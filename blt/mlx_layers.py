"""MLX transformer primitives for the ternary BLT student.

A numerical mirror of :mod:`blt.layers.transformer_block` and
:mod:`blt.layers.cross_attention`, not of the BitNet stack's ``MLXHBitLinear``.
The two stacks agree on ternary weight quantization, and
``mx.hadamard_transform`` matches the torch dense Hadamard matmul to float32
precision, but BLT's blocks differ in shape (SwiGLU with an identity-initialised
``mid_proj``, cross-attention with a projected residual), so these are written
against the BLT torch modules and parity-tested against them.

Conventions worth stating because they are easy to get silently wrong:

- RoPE rotates *interleaved pairs* (``x[0::2]``/``x[1::2]``), the original
  RoFormer/GPT-J form (``mx.fast.rope(traditional=True)``), not the half-split
  NeoX/Llama form.
- ``RMSNorm`` uses the float32 machine epsilon, because ``torch.nn.RMSNorm``
  defaults ``eps=None`` and falls back to ``finfo(dtype).eps``. MLX's own default
  is 1e-5, which would quietly diverge.
- Fully masked query rows are zeroed after attention rather than left to softmax
  into a uniform distribution over dropped keys.
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from blt.config import TernaryBLTConfig
from blt.ngram_hash import HASH_MODULUS, HASH_PAD, hash_bases

# torch.nn.RMSNorm(dim) leaves eps=None and uses finfo(x.dtype).eps at runtime.
_TORCH_FLOAT32_EPS = 1.1920928955078125e-07

_MASK_FLOOR = -1e9


def _mask_floor(dtype) -> mx.array:
    """Finite additive mask floor that never overflows to -inf in bf16 or fp16."""
    value = -1e4 if dtype == mx.float16 else _MASK_FLOOR
    return mx.array(value, dtype=dtype)


def rope(x: mx.array, *, theta: float, offset: int = 0) -> mx.array:
    """RoPE on ``x`` [batch, heads, seq, head_dim], matching ``utils.apply_rotary_emb``.

    ``traditional=True`` rotates consecutive pairs, the layout ``utils.rotate_half``
    uses. The fused kernel needs no cos/sin tables, so decode at ``offset`` costs
    O(new positions), not O(offset).

    Needs MLX with PrismML-Eng/mlx 76a977ca (ml-explore #3498): older builds
    rotate only batch row 0 for ``seq == 1``, ``batch > 1``, scalar offset.
    """
    return mx.fast.rope(x, x.shape[-1], traditional=True, base=theta, scale=1.0, offset=offset)


def causal_window_attention_bias(seq_len: int, window: int | None, *, dtype=mx.float32) -> mx.array:
    """Additive bias for causal attention, optionally limited to a sliding window."""
    q_pos = mx.arange(seq_len).reshape(seq_len, 1)
    k_pos = mx.arange(seq_len).reshape(1, seq_len)
    invalid = k_pos > q_pos
    if window is not None and window > 0:
        invalid = invalid | (q_pos - k_pos >= window)
    return mx.where(invalid, _mask_floor(dtype), mx.array(0.0, dtype=dtype))


def windowed_block_attention_bias(window: int, *, dtype=mx.float32) -> mx.array:
    """Mask for one query block against ``[previous block, current block]``.

    Query at offset ``p`` in a block covering absolute positions ``[jw, jw+w)``
    attends to absolute ``[jw+p-w+1, jw+p]``, which in the concatenated pair is
    exactly ``[p+1, p+w]`` -- a fixed band, the same for every block. Shape
    ``[w, 2w]``.
    """
    p = mx.arange(window).reshape(window, 1)
    c = mx.arange(2 * window).reshape(1, 2 * window)
    keep = (c >= p + 1) & (c <= p + window)
    return mx.where(keep, mx.array(0.0, dtype=dtype), _mask_floor(dtype))


def combine_attention_bias(
    attention_mask: mx.array | None,
    *,
    base_bias: mx.array | None,
    batch_size: int,
    q_len: int,
    k_len: int,
    dtype=mx.float32,
) -> tuple[mx.array | None, mx.array | None]:
    """Fold a caller mask into ``base_bias``; mirrors ``utils.combine_attention_bias``.

    Returns ``(attn_bias, query_valid)``. ``query_valid`` marks rows the caller
    must zero afterwards: a row with every key dropped still softmaxes to a
    uniform distribution over nothing, which is not zero.
    """
    if attention_mask is None:
        return base_bias, None

    if attention_mask.ndim == 2:
        keep = attention_mask[:, None, None, :k_len].astype(mx.bool_)
        query_valid = attention_mask[:, None, :q_len, None].astype(mx.bool_)
    else:
        keep = attention_mask[:, None, :q_len, :k_len].astype(mx.bool_)
        query_valid = mx.any(keep, axis=-1, keepdims=True)

    if base_bias is None:
        attn_bias = mx.zeros((batch_size, 1, q_len, k_len), dtype=dtype)
    else:
        attn_bias = mx.broadcast_to(base_bias, (batch_size, 1, q_len, k_len))
    attn_bias = mx.where(keep, attn_bias, _mask_floor(dtype))
    return attn_bias, query_valid


class MLXHBitLinear(nn.Module):
    """Ternary linear with optional Hadamard-preconditioned inputs.

    Matches ``layers.h_bitlinear.HBitLinear``: per-output-channel abs-mean weight
    scale and a straight-through estimator. Weight is stored ``[out, in]`` so
    checkpoints transfer directly. Activations stay full precision.
    """

    def __init__(self, in_features: int, out_features: int, *, config: TernaryBLTConfig) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.use_hadamard = bool(config.use_hadamard) and in_features & (in_features - 1) == 0
        self.per_tensor_weight_scale = bool(getattr(config, "per_tensor_weight_scale", False))

        # kaiming_uniform_(a=sqrt(5)) reduces to U(-1/sqrt(fan_in), 1/sqrt(fan_in)).
        bound = 1.0 / math.sqrt(in_features)
        self.weight = mx.random.uniform(low=-bound, high=bound, shape=(out_features, in_features))
        # Generation-only: materialize ternarized weight once per generate() call
        # instead of redoing abs-mean scale + threshold every matmul. None while training.
        self._pinned_weight: mx.array | None = None
        self._pinned_packed: tuple[mx.array, mx.array, int] | None = None
        # Set by MLXTernaryMLP for mid_proj only; see TernaryBLTConfig.mid_fixed_scale.
        self.fixed_scale: float | None = None

    def prepare_input(self, x: mx.array) -> mx.array:
        if self.use_hadamard:
            x = mx.hadamard_transform(x)
        return x

    def effective_weight(self) -> mx.array:
        if self._pinned_weight is not None:
            return self._pinned_weight
        weight = self.weight
        if self.fixed_scale is not None:
            normalized = weight / self.fixed_scale
            ternary = mx.where(normalized > 0.5, 1.0, mx.where(normalized < -0.5, -1.0, 0.0)).astype(weight.dtype)
            return mx.stop_gradient(ternary) + (weight - mx.stop_gradient(weight))
        if self.per_tensor_weight_scale:
            scale = mx.maximum(mx.mean(mx.abs(mx.stop_gradient(weight))), 1e-5)
        else:
            scale = mx.maximum(mx.mean(mx.abs(mx.stop_gradient(weight)), axis=-1, keepdims=True), 1e-5)
        normalized = weight / scale
        ternary = mx.where(normalized > 0.5, 1.0, mx.where(normalized < -0.5, -1.0, 0.0)).astype(weight.dtype)
        # BitNet STE: sg(q) + (w - sg(w)). Not w + sg(q - w) — that subtracts
        # q-w and loses digits on the identity FFN mid (w ~ N, q ~ 1).
        return mx.stop_gradient(ternary * scale) + (weight - mx.stop_gradient(weight))

    def pin_inference_weight(self, *, prefer_packed: bool = False) -> None:
        """Materialize one effective or packed 2-bit weight for the generation lifetime."""
        self._pinned_weight = None  # force recompute from current master
        self._pinned_packed = None
        if (
            prefer_packed
            and not self.per_tensor_weight_scale
            and self.fixed_scale is None
            and self.in_features % 32 == 0
            and min(self.weight.shape) >= 32
            and mx.metal.is_available()
            and mx.default_device() == mx.gpu
        ):
            try:
                from mlx_ternary_kernel import pack_ternary_weight

                packed, scales, group_size = pack_ternary_weight(self.weight)
                self._pinned_packed = (packed, scales, group_size)
                return
            except ValueError:
                self._pinned_packed = None
        self._pinned_weight = self.effective_weight()

    def clear_pinned_inference_weight(self) -> None:
        self._pinned_weight = None
        self._pinned_packed = None

    def __call__(self, x: mx.array) -> mx.array:
        return self.forward_prepared(self.prepare_input(x))

    def forward_prepared(self, x: mx.array) -> mx.array:
        """Project input already prepared by an equivalent layer."""
        if self._pinned_packed is not None:
            packed, scales, group_size = self._pinned_packed
            if scales.dtype != x.dtype:
                scales = scales.astype(x.dtype)
            if x.size == x.shape[-1]:
                from mlx_ternary_kernel import ternary_fused_linear_m1

                return ternary_fused_linear_m1(
                    x,
                    packed,
                    scales,
                    in_dim=self.in_features,
                    out_dim=self.out_features,
                    group_size=group_size,
                    prepare=False,
                )
            return mx.quantized_matmul(
                x,
                packed,
                scales,
                -scales,
                group_size=group_size,
                bits=2,
            )
        return x @ self.effective_weight().T


def _rms_norm(dim: int) -> nn.RMSNorm:
    return nn.RMSNorm(dim, eps=_TORCH_FLOAT32_EPS)


def _attend(q: mx.array, k: mx.array, v: mx.array, bias: mx.array | None, valid: mx.array | None) -> mx.array:
    scale = 1.0 / math.sqrt(q.shape[-1])
    context = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=bias)
    if valid is not None:
        context = mx.where(valid, context, 0.0)
    return context


class MLXTernarySelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        config: TernaryBLTConfig,
        local_window: int | None = None,
        causal: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.local_window = local_window
        self.causal = causal
        self.rope_theta = config.rope_theta

        self.q_proj = MLXHBitLinear(dim, dim, config=config)
        self.k_proj = MLXHBitLinear(dim, dim, config=config)
        self.v_proj = MLXHBitLinear(dim, dim, config=config)
        self.o_proj = MLXHBitLinear(dim, dim, config=config)

    def _chunkable(self, seq_len: int, attention_mask: mx.array | None) -> bool:
        """Whether the windowed path can run block-by-block instead of dense.

        Needs a causal window shorter than the sequence -- below that the
        dense mask is already the smaller matrix. A caller mask is folded per
        key, which the shared band mask cannot express, so those fall back.
        """
        window = self.local_window
        return (
            self.causal
            and attention_mask is None
            and window is not None
            and 0 < window < seq_len
        )

    def _windowed_attend(self, q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        """Causal sliding-window attention over query blocks of ``local_window``.

        The dense path scores every query against every key and then throws away
        everything outside the band -- at sequence 1024 and window 256 that is
        75% of the work. Here each query block sees only the previous and current
        key blocks, folded onto the batch axis. Identical output to the dense mask.

        Block 0 runs separately rather than sharing the fold. Its "previous"
        block is zero padding that has to be masked away entirely, and
        broadcasting a per-block-instance mask to express that costs
        ``[batch*blocks, 1, window, 2*window]`` -- 33 MB at batch 16, sequence
        1024, window 256, against 4 MB for the dense mask this is replacing.
        Two calls with two shared masks allocate neither.
        """
        window = self.local_window
        batch, heads, seq_len, head_dim = q.shape
        # A generated prefix almost never tiles the window. Pad only the last
        # block: causal masking hides these future keys from every real query,
        # and the padded query outputs are discarded before the projection.
        # This keeps attention O(sequence * window) between window boundaries.
        padding = (-seq_len) % window
        if padding:
            pads = [(0, 0), (0, 0), (0, padding), (0, 0)]
            q, k, v = (mx.pad(t, pads) for t in (q, k, v))
        blocks = (seq_len + padding) // window
        scale = 1.0 / math.sqrt(head_dim)

        def blocked(t):
            return t.reshape(batch, heads, blocks, window, head_dim)

        def fold(t, count):
            return t.transpose(0, 2, 1, 3, 4).reshape(batch * count, heads, -1, head_dim)

        queries, keys, values = blocked(q), blocked(k), blocked(v)

        # Block 0: plain causal attention over its own keys.
        head_context = mx.fast.scaled_dot_product_attention(
            queries[:, :, 0], keys[:, :, 0], values[:, :, 0], scale=scale, mask="causal"
        )

        if blocks == 1:
            return head_context

        # Blocks 1..n-1: each against [previous, current], one shared band mask.
        def pair(t):
            return fold(mx.concatenate([t[:, :, :-1], t[:, :, 1:]], axis=3), blocks - 1)

        tail_context = mx.fast.scaled_dot_product_attention(
            fold(queries[:, :, 1:], blocks - 1),
            pair(keys),
            pair(values),
            scale=scale,
            mask=windowed_block_attention_bias(window, dtype=q.dtype),
        )
        tail_context = tail_context.reshape(batch, blocks - 1, heads, window, head_dim)
        context = mx.concatenate([head_context[:, :, None], tail_context.transpose(0, 2, 1, 3, 4)], axis=2)
        return context.reshape(batch, heads, seq_len + padding, head_dim)[:, :, :seq_len]

    def _project_qkv(self, x: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        batch_size, seq_len, _ = x.shape

        def heads(t):
            return t.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        prepared = self.q_proj.prepare_input(x)
        q, k, v = (heads(layer.forward_prepared(prepared)) for layer in (self.q_proj, self.k_proj, self.v_proj))
        return q, k, v

    def __call__(self, x: mx.array, attention_mask: mx.array | None = None) -> mx.array:
        batch_size, seq_len, _ = x.shape
        q, k, v = self._project_qkv(x)
        q = rope(q, theta=self.rope_theta)
        k = rope(k, theta=self.rope_theta)

        if self._chunkable(seq_len, attention_mask):
            context = self._windowed_attend(q, k, v)
        else:
            base_bias = (
                causal_window_attention_bias(seq_len, self.local_window, dtype=q.dtype)
                if self.causal
                else None
            )
            bias, valid = combine_attention_bias(
                attention_mask,
                base_bias=base_bias,
                batch_size=batch_size,
                q_len=seq_len,
                k_len=seq_len,
                dtype=q.dtype,
            )
            context = _attend(q, k, v, bias, valid)
        context = context.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, self.dim)
        return self.o_proj(context)

    def prefill(self, x: mx.array) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        """Full-prefix attention; return output and (K, V) cache for later extend.

        Generation only, no padding mask. Matches ``__call__`` with mask=None.
        """
        batch_size, seq_len, _ = x.shape
        q, k, v = self._project_qkv(x)
        q = rope(q, theta=self.rope_theta)
        k = rope(k, theta=self.rope_theta)
        if self._chunkable(seq_len, None):
            context = self._windowed_attend(q, k, v)
        else:
            base_bias = (
                causal_window_attention_bias(seq_len, self.local_window, dtype=q.dtype)
                if self.causal
                else None
            )
            context = _attend(q, k, v, base_bias, None)
        context = context.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, self.dim)
        return self.o_proj(context), (k, v)

    def extend(
        self, x: mx.array, cache: tuple[mx.array, mx.array], *, offset: int
    ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        """One (or few) new positions with prior K/V; returns last-chunk output + cache.

        ``offset`` is the absolute position of the first new token (for RoPE).
        A single new query needs no mask; multiple new queries retain their
        causal/window mask until attention has consumed the shared history.
        """
        batch_size, new_len, _ = x.shape
        q, k_new, v_new = self._project_qkv(x)
        total = offset + new_len
        q = rope(q, theta=self.rope_theta, offset=offset)
        k_new = rope(k_new, theta=self.rope_theta, offset=offset)
        k = mx.concatenate([cache[0], k_new], axis=2)
        v = mx.concatenate([cache[1], v_new], axis=2)
        window = self.local_window
        if window is not None and window > 0:
            keep = window + new_len - 1
            k, v = k[:, :, -keep:], v[:, :, -keep:]
        bias = None
        if new_len > 1:
            q_pos = mx.arange(offset, total)[:, None]
            k_pos = mx.arange(total - k.shape[2], total)[None, :]
            keep_mask = q_pos >= k_pos if self.causal else mx.ones((new_len, k.shape[2]), dtype=mx.bool_)
            if window is not None and window > 0:
                keep_mask = keep_mask & (k_pos > q_pos - window)
            bias = mx.where(keep_mask, mx.array(0.0, dtype=q.dtype), mx.array(-1e9, dtype=q.dtype))
        context = _attend(q, k, v, bias, None)
        if window is not None and window > 0:
            k, v = k[:, :, -window:], v[:, :, -window:]
        context = context.transpose(0, 2, 1, 3).reshape(batch_size, new_len, self.dim)
        return self.o_proj(context), (k, v)


class MLXTernaryMLP(nn.Module):
    """SwiGLU expand -> mid (silu) -> down, with ``mid_proj`` seeded to identity."""

    def __init__(self, dim: int, multiplier: float, *, config: TernaryBLTConfig) -> None:
        super().__init__()
        hidden_dim = max(int(dim * multiplier), dim)
        self.hidden_dim = hidden_dim
        self.gate_proj = MLXHBitLinear(dim, hidden_dim, config=config)
        self.up_proj = MLXHBitLinear(dim, hidden_dim, config=config)
        self.mid_proj = MLXHBitLinear(hidden_dim, hidden_dim, config=config)
        # Scaled so ternarisation lands on a *true* identity. The per-output-channel
        # scale is mean(|row|); a plain eye(N) row is one 1 and N-1 zeros, so the
        # scale is 1/N and the quantised weight comes out as eye(N)/N -- a 1/1024
        # attenuator, not a pass-through. eye(N)*N gives mean(|row|) = 1, so the
        # quantised weight is exactly eye(N).
        if config.mid_fixed_scale is None:
            if self.mid_proj.use_hadamard:
                self.mid_proj.weight = mx.hadamard_transform(
                    mx.eye(hidden_dim, dtype=mx.float32)
                ).astype(self.mid_proj.weight.dtype)
            else:
                self.mid_proj.weight = mx.eye(hidden_dim, dtype=self.mid_proj.weight.dtype) * hidden_dim
        else:
            c = config.mid_fixed_scale
            self.mid_proj.fixed_scale = c
            noise = mx.random.normal((hidden_dim, hidden_dim))
            if self.mid_proj.use_hadamard:
                h_sign = mx.hadamard_transform(mx.eye(hidden_dim, dtype=mx.float32)) * math.sqrt(hidden_dim)
                self.mid_proj.weight = c * (h_sign + 0.1 * noise)
            else:
                self.mid_proj.weight = c * (mx.eye(hidden_dim) + 0.1 * noise)
        self.down_proj = MLXHBitLinear(hidden_dim, dim, config=config)

    def __call__(self, x: mx.array) -> mx.array:
        prepared = self.gate_proj.prepare_input(x)
        gate = self.gate_proj.forward_prepared(prepared)
        up = self.up_proj.forward_prepared(prepared)
        hidden = nn.silu(gate) * up
        return self.down_proj(nn.silu(self.mid_proj(hidden)))


class MLXTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        config: TernaryBLTConfig,
        ffn_multiplier: float,
        local_window: int | None = None,
        causal: bool = True,
    ) -> None:
        super().__init__()
        self.attn_norm = _rms_norm(dim)
        self.mlp_norm = _rms_norm(dim)
        self.attn = MLXTernarySelfAttention(
            dim, num_heads, config=config, local_window=local_window, causal=causal
        )
        self.mlp = MLXTernaryMLP(dim, ffn_multiplier, config=config)

    def __call__(self, x: mx.array, attention_mask: mx.array | None = None) -> mx.array:
        x = x + self.attn(self.attn_norm(x), attention_mask=attention_mask)
        return x + self.mlp(self.mlp_norm(x))

    def prefill(self, x: mx.array) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        attn_out, cache = self.attn.prefill(self.attn_norm(x))
        x = x + attn_out
        return x + self.mlp(self.mlp_norm(x)), cache

    def extend(
        self, x: mx.array, cache: tuple[mx.array, mx.array], *, offset: int
    ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        attn_out, cache = self.attn.extend(self.attn_norm(x), cache, offset=offset)
        x = x + attn_out
        return x + self.mlp(self.mlp_norm(x)), cache


class MLXTernaryCrossAttention(nn.Module):
    def __init__(
        self,
        query_dim: int,
        kv_dim: int,
        *,
        hidden_dim: int,
        num_heads: int,
        config: TernaryBLTConfig,
        output_dim: int | None = None,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if (hidden_dim // num_heads) % 2 != 0:
            raise ValueError("cross-attention head_dim must be even")

        self.output_dim = output_dim or query_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.query_norm = _rms_norm(query_dim)
        self.kv_norm = _rms_norm(kv_dim)
        self.q_proj = MLXHBitLinear(query_dim, hidden_dim, config=config)
        self.k_proj = MLXHBitLinear(kv_dim, hidden_dim, config=config)
        self.v_proj = MLXHBitLinear(kv_dim, hidden_dim, config=config)
        self.out_proj = MLXHBitLinear(hidden_dim, self.output_dim, config=config)
        self.residual_proj = (
            MLXHBitLinear(query_dim, self.output_dim, config=config)
            if query_dim != self.output_dim
            else None
        )

    def _as_heads(self, tensor: mx.array) -> mx.array:
        batch, length, _ = tensor.shape
        return tensor.reshape(batch, length, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

    def project_kv(self, key_value: mx.array) -> tuple[mx.array, mx.array]:
        """K/V of frozen latents, reusable across draft queries."""
        normed_kv = self.kv_norm(key_value)
        prepared = self.k_proj.prepare_input(normed_kv)
        return (
            self._as_heads(self.k_proj.forward_prepared(prepared)),
            self._as_heads(self.v_proj.forward_prepared(prepared)),
        )

    def forward_uniform_spans(
        self,
        query: mx.array,
        key_value: mx.array,
        patch_lengths: mx.array,
        span_size: int,
    ) -> mx.array:
        """Cross-attend each patch query to its contiguous byte span.

        The generic path below forms a ``[batch, patches, bytes]`` mask and
        invokes attention over the whole byte sequence. Uniform patches let us
        reshape the sequence into ``[batch, patches, span, hidden]`` instead;
        attention then computes exactly the allowed patch/byte pairs. The final
        span may be shorter, and per-row suffix padding is masked by
        ``patch_lengths``.

        This preserves the BLT operation (learned within-patch pooling) while
        avoiding dense masked score computation. Ragged entropy patches retain
        the generic path because their spans cannot be represented by one view.
        """
        if span_size <= 0:
            raise ValueError("span_size must be positive")
        batch_size, query_len, _ = query.shape
        seq_len = key_value.shape[1]
        expected_patches = (seq_len + span_size - 1) // span_size
        if query_len != expected_patches or patch_lengths.shape != (batch_size, query_len):
            raise ValueError("uniform span layout does not match query and key shapes")

        padded_len = expected_patches * span_size
        padding = padded_len - seq_len
        if padding:
            key_value = mx.pad(key_value, [(0, 0), (0, padding), (0, 0)])

        q = self._as_heads(self.q_proj(self.query_norm(query)))
        k, v = self.project_kv(key_value)
        # [B, H, P*W, D] -> [B*P, H, W, D].
        k = k.reshape(batch_size, self.num_heads, query_len, span_size, self.head_dim)
        v = v.reshape(batch_size, self.num_heads, query_len, span_size, self.head_dim)
        k = k.transpose(0, 2, 1, 3, 4).reshape(batch_size * query_len, self.num_heads, span_size, self.head_dim)
        v = v.transpose(0, 2, 1, 3, 4).reshape(batch_size * query_len, self.num_heads, span_size, self.head_dim)
        q = q.transpose(0, 2, 1, 3).reshape(
            batch_size * query_len, self.num_heads, 1, self.head_dim
        )

        positions = mx.arange(span_size, dtype=patch_lengths.dtype).reshape(1, 1, 1, span_size)
        valid = positions < patch_lengths[..., None, None]
        query_valid = (patch_lengths > 0).reshape(batch_size * query_len, 1, 1, 1)
        floor = _mask_floor(q.dtype)
        bias = mx.where(valid, mx.array(0.0, dtype=q.dtype), floor)
        context = _attend(q, k, v, bias.reshape(batch_size * query_len, 1, 1, span_size), query_valid)
        context = context.reshape(batch_size, query_len, self.num_heads, self.head_dim)
        context = context.reshape(batch_size, query_len, self.hidden_dim)
        residual = self.residual_proj(query) if self.residual_proj is not None else query
        return residual + self.out_proj(context)

    def forward_patch_slots(
        self,
        query: mx.array,
        key_value: mx.array,
        patch_ids: mx.array,
        *,
        num_patches: int,
        k_slots: int,
        valid: mx.array | None = None,
        projected_kv: tuple[mx.array, mx.array] | None = None,
    ) -> mx.array:
        """O(B*L*k) exact decoder cross-attention over each byte's ``k_slots`` patch keys."""
        batch_size, query_len, _ = query.shape
        q = self._as_heads(self.q_proj(self.query_norm(query)))  # [B, H, L, Dh]
        k, v = projected_kv if projected_kv is not None else self.project_kv(key_value)
        # [B, H, P*k, Dh] -> [B, P, H, k, Dh] so indexing by [batch, patch_id] gathers [B, L, H, k, Dh].
        k_p = k.reshape(batch_size, self.num_heads, num_patches, k_slots, self.head_dim).transpose(0, 2, 1, 3, 4)
        v_p = v.reshape(batch_size, self.num_heads, num_patches, k_slots, self.head_dim).transpose(0, 2, 1, 3, 4)
        safe_ids = mx.stop_gradient(mx.clip(patch_ids, 0, max(num_patches - 1, 0)).astype(mx.int32))
        batch_idx = mx.stop_gradient(mx.arange(batch_size, dtype=mx.int32)[:, None])
        k_sel = k_p[batch_idx, safe_ids]
        v_sel = v_p[batch_idx, safe_ids]
        q_t = q.transpose(0, 2, 1, 3)[..., None, :]  # [B, L, H, 1, Dh]
        scores = mx.sum(q_t * k_sel, axis=-1) * (self.head_dim ** -0.5)
        weights = mx.softmax(scores.astype(mx.float32), axis=-1).astype(v_sel.dtype)
        context = mx.sum(weights[..., None] * v_sel, axis=-2)  # [B, L, H, Dh]
        if valid is not None:
            context = mx.where(valid[:, :, None, None], context, 0.0)
        context = context.reshape(batch_size, query_len, self.hidden_dim)
        residual = self.residual_proj(query) if self.residual_proj is not None else query
        return residual + self.out_proj(context)

    def __call__(
        self,
        query: mx.array,
        key_value: mx.array,
        *,
        mask: mx.array | None = None,
        projected_kv: tuple[mx.array, mx.array] | None = None,
        uniform_span_size: int | None = None,
        span_lengths: mx.array | None = None,
    ) -> mx.array:
        if uniform_span_size is not None:
            if mask is not None or projected_kv is not None or span_lengths is None:
                raise ValueError("uniform span attention requires span lengths and no dense mask/cache")
            return self.forward_uniform_spans(query, key_value, span_lengths, uniform_span_size)
        batch_size, query_len, _ = query.shape
        k, v = projected_kv if projected_kv is not None else self.project_kv(key_value)
        q = self._as_heads(self.q_proj(self.query_norm(query)))
        kv_len = k.shape[2]

        bias, valid = combine_attention_bias(
            mask, base_bias=None, batch_size=batch_size, q_len=query_len, k_len=kv_len, dtype=q.dtype
        )
        context = _attend(q, k, v, bias, valid)
        context = context.transpose(0, 2, 1, 3).reshape(batch_size, query_len, self.hidden_dim)
        residual = self.residual_proj(query) if self.residual_proj is not None else query
        return residual + self.out_proj(context)


class MLXTernaryPatchGather(nn.Module):
    """Byte reads the value of the one patch it belongs to.

    Mirrors :class:`blt.layers.cross_attention.TernaryPatchGather`, which
    replaced a cross-attention whose mask was one-hot by construction. With a
    single permitted key the attention weights are a constant 1, so the query and
    key projections could not affect the output and received exactly zero
    gradient. Only ``kv_norm``, ``v_proj``, ``out_proj`` and the residual
    projection survive.
    """

    def __init__(
        self,
        query_dim: int,
        kv_dim: int,
        *,
        hidden_dim: int,
        num_heads: int,
        config: TernaryBLTConfig,
        output_dim: int | None = None,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")

        self.output_dim = output_dim or query_dim
        self.hidden_dim = hidden_dim
        self.kv_norm = _rms_norm(kv_dim)
        self.v_proj = MLXHBitLinear(kv_dim, hidden_dim, config=config)
        self.out_proj = MLXHBitLinear(hidden_dim, self.output_dim, config=config)
        self.residual_proj = (
            MLXHBitLinear(query_dim, self.output_dim, config=config)
            if query_dim != self.output_dim
            else None
        )

    def project_values(self, key_value: mx.array) -> mx.array:
        """Value projection of frozen latents, reusable across draft queries."""
        return self.v_proj(self.kv_norm(key_value))

    def __call__(
        self,
        query: mx.array,
        key_value: mx.array,
        patch_ids: mx.array,
        *,
        valid: mx.array | None = None,
        values: mx.array | None = None,
    ) -> mx.array:
        if values is None:
            values = self.project_values(key_value)
        # patch_ids is -1 on padded bytes; clamp to keep the gather in range and
        # zero those rows, matching what a fully masked attention row produced.
        safe = mx.maximum(patch_ids, 0)[..., None]
        gathered = mx.take_along_axis(
            values, mx.broadcast_to(safe, (*patch_ids.shape, values.shape[-1])), axis=1
        )
        if valid is not None:
            gathered = mx.where(valid[..., None], gathered, 0.0)
        residual = self.residual_proj(query) if self.residual_proj is not None else query
        return residual + self.out_proj(gathered)


class MLXHashNgramEmbedding(nn.Module):
    """Hashed byte n-gram embeddings summed into the byte embedding.

    Meta's BLT, eq. 3: ``e_i = (x_i + sum_n E_n[Hash(g_{i,n})]) / (|sizes| + 1)``.
    See :mod:`blt.ngram_hash` for why this exists and what the hash guarantees.

    One table holds every size, offset by slot, which keeps the whole thing to a
    single gather. The tables are ``ngram_dim`` wide rather than ``local_dim``
    and a shared projection lifts the sum back up -- at this scale Meta's
    full-width tables would outweigh the model.
    """

    def __init__(self, config: TernaryBLTConfig) -> None:
        super().__init__()
        self.sizes = tuple(config.ngram_sizes)
        self.vocab_size = int(config.ngram_vocab_size)
        self.dim = int(config.ngram_dim)
        self.embedding = nn.Embedding(len(self.sizes) * self.vocab_size, self.dim)
        self.proj = (
            MLXHBitLinear(self.dim, config.local_dim, config=config)
            if self.dim != config.local_dim
            else None
        )
        # Derived constants, deliberately not module state: storing them would
        # put them in parameters() on this side and not in the torch state dict,
        # breaking the name-for-name parity both stacks are built on.
        self.bases = hash_bases(max(self.sizes))

    def hashes(self, input_ids: mx.array) -> tuple[mx.array, mx.array]:
        """``(indices, valid)`` per n-gram size, both ``[len(sizes), B, L]``."""
        batch, length = input_ids.shape
        ids = input_ids.astype(mx.int64)
        running = mx.zeros((batch, length), dtype=mx.int64)
        wanted = {size: slot for slot, size in enumerate(self.sizes)}
        indices: list[mx.array] = [None] * len(self.sizes)
        valid: list[mx.array] = [None] * len(self.sizes)
        positions = mx.arange(length)
        for lag in range(max(self.sizes)):
            if lag == 0:
                shifted = ids
            elif lag < length:
                pad = mx.full((batch, lag), HASH_PAD, dtype=mx.int64)
                shifted = mx.concatenate((pad, ids[:, : length - lag]), axis=1)
            else:
                shifted = mx.full((batch, length), HASH_PAD, dtype=mx.int64)
            running = mx.remainder(running + shifted * self.bases[lag], HASH_MODULUS)
            size = lag + 1
            if size in wanted:
                slot = wanted[size]
                indices[slot] = mx.remainder(running, self.vocab_size)
                valid[slot] = mx.broadcast_to(positions[None, :] >= size - 1, (batch, length))
        return mx.stack(indices), mx.stack(valid)

    def __call__(self, byte_embeddings: mx.array, input_ids: mx.array, attention_mask: mx.array | None = None):
        indices, valid = self.hashes(input_ids)
        if attention_mask is not None:
            # Padding is a suffix, so a position being real implies its whole
            # backward window is real; masking the position is enough.
            valid = valid & attention_mask.astype(mx.bool_)[None]
        offsets = (mx.arange(len(self.sizes), dtype=indices.dtype) * self.vocab_size)[:, None, None]
        gathered = self.embedding(indices + offsets)
        gathered = mx.where(valid[..., None], gathered, 0.0)
        total = mx.sum(gathered, axis=0).astype(byte_embeddings.dtype)
        if self.proj is not None:
            total = self.proj(total)
        # Eq. 3 is a plain sum. An earlier draft averaged over |sizes|+1, which
        # measured as dividing the byte embedding by 7 -- std 0.994 -> 0.204 --
        # because the projected n-gram term is much smaller than the byte term,
        # so the mean mostly just shrinks the latter.
        return byte_embeddings + total
