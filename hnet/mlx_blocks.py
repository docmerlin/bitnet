"""MLX ternary linear, transformer block, and legacy MTP primitives for H-Net / BitLoom."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from hnet.config import TernaryHNetConfig

_TORCH_FLOAT32_EPS = 1.1920928955078125e-07
_MASK_FLOOR = -1e9


def _mask_floor(dtype) -> mx.array:
    """Finite additive mask floor that never overflows to -inf in bf16 or fp16."""
    value = -1e4 if dtype == mx.float16 else _MASK_FLOOR
    return mx.array(value, dtype=dtype)


def rope(x: mx.array, *, theta: float, offset: int = 0) -> mx.array:
    """Interleaved-pair RoPE on ``x`` [batch, heads, seq, head_dim]."""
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
    """Mask for one query block against ``[previous block, current block]``."""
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
    """Fold a caller mask into ``base_bias`` and return ``(attn_bias, query_valid)``."""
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
    """Ternary linear with optional Hadamard-preconditioned inputs for H-Net stages."""

    def __init__(self, in_features: int, out_features: int, *, config: TernaryHNetConfig) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.use_hadamard = bool(config.use_hadamard) and in_features & (in_features - 1) == 0
        self.per_tensor_weight_scale = bool(getattr(config, "per_tensor_weight_scale", False))

        bound = 1.0 / math.sqrt(in_features)
        self.weight = mx.random.uniform(low=-bound, high=bound, shape=(out_features, in_features))
        self._pinned_weight: mx.array | None = None
        self._pinned_packed: tuple[mx.array, mx.array, int] | None = None
        self.fixed_scale: float | None = None

    def prepare_input(self, x: mx.array) -> mx.array:
        if self.use_hadamard:
            x = mx.hadamard_transform(x)
        return x

    def effective_weight(self) -> mx.array:
        if self._pinned_weight is not None:
            return self._pinned_weight
        weight = self.weight
        if self.fixed_scale is None:
            from mlx_model import _ste_cached_weight, _step_ste_weight_cache

            step_cache = _step_ste_weight_cache.get()
            if step_cache is not None:
                cached = step_cache.get((id(self), "weight"))
                if cached is not None:
                    return _ste_cached_weight(weight, cached)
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
        return mx.stop_gradient(ternary * scale) + (weight - mx.stop_gradient(weight))

    def pin_inference_weight(self, *, prefer_packed: bool = False) -> None:
        """Materialize one effective or packed 2-bit weight for the generation lifetime."""
        self._pinned_weight = None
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
        config: TernaryHNetConfig,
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
        window = self.local_window
        return (
            self.causal
            and attention_mask is None
            and window is not None
            and 0 < window < seq_len
        )

    def _windowed_attend(self, q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        window = self.local_window
        batch, heads, seq_len, head_dim = q.shape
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
        head_context = mx.fast.scaled_dot_product_attention(
            queries[:, :, 0], keys[:, :, 0], values[:, :, 0], scale=scale, mask="causal"
        )
        if blocks == 1:
            return head_context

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

    def __init__(self, dim: int, multiplier: float, *, config: TernaryHNetConfig) -> None:
        super().__init__()
        hidden_dim = max(int(dim * multiplier), dim)
        self.hidden_dim = hidden_dim
        self.gate_proj = MLXHBitLinear(dim, hidden_dim, config=config)
        self.up_proj = MLXHBitLinear(dim, hidden_dim, config=config)
        self.mid_proj = MLXHBitLinear(hidden_dim, hidden_dim, config=config)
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
        config: TernaryHNetConfig,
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


class MLXHNetMTPTransform(nn.Module):
    """Legacy parallel MTP projection head (kept for loading pre-EAGLE-3 checkpoints)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(dim, eps=_TORCH_FLOAT32_EPS)
        self.projection = nn.Linear(dim, dim, bias=False)

    def __call__(self, hidden: mx.array) -> mx.array:
        return self.projection(self.norm(hidden))
