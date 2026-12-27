"""MLX primitives for ternary H-Net (Dynamic Chunking + Mamba-2 SSD).

Implements the core mechanisms of:
  "Dynamic Chunking for End-to-End Hierarchical Sequence Modeling"
  (Hwang, Wang, Gu — arXiv:2507.07955):

- :class:`MLXTernaryMamba2Block`: O(L) chunked State Space Duality (SSD) with
  causal depthwise conv, ternary ``MLXHBitLinear`` projections, and O(1)
  streaming decode step.
- :class:`MLXRoutingModule`: adjacent-token cosine-similarity boundary router
  with identity-initialized Q/K projections and causal streaming step.
- :class:`MLXChunkLayer`: zero-host-sync ``argsort`` static-capacity chunker
  (``mx.compile``-friendly) plus exact dynamic mode.
- :class:`MLXDeChunkLayer`: FP32 recurrence-scan EMA smoothing
  module + causal plug-back + O(1) streaming step.
- :func:`mlx_ste_ones` & :func:`mlx_ratio_loss`: straight-through confidence
  gating (Eq. 8) and MoE-style compression ratio loss (Eq. 10).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import mlx.core as mx
import mlx.nn as nn

from blt.mlx_layers import MLXHBitLinear
from hnet import mlx_kernels
from hnet.config import TernaryHNetConfig

_TORCH_FLOAT32_EPS = 1.1920928955078125e-07


def _safe_cumsum(x: mx.array, *, axis: int) -> mx.array:
    """Cumulative sum guarded against MLX 0.32 Metal GPU scan bugs.

    MLX 0.32 has two Metal scan hazards:
      1. ``mx.cumsum`` along an axis of size 1 can corrupt adjacent live
         ``SmallSizePool`` parameter buffers on GPU.
      2. Last-axis ``mx.cumsum`` on a non-contiguous view with odd length
         can read stale recycled Metal buffers.
    """
    ax = axis if axis >= 0 else x.ndim + axis
    if x.shape[ax] <= 1:
        return x
    if ax == x.ndim - 1:
        x = mx.contiguous(x)
    return mx.cumsum(x, axis=ax)


def mlx_ste_ones(p: mx.array) -> mx.array:
    """Straight-through estimator with forward value 1.0 and unit gradient w.r.t. ``p``.

    Matches H-Net Eq. 8 (``STE.forward(x) = ones_like(x)``, ``STE.backward(g) = g``).
    """
    return p + mx.stop_gradient(mx.ones_like(p) - p)


def mlx_ratio_loss(
    boundary_mask: mx.array,
    boundary_prob: mx.array,
    target_ratio: float,
    *,
    attention_mask: mx.array | None = None,
) -> mx.array:
    """Auxiliary ratio loss (arXiv:2507.07955 Eq. 10) targeting compression ratio ``N``.

    ``L_ratio = (N / (N - 1)) * ((N - 1) * F * G + (1 - F) * (1 - G))``
    where ``F`` is the discrete selected-boundary fraction (detached) and
    ``G`` is the differentiable mean boundary probability.
    """
    n = float(target_ratio)
    b = mx.stop_gradient(boundary_mask.astype(mx.float32))
    p = boundary_prob.astype(mx.float32)
    if attention_mask is not None:
        valid = attention_mask.astype(mx.float32)
        denom = mx.maximum(mx.sum(valid), mx.array(1.0, dtype=mx.float32))
        f = mx.sum(b * valid) / denom
        g = mx.sum(p * valid) / denom
    else:
        f = mx.mean(b)
        g = mx.mean(p)
    return (n / (n - 1.0)) * ((n - 1.0) * f * g + (1.0 - f) * (1.0 - g))


def parallel_linear_recurrence(a: mx.array, u: mx.array, *, axis: int = 1) -> mx.array:
    """Scan y[t] = a[t] * y[t-1] + u[t] from zero, including exact resets."""
    if mlx_kernels.enabled():
        return mlx_kernels.linear_recurrence(a, u, axis=axis)
    return reference_linear_recurrence(a, u, axis=axis)


def reference_linear_recurrence(a: mx.array, u: mx.array, *, axis: int = 1) -> mx.array:
    """Differentiable pure MLX associative scan in ceil(log2(length)) stages."""
    length = u.shape[axis]
    if length <= 1:
        return u
    axis %= u.ndim
    shape = (1,) * (u.ndim - a.ndim) + a.shape
    a = mx.broadcast_to(a, u.shape[:axis + 1] + shape[axis + 1:])
    if u.ndim == 1:
        return reference_linear_recurrence(a[None], u[None])[0]
    if axis != 1:
        a = mx.swapaxes(a, axis, 1)
        u = mx.swapaxes(u, axis, 1)

    a_cur = a.astype(mx.float32)
    u_cur = u.astype(mx.float32)
    offset = 1
    while offset < length:
        a_prev = a_cur[:, :-offset]
        u_prev = u_cur[:, :-offset]
        a_hi = a_cur[:, offset:]
        u_hi = u_cur[:, offset:]
        u_new = mx.concatenate([u_cur[:, :offset], a_hi * u_prev + u_hi], axis=1)
        a_new = mx.concatenate([a_cur[:, :offset], a_hi * a_prev], axis=1)
        a_cur, u_cur = a_new, u_new
        offset *= 2

    if axis != 1:
        u_cur = mx.swapaxes(u_cur, axis, 1)
    return u_cur


@dataclass
class MLXMamba2State:
    """Constant-size O(1) streaming state for one :class:`MLXTernaryMamba2Block`."""

    conv_state: mx.array  # [B, d_conv - 1, d_inner + 2 * d_state]
    ssm_state: mx.array   # [B, H, head_dim, d_state]


class MLXTernaryMamba2Block(nn.Module):
    """Ternary Mamba-2 State Space Duality (SSD) block (Dao & Gu 2024).

    Uses ``MLXHBitLinear`` for ``in_proj`` and ``out_proj`` while keeping
    depthwise causal Conv1d, scalar decay parameters (``A_log``, ``dt_bias``,
    ``D``), and gated RMSNorm in continuous precision.
    """

    def __init__(self, dim: int, *, config: TernaryHNetConfig) -> None:
        super().__init__()
        self.dim = dim
        self.d_state = config.mamba_d_state
        self.d_conv = config.mamba_d_conv
        self.expand = config.mamba_expand
        self.d_inner = dim * self.expand
        self.head_dim = config.mamba_head_dim
        self.num_heads = self.d_inner // self.head_dim
        self.chunk_size = config.mamba_chunk_size
        self.conv_dim = self.d_inner + 2 * self.d_state

        self.norm = nn.RMSNorm(dim, eps=_TORCH_FLOAT32_EPS)
        # Single fused ternary input projection: [z, x, B, C, dt].
        proj_out = 2 * self.d_inner + 2 * self.d_state + self.num_heads
        self.in_proj = MLXHBitLinear(dim, proj_out, config=config)

        # Depthwise causal conv weights [conv_dim, d_conv] + bias [conv_dim].
        bound = 1.0 / math.sqrt(self.d_conv)
        self.conv_weight = mx.random.uniform(-bound, bound, shape=(self.conv_dim, self.d_conv))
        self.conv_bias = mx.zeros((self.conv_dim,))

        # Mamba-2 scalar-per-head log decay A = -exp(A_log), skip D, and dt_bias.
        # Initialize A_log in log([1, 16]) and dt_bias so softplus(dt_bias) ~ 0.05.
        a_init = mx.linspace(1.0, min(16.0, float(max(self.num_heads, 2))), self.num_heads)
        self.A_log = mx.log(a_init)
        dt_init = mx.exp(mx.linspace(math.log(0.01), math.log(0.1), self.num_heads))
        self.dt_bias = mx.log(mx.expm1(dt_init))
        self.D = mx.ones((self.num_heads,))

        self.out_norm = nn.RMSNorm(self.d_inner, eps=_TORCH_FLOAT32_EPS)
        self.out_proj = MLXHBitLinear(self.d_inner, dim, config=config)
        self._causal_masks: dict[int, mx.array] = {}

    def _get_causal_mask(self, q: int) -> mx.array:
        mask = self._causal_masks.get(q)
        if mask is None:
            idx = mx.arange(q)
            mask = idx[:, None] >= idx[None, :]
            self._causal_masks[q] = mask
        return mask

    def _causal_depthwise_conv(self, xbc: mx.array) -> tuple[mx.array, mx.array]:
        """Causal depthwise 1D convolution over ``xbc`` [B, L, C]. Returns ``(out, tail_state)``."""
        batch_size, seq_len, channels = xbc.shape
        k = self.d_conv
        if k == 1:
            out = xbc * self.conv_weight[:, 0] + self.conv_bias
            return out, mx.zeros((batch_size, 0, channels), dtype=xbc.dtype)

        pad = mx.zeros((batch_size, k - 1, channels), dtype=xbc.dtype)
        padded = mx.concatenate([pad, xbc], axis=1)  # [B, L + k - 1, C]
        tail_state = padded[:, -(k - 1) :]
        w = self.conv_weight.astype(xbc.dtype)[:, :, None]  # [C, k, 1]
        out = mx.conv1d(padded, w, groups=channels)
        return out + self.conv_bias.astype(xbc.dtype), tail_state

    def _ssd_chunked(
        self,
        x_ssm: mx.array,
        b_ssm: mx.array,
        c_ssm: mx.array,
        dt: mx.array,
        *,
        return_state: bool = False,
    ) -> tuple[mx.array, mx.array | None]:
        """Exact chunked SSD forward in fp32 state precision.

        Inputs:
        - ``x_ssm``: ``[B, L, H, P]``
        - ``b_ssm``, ``c_ssm``: ``[B, L, N]`` (shared across heads, ``n_groups=1``)
        - ``dt``: ``[B, L, H]``
        """
        if mlx_kernels.enabled():
            return mlx_kernels.mamba_ssd(
                x_ssm, b_ssm, c_ssm, dt, self.A_log, self.D, self.chunk_size,
                return_state=return_state,
            )
        batch_size, seq_len, num_heads, head_dim = x_ssm.shape
        d_state = self.d_state
        q = min(self.chunk_size, max(seq_len, 1))
        pad_len = (q - (seq_len % q)) % q
        total_len = seq_len + pad_len
        num_chunks = total_len // q

        x_f = x_ssm.astype(mx.float32)
        b_f = b_ssm.astype(mx.float32)
        c_f = c_ssm.astype(mx.float32)
        dt_f = dt.astype(mx.float32)
        a_neg = -mx.exp(self.A_log.astype(mx.float32))  # [H]

        if pad_len > 0:
            x_f = mx.concatenate([x_f, mx.zeros((batch_size, pad_len, num_heads, head_dim), dtype=mx.float32)], axis=1)
            b_f = mx.concatenate([b_f, mx.zeros((batch_size, pad_len, d_state), dtype=mx.float32)], axis=1)
            c_f = mx.concatenate([c_f, mx.zeros((batch_size, pad_len, d_state), dtype=mx.float32)], axis=1)
            dt_f = mx.concatenate([dt_f, mx.zeros((batch_size, pad_len, num_heads), dtype=mx.float32)], axis=1)

        # Reshape into chunks [B, H, K, Q, ...]. _safe_cumsum handles MLX 0.32's
        # GPU scan bugs on Q <= 1 and strided odd-Q last-axis views.
        dA = (dt_f * a_neg[None, None, :]).transpose(0, 2, 1).reshape(batch_size, num_heads, num_chunks, q)
        x_scaled = (x_f * dt_f[..., None]).transpose(0, 2, 1, 3).reshape(batch_size, num_heads, num_chunks, q, head_dim)
        b_c = b_f.reshape(batch_size, 1, num_chunks, q, d_state)
        c_c = c_f.reshape(batch_size, 1, num_chunks, q, d_state)

        dA_cs = _safe_cumsum(dA, axis=-1)  # [B, H, K, Q] (fp32)
        compute_dtype = x_ssm.dtype

        # 1. Intra-chunk causal decayed GEMM in fp32 (matches streaming step() and PyTorch
        # so BF16 training/prefill stays numerically aligned with incremental decoding).
        causal = self._get_causal_mask(q)  # [Q, Q]
        diff = dA_cs[..., :, None] - dA_cs[..., None, :]  # [B, H, K, Q, Q]
        seg_decay = mx.where(causal, mx.exp(mx.where(causal, diff, 0.0)), 0.0)
        cb = mx.matmul(c_c, b_c.swapaxes(-1, -2))  # [B, 1, K, Q, Q]
        y_diag = mx.matmul(cb * seg_decay, x_scaled)  # [B, H, K, Q, P]

        # 2. Intra-chunk final states: sum_s exp(dA_cs[-1] - dA_cs[s]) * (X_scaled[s] outer B[s])
        decay_to_end = mx.exp(dA_cs[..., -1:] - dA_cs)  # [B, H, K, Q]
        # [B, H, K, P, Q] @ [B, 1, K, Q, N] -> [B, H, K, P, N]
        chunk_states = mx.matmul((x_scaled * decay_to_end[..., None]).swapaxes(-1, -2), b_c)

        # 3. Inter-chunk scan over K chunks (FP32 recurrence).
        chunk_decay = mx.exp(dA_cs[..., -1])  # [B, H, K]
        if num_chunks == 1:
            s_end = chunk_states
            s_prev = mx.zeros_like(chunk_states)
        else:
            s_end = parallel_linear_recurrence(
                chunk_decay[..., None, None],
                chunk_states,
                axis=2,
            )
            zeros_first = mx.zeros((batch_size, num_heads, 1, head_dim, d_state), dtype=mx.float32)
            s_prev = mx.concatenate([zeros_first, s_end[:, :, :-1]], axis=2)

        # 4. Off-diagonal contribution from S_prev into chunk positions:
        decay_from_start = mx.exp(dA_cs)  # [B, H, K, Q]
        c_decayed = c_c * decay_from_start[..., None]  # [B, H, K, Q, N]
        y_off = mx.matmul(c_decayed, s_prev.swapaxes(-1, -2))  # [B, H, K, Q, P]

        y = (y_diag + y_off).reshape(batch_size, num_heads, total_len, head_dim)
        y = y[:, :, :seq_len, :].transpose(0, 2, 1, 3)  # [B, L, H, P]
        y = (y + x_ssm.astype(mx.float32) * self.D.astype(mx.float32)[None, None, :, None]).astype(compute_dtype)

        final_state = None
        if return_state:
            final_state = s_end[:, :, -1]  # [B, H, P, N]
        return y, final_state

    def _forward_impl(
        self,
        x: mx.array,
        *,
        attention_mask: mx.array | None = None,
        return_state: bool = False,
    ) -> tuple[mx.array, MLXMamba2State | None]:
        batch_size, seq_len, _ = x.shape
        proj = self.in_proj(self.norm(x))
        z = proj[..., : self.d_inner]
        xbc = proj[..., self.d_inner : self.d_inner + self.conv_dim]
        dt_raw = proj[..., self.d_inner + self.conv_dim :]

        if attention_mask is not None:
            mask_f = attention_mask.astype(xbc.dtype)[..., None]
            xbc = xbc * mask_f

        if mlx_kernels.enabled() and self.d_conv > 1:
            act = mlx_kernels.causal_conv1d_silu(
                xbc, self.conv_weight, self.conv_bias, return_state=return_state,
            )
            xbc_act, conv_state = act if return_state else (act, None)
        else:
            xbc_conv, conv_state = self._causal_depthwise_conv(xbc)
            xbc_act = nn.silu(xbc_conv)
        x_ssm = xbc_act[..., : self.d_inner].reshape(batch_size, seq_len, self.num_heads, self.head_dim)
        b_ssm = xbc_act[..., self.d_inner : self.d_inner + self.d_state]
        c_ssm = xbc_act[..., self.d_inner + self.d_state :]

        dt = nn.softplus(dt_raw.astype(mx.float32) + self.dt_bias.astype(mx.float32))
        if attention_mask is not None:
            mask_bool = attention_mask.astype(mx.bool_)
            dt = mx.where(mask_bool[..., None], dt, 0.0)
            x_ssm = mx.where(mask_bool[..., None, None], x_ssm, 0.0)

        y, ssm_state = self._ssd_chunked(x_ssm, b_ssm, c_ssm, dt, return_state=return_state)
        y = y.reshape(batch_size, seq_len, self.d_inner)
        y = self.out_norm(y * nn.silu(z))
        out = x + self.out_proj(y)
        if attention_mask is not None:
            out = mx.where(attention_mask.astype(mx.bool_)[..., None], out, 0.0)
        state = MLXMamba2State(conv_state=conv_state, ssm_state=ssm_state) if return_state else None
        return out, state

    def __call__(self, x: mx.array, *, attention_mask: mx.array | None = None) -> mx.array:
        out, _ = self._forward_impl(x, attention_mask=attention_mask, return_state=False)
        return out

    def prefill(self, x: mx.array) -> tuple[mx.array, MLXMamba2State]:
        out, state = self._forward_impl(x, attention_mask=None, return_state=True)
        assert state is not None
        return out, state

    def step(self, x_step: mx.array, state: MLXMamba2State) -> tuple[mx.array, MLXMamba2State]:
        """Exact O(1) single-token streaming update for ``x_step`` [B, 1, D]."""
        proj = self.in_proj(self.norm(x_step))  # [B, 1, proj_out]
        z = proj[:, 0, : self.d_inner]
        use_metal = (
            mlx_kernels.enabled()
            and self.d_conv > 1
            and self.d_state <= 1024  # bound threadgroup storage for B and C
            and proj.dtype in (mx.float32, mx.bfloat16, mx.float16)
            and proj.dtype == self.conv_weight.dtype == self.conv_bias.dtype == state.conv_state.dtype
            and state.ssm_state.dtype == mx.float32
        )
        update = mlx_kernels.mamba_step if use_metal else mlx_kernels.reference_mamba_step
        y, next_conv, next_ssm = update(
            proj, state.conv_state, state.ssm_state, self.conv_weight,
            self.conv_bias, self.dt_bias, self.A_log, self.D,
        )
        y = y.astype(x_step.dtype)
        y = self.out_norm(y * nn.silu(z))
        out = x_step + self.out_proj(y)[:, None, :]
        return out, MLXMamba2State(conv_state=next_conv, ssm_state=next_ssm)

    def extend_with_snapshots(
        self,
        x_chunk: mx.array,
        state: MLXMamba2State,
    ) -> tuple[mx.array, list[MLXMamba2State]]:
        """Batched multi-byte streaming extend returning per-step state snapshots.

        Runs ``in_proj`` and ``out_proj`` as single batched GEMMs over ``S`` bytes
        while stepping the fused Mamba-2 state kernel, enabling O(1) rollback
        for byte-level MTP speculative verification.
        """
        steps = x_chunk.shape[1]
        proj_all = self.in_proj(self.norm(x_chunk))  # [B, S, proj_out]
        z_all = proj_all[:, :, : self.d_inner]
        use_metal = (
            mlx_kernels.enabled()
            and self.d_conv > 1
            and self.d_state <= 1024
            and proj_all.dtype in (mx.float32, mx.bfloat16, mx.float16)
            and proj_all.dtype == self.conv_weight.dtype == self.conv_bias.dtype == state.conv_state.dtype
            and state.ssm_state.dtype == mx.float32
        )
        params = (self.conv_weight, self.conv_bias, self.dt_bias, self.A_log, self.D)
        if use_metal:
            ys, histories, states = mlx_kernels.mamba_extend_snapshots(
                proj_all, state.conv_state, state.ssm_state, *params,
            )
            y_all = ys.astype(x_chunk.dtype)
            snaps = [MLXMamba2State(histories[t], states[t]) for t in range(steps)]
        else:
            cur_conv, cur_ssm = state.conv_state, state.ssm_state
            outputs, snaps = [], []
            for t in range(steps):
                y_t, cur_conv, cur_ssm = mlx_kernels.reference_mamba_step(
                    proj_all[:, t:t + 1], cur_conv, cur_ssm, *params,
                )
                outputs.append(y_t.astype(x_chunk.dtype))
                snaps.append(MLXMamba2State(cur_conv, cur_ssm))
            y_all = mx.stack(outputs, axis=1)
        y_all = self.out_norm(y_all * nn.silu(z_all))
        out = x_chunk + self.out_proj(y_all)
        return out, snaps


@dataclass
class MLXMamba3State:
    """Constant-size O(1) streaming state for one :class:`MLXTernaryMamba3Block`."""

    ssm_state: mx.array  # [B, H, head_dim, d_state] (fp32 gauge-transformed state)
    prev_x: mx.array     # [B, H, head_dim] (fp32 last activated x_ssm)
    prev_b: mx.array     # [B, d_state] (fp32 last rotated B_tilde)
    phase: mx.array      # [B, d_state // 2] (fp32 cumulative RoPE phase)


def _rot_neg_phase(vec: mx.array, phase: mx.array) -> mx.array:
    """Apply complex pair rotation ``R(-phase)`` to ``vec`` [..., N] in FP32."""
    half = vec.shape[-1] // 2
    v_re = vec[..., :half]
    v_im = vec[..., half:]
    cos_p = mx.cos(phase)
    sin_p = mx.sin(phase)
    out_re = v_re * cos_p + v_im * sin_p
    out_im = -v_re * sin_p + v_im * cos_p
    return mx.concatenate([out_re, out_im], axis=-1)


class MLXTernaryMamba3Block(nn.Module):
    """Ternary SISO Mamba-3 block (Lahoti, Li, Dao, Gu et al., 2026).

    Key upgrades over :class:`MLXTernaryMamba2Block`:
    - **Exponential-trapezoidal discretization** (data-dependent ``lam`` in (0, 1)),
      which acts as an implicit 2-tap data-dependent convolution and eliminates
      explicit ``conv1d`` + ``conv_state``.
    - **Complex-valued state via data-dependent RoPE** on ``B`` and ``C`` (shared
      across heads so the real-valued ``simdgroup_float8x8`` Metal ``mamba_ssd``
      kernel executes the full recurrence with zero extra Metal kernels).
    - **BC RMSNorm + learned channel biases** (initialized to 1.0).
    """

    def __init__(self, dim: int, *, config: TernaryHNetConfig) -> None:
        super().__init__()
        self.dim = dim
        self.d_state = config.mamba_d_state
        self.half_state = self.d_state // 2
        self.expand = config.mamba_expand
        self.d_inner = dim * self.expand
        self.head_dim = config.mamba_head_dim
        self.num_heads = self.d_inner // self.head_dim
        self.chunk_size = config.mamba_chunk_size

        self.norm = nn.RMSNorm(dim, eps=_TORCH_FLOAT32_EPS)
        # Single fused ternary projection: [z, x, B, C, dt, lam, theta].
        proj_out = (
            2 * self.d_inner
            + 2 * self.d_state
            + 2 * self.num_heads
            + self.half_state
        )
        self.in_proj = MLXHBitLinear(dim, proj_out, config=config)

        # BC normalization + learned channel bias (replaces explicit short conv).
        self.b_norm = nn.RMSNorm(self.d_state, eps=_TORCH_FLOAT32_EPS)
        self.c_norm = nn.RMSNorm(self.d_state, eps=_TORCH_FLOAT32_EPS)
        self.b_bias = mx.ones((self.d_state,))
        self.c_bias = mx.ones((self.d_state,))

        a_init = mx.linspace(1.0, min(16.0, float(max(self.num_heads, 2))), self.num_heads)
        self.A_log = mx.log(a_init)
        dt_init = mx.exp(mx.linspace(math.log(0.01), math.log(0.1), self.num_heads))
        self.dt_bias = mx.log(mx.expm1(dt_init))
        # Initialize lam_bias = 0 -> sigmoid(0) = 0.5 (symmetric trapezoidal rule).
        self.lam_bias = mx.zeros((self.num_heads,))
        self.D = mx.ones((self.num_heads,))

        self.out_norm = nn.RMSNorm(self.d_inner, eps=_TORCH_FLOAT32_EPS)
        self.out_proj = MLXHBitLinear(self.d_inner, dim, config=config)
        self._causal_masks: dict[int, mx.array] = {}

    def _get_causal_mask(self, q: int) -> mx.array:
        mask = self._causal_masks.get(q)
        if mask is None:
            idx = mx.arange(q)
            mask = idx[:, None] >= idx[None, :]
            self._causal_masks[q] = mask
        return mask

    def _ssd_reference_fp32(
        self,
        x_in: mx.array,
        b_tilde: mx.array,
        c_tilde: mx.array,
        dt: mx.array,
        w_eff: mx.array,
        diag_skip: mx.array,
        *,
        return_state: bool = False,
    ) -> tuple[mx.array, mx.array | None]:
        """Pure-MLX FP32 strictly-lower-triangular trapezoidal SSD fallback."""
        batch_size, seq_len, num_heads, head_dim = x_in.shape
        d_state = self.d_state
        q = min(self.chunk_size, max(seq_len, 1))
        pad_len = (q - (seq_len % q)) % q
        total_len = seq_len + pad_len
        num_chunks = total_len // q

        x_f = x_in.astype(mx.float32)
        b_f = b_tilde.astype(mx.float32)
        c_f = c_tilde.astype(mx.float32)
        dt_f = dt.astype(mx.float32)
        w_f = w_eff.astype(mx.float32)
        a_neg = -mx.exp(self.A_log.astype(mx.float32))

        if pad_len > 0:
            x_f = mx.concatenate([x_f, mx.zeros((batch_size, pad_len, num_heads, head_dim), dtype=mx.float32)], axis=1)
            b_f = mx.concatenate([b_f, mx.zeros((batch_size, pad_len, d_state), dtype=mx.float32)], axis=1)
            c_f = mx.concatenate([c_f, mx.zeros((batch_size, pad_len, d_state), dtype=mx.float32)], axis=1)
            dt_f = mx.concatenate([dt_f, mx.zeros((batch_size, pad_len, num_heads), dtype=mx.float32)], axis=1)
            w_f = mx.concatenate([w_f, mx.zeros((batch_size, pad_len, num_heads), dtype=mx.float32)], axis=1)

        dA = (dt_f * a_neg[None, None, :]).transpose(0, 2, 1).reshape(batch_size, num_heads, num_chunks, q)
        x_scaled = (x_f * w_f[..., None]).transpose(0, 2, 1, 3).reshape(batch_size, num_heads, num_chunks, q, head_dim)
        b_c = b_f.reshape(batch_size, 1, num_chunks, q, d_state)
        c_c = c_f.reshape(batch_size, 1, num_chunks, q, d_state)
        dA_cs = _safe_cumsum(dA, axis=-1)

        idx = mx.arange(q)
        strict_causal = idx[:, None] > idx[None, :]
        diff = dA_cs[..., :, None] - dA_cs[..., None, :]
        seg_decay = mx.where(strict_causal, mx.exp(mx.where(strict_causal, diff, 0.0)), 0.0)
        cb = mx.matmul(c_c, b_c.swapaxes(-1, -2))
        y_diag = mx.matmul(cb * seg_decay, x_scaled)

        decay_to_end = mx.exp(dA_cs[..., -1:] - dA_cs)
        chunk_states = mx.matmul((x_scaled * decay_to_end[..., None]).swapaxes(-1, -2), b_c)

        chunk_decay = mx.exp(dA_cs[..., -1])
        if num_chunks == 1:
            s_end = chunk_states
            s_prev = mx.zeros_like(chunk_states)
        else:
            s_end = parallel_linear_recurrence(chunk_decay[..., None, None], chunk_states, axis=2)
            zeros_first = mx.zeros((batch_size, num_heads, 1, head_dim, d_state), dtype=mx.float32)
            s_prev = mx.concatenate([zeros_first, s_end[:, :, :-1]], axis=2)

        decay_from_start = mx.exp(dA_cs)
        y_off = mx.matmul(c_c * decay_from_start[..., None], s_prev.swapaxes(-1, -2))
        y = (y_diag + y_off).reshape(batch_size, num_heads, total_len, head_dim)[:, :, :seq_len, :].transpose(0, 2, 1, 3)
        y = y + x_in.astype(mx.float32) * diag_skip.astype(mx.float32)[..., None]
        final_state = s_end[:, :, -1] if return_state else None
        return y, final_state

    def _split_proj(self, proj: mx.array):
        i0 = self.d_inner
        i1 = i0 + self.d_inner
        i2 = i1 + self.d_state
        i3 = i2 + self.d_state
        i4 = i3 + self.num_heads
        i5 = i4 + self.num_heads
        z = proj[..., :i0]
        x_raw = proj[..., i0:i1]
        b_raw = proj[..., i1:i2]
        c_raw = proj[..., i2:i3]
        dt_raw = proj[..., i3:i4]
        lam_raw = proj[..., i4:i5]
        theta_raw = proj[..., i5:]
        return z, x_raw, b_raw, c_raw, dt_raw, lam_raw, theta_raw

    def _forward_impl(
        self,
        x: mx.array,
        *,
        attention_mask: mx.array | None = None,
        return_state: bool = False,
    ) -> tuple[mx.array, MLXMamba3State | None]:
        batch_size, seq_len, _ = x.shape
        proj = self.in_proj(self.norm(x))
        z, x_raw, b_raw, c_raw, dt_raw, lam_raw, theta_raw = self._split_proj(proj)

        x_ssm_act = nn.silu(x_raw).reshape(batch_size, seq_len, self.num_heads, self.head_dim)
        b_f = (self.b_norm(b_raw) + self.b_bias.astype(b_raw.dtype)).astype(mx.float32)
        c_f = (self.c_norm(c_raw) + self.c_bias.astype(c_raw.dtype)).astype(mx.float32)
        dt = nn.softplus(dt_raw.astype(mx.float32) + self.dt_bias.astype(mx.float32))
        lam = mx.sigmoid(lam_raw.astype(mx.float32) + self.lam_bias.astype(mx.float32))

        if attention_mask is not None:
            mask_bool = attention_mask.astype(mx.bool_)
            dt = mx.where(mask_bool[..., None], dt, 0.0)
            x_ssm_act = mx.where(mask_bool[..., None, None], x_ssm_act, 0.0)

        # Data-dependent complex RoPE cumulative phase (masked bytes have dt=0 -> phi=0).
        phi = mx.mean(dt, axis=-1, keepdims=True) * theta_raw.astype(mx.float32)
        phase = _safe_cumsum(phi, axis=1)
        b_tilde = _rot_neg_phase(b_f, phase)
        c_tilde = _rot_neg_phase(c_f, phase)

        # Exact exponential-trapezoidal rewrite:
        # h_t = alpha_t h_{t-1} + beta_t (x_{t-1} outer B_{t-1}) + gamma_t (x_t outer B_t)
        # with gamma_t = lam_t * dt_t and beta_t = (1 - lam_t) * dt_t * alpha_t.
        gamma = lam * dt
        beta_over_alpha = (1.0 - lam) * dt
        if seq_len > 1:
            w_next = mx.concatenate(
                [beta_over_alpha[:, 1:, :], mx.zeros((batch_size, 1, self.num_heads), dtype=mx.float32)],
                axis=1,
            )
        else:
            w_next = mx.zeros_like(gamma)
        w_eff = gamma + w_next

        bc_dot = mx.sum(b_f * c_f, axis=-1)  # orthogonal rotation preserves <b, c>
        diag_skip = gamma * bc_dot[..., None] + self.D.astype(mx.float32)[None, None, :]
        if mlx_kernels.enabled():
            # Strictly lower-triangular Metal SSD (TRAP=True): row t never touches w_next[t],
            # keeping BF16 inputs 100% causal with zero diagonal subtraction.
            y_ssd, final_state = mlx_kernels.mamba3_ssd(
                x_ssm_act,
                b_tilde.astype(x.dtype),
                c_tilde.astype(x.dtype),
                dt,
                w_eff,
                self.A_log,
                diag_skip,
                self.chunk_size,
                return_state=return_state,
            )
            y = y_ssd.reshape(batch_size, seq_len, self.d_inner)
        else:
            y_ssd, final_state = self._ssd_reference_fp32(
                x_ssm_act,
                b_tilde,
                c_tilde,
                dt,
                w_eff,
                diag_skip,
                return_state=return_state,
            )
            y = y_ssd.astype(x.dtype).reshape(batch_size, seq_len, self.d_inner)

        y = self.out_norm(y * nn.silu(z))
        out = x + self.out_proj(y)
        if attention_mask is not None:
            out = mx.where(attention_mask.astype(mx.bool_)[..., None], out, 0.0)

        state = None
        if return_state:
            assert final_state is not None
            state = MLXMamba3State(
                ssm_state=final_state,
                prev_x=x_ssm_act[:, -1].astype(mx.float32),
                prev_b=b_tilde[:, -1],
                phase=phase[:, -1],
            )
        return out, state

    def __call__(self, x: mx.array, *, attention_mask: mx.array | None = None) -> mx.array:
        out, _ = self._forward_impl(x, attention_mask=attention_mask, return_state=False)
        return out

    def prefill(self, x: mx.array) -> tuple[mx.array, MLXMamba3State]:
        out, state = self._forward_impl(x, attention_mask=None, return_state=True)
        assert state is not None
        return out, state

    def _metal_params(self):
        return (self.b_norm.weight, self.c_norm.weight, self.b_bias, self.c_bias,
                self.dt_bias, self.lam_bias, self.A_log, self.D)

    def _use_metal(self, proj):
        return (mlx_kernels.enabled() and 0 < self.d_state <= 1024
                and self.d_state % 2 == 0 and self.num_heads <= 1024
                and proj.dtype in (mx.float32, mx.bfloat16, mx.float16)
                and all(v.dtype == proj.dtype for v in self._metal_params()[:4]))

    def _step_from_proj(
        self,
        proj_t: mx.array,
        state: MLXMamba3State,
    ) -> tuple[mx.array, mx.array, MLXMamba3State]:
        """Single-step Mamba-3 recurrence from ``proj_t`` [B, proj_out]."""
        if self._use_metal(proj_t):
            y, *cache = mlx_kernels.mamba3_step(
                proj_t[:, None], state.ssm_state, state.prev_x, state.prev_b,
                state.phase, *self._metal_params(),
            )
            return y, proj_t[:, :self.d_inner], MLXMamba3State(*cache)
        batch = proj_t.shape[0]
        z, x_raw, b_raw, c_raw, dt_raw, lam_raw, theta_raw = self._split_proj(proj_t)
        x_t = nn.silu(x_raw).reshape(batch, self.num_heads, self.head_dim).astype(mx.float32)
        b_f = (self.b_norm(b_raw) + self.b_bias.astype(b_raw.dtype)).astype(mx.float32)
        c_f = (self.c_norm(c_raw) + self.c_bias.astype(c_raw.dtype)).astype(mx.float32)
        dt = nn.softplus(dt_raw.astype(mx.float32) + self.dt_bias.astype(mx.float32))
        lam = mx.sigmoid(lam_raw.astype(mx.float32) + self.lam_bias.astype(mx.float32))

        phi = mx.mean(dt, axis=-1, keepdims=True) * theta_raw.astype(mx.float32)
        next_phase = state.phase.astype(mx.float32) + phi
        b_tilde = _rot_neg_phase(b_f, next_phase)
        c_tilde = _rot_neg_phase(c_f, next_phase)

        alpha = mx.exp(dt * -mx.exp(self.A_log.astype(mx.float32)))  # [B, H]
        gamma = lam * dt
        beta = (1.0 - lam) * dt * alpha
        next_ssm = (
            alpha[:, :, None, None] * state.ssm_state.astype(mx.float32)
            + beta[:, :, None, None] * (state.prev_x.astype(mx.float32)[..., None] * state.prev_b.astype(mx.float32)[:, None, None, :])
            + gamma[:, :, None, None] * (x_t[..., None] * b_tilde[:, None, None, :])
        )
        y_t = (
            mx.sum(next_ssm * c_tilde[:, None, None, :], axis=-1)
            + x_t * self.D.astype(mx.float32)[None, :, None]
        ).reshape(batch, self.d_inner)
        return y_t, z, MLXMamba3State(ssm_state=next_ssm, prev_x=x_t, prev_b=b_tilde, phase=next_phase)

    def step(self, x_step: mx.array, state: MLXMamba3State) -> tuple[mx.array, MLXMamba3State]:
        """Exact O(1) single-token streaming update for ``x_step`` [B, 1, D]."""
        proj = self.in_proj(self.norm(x_step))[:, 0, :]
        y_t, z_t, next_state = self._step_from_proj(proj, state)
        y_out = self.out_norm(y_t.astype(x_step.dtype) * nn.silu(z_t))
        out = x_step + self.out_proj(y_out)[:, None, :]
        return out, next_state

    def extend_with_snapshots(
        self,
        x_chunk: mx.array,
        state: MLXMamba3State,
    ) -> tuple[mx.array, list[MLXMamba3State]]:
        """Batched multi-byte extend returning per-step rollback snapshots."""
        steps = x_chunk.shape[1]
        proj_all = self.in_proj(self.norm(x_chunk))
        z_all = proj_all[:, :, : self.d_inner]
        if self._use_metal(proj_all):
            y_all, *caches = mlx_kernels.mamba3_extend_snapshots(
                proj_all, state.ssm_state, state.prev_x, state.prev_b,
                state.phase, *self._metal_params(),
            )
            y_all = y_all.astype(x_chunk.dtype)
            snaps = [MLXMamba3State(*(v[t] for v in caches)) for t in range(steps)]
        else:
            cur_state = state
            ys, snaps = [], []
            for t in range(steps):
                y_t, _, cur_state = self._step_from_proj(proj_all[:, t, :], cur_state)
                ys.append(y_t.astype(x_chunk.dtype))
                snaps.append(cur_state)
            y_all = mx.stack(ys, axis=1)
        y_all = self.out_norm(y_all * nn.silu(z_all))
        out = x_chunk + self.out_proj(y_all)
        return out, snaps


@dataclass
class MLXRoutingOutput:
    boundary_prob: mx.array   # [B, L] in [0, 1], p_0 = 1.0
    boundary_mask: mx.array   # [B, L] bool, b_t = (p_t >= 0.5)
    selected_prob: mx.array   # [B, L] in [0.5, 1], P_t = b_t*p_t + (1-b_t)*(1-p_t)


class MLXRoutingModule(nn.Module):
    """H-Net Cosine-Similarity Routing Module (arXiv:2507.07955 Eq. 1-2).

    Computes ``p_t = 0.5 * (1 - cos(W_q h_{t-1}, W_k h_t))`` with ``p_0 = 1``,
    or when ``calibrated=True``, ``p_t = sigmoid(scale * (-cos) + bias)`` with
    identity-calibrated initialization (``scale = 1, bias = 0``, keeping
    ``cos = 0 -> p = 0.5`` at step 0). ``W_q`` and ``W_k`` are identity-initialized
    (matching ``goombalab/hnet``) so cosine similarity starts calibrated from step 0.
    """

    def __init__(self, dim: int, *, eps: float = 1e-6, calibrated: bool = False) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.calibrated = bool(calibrated)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.q_proj.weight = mx.eye(dim, dtype=mx.float32)
        self.k_proj.weight = mx.eye(dim, dtype=mx.float32)
        if self.calibrated:
            self.logit_bias = mx.zeros((1,), dtype=mx.float32)
            self.log_scale = mx.zeros((1,), dtype=mx.float32)
        else:
            self.logit_bias = None
            self.log_scale = None

    def prob_from_cos(self, cos_sim: mx.array) -> mx.array:
        """Map adjacent cosine similarity in ``[-1, 1]`` to boundary prob in ``[0, 1]``."""
        cos_f = cos_sim.astype(mx.float32)
        if self.calibrated and self.logit_bias is not None and self.log_scale is not None:
            scale = mx.exp(mx.clip(self.log_scale.astype(mx.float32), -2.0, 2.5))
            bias = self.logit_bias.astype(mx.float32)
            return mx.sigmoid(scale * (-cos_f) + bias)
        return mx.clip(0.5 * (1.0 - cos_f), 0.0, 1.0)

    @staticmethod
    def _l2_normalize(x: mx.array, eps: float) -> mx.array:
        x_f = x.astype(mx.float32)
        norm = mx.sqrt(mx.maximum(mx.sum(x_f * x_f, axis=-1, keepdims=True), mx.array(eps * eps, dtype=mx.float32)))
        return x_f / norm

    def __call__(
        self,
        hidden: mx.array,
        *,
        attention_mask: mx.array | None = None,
    ) -> MLXRoutingOutput:
        batch_size, seq_len, _ = hidden.shape
        if seq_len == 0:
            empty_f = mx.zeros((batch_size, 0), dtype=mx.float32)
            empty_b = mx.zeros((batch_size, 0), dtype=mx.bool_)
            return MLXRoutingOutput(empty_f, empty_b, empty_f)

        ones_first = mx.ones((batch_size, 1), dtype=mx.float32)
        if seq_len == 1:
            p = ones_first
        else:
            q = self._l2_normalize(self.q_proj(hidden[:, :-1]), self.eps)
            k = self._l2_normalize(self.k_proj(hidden[:, 1:]), self.eps)
            cos_sim = mx.sum(q * k, axis=-1)  # [B, L - 1]
            p_rest = self.prob_from_cos(cos_sim)
            p = mx.concatenate([ones_first, p_rest], axis=1)

        if attention_mask is not None:
            valid = attention_mask.astype(mx.bool_)
            p = mx.where(valid, p, 0.0)
            b = (p >= 0.5) & valid
        else:
            b = p >= 0.5

        selected = mx.where(b, p, 1.0 - p)
        if attention_mask is not None:
            selected = mx.where(attention_mask.astype(mx.bool_), selected, 0.0)
        return MLXRoutingOutput(boundary_prob=p, boundary_mask=b, selected_prob=selected)

    def step(
        self,
        hidden_step: mx.array,
        prev_q_norm: mx.array | None,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """Causal O(1) routing step for ``hidden_step`` [B, 1, D].

        Returns ``(boundary_prob [B, 1], boundary_mask [B, 1], selected_prob [B, 1], next_q_norm [B, 1, D])``.
        """
        batch_size = hidden_step.shape[0]
        next_q = self._l2_normalize(self.q_proj(hidden_step), self.eps)
        if prev_q_norm is None:
            p = mx.ones((batch_size, 1), dtype=mx.float32)
        else:
            k_cur = self._l2_normalize(self.k_proj(hidden_step), self.eps)
            cos_sim = mx.sum(prev_q_norm * k_cur, axis=-1)  # [B, 1]
            p = self.prob_from_cos(cos_sim)
        b = p >= 0.5
        selected = mx.where(b, p, 1.0 - p)
        return p, b, selected, next_q


@dataclass
class MLXChunkOutput:
    chunk_hidden: mx.array        # [B, M, D]
    chunk_probs: mx.array         # [B, M] float32
    chunk_mask: mx.array          # [B, M] bool
    token_chunk_idx: mx.array     # [B, L] int32 index into [0, M - 1]
    prev_spans: mx.array          # [B, M] int32 causal elapsed parent steps since previous boundary
    chunk_positions: mx.array     # [B, M] int32 source positions (0 on pad slots)
    overflow_fraction: mx.array   # scalar float32: fraction of boundaries dropped by static cap
    max_boundary_count: mx.array  # scalar int32: peak requested boundaries in batch


class MLXChunkLayer(nn.Module):
    """Dynamic Chunking downsampler (arXiv:2507.07955 Section 2.1).

    Selects tokens where ``boundary_mask == True`` in exact causal order.
    - When ``capacity`` is given (e.g. during compiled training), packs into a
      fixed ``[B, capacity, D]`` tensor via GPU ``argsort`` with **zero
      host-device synchronization**, making the entire H-Net ``mx.compile``-able.
    - When ``capacity is None``, packs tightly to ``max_b sum(b_t)``.
    """

    def __call__(
        self,
        hidden: mx.array,
        boundary_mask: mx.array,
        boundary_prob: mx.array,
        *,
        capacity: int | None = None,
    ) -> MLXChunkOutput:
        batch_size, seq_len, dim = hidden.shape
        b = mx.stop_gradient(boundary_mask.astype(mx.bool_))
        # Position 0 is always a valid chunk anchor so every row has >= 1 chunk.
        b_safe = mx.concatenate([mx.ones((batch_size, 1), dtype=mx.bool_), b[:, 1:]], axis=1)

        if capacity is None:
            counts = mx.sum(b_safe.astype(mx.int32), axis=1)
            raw_cap = max(1, int(mx.max(counts).item()))
            # For batched (B > 1) dynamic chunking, pad to a multiple of 8 to avoid
            # an MLX 0.32 Metal heap-corruption bug on unaligned batched PaTH lengths.
            # B == 1 stays exact for streaming prefill (no trailing pad chunks).
            if batch_size > 1:
                cap = min(seq_len, ((raw_cap + 7) // 8) * 8)
            else:
                cap = raw_cap
        else:
            cap = min(max(1, int(capacity)), seq_len)

        raw_pos = _safe_cumsum(b_safe.astype(mx.int32), axis=1) - 1  # [B, L]
        effective_b = b_safe & (raw_pos < cap)
        requested_counts = mx.sum(b_safe.astype(mx.int32), axis=1)  # [B]
        effective_counts = mx.sum(effective_b.astype(mx.int32), axis=1)  # [B]
        dropped_total = mx.sum((requested_counts - effective_counts).astype(mx.float32))
        requested_total = mx.maximum(mx.sum(requested_counts.astype(mx.float32)), mx.array(1.0, dtype=mx.float32))
        overflow_fraction = mx.stop_gradient(dropped_total / requested_total)
        max_boundary_count = mx.stop_gradient(mx.max(requested_counts))
        token_chunk_idx = mx.stop_gradient(
            mx.clip(_safe_cumsum(effective_b.astype(mx.int32), axis=1) - 1, 0, cap - 1)
        )

        # O(L) zero-sync causal selection via unique prefix-sum scatter slots:
        # every selected boundary has a unique slot raw_pos in [0, cap - 1];
        # non-selected tokens scatter 0 into trailing trash slot `cap`.
        positions = mx.arange(seq_len, dtype=mx.int32)[None, :]
        slots = mx.where(effective_b, raw_pos, cap)
        row_idx = mx.arange(batch_size, dtype=mx.int32)[:, None]
        table = mx.zeros((batch_size, cap + 1), dtype=mx.int32)
        order = mx.stop_gradient(
            table.at[row_idx, slots].add(mx.where(effective_b, positions, 0))[:, :cap]
        )  # [B, cap]

        chunk_mask = mx.arange(cap, dtype=mx.int32)[None, :] < effective_counts[:, None]
        chunk_hidden = mx.take_along_axis(hidden, order[:, :, None], axis=1)
        chunk_hidden = mx.where(chunk_mask[:, :, None], chunk_hidden, 0.0)
        chunk_probs = mx.take_along_axis(boundary_prob.astype(mx.float32), order, axis=1)
        chunk_probs = mx.where(chunk_mask, chunk_probs, 0.0)

        # Strictly causal elapsed bytes since the previous selected boundary:
        # chunk 0 has prev_span = 0; chunk m >= 1 has order[m] - order[m - 1].
        if cap > 1:
            diffs = order[:, 1:] - order[:, :-1]
            prev_spans = mx.concatenate([mx.zeros((batch_size, 1), dtype=mx.int32), diffs], axis=1)
        else:
            prev_spans = mx.zeros((batch_size, cap), dtype=mx.int32)
        prev_spans = mx.stop_gradient(mx.where(chunk_mask, prev_spans, 0))
        chunk_positions = mx.stop_gradient(mx.where(chunk_mask, order, 0))

        return MLXChunkOutput(
            chunk_hidden=chunk_hidden,
            chunk_probs=chunk_probs,
            chunk_mask=chunk_mask,
            token_chunk_idx=token_chunk_idx,
            prev_spans=prev_spans,
            chunk_positions=chunk_positions,
            overflow_fraction=overflow_fraction,
            max_boundary_count=max_boundary_count,
        )


class MLXDeChunkLayer(nn.Module):
    """H-Net Smoothing Module + Causal Dechunking (arXiv:2507.07955 Eq. 4-6).

    Applies causal EMA smoothing over compressed chunk outputs:
      ``z_bar[0] = z_hat[0]``
      ``z_bar[k] = p_k * z_hat[k] + (1 - p_k) * z_bar[k - 1]``
    using an FP32 recurrence scan, then plugs smoothed
    chunk states back into each byte's causal chunk index ``token_chunk_idx``.

    When ``offset_conditioning=True``, applies a zero-initialized causal FiLM
    modulation ``z * (1 + scale[off]) + shift[off]`` indexed by the elapsed
    positions since the active chunk's boundary (clamped to ``[0, max_offset - 1]``)
    so the outer decoder can unpack multi-byte chunks without spending state
    capacity counting offsets.
    """

    def __init__(
        self,
        dim: int | None = None,
        *,
        offset_conditioning: bool = False,
        max_offset: int = 32,
    ) -> None:
        super().__init__()
        self.offset_conditioning = bool(offset_conditioning)
        self.max_offset = int(max_offset)
        if self.offset_conditioning:
            if dim is None or dim <= 0:
                raise ValueError("MLXDeChunkLayer(offset_conditioning=True) requires positive dim")
            self.offset_scale = mx.zeros((self.max_offset, dim), dtype=mx.float32)
            self.offset_shift = mx.zeros((self.max_offset, dim), dtype=mx.float32)
        else:
            self.offset_scale = None
            self.offset_shift = None

    @staticmethod
    def compute_rel_offsets(chunk_positions: mx.array, token_chunk_idx: mx.array) -> mx.array:
        """Compute strictly causal intra-chunk offsets ``t - chunk_start(t)`` in ``[B, L]``."""
        seq_len = token_chunk_idx.shape[1]
        chunk_starts = mx.take_along_axis(chunk_positions, mx.stop_gradient(token_chunk_idx), axis=1)
        pos = mx.arange(seq_len, dtype=mx.int32)[None, :]
        return mx.stop_gradient(mx.maximum(pos - chunk_starts, mx.array(0, dtype=mx.int32)))

    def apply_offset(self, expanded: mx.array, rel_offsets: mx.array | None) -> mx.array:
        """Apply zero-init causal intra-chunk FiLM modulation when enabled."""
        if (
            not self.offset_conditioning
            or rel_offsets is None
            or self.offset_scale is None
            or self.offset_shift is None
        ):
            return expanded
        idx = mx.clip(rel_offsets.astype(mx.int32), 0, self.max_offset - 1)
        if idx.size <= 4:
            scale = mx.take(self.offset_scale, idx, axis=0).astype(expanded.dtype)
            shift = mx.take(self.offset_shift, idx, axis=0).astype(expanded.dtype)
        else:
            # Single dense one-hot GEMM avoids Metal atomic_add contention in
            # mx.take's backward scatter when thousands of positions collide on offsets 0..3.
            oh = (idx[..., None] == mx.arange(self.max_offset, dtype=mx.int32)).astype(expanded.dtype)
            film = mx.matmul(
                oh,
                mx.concatenate([self.offset_scale, self.offset_shift], axis=-1).astype(expanded.dtype),
            )
            dim = expanded.shape[-1]
            scale, shift = film[..., :dim], film[..., dim:]
        return expanded * (1.0 + scale) + shift

    def __call__(
        self,
        chunk_hidden: mx.array,
        chunk_probs: mx.array,
        token_chunk_idx: mx.array,
        *,
        chunk_mask: mx.array | None = None,
        attention_mask: mx.array | None = None,
        chunk_positions: mx.array | None = None,
    ) -> mx.array:
        dtype = chunk_hidden.dtype
        z = chunk_hidden.astype(mx.float32)
        p = mx.clip(chunk_probs.astype(mx.float32), 0.0, 1.0)
        if chunk_mask is not None:
            p = mx.where(chunk_mask, p, 0.0)

        # Ensure k=0 initializes z_bar[0] = z[0] cleanly (a[0] = 0, u[0] = z[0]).
        if p.shape[1] > 0:
            p_eff = mx.concatenate([mx.ones((p.shape[0], 1), dtype=mx.float32), p[:, 1:]], axis=1)
        else:
            p_eff = p

        a = (1.0 - p_eff)[:, :, None]  # [B, M, 1]
        u = p_eff[:, :, None] * z       # [B, M, D]
        z_bar = parallel_linear_recurrence(a, u, axis=1).astype(dtype)  # [B, M, D]

        expanded = mx.take_along_axis(z_bar, mx.stop_gradient(token_chunk_idx)[:, :, None], axis=1)
        if self.offset_conditioning and chunk_positions is not None:
            rel_offsets = self.compute_rel_offsets(chunk_positions, token_chunk_idx)
            expanded = self.apply_offset(expanded, rel_offsets)
        if attention_mask is not None:
            expanded = mx.where(attention_mask.astype(mx.bool_)[..., None], expanded, 0.0)
        return expanded

    @staticmethod
    def step(
        chunk_vec: mx.array,
        boundary_prob: mx.array,
        prev_ema: mx.array | None,
    ) -> mx.array:
        """O(1) streaming EMA update when a new chunk boundary fires.

        Keeps the returned EMA state in ``float32`` (matching batched
        ``parallel_linear_recurrence``) so BF16 streaming does not drift.
        ``chunk_vec`` is ``[B, 1, D]`` and ``boundary_prob`` is ``[B, 1]``.
        """
        if prev_ema is None:
            return chunk_vec.astype(mx.float32)
        p = mx.clip(boundary_prob.astype(mx.float32), 0.0, 1.0)[..., None]
        return p * chunk_vec.astype(mx.float32) + (1.0 - p) * prev_ema.astype(mx.float32)


def _rolling_byte_ngram_hashes(
    input_ids: mx.array,
    sizes: tuple[int, ...],
    vocab_size: int,
    bases: tuple[int, ...],
    *,
    history: mx.array | None = None,
    attention_mask: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Causal polynomial rolling byte n-gram hashes supporting streaming ``history``.

    Returns ``(indices, valid)`` each of shape ``[len(sizes), B, L]`` where ``L``
    is ``input_ids.shape[1]``. Leading unfilled history slots use ``-1`` sentinel;
    invalid positions produce safe index ``0`` with ``valid == False``.
    """
    from blt.ngram_hash import HASH_MODULUS

    batch, step_len = input_ids.shape
    cur_ids = input_ids.astype(mx.int64)
    if attention_mask is not None:
        # Replace masked bytes with sentinel -1 BEFORE rolling lags so no valid
        # n-gram crossing a masked/padded position can hash a fake byte 0.
        cur_ids = mx.where(attention_mask.astype(mx.bool_), cur_ids, mx.full(cur_ids.shape, -1, dtype=mx.int64))
    if history is not None:
        seq = mx.concatenate([history.astype(mx.int64), cur_ids], axis=1)
    else:
        seq = cur_ids
    total_len = seq.shape[1]
    wanted = {size: slot for slot, size in enumerate(sizes)}
    if len(wanted) != len(sizes):
        raise ValueError(f"n-gram sizes must not contain duplicates: {sizes}")
    indices: list[mx.array] = [None] * len(sizes)  # type: ignore[list-item]
    valid: list[mx.array] = [None] * len(sizes)  # type: ignore[list-item]
    # Fast streaming M=1 path: slice only the final position across lags instead of
    # shifting/concatenating the entire history window on every byte.
    if step_len == 1:
        running = mx.zeros((batch, 1), dtype=mx.int64)
        all_real = mx.ones((batch, 1), dtype=mx.bool_)
        zero_one = mx.zeros((batch, 1), dtype=mx.int64)
        for lag in range(max(sizes)):
            pos = total_len - 1 - lag
            if pos >= 0:
                b_lag = seq[:, pos : pos + 1]
                is_real = b_lag >= 0
                safe_b = mx.where(is_real, b_lag, zero_one)
            else:
                is_real = mx.zeros((batch, 1), dtype=mx.bool_)
                safe_b = zero_one
            all_real = all_real & is_real
            running = mx.remainder(running + safe_b * bases[lag], HASH_MODULUS)
            size = lag + 1
            if size in wanted:
                slot = wanted[size]
                idx_tail = mx.remainder(running, vocab_size)
                val_tail = all_real
                if attention_mask is not None:
                    val_tail = val_tail & attention_mask.astype(mx.bool_)
                indices[slot] = mx.stop_gradient(mx.where(val_tail, idx_tail, zero_one))
                valid[slot] = mx.stop_gradient(val_tail)
        return mx.stack(indices, axis=0), mx.stack(valid, axis=0)

    running = mx.zeros((batch, total_len), dtype=mx.int64)
    all_real = mx.ones((batch, total_len), dtype=mx.bool_)
    for lag in range(max(sizes)):
        if lag == 0:
            shifted = seq
        elif lag < total_len:
            pad = mx.full((batch, lag), -1, dtype=mx.int64)
            shifted = mx.concatenate([pad, seq[:, : total_len - lag]], axis=1)
        else:
            shifted = mx.full((batch, total_len), -1, dtype=mx.int64)
        is_real = shifted >= 0
        all_real = all_real & is_real
        safe_shifted = mx.where(is_real, shifted, mx.zeros_like(shifted))
        running = mx.remainder(running + safe_shifted * bases[lag], HASH_MODULUS)
        size = lag + 1
        if size in wanted:
            slot = wanted[size]
            idx_tail = mx.remainder(running[:, -step_len:], vocab_size)
            val_tail = all_real[:, -step_len:]
            if attention_mask is not None:
                val_tail = val_tail & attention_mask.astype(mx.bool_)
            indices[slot] = mx.stop_gradient(mx.where(val_tail, idx_tail, mx.zeros_like(idx_tail)))
            valid[slot] = mx.stop_gradient(val_tail)
    return mx.stack(indices, axis=0), mx.stack(valid, axis=0)


class MLXByteNgramEmbedding(nn.Module):
    """#1: Stage-0 byte-level hash n-gram embeddings summed into byte embeddings.

    Strictly causal, zero-sync, ``mx.compile``-friendly, and streaming-exact via a
    fixed-shape ``(B, max_size - 1)`` byte history window.
    """

    def __init__(
        self,
        out_dim: int,
        *,
        sizes: tuple[int, ...] = (3, 4, 5, 6, 7, 8),
        vocab_size: int = 8192,
        ngram_dim: int | None = None,
    ) -> None:
        super().__init__()
        from blt.ngram_hash import hash_bases

        raw_sizes = tuple(int(s) for s in sizes)
        if not raw_sizes or any(s < 2 for s in raw_sizes):
            raise ValueError("sizes must be non-empty with values >= 2")
        if len(set(raw_sizes)) != len(raw_sizes):
            raise ValueError(f"sizes must not contain duplicates: {raw_sizes}")
        if int(vocab_size) < 1:
            raise ValueError("vocab_size must be positive")
        if ngram_dim is not None and int(ngram_dim) < 1:
            raise ValueError(f"ngram_dim must be positive, got {ngram_dim}")
        self.sizes = tuple(sorted(raw_sizes))
        self.max_size = max(self.sizes)
        self.vocab_size = int(vocab_size)
        self.dim = int(ngram_dim) if ngram_dim is not None else max(out_dim // 4, 16)
        self.out_dim = int(out_dim)
        self.embedding = nn.Embedding(len(self.sizes) * self.vocab_size, self.dim)
        self.embedding.weight = self.embedding.weight * 0.05
        self.proj = nn.Linear(self.dim, self.out_dim, bias=False) if self.dim != self.out_dim else None
        self.bases = hash_bases(self.max_size)

    def __call__(
        self,
        byte_embeddings: mx.array,
        input_ids: mx.array,
        *,
        history: mx.array | None = None,
        attention_mask: mx.array | None = None,
    ) -> mx.array:
        indices, valid = _rolling_byte_ngram_hashes(
            input_ids,
            self.sizes,
            self.vocab_size,
            self.bases,
            history=history,
            attention_mask=attention_mask,
        )
        offsets = (mx.arange(len(self.sizes), dtype=indices.dtype) * self.vocab_size)[:, None, None]
        gathered = self.embedding(indices + offsets)
        gathered = mx.where(valid[..., None], gathered, 0.0)
        total = mx.sum(gathered, axis=0).astype(byte_embeddings.dtype)
        if self.proj is not None:
            total = self.proj(total.astype(self.proj.weight.dtype)).astype(byte_embeddings.dtype)
        return byte_embeddings + total


class MLXCoreByteEngram(nn.Module):
    """#2: Boundary-invariant pooled byte-n-gram context-gated Engram at Core L0.

    Pools rolling byte n-gram embeddings across each innermost chunk's full causal
    byte span (making the lookup invariant to 1-byte H-Net boundary jitter), then
    applies DeepSeek-style context gating + causal short depthwise conv at core
    chunk rate (~1/20x byte rate, outside MoD-Loop).
    """

    def __init__(
        self,
        core_dim: int,
        *,
        sizes: tuple[int, ...] = (3, 4, 5, 6),
        vocab_size: int = 8192,
        head_dim: int = 16,
        kernel_size: int = 4,
    ) -> None:
        super().__init__()
        from blt.ngram_hash import hash_bases

        raw_sizes = tuple(int(s) for s in sizes)
        if not raw_sizes or any(s < 2 for s in raw_sizes):
            raise ValueError("sizes must be non-empty with values >= 2")
        if len(set(raw_sizes)) != len(raw_sizes):
            raise ValueError(f"sizes must not contain duplicates: {raw_sizes}")
        if int(vocab_size) < 1 or int(head_dim) < 1 or int(kernel_size) < 1:
            raise ValueError("vocab_size, head_dim, and kernel_size must be positive")
        self.sizes = tuple(sorted(raw_sizes))
        self.max_size = max(self.sizes)
        self.vocab_size = int(vocab_size)
        self.head_dim = int(head_dim)
        self.mem_dim = len(self.sizes) * self.head_dim
        self.core_dim = int(core_dim)
        self.kernel_size = int(kernel_size)
        self.bases = hash_bases(self.max_size)

        self.embedding = nn.Embedding(len(self.sizes) * self.vocab_size, self.head_dim)
        self.key_proj = nn.Linear(self.mem_dim, self.core_dim, bias=False)
        self.value_proj = nn.Linear(self.mem_dim, self.core_dim, bias=False)
        self.value_proj.weight = self.value_proj.weight * 0.1
        self.key_norm = nn.RMSNorm(self.core_dim, eps=1e-5)
        self.query_norm = nn.RMSNorm(self.core_dim, eps=1e-5)
        self.conv_norm = nn.RMSNorm(self.core_dim, eps=1e-5)
        self.short_conv_weight = mx.random.uniform(
            low=-(self.kernel_size**-0.5),
            high=self.kernel_size**-0.5,
            shape=(self.core_dim, self.kernel_size),
        )

    def byte_memory(
        self,
        input_ids: mx.array,
        *,
        history: mx.array | None = None,
        attention_mask: mx.array | None = None,
    ) -> mx.array:
        """Lookup per-byte concatenated n-gram memory in float32 ``[B, L, mem_dim]``."""
        indices, valid = _rolling_byte_ngram_hashes(
            input_ids,
            self.sizes,
            self.vocab_size,
            self.bases,
            history=history,
            attention_mask=attention_mask,
        )
        offsets = (mx.arange(len(self.sizes), dtype=indices.dtype) * self.vocab_size)[:, None, None]
        gathered = self.embedding(indices + offsets)  # [S, B, L, head_dim]
        gathered = mx.where(valid[..., None], gathered, 0.0)
        # Transpose to [B, L, S, head_dim] -> [B, L, mem_dim] in float32 for exact cumsum pooling
        return gathered.transpose(1, 2, 0, 3).reshape(
            input_ids.shape[0], input_ids.shape[1], self.mem_dim
        ).astype(mx.float32)

    @staticmethod
    def pool_chunks(
        cum_mem: mx.array,
        end_byte: mx.array,
        chunk_mask: mx.array | None = None,
        cum_cnt: mx.array | None = None,
    ) -> mx.array:
        """Mean-pool ``byte_memory`` over each chunk's exact causal byte span ``(prev_end, end]``."""
        batch_size = end_byte.shape[0]
        safe_end = mx.stop_gradient(end_byte)
        end_cum = mx.take_along_axis(cum_mem, safe_end[..., None], axis=1)
        prev_cum = mx.concatenate([mx.zeros_like(end_cum[:, :1]), end_cum[:, :-1]], axis=1)
        if cum_cnt is not None:
            end_cnt = mx.take_along_axis(cum_cnt, safe_end, axis=1)
            prev_cnt = mx.concatenate([mx.zeros_like(end_cnt[:, :1]), end_cnt[:, :-1]], axis=1)
            span_len = mx.maximum(end_cnt - prev_cnt, mx.array(1.0, dtype=mx.float32))
        else:
            prev_end = mx.concatenate(
                [mx.full((batch_size, 1), -1, dtype=safe_end.dtype), safe_end[:, :-1]], axis=1
            )
            span_len = mx.maximum(safe_end - prev_end, 1).astype(mx.float32)
        pooled = (end_cum - prev_cum) / span_len[..., None]
        if chunk_mask is not None:
            pooled = mx.where(chunk_mask.astype(mx.bool_)[..., None], pooled, 0.0)
        return pooled

    def _gated_value(self, hidden: mx.array, chunk_mem: mx.array) -> tuple[mx.array, mx.array]:
        mem = chunk_mem.astype(self.key_proj.weight.dtype)
        h = hidden.astype(self.key_proj.weight.dtype)
        key = self.key_norm(self.key_proj(mem))
        query = self.query_norm(h)
        score = mx.sum(key.astype(mx.float32) * query.astype(mx.float32), axis=-1) / math.sqrt(
            float(self.core_dim)
        )
        score = mx.sign(score) * mx.sqrt(mx.maximum(mx.abs(score), 1e-6))
        gate = mx.sigmoid(score).astype(h.dtype)[..., None]
        value = gate * self.value_proj(mem)
        normalized = self.conv_norm(value)
        return value, normalized

    def _convolve(self, normalized: mx.array, chunk_mask: mx.array | None = None) -> mx.array:
        if chunk_mask is not None:
            normalized = mx.where(chunk_mask.astype(mx.bool_)[..., None], normalized, 0.0)
        convolved = mx.zeros_like(normalized)
        w_all = self.short_conv_weight.astype(normalized.dtype)
        seq_len = normalized.shape[1]
        for lag in range(self.kernel_size):
            if lag == 0:
                shifted = normalized
            elif lag >= seq_len:
                shifted = mx.zeros_like(normalized)
            else:
                shifted = mx.concatenate([mx.zeros_like(normalized[:, :lag]), normalized[:, :-lag]], axis=1)
            convolved = convolved + shifted * w_all[:, self.kernel_size - 1 - lag]
        if chunk_mask is not None:
            convolved = mx.where(chunk_mask.astype(mx.bool_)[..., None], convolved, 0.0)
        return convolved

    def __call__(
        self,
        hidden: mx.array,
        chunk_mem: mx.array,
        chunk_mask: mx.array | None = None,
    ) -> mx.array:
        value, normalized = self._gated_value(hidden, chunk_mem)
        delta = (value + nn.silu(self._convolve(normalized, chunk_mask))).astype(hidden.dtype)
        if chunk_mask is not None:
            delta = mx.where(chunk_mask.astype(mx.bool_)[..., None], delta, 0.0)
        return hidden + delta

    def prefill(self, hidden: mx.array, chunk_mem: mx.array) -> tuple[mx.array, mx.array]:
        value, normalized = self._gated_value(hidden, chunk_mem)
        delta = (value + nn.silu(self._convolve(normalized, None))).astype(hidden.dtype)
        keep = self.kernel_size - 1
        if keep <= 0:
            conv_hist = mx.zeros((hidden.shape[0], 0, self.core_dim), dtype=normalized.dtype)
        elif normalized.shape[1] >= keep:
            conv_hist = normalized[:, -keep:]
        else:
            pad = mx.zeros((hidden.shape[0], keep - normalized.shape[1], self.core_dim), dtype=normalized.dtype)
            conv_hist = mx.concatenate([pad, normalized], axis=1)
        return hidden + delta, conv_hist

    def step(
        self,
        hidden_step: mx.array,
        chunk_mem_step: mx.array,
        conv_hist: mx.array,
    ) -> tuple[mx.array, mx.array]:
        value, normalized = self._gated_value(hidden_step, chunk_mem_step)
        w_all = self.short_conv_weight.astype(normalized.dtype)
        convolved = normalized * w_all[:, self.kernel_size - 1]
        keep = self.kernel_size - 1
        for lag in range(1, self.kernel_size):
            idx = keep - lag
            convolved = convolved + conv_hist[:, idx : idx + 1] * w_all[:, self.kernel_size - 1 - lag]
        delta = (value + nn.silu(convolved)).astype(hidden_step.dtype)
        if keep > 0:
            next_hist = mx.concatenate([conv_hist[:, 1:], normalized], axis=1)
        else:
            next_hist = conv_hist
        return hidden_step + delta, next_hist
