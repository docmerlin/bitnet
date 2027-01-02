"""MLX primitives for ternary H-Net (Dynamic Chunking + SISO Mamba-3 SSD).

Implements the core mechanisms of:
  "Dynamic Chunking for End-to-End Hierarchical Sequence Modeling"
  (Hwang, Wang, Gu — arXiv:2507.07955):

- :class:`MLXTernaryMamba3Block`: O(L) exponential-trapezoidal SISO Mamba-3 SSD
  with complex data-dependent RoPE, BC RMSNorm, ternary ``MLXHBitLinear``
  projections, and O(1) streaming decode step.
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

from hnet.mlx_blocks import MLXHBitLinear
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
class MLXMamba3State:
    """Constant-size O(1) streaming state for one :class:`MLXTernaryMamba3Block`."""

    ssm_state: mx.array  # [B, H, head_dim, d_state] (fp32 gauge-transformed state)
    prev_x: mx.array     # [B, H, head_dim] (fp32 last activated x_ssm)
    prev_b: mx.array     # [B, d_state] (fp32 last rotated B_tilde)
    phase: mx.array      # [B, d_state // 2] (fp32 cumulative RoPE phase)


def _rot_neg_phase_pair(
    b_vec: mx.array,
    c_vec: mx.array,
    phase: mx.array,
) -> tuple[mx.array, mx.array]:
    """Apply complex pair rotation ``R(-phase)`` to both ``B`` and ``C`` sharing one cos/sin."""
    half = b_vec.shape[-1] // 2
    cos_p = mx.cos(phase)
    sin_p = mx.sin(phase)
    b_re, b_im = b_vec[..., :half], b_vec[..., half:]
    c_re, c_im = c_vec[..., :half], c_vec[..., half:]
    b_rot = mx.concatenate([b_re * cos_p + b_im * sin_p, -b_re * sin_p + b_im * cos_p], axis=-1)
    c_rot = mx.concatenate([c_re * cos_p + c_im * sin_p, -c_re * sin_p + c_im * cos_p], axis=-1)
    return b_rot, c_rot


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

    Key design elements:
    - **Exponential-trapezoidal discretization** (data-dependent ``lam`` in (0, 1)),
      which acts as an implicit 2-tap data-dependent convolution without an
      explicit ``conv1d`` + ``conv_state``.
    - **Complex-valued state via data-dependent RoPE** on ``B`` and ``C`` (shared
      across heads so the real-valued ``simdgroup_float8x8`` Metal ``mamba3_ssd``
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
        self.mimo_rank = int(getattr(config, "mamba_mimo_rank", 1))

        self.norm = nn.RMSNorm(dim, eps=_TORCH_FLOAT32_EPS)
        # Single fused ternary projection: [z, x, B (r*d_state), C (r*d_state), dt, lam, theta].
        # For MIMO (r > 1), x stays d_inner and lightweight per-channel mimo_x / mimo_o
        # expand/collapse the r streams without bloating in_proj (Dao & Gu, Mamba-3).
        proj_out = (
            2 * self.d_inner
            + 2 * self.mimo_rank * self.d_state
            + 2 * self.num_heads
            + self.half_state
        )
        self.in_proj = MLXHBitLinear(dim, proj_out, config=config)
        if self.mimo_rank > 1:
            self.mimo_x = (
                mx.ones((self.mimo_rank, self.num_heads, self.head_dim))
                + mx.random.normal((self.mimo_rank, self.num_heads, self.head_dim)) * 0.02
            )
            self.mimo_o = mx.full(
                (self.mimo_rank, self.num_heads, self.head_dim),
                1.0 / float(self.mimo_rank),
            )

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
        mimo_rank: int = 1,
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
        strict_causal = (idx[:, None] // mimo_rank) > (idx[None, :] // mimo_rank)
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

    def _apply_out_norm(self, y: mx.array, z: mx.array, *, fused: bool = False) -> mx.array:
        """Per-head gated RMSNorm: ``RMSNorm_head(y * silu(z)) * out_norm.weight``."""
        if fused:
            return mlx_kernels.mamba3_gated_rmsnorm(
                y,
                z,
                self.out_norm.weight,
                group_size=self.head_dim,
                eps=_TORCH_FLOAT32_EPS,
            )
        g = (y * nn.silu(z)).reshape(*y.shape[:-1], self.num_heads, self.head_dim)
        w = self.out_norm.weight.reshape((1,) * (g.ndim - 2) + (self.num_heads, self.head_dim))
        return (mx.fast.rms_norm(g, None, _TORCH_FLOAT32_EPS) * w).reshape(y.shape)

    def _split_proj(self, proj: mx.array):
        r = self.mimo_rank
        i0 = self.d_inner
        i1 = i0 + self.d_inner
        i2 = i1 + r * self.d_state
        i3 = i2 + r * self.d_state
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

    def _forward_mimo(
        self,
        x: mx.array,
        proj: mx.array,
        *,
        attention_mask: mx.array | None = None,
        return_state: bool = False,
    ) -> tuple[mx.array, MLXMamba3State | None]:
        """Strictly causal rank-r trapezoidal MIMO Mamba-3 via fused Metal prep, SSD, & post-norm."""
        batch_size, seq_len, _ = x.shape
        r = self.mimo_rank
        use_fused = (
            mlx_kernels.enabled()
            and seq_len > 0
            and r <= 4
            and self.d_state <= 128
            and self.num_heads <= 128
            and self.head_dim <= 128
            and self.d_state % 2 == 0
        )
        if use_fused and not return_state:
            meta_dim = 2 * r * self.d_state + 2 * self.num_heads + self.half_state
            z, x_act_flat, meta = mlx_kernels.mamba3_split_silu(proj, self.d_inner, meta_dim)
            x_base = x_act_flat.reshape(batch_size, seq_len, self.num_heads, self.head_dim)
            if attention_mask is not None:
                x_base = mx.where(attention_mask.astype(mx.bool_)[..., None, None], x_base, 0.0)
            b_inter, c_inter, dt_inter, w_inter, cb_self, gamma, _phase = (
                mlx_kernels.mamba3_mimo_pre_ssd_prep(
                    meta,
                    self.b_norm.weight,
                    self.c_norm.weight,
                    self.b_bias,
                    self.c_bias,
                    self.dt_bias,
                    self.lam_bias,
                    d_state=self.d_state,
                    num_heads=self.num_heads,
                    mimo_rank=r,
                    out_dtype=x.dtype,
                    attention_mask=attention_mask,
                    eps=_TORCH_FLOAT32_EPS,
                )
            )
            x_inter = mlx_kernels.mamba3_mimo_x_expand(x_base, self.mimo_x)
            diag_zero = mx.zeros((batch_size, seq_len * r, self.num_heads), dtype=mx.float32)
            y_inter, _ = mlx_kernels.mamba3_ssd(
                x_inter,
                b_inter,
                c_inter,
                dt_inter,
                w_inter,
                self.A_log,
                diag_zero,
                self.chunk_size,
                return_state=False,
                mimo_rank=r,
            )
            y = mlx_kernels.mamba3_mimo_post_combine_norm(
                y_inter,
                x_base,
                z,
                cb_self,
                gamma,
                self.mimo_x,
                self.mimo_o,
                self.D,
                self.out_norm.weight,
                eps=_TORCH_FLOAT32_EPS,
            )
            out = x + self.out_proj(y)
            if attention_mask is not None:
                out = mx.where(attention_mask.astype(mx.bool_)[..., None], out, 0.0)
            return out, None

        z, x_raw, b_raw, c_raw, dt_raw, lam_raw, theta_raw = self._split_proj(proj)
        x_base = nn.silu(x_raw).reshape(batch_size, seq_len, self.num_heads, self.head_dim)
        b_r = (
            self.b_norm(b_raw.reshape(batch_size, seq_len, r, self.d_state))
            + self.b_bias.astype(b_raw.dtype)
        ).astype(mx.float32)
        c_r = (
            self.c_norm(c_raw.reshape(batch_size, seq_len, r, self.d_state))
            + self.c_bias.astype(c_raw.dtype)
        ).astype(mx.float32)
        dt = nn.softplus(dt_raw.astype(mx.float32) + self.dt_bias.astype(mx.float32))
        lam = mx.sigmoid(lam_raw.astype(mx.float32) + self.lam_bias.astype(mx.float32))
        if attention_mask is not None:
            mask_bool = attention_mask.astype(mx.bool_)
            dt = mx.where(mask_bool[..., None], dt, 0.0)
            x_base = mx.where(mask_bool[..., None, None], x_base, 0.0)

        x_r = x_base[:, :, None, :, :] * self.mimo_x.astype(x_base.dtype)[None, None, :, :, :]
        gamma = lam * dt
        boa = (1.0 - lam) * dt
        boa_next = (
            mx.concatenate(
                [boa[:, 1:, :], mx.zeros((batch_size, 1, self.num_heads), dtype=mx.float32)],
                axis=1,
            )
            if seq_len > 1
            else mx.zeros_like(boa)
        )
        w_eff = gamma + boa_next

        phi = mx.mean(dt, axis=-1, keepdims=True) * theta_raw.astype(mx.float32)
        phase = _safe_cumsum(phi, axis=1)
        ph_r = mx.broadcast_to(phase[:, :, None, :], (batch_size, seq_len, r, self.half_state))
        b_tilde_r, c_tilde_r = _rot_neg_phase_pair(b_r, c_r, ph_r)

        # Interleave r rank slots along time: slot 0 decays by dt_t, slots 1..r-1
        # have dt=0 (alpha=1). The Metal SSD kernel masks lo < (hi & ~(r-1)), so
        # strictly earlier tokens s < t contribute with trapezoidal w_eff_s and
        # same-token slots never see boa_{t+1} (exact BF16 causality).
        zeros_dt = mx.zeros((batch_size, seq_len, r - 1, self.num_heads), dtype=mx.float32)
        dt_inter = mx.concatenate([dt[:, :, None, :], zeros_dt], axis=2).reshape(
            batch_size, seq_len * r, self.num_heads
        )
        w_inter = mx.broadcast_to(w_eff[:, :, None, :], (batch_size, seq_len, r, self.num_heads)).reshape(
            batch_size, seq_len * r, self.num_heads
        )
        x_inter = x_r.reshape(batch_size, seq_len * r, self.num_heads, self.head_dim)
        b_inter = b_tilde_r.reshape(batch_size, seq_len * r, self.d_state)
        c_inter = c_tilde_r.reshape(batch_size, seq_len * r, self.d_state)
        diag_zero = mx.zeros((batch_size, seq_len * r, self.num_heads), dtype=mx.float32)

        if mlx_kernels.enabled() and seq_len > 0:
            y_inter, final_state = mlx_kernels.mamba3_ssd(
                x_inter,
                b_inter.astype(x.dtype),
                c_inter.astype(x.dtype),
                dt_inter,
                w_inter,
                self.A_log,
                diag_zero,
                self.chunk_size,
                return_state=return_state,
                mimo_rank=r,
            )
        else:
            y_inter, final_state = self._ssd_reference_fp32(
                x_inter,
                b_inter,
                c_inter,
                dt_inter,
                w_inter,
                diag_zero,
                return_state=return_state,
                mimo_rank=r,
            )
        y_past = y_inter.astype(mx.float32).reshape(batch_size, seq_len, r, self.num_heads, self.head_dim)
        # Exact same-token trapezoidal term: gamma_t * sum_j <b_{t,j}, c_{t,k}> * x_{t,j}
        cb_self = mx.matmul(c_tilde_r, b_tilde_r.swapaxes(-1, -2))  # [B, L, r, r]
        x_rf = x_r.astype(mx.float32).reshape(batch_size, seq_len, r, self.d_inner)
        y_self = mx.matmul(cb_self, x_rf).reshape(batch_size, seq_len, r, self.num_heads, self.head_dim)
        y_slots = y_past + y_self * gamma[:, :, None, :, None]
        y_tot = (
            mx.sum(y_slots * self.mimo_o.astype(mx.float32)[None, None, :, :, :], axis=2)
            + x_base.astype(mx.float32) * self.D.astype(mx.float32)[None, None, :, None]
        ).reshape(batch_size, seq_len, self.d_inner)
        y = self._apply_out_norm(y_tot.astype(x.dtype), z, fused=mlx_kernels.enabled() and seq_len > 0)
        out = x + self.out_proj(y)
        if attention_mask is not None:
            out = mx.where(attention_mask.astype(mx.bool_)[..., None], out, 0.0)
        state = None
        if return_state:
            assert final_state is not None
            state = MLXMamba3State(
                ssm_state=final_state,
                prev_x=x_base[:, -1].astype(mx.float32),
                prev_b=b_tilde_r[:, -1],
                phase=phase[:, -1],
            )
        return out, state

    def _forward_impl(
        self,
        x: mx.array,
        *,
        attention_mask: mx.array | None = None,
        return_state: bool = False,
    ) -> tuple[mx.array, MLXMamba3State | None]:
        batch_size, seq_len, _ = x.shape
        proj = self.in_proj(self.norm(x))
        if self.mimo_rank > 1:
            return self._forward_mimo(x, proj, attention_mask=attention_mask, return_state=return_state)
        use_fused_m3 = mlx_kernels.enabled() and seq_len > 0
        if use_fused_m3:
            meta_dim = 2 * self.d_state + 2 * self.num_heads + (self.d_state // 2)
            z, x_act_flat, meta = mlx_kernels.mamba3_split_silu(proj, self.d_inner, meta_dim)
            x_ssm_act = x_act_flat.reshape(batch_size, seq_len, self.num_heads, self.head_dim)
            if attention_mask is not None:
                x_ssm_act = mx.where(attention_mask.astype(mx.bool_)[..., None, None], x_ssm_act, 0.0)
            if not return_state and self.d_state <= 128 and self.num_heads <= 128 and self.d_state % 2 == 0:
                b_tilde, c_tilde, dt, w_eff, diag_skip, phase = mlx_kernels.mamba3_pre_ssd_prep(
                    meta,
                    self.b_norm.weight,
                    self.c_norm.weight,
                    self.b_bias,
                    self.c_bias,
                    self.dt_bias,
                    self.lam_bias,
                    self.D,
                    d_state=self.d_state,
                    num_heads=self.num_heads,
                    out_dtype=x.dtype,
                    attention_mask=attention_mask,
                    eps=_TORCH_FLOAT32_EPS,
                )
                y_ssd, final_state = mlx_kernels.mamba3_ssd(
                    x_ssm_act,
                    b_tilde,
                    c_tilde,
                    dt,
                    w_eff,
                    self.A_log,
                    diag_skip,
                    self.chunk_size,
                    return_state=False,
                )
                y = y_ssd.reshape(batch_size, seq_len, self.d_inner)
                y = self._apply_out_norm(y, z, fused=True)
                out = x + self.out_proj(y)
                if attention_mask is not None:
                    out = mx.where(attention_mask.astype(mx.bool_)[..., None], out, 0.0)
                return out, None
            m0 = self.d_state
            m1 = m0 + self.d_state
            m2 = m1 + self.num_heads
            m3 = m2 + self.num_heads
            b_raw = meta[..., :m0]
            c_raw = meta[..., m0:m1]
            dt_raw = meta[..., m1:m2]
            lam_raw = meta[..., m2:m3]
            theta_raw = meta[..., m3:]
        else:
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
        b_tilde, c_tilde = _rot_neg_phase_pair(b_f, c_f, phase)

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

        y = self._apply_out_norm(y, z, fused=use_fused_m3)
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
        return (self.mimo_rank == 1 and mlx_kernels.enabled() and 0 < self.d_state <= 1024
                and self.d_state % 2 == 0 and self.num_heads <= 1024
                and proj.dtype in (mx.float32, mx.bfloat16, mx.float16)
                and all(v.dtype == proj.dtype for v in self._metal_params()[:4]))

    def _use_metal_mimo(self, proj):
        return (2 <= self.mimo_rank <= 4 and mlx_kernels.enabled()
                and 0 < self.d_state <= 256 and self.d_state % 2 == 0
                and self.num_heads <= 1024
                and proj.dtype in (mx.float32, mx.bfloat16, mx.float16)
                and all(v.dtype == proj.dtype for v in self._metal_params()[:4]))

    def _step_from_proj(
        self,
        proj_t: mx.array,
        state: MLXMamba3State,
    ) -> tuple[mx.array, mx.array, MLXMamba3State]:
        """Single-step Mamba-3 recurrence from ``proj_t`` [B, proj_out]."""
        if self.mimo_rank > 1:
            if self._use_metal_mimo(proj_t):
                y, *cache = mlx_kernels.mamba3_mimo_step(
                    proj_t[:, None], state.ssm_state, state.prev_x, state.prev_b,
                    state.phase, *self._metal_params(), self.mimo_x, self.mimo_o,
                )
                return y, proj_t[:, :self.d_inner], MLXMamba3State(*cache)
            batch = proj_t.shape[0]
            r = self.mimo_rank
            z, x_raw, b_raw, c_raw, dt_raw, lam_raw, theta_raw = self._split_proj(proj_t)
            x_base = nn.silu(x_raw).reshape(batch, self.num_heads, self.head_dim).astype(mx.float32)
            mx_w = self.mimo_x.astype(mx.float32)
            mo_w = self.mimo_o.astype(mx.float32)
            x_r = x_base[:, None, :, :] * mx_w[None, :, :, :]
            prev_x_r = state.prev_x.astype(mx.float32)[:, None, :, :] * mx_w[None, :, :, :]
            prev_b_r = state.prev_b.astype(mx.float32)
            b_r = (self.b_norm(b_raw.reshape(batch, r, self.d_state)) + self.b_bias.astype(b_raw.dtype)).astype(mx.float32)
            c_r = (self.c_norm(c_raw.reshape(batch, r, self.d_state)) + self.c_bias.astype(c_raw.dtype)).astype(mx.float32)
            dt = nn.softplus(dt_raw.astype(mx.float32) + self.dt_bias.astype(mx.float32))
            lam = mx.sigmoid(lam_raw.astype(mx.float32) + self.lam_bias.astype(mx.float32))
            phi = mx.mean(dt, axis=-1, keepdims=True) * theta_raw.astype(mx.float32)
            next_phase = state.phase.astype(mx.float32) + phi
            ph_r = mx.broadcast_to(next_phase[:, None, :], (batch, r, self.half_state))
            b_tilde_r, c_tilde_r = _rot_neg_phase_pair(b_r, c_r, ph_r)
            alpha = mx.exp(dt * -mx.exp(self.A_log.astype(mx.float32)))
            gamma = lam * dt
            beta = (1.0 - lam) * dt * alpha
            prev_upd = mx.zeros(state.ssm_state.shape, dtype=mx.float32)
            curr_upd = mx.zeros(state.ssm_state.shape, dtype=mx.float32)
            for j in range(r):
                prev_upd = prev_upd + prev_x_r[:, j, :, :, None] * prev_b_r[:, j, None, None, :]
                curr_upd = curr_upd + x_r[:, j, :, :, None] * b_tilde_r[:, j, None, None, :]
            next_ssm = (
                alpha[:, :, None, None] * state.ssm_state.astype(mx.float32)
                + beta[:, :, None, None] * prev_upd
                + gamma[:, :, None, None] * curr_upd
            )
            y_tot = mx.zeros((batch, self.num_heads, self.head_dim), dtype=mx.float32)
            for k in range(r):
                yk = mx.sum(next_ssm * c_tilde_r[:, k, None, None, :], axis=-1)
                y_tot = y_tot + yk * mo_w[None, k, :, :]
            y_t = (y_tot + x_base * self.D.astype(mx.float32)[None, :, None]).reshape(batch, self.d_inner)
            return y_t, z, MLXMamba3State(ssm_state=next_ssm, prev_x=x_base, prev_b=b_tilde_r, phase=next_phase)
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
        y_out = self._apply_out_norm(y_t.astype(x_step.dtype), z_t, fused=False)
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
        elif self._use_metal_mimo(proj_all):
            y_all, *caches = mlx_kernels.mamba3_mimo_extend_snapshots(
                proj_all, state.ssm_state, state.prev_x, state.prev_b,
                state.phase, *self._metal_params(), self.mimo_x, self.mimo_o,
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
        y_all = self._apply_out_norm(y_all, z_all, fused=False)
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
    from hnet.ngram_hash import HASH_MODULUS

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
        from hnet.ngram_hash import hash_bases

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
        if (
            not self.training
            and input_ids.shape[1] == 1
            and history is not None
            and attention_mask is None
            and mlx_kernels.enabled()
        ):
            total = mlx_kernels.ngram_embed_sum_m1(
                input_ids,
                history,
                self.embedding.weight,
                self.sizes,
                max_size=self.max_size,
                vocab_size=self.vocab_size,
            ).astype(byte_embeddings.dtype)
            if self.proj is not None:
                total = self.proj(total.astype(self.proj.weight.dtype)).astype(byte_embeddings.dtype)
            return byte_embeddings + total
        if mlx_kernels.enabled() and input_ids.shape[1] > 0:
            total = mlx_kernels.ngram_embed_sum(
                input_ids,
                self.embedding.weight,
                self.sizes,
                max_size=self.max_size,
                vocab_size=self.vocab_size,
                history=history,
                attention_mask=attention_mask,
            ).astype(byte_embeddings.dtype)
            if self.proj is not None:
                total = self.proj(total.astype(self.proj.weight.dtype)).astype(byte_embeddings.dtype)
            return byte_embeddings + total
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
        from hnet.ngram_hash import hash_bases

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
        if (
            not self.training
            and input_ids.shape[1] == 1
            and history is not None
            and attention_mask is None
            and mlx_kernels.enabled()
        ):
            return mlx_kernels.core_engram_step_mem_m1(
                input_ids,
                history,
                self.embedding.weight,
                self.sizes,
                None,
                vocab_size=self.vocab_size,
            )
        if mlx_kernels.enabled() and input_ids.shape[1] > 0:
            return mlx_kernels.core_engram_byte_memory(
                input_ids,
                self.embedding.weight,
                self.sizes,
                vocab_size=self.vocab_size,
                history=history,
                attention_mask=attention_mask,
            )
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

    def step_accumulate_memory(
        self,
        input_ids: mx.array,
        prev_sum: mx.array | None,
        *,
        history: mx.array | None = None,
    ) -> mx.array:
        """Accumulate M=1 byte memory into ``prev_sum`` in one fused Metal kernel."""
        if (
            not self.training
            and input_ids.shape[1] == 1
            and history is not None
            and mlx_kernels.enabled()
        ):
            return mlx_kernels.core_engram_step_mem_m1(
                input_ids,
                history,
                self.embedding.weight,
                self.sizes,
                prev_sum,
                vocab_size=self.vocab_size,
            )
        bm = self.byte_memory(input_ids, history=history)
        return bm if prev_sum is None else (prev_sum + bm)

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


class MLXColdByteEngramAdapter(nn.Module):
    """Post-Stage-0 decoder cold byte-n-gram Engram adapter with a signed hyperplane gate.

    Implements the winning Phase-4 cold-adapter design verified in
    ``benchmarks/ab_rfmoe_engram.py`` (see ``adding_experts.md``):
    - Placed post-Stage-0 decoder (raw byte rate, richest contextual hidden state,
      zero disruption to frozen H-Net boundary routers).
    - Uses a contextual **signed hyperplane threshold gate**
      ``ReLU(w · RMSNorm(h_dec) - b)`` so negative-domain replay pushes old-domain
      activations strictly negative (exact ``0.0`` via ReLU), avoiding both the
      permanent leakage of ``sigmoid`` and the nullspace trap of unsigned ``||A·h||``.
    - ``val_proj`` is zero-initialized for exact ``0.0`` output perturbation at step 0.
    - ``bias`` is stored in ``float32`` and frozen during 15%-replay training, then
      shifted upward at deployment (``shift_bias(delta)``) to dial exact zero-drift
      shutoff on out-of-domain inputs.
    """

    def __init__(
        self,
        dim: int,
        *,
        sizes: tuple[int, ...] = (3, 4, 5, 6),
        vocab_size: int = 4096,
        head_dim: int = 16,
        init_bias: float = 0.25,
        name: str = "",
        freeze_bias: bool = True,
    ) -> None:
        super().__init__()
        from hnet.ngram_hash import hash_bases

        raw_sizes = tuple(int(s) for s in sizes)
        if not raw_sizes or any(s < 2 for s in raw_sizes):
            raise ValueError("sizes must be non-empty with values >= 2")
        if len(set(raw_sizes)) != len(raw_sizes):
            raise ValueError(f"sizes must not contain duplicates: {raw_sizes}")
        if int(vocab_size) < 1 or int(head_dim) < 1:
            raise ValueError("vocab_size and head_dim must be positive")
        self.dim = int(dim)
        self.sizes = tuple(sorted(raw_sizes))
        self.max_size = max(self.sizes)
        self.vocab_size = int(vocab_size)
        self.head_dim = int(head_dim)
        self.mem_dim = len(self.sizes) * self.head_dim
        self.init_bias = float(init_bias)
        self.name = str(name)
        self.bases = hash_bases(self.max_size)

        self.embedding = nn.Embedding(len(self.sizes) * self.vocab_size, self.head_dim)
        self.embedding.weight = self.embedding.weight * 0.05
        self.val_proj = nn.Linear(self.mem_dim, self.dim, bias=False)
        self.val_proj.weight = mx.zeros((self.dim, self.mem_dim), dtype=mx.float32)
        self.gate_norm = nn.RMSNorm(self.dim, eps=1e-5)
        self.gate_vec = mx.random.normal((self.dim,)) * (1.0 / math.sqrt(float(self.dim)))
        self.bias = mx.array([self.init_bias], dtype=mx.float32)
        if freeze_bias:
            self.freeze(keys=["bias"], recurse=False)
        self._last_fire_rate: mx.array | None = None
        self._last_score_mean: mx.array | None = None

    @property
    def last_fire_rate(self) -> mx.array | None:
        return self._last_fire_rate

    @property
    def last_score_mean(self) -> mx.array | None:
        return self._last_score_mean

    def ensure_fp32_state(self) -> None:
        """Keep threshold ``bias`` in float32 even when model weights are cast to BF16/FP16."""
        if self.bias.dtype != mx.float32:
            self.bias = self.bias.astype(mx.float32)

    def shift_bias(self, delta: float) -> float:
        """Shift gate threshold ``b <- b + delta`` in float32 and return the new value."""
        self.bias = (self.bias.astype(mx.float32) + float(delta)).astype(mx.float32)
        mx.eval(self.bias)
        return float(self.bias.item())

    def set_bias(self, value: float) -> float:
        """Set gate threshold ``b = value`` in float32 and return the new value."""
        self.bias = mx.array([float(value)], dtype=mx.float32)
        mx.eval(self.bias)
        return float(self.bias.item())

    def adapter_config(self) -> dict:
        return {
            "dim": self.dim,
            "sizes": list(self.sizes),
            "vocab_size": self.vocab_size,
            "head_dim": self.head_dim,
            "init_bias": self.init_bias,
            "name": self.name,
        }

    def __call__(
        self,
        hidden: mx.array,
        hash_ids: mx.array,
        *,
        history: mx.array | None = None,
        attention_mask: mx.array | None = None,
        record_stats: bool = True,
    ) -> mx.array:
        indices, valid = _rolling_byte_ngram_hashes(
            hash_ids,
            self.sizes,
            self.vocab_size,
            self.bases,
            history=history,
            attention_mask=attention_mask,
        )
        offsets = (mx.arange(len(self.sizes), dtype=indices.dtype) * self.vocab_size)[:, None, None]
        gathered = self.embedding(indices + offsets)  # [S, B, L, head_dim]
        gathered = mx.where(valid[..., None], gathered, 0.0)
        mem = gathered.transpose(1, 2, 0, 3).reshape(
            hash_ids.shape[0], hash_ids.shape[1], self.mem_dim
        )

        h_norm = self.gate_norm(hidden.astype(mx.float32)).astype(mx.float32)
        score = mx.sum(h_norm * self.gate_vec.astype(mx.float32), axis=-1)
        gate = nn.relu(score - self.bias.astype(mx.float32))
        if record_stats:
            self._last_fire_rate = mx.stop_gradient(mx.mean((gate > 0.0).astype(mx.float32)))
            self._last_score_mean = mx.stop_gradient(mx.mean(score))

        val = self.val_proj(mem.astype(self.val_proj.weight.dtype)).astype(hidden.dtype)
        delta = gate.astype(hidden.dtype)[..., None] * val
        if attention_mask is not None:
            delta = mx.where(attention_mask.astype(mx.bool_)[..., None], delta, 0.0)
        return hidden + delta


class MLXSequentialByteDrafter(nn.Module):
    """EAGLE-3 / DeepSeek-V3 style 1-layer sequential byte drafter for BitLoom.

    Advances a hidden draft state ``h`` conditioned on the previously predicted
    or ground-truth byte embedding ``e = byte_embeddings(prev_tok)``:
      1. ``fused = fuse_proj(concat([h_norm(h), e_norm(e)]))``  (``2D -> D``)
      2. ``z = sigmoid(update_gate(fused))``
      3. ``h_mid = (1 - z) * h + z * cand_proj(fused)``  (gated state update)
      4. ``h_next = h_mid + down_proj(silu(gate_proj(ffn_norm(h_mid))) * up_proj(ffn_norm(h_mid)))``
      5. ``out = out_norm(h_next)`` -> shared ``model.output_head``

    Pointwise across sequence positions ``t`` and recurrent only along the draft
    horizon ``k = 0 .. K-1``, giving O(1) memory, zero KV cache, <0.15 ms rollout
    inside ``mx.compile``, and bit-exact parity between batched training and
    streaming speculative drafting for arbitrary draft lengths ``K``.
    """

    def __init__(self, dim: int, *, ffn_mult: float = 2.0) -> None:
        super().__init__()
        if int(dim) <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        self.dim = int(dim)
        self.ffn_dim = max(int(round(self.dim * float(ffn_mult))), self.dim)

        self.h_norm = nn.RMSNorm(self.dim, eps=_TORCH_FLOAT32_EPS)
        self.e_norm = nn.RMSNorm(self.dim, eps=_TORCH_FLOAT32_EPS)
        self.fuse_proj = nn.Linear(2 * self.dim, self.dim, bias=False)
        self.update_gate = nn.Linear(self.dim, self.dim, bias=True)
        # Mild negative bias starts near identity (preserves target semantic state h_0).
        self.update_gate.bias = mx.full((self.dim,), -1.0, dtype=mx.float32)
        self.cand_proj = nn.Linear(self.dim, self.dim, bias=False)

        self.ffn_norm = nn.RMSNorm(self.dim, eps=_TORCH_FLOAT32_EPS)
        self.gate_proj = nn.Linear(self.dim, self.ffn_dim, bias=False)
        self.up_proj = nn.Linear(self.dim, self.ffn_dim, bias=False)
        self.down_proj = nn.Linear(self.ffn_dim, self.dim, bias=False)
        self.out_norm = nn.RMSNorm(self.dim, eps=_TORCH_FLOAT32_EPS)

    def step(
        self,
        hidden: mx.array,
        prev_tokens: mx.array,
        byte_embeddings: nn.Embedding,
    ) -> tuple[mx.array, mx.array]:
        """Advance draft state by 1 byte; return ``(next_hidden, normed_out)``."""
        dtype = hidden.dtype
        w_dtype = self.fuse_proj.weight.dtype
        e = byte_embeddings(prev_tokens).astype(w_dtype)
        h_n = self.h_norm(hidden.astype(w_dtype))
        e_n = self.e_norm(e)
        fused = self.fuse_proj(mx.concatenate([h_n, e_n], axis=-1))
        z = mx.sigmoid(self.update_gate(fused).astype(mx.float32)).astype(w_dtype)
        cand = self.cand_proj(fused)
        h_mid = ((1.0 - z) * hidden.astype(w_dtype) + z * cand).astype(w_dtype)
        ffn_in = self.ffn_norm(h_mid)
        h_next = (h_mid + self.down_proj(nn.silu(self.gate_proj(ffn_in)) * self.up_proj(ffn_in))).astype(dtype)
        out = self.out_norm(h_next.astype(w_dtype)).astype(dtype)
        return h_next, out

    def draft_greedy(
        self,
        dec_hidden: mx.array,
        first_tokens: mx.array,
        byte_embeddings: nn.Embedding,
        output_head: nn.Module,
        steps: int,
    ) -> mx.array:
        """Roll out ``steps`` sequential greedy draft tokens -> ``[*dec_hidden.shape[:-1], steps]``."""
        cur_h = dec_hidden
        cur_tok = first_tokens.astype(mx.int32)
        cols: list[mx.array] = []
        for _ in range(steps):
            cur_h, out = self.step(cur_h, cur_tok, byte_embeddings)
            logits = output_head(out)
            cur_tok = mx.argmax(logits, axis=-1).astype(mx.int32)
            cols.append(cur_tok[..., None])
        return mx.concatenate(cols, axis=-1)

    def rollout_loss(
        self,
        dec_hidden: mx.array,
        labels: mx.array,
        loss_mask: mx.array,
        byte_embeddings: nn.Embedding,
        output_head: nn.Module,
        *,
        steps: int,
        target_logits: mx.array | None = None,
        distill_alpha: float = 0.0,
        self_draft_mix: float = 0.0,
        decay: float = 0.85,
        stride: int = 1,
    ) -> mx.array:
        """Multi-step EAGLE-3 / DeepSeek-V3 sequential rollout loss across ``steps`` horizons.

        ``labels[:, t]`` is the byte predicted by ``dec_hidden[:, t]``; step ``k``
        conditions on byte ``t + k`` and predicts byte ``t + k + 1``. Setting
        ``stride = steps`` partitions the sequence into non-overlapping ``steps``-byte
        windows so every byte is predicted once across the ``steps`` horizons at
        ``1/steps`` the compute and logit memory.
        """
        seq_len = dec_hidden.shape[1]
        max_k = min(int(steps), max(seq_len - 1, 0))
        if max_k <= 0:
            return mx.array(0.0, dtype=mx.float32)

        step_stride = max(1, int(stride))
        if step_stride > 1 and seq_len <= max_k + step_stride:
            step_stride = 1
        base_end = seq_len - max_k if step_stride > 1 else seq_len

        cur_h = dec_hidden[:, :base_end:step_stride] if step_stride > 1 else dec_hidden
        cur_tok = mx.maximum(
            labels[:, :base_end:step_stride] if step_stride > 1 else labels,
            mx.array(0, dtype=labels.dtype),
        )
        total_loss = mx.array(0.0, dtype=mx.float32)
        total_w = 0.0

        for k in range(max_k):
            shift = k + 1
            if step_stride > 1:
                h_in = cur_h
                tok_in = cur_tok
                tgt_sl = slice(shift, base_end + shift, step_stride)
                tgt_y = labels[:, tgt_sl]
                tgt_m = loss_mask[:, tgt_sl].astype(mx.float32)
                t_log_slice = target_logits[:, tgt_sl] if target_logits is not None else None
            else:
                valid_len = seq_len - shift
                h_in = cur_h[:, :valid_len]
                tok_in = cur_tok[:, :valid_len]
                tgt_y = labels[:, shift:]
                tgt_m = loss_mask[:, shift:].astype(mx.float32)
                t_log_slice = target_logits[:, shift:] if target_logits is not None else None

            next_h, out = self.step(h_in, tok_in, byte_embeddings)
            d_logits = output_head(out).astype(mx.float32)

            denom = mx.maximum(mx.sum(tgt_m), mx.array(1.0, dtype=mx.float32))
            ce = mx.sum(nn.losses.cross_entropy(d_logits, tgt_y, reduction="none") * tgt_m) / denom

            if t_log_slice is not None and distill_alpha > 0.0:
                t_log = mx.stop_gradient(t_log_slice.astype(mx.float32))
                t_log_p = t_log - mx.logsumexp(t_log, axis=-1, keepdims=True)
                d_log_p = d_logits - mx.logsumexp(d_logits, axis=-1, keepdims=True)
                t_p = mx.exp(t_log_p)
                kl = mx.sum(t_p * (t_log_p - d_log_p), axis=-1)
                kl_mean = mx.sum(kl * tgt_m) / denom
                step_loss = (1.0 - distill_alpha) * ce + distill_alpha * kl_mean
            else:
                step_loss = ce

            w = decay ** k
            total_loss = total_loss + w * step_loss
            total_w += w

            # Prepare state + token for step k+1
            cur_h = next_h
            gt_next = mx.maximum(tgt_y, mx.array(0, dtype=tgt_y.dtype))
            if self_draft_mix > 0.0 and k + 1 < max_k:
                pred_next = mx.stop_gradient(mx.argmax(d_logits, axis=-1).astype(gt_next.dtype))
                if self_draft_mix >= 1.0:
                    cur_tok = pred_next
                else:
                    use_pred = mx.random.uniform(shape=gt_next.shape) < self_draft_mix
                    cur_tok = mx.where(use_pred, pred_next, gt_next)
            else:
                cur_tok = gt_next

        return total_loss / max(total_w, 1e-6)

