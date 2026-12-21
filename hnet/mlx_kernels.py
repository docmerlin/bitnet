"""Metal primitives for BitLoom's SSD, EMA and single-byte streaming path."""

from __future__ import annotations

from math import prod

import mlx.core as mx
import mlx.nn as nn

# Set before tracing a model to compare against the pure MLX implementations.
USE_METAL = mx.metal.is_available()


def enabled() -> bool:
    return USE_METAL and mx.default_device() == mx.gpu


# Flatten to [outer, time, width]. Each thread owns one independent recurrence.
# Consecutive lanes share a coefficient for the broadcast suffix (P*N for SSD,
# D for EMA), so neither scan needs to materialize those copies.
_SCAN = mx.fast.metal_kernel(
    name="bitloom_scan",
    input_names=["a", "u"],
    output_names=["y"],
    source=r"""
        uint lane = thread_position_in_grid.x;
        uint row = thread_position_in_grid.y;
        uint length = u_shape[1], width = u_shape[2], coeffs = a_shape[2];
        if (lane >= width) return;
        ulong i = ulong(row) * length * width + lane;
        ulong j = ulong(row) * length * coeffs + lane / (width / coeffs);
        float state = u[i];
        y[i] = state;
        for (uint t = 1; t < length; ++t) {
            i += width;
            j += coeffs;
            state = a[j] * state + u[i];
            y[i] = state;
        }
    """,
)

_SCAN_VJP = mx.fast.metal_kernel(
    name="bitloom_scan_vjp",
    input_names=["a", "y", "dy"],
    output_names=["da", "du"],
    source=r"""
        uint lane = thread_position_in_grid.x;
        uint row = thread_position_in_grid.y;
        uint length = y_shape[1], width = y_shape[2], coeffs = a_shape[2];
        if (lane >= width) return;
        ulong i = ulong(row + 1) * length * width - width + lane;
        ulong j = ulong(row + 1) * length * coeffs - coeffs + lane / (width / coeffs);
        float carry = 0.0f;
        for (uint t = length - 1; t > 0; --t) {
            float grad = dy[i] + carry;
            du[i] = grad;
            da[i] = grad * y[i - width];
            carry = grad * a[j];
            i -= width;
            j -= coeffs;
        }
        du[i] = dy[i] + carry;
        da[i] = 0.0f;
    """,
)


def _scan_dispatch(kernel, a, u, *extra):
    outer, _, width = u.shape
    return kernel(
        inputs=[a, u, *extra],
        grid=(width, outer, 1),
        threadgroup=(min(width, 256), 1, 1),
        output_shapes=[u.shape] * (1 + len(extra)),
        output_dtypes=[mx.float32] * (1 + len(extra)),
    )


@mx.custom_function
def _scan(a: mx.array, u: mx.array) -> mx.array:
    return _scan_dispatch(_SCAN, a, u)[0]


@_scan.vjp
def _scan_vjp(primals, cotangent, output):
    a, _ = primals
    # du[t] = dy[t] + a[t+1] * du[t+1]. Each shared decay receives
    # the sum of du[t] * y[t-1] over its broadcast suffix.
    da, du = _scan_dispatch(_SCAN_VJP, a, output, cotangent.astype(mx.float32))
    if a.shape != da.shape:
        da = da.reshape(*a.shape, -1).sum(axis=-1)
    return da, du


def linear_recurrence(a: mx.array, u: mx.array, *, axis: int) -> mx.array:
    """FP32 scan along any axis, with a broadcastable decay."""
    length = u.shape[axis]
    if length <= 1:
        return u
    if not u.size:
        return u.astype(mx.float32)
    axis %= u.ndim
    outer = prod(u.shape[:axis])
    width = prod(u.shape[axis + 1:])
    # Let MLX handle any other broadcast dimensions and their adjoints.
    shape = (1,) * (u.ndim - a.ndim) + a.shape
    end = u.ndim
    while end > axis + 1 and shape[end - 1] == 1:
        end -= 1
    a = mx.broadcast_to(a, u.shape[:end] + (1,) * (u.ndim - end))
    return _scan(
        a.astype(mx.float32).reshape(outer, length, -1),
        u.astype(mx.float32).reshape(outer, length, width),
    ).reshape(u.shape)


# One SIMD group per inner channel. Eight groups share the B/C convolution
# and each reduces one row of the FP32 state against C.
_MAMBA_STEP = mx.fast.metal_kernel(
    name="bitloom_mamba_step",
    input_names=["proj", "history", "state", "weight", "bias", "dt_bias", "a_log", "skip"],
    output_names=["y", "next_history", "next_state"],
    source=r"""
        constexpr uint INNER = H * P;
        constexpr uint C = INNER + 2 * N;
        uint batch = threadgroup_position_in_grid.y;
        uint first = threadgroup_position_in_grid.x * 8;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = thread_index_in_simdgroup;
        auto xbc = proj + batch * (INNER + C + H) + INNER;
        uint base = batch * (K - 1) * C;
        threadgroup float act[8 + 2 * N];

        for (uint j = tid; j < 8 + 2 * N; j += 256) {
            uint c = j < 8 ? first + j : INNER + j - 8;
            if (j < 8 && c >= INNER) continue;
            T acc = T(0);
            for (uint k = 0; k < K; ++k) {
                T val = k == K - 1 ? xbc[c] : history[base + k * C + c];
                // Round each product before summation like mx.sum(window * w).
                // Contracting into an FMA changes BF16 routing decisions.
                volatile T product = val * weight[c * K + k];
                acc += product;
                // Only the first tile writes the shared B and C history.
                if (k > 0 && (j < 8 || first == 0))
                    next_history[base + (k - 1) * C + c] = val;
            }
            T v = acc + bias[c];
            auto s = 1 / (1 + metal::exp(metal::abs(v)));
            act[j] = float(T(v * T(v < 0 ? s : 1 - s)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint group = simdgroup_index_in_threadgroup;
        uint channel = first + group;
        if (channel >= INNER) return;
        uint h = channel / P;
        float raw = float(xbc[C + h]) + float(dt_bias[h]);
        float dt = max(raw, 0.0f) + log1p(exp(-abs(raw)));
        float decay = exp(-exp(float(a_log[h])) * dt);
        float x = act[group];
        float scaled = x * dt;
        uint row = batch * INNER + channel;
        float dot = 0.0f;
        for (uint n = lane; n < N; n += 32) {
            uint i = row * N + n;
            float value = decay * state[i] + scaled * act[8 + n];
            next_state[i] = value;
            dot += value * act[8 + N + n];
        }
        float sum = simd_sum(dot);
        if (lane == 0) y[row] = sum + x * float(skip[h]);
    """,
)


@mx.custom_function
def _mamba_step(proj, history, state, weight, bias, dt_bias, a_log, skip):
    """Single dispatch for convolution, SiLU, discretization and SSM update."""
    batch, heads, head_dim, d_state = state.shape
    inner = heads * head_dim
    channels = inner + 2 * d_state
    if (
        proj.shape != (batch, 1, inner + channels + heads)
        or history.shape != (batch, weight.shape[1] - 1, channels)
        or weight.shape[0] != channels
        or bias.shape != (channels,)
        or any(param.shape != (heads,) for param in (dt_bias, a_log, skip))
    ):
        raise ValueError("Incompatible Mamba projection, parameters or streaming state")
    return _MAMBA_STEP(
        inputs=[proj, history, state, weight, bias, dt_bias, a_log, skip],
        template=[
            ("T", proj.dtype), ("H", heads), ("P", head_dim),
            ("N", d_state), ("K", weight.shape[1]),
        ],
        grid=(256 * ((inner + 7) // 8), batch, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(batch, inner), history.shape, state.shape],
        output_dtypes=[mx.float32, proj.dtype, mx.float32],
    )


def reference_mamba_step(proj, history, state, weight, bias, dt_bias, a_log, skip):
    """Pure MLX streaming step between the input projection and gated norm."""
    batch, heads, head_dim, d_state = state.shape
    inner = heads * head_dim
    channels = inner + 2 * d_state
    xbc = proj[:, 0, inner:inner + channels]
    dt_raw = proj[:, 0, inner + channels:]
    if weight.shape[1] == 1:
        conv_out = xbc * weight[:, 0] + bias
        next_history = history
    else:
        window = mx.concatenate([history, xbc[:, None, :]], axis=1)
        w = weight.astype(xbc.dtype).T[None, :, :]
        conv_out = mx.sum(window * w, axis=1) + bias.astype(xbc.dtype)
        next_history = window[:, 1:]

    act = nn.silu(conv_out).astype(mx.float32)
    x = act[:, :inner].reshape(batch, heads, head_dim)
    b = act[:, inner:inner + d_state]
    c = act[:, inner + d_state:]
    dt = nn.softplus(dt_raw.astype(mx.float32) + dt_bias.astype(mx.float32))
    decay = mx.exp(dt * -mx.exp(a_log.astype(mx.float32)))
    scaled = x * dt[:, :, None]
    next_state = (
        decay[:, :, None, None] * state.astype(mx.float32)
        + scaled[:, :, :, None] * b[:, None, None, :]
    )
    y = mx.sum(next_state * c[:, None, None, :], axis=-1) + x * skip.astype(mx.float32)[None, :, None]
    return y.reshape(batch, inner), next_history, next_state


@_mamba_step.vjp
def _mamba_step_vjp(primals, cotangents, output):
    # Generation only needs the forward kernel. Preserve autodiff for callers
    # that differentiate a streamed suffix by replaying the MLX equations.
    return tuple(mx.vjp(reference_mamba_step, primals, cotangents)[1])


# Amortize Python kernel dispatch and shape checks over the generated bytes.
mamba_step = mx.compile(_mamba_step)
