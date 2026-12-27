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
        constexpr ulong STRIDE = INNER + C + H;
        ulong batch = threadgroup_position_in_grid.y;
        ulong batches = proj_shape[0];
        uint first = threadgroup_position_in_grid.x * 8;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = thread_index_in_simdgroup;
        uint group = simdgroup_index_in_threadgroup;
        uint channel = first + group;
        ulong base = batch * (K - 1) * C;
        threadgroup float act[8 + 2 * N];

        // Each lane carries its slice of one state row across the suffix.
        float row[(N + 31) / 32];
        if (channel < INNER)
            for (uint n = lane; n < N; n += 32)
                row[n/32] = state[(batch * INNER + channel) * N + n];

        auto inputs = proj + batch * S * STRIDE + INNER;
        for (ulong t = 0; t < S; ++t) {
            if (t) threadgroup_barrier(mem_flags::mem_threadgroup);
            ulong snap = t * batches + batch;
            for (uint j = tid; j < 8 + 2 * N; j += 256) {
                ulong c = j < 8 ? first + j : INNER + j - 8;
                if (j < 8 && c >= INNER) continue;
                T acc = T(0);
                for (uint k = 0; k < K; ++k) {
                    ulong pos = t + k;
                    T val = pos < K - 1 ? history[base + pos * C + c]
                                        : inputs[(pos - (K - 1)) * STRIDE + c];
                    // Round each product before summation like mx.sum(window * w).
                    // Contracting into an FMA changes BF16 routing decisions.
                    volatile T product = val * weight[c * K + k];
                    acc += product;
                    if (k > 0 && (j < 8 || first == 0))
                        next_history[(snap * (K - 1) + k - 1) * C + c] = val;
                }
                T v = acc + bias[c];
                auto s = 1 / (1 + metal::exp(metal::abs(v)));
                act[j] = float(T(v * T(v < 0 ? s : 1 - s)));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Partial tiles must still participate in both barriers.
            if (channel >= INNER) continue;
            uint h = channel / P;
            float raw = float(inputs[t * STRIDE + C + h]) + float(dt_bias[h]);
            float dt = max(raw, 0.0f) + log1p(exp(-abs(raw)));
            float decay = exp(-exp(float(a_log[h])) * dt);
            float x = act[group];
            float scaled = x * dt;
            float dot = 0.0f;
            for (uint n = lane; n < N; n += 32) {
                float value = decay * row[n/32] + scaled * act[8 + n];
                row[n/32] = value;
                next_state[(snap * INNER + channel) * N + n] = value;
                dot += value * act[8 + N + n];
            }
            float sum = simd_sum(dot);
            if (lane == 0) y[(batch * S + t) * INNER + channel] = sum + x * float(skip[h]);
        }
    """,
)


@mx.custom_function
def _extend(proj, history, state, weight, bias, dt_bias, a_log, skip):
    """Batch-major output, time-major snapshots for contiguous rollback views."""
    batch, heads, head_dim, d_state = state.shape
    inner = heads * head_dim
    channels = inner + 2 * d_state
    steps = proj.shape[1]
    if (
        proj.shape != (batch, steps, inner + channels + heads) or steps < 1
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
            ("N", d_state), ("K", weight.shape[1]), ("S", steps),
        ],
        grid=(256 * ((inner + 7) // 8), batch, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(batch, steps, inner), (steps, *history.shape), (steps, *state.shape)],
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


@_extend.vjp
def _extend_vjp(primals, cotangents, output):
    # Generation only needs the forward kernel. Replay the MLX equations
    # for callers differentiating a suffix, including all snapshot adjoints.
    def replay(proj, history, state, *params):
        ys, histories, states = [], [], []
        for t in range(proj.shape[1]):
            y, history, state = reference_mamba_step(proj[:, t:t + 1], history, state, *params)
            ys.append(y)
            histories.append(history)
            states.append(state)
        return mx.stack(ys, axis=1), mx.stack(histories), mx.stack(states)

    return tuple(mx.vjp(replay, primals, cotangents)[1])


def _mamba_step(proj, history, state, weight, bias, dt_bias, a_log, skip):
    if proj.shape[1] != 1:
        raise ValueError("Expected a single Mamba projection")
    y, histories, states = _extend(proj, history, state, weight, bias, dt_bias, a_log, skip)
    return y[:, 0], histories[0], states[0]


mamba_step = mx.compile(_mamba_step)
mamba_extend_snapshots = mx.compile(_extend)


# Each lane walks one channel through a short time tile. In reverse mode
# replay the convolution (including the right halo) instead of saving logits.
_CONV_BODY = r"""
    ulong channel = thread_position_in_grid.x;
    ulong tile = thread_position_in_grid.y;
    ulong batch = thread_position_in_grid.z;
    ulong C = x_shape[2], L = x_shape[1];
    if (channel >= C) return;
    ulong start = tile * TILE;
    ulong end = min(start + TILE, L);
    ulong base = batch * L * C + channel;
    float window[K] = {};
    for (uint i = 1; i < K; ++i)
        if (start + i >= K)
            window[i] = float(x[base + (start + i - K) * C]);
"""

_CONV_LOOP = r"""
        for (uint i = 1; i < K; ++i) window[i-1] = window[i];
        window[K-1] = t < L ? float(x[base + t * C]) : 0.0f;
        float sum = 0;
        for (uint i = 0; i < K; ++i)
            sum += window[i] * float(w[channel * K + i]);
        T v = T(sum) + bias[channel];
        auto s = 1 / (1 + metal::exp(metal::abs(v)));
        T sig = T(v < 0 ? s : 1 - s);
"""

_CONV = mx.fast.metal_kernel(
    name="bitloom_conv_silu",
    input_names=["x", "w", "bias"],
    output_names=["y"],
    source=_CONV_BODY + r"""
    for (ulong t = start; t < end; ++t) {
    """ + _CONV_LOOP + r"""
        y[base + t * C] = v * sig;
    }
    """,
)

_CONV_VJP = mx.fast.metal_kernel(
    name="bitloom_conv_silu_vjp",
    input_names=["x", "w", "bias", "dy"],
    output_names=["dx", "partial", "db"],
    source=_CONV_BODY + r"""
    float dw[K] = {};
    float carry[K] = {};
    for (ulong t = start; t < end + K - 1; ++t) {
    """ + _CONV_LOOP + r"""
        T g = t < L ? dy[base + t * C] : T(0);
        volatile T direct = g * sig;
        volatile T indirect = T(g * v) * T(sig * (T(1) - sig));
        float grad = float(T(direct + indirect));
        if (t < end) {
            db[base + t * C] = T(grad);
            for (uint i = 0; i < K; ++i) dw[i] += grad * window[i];
        }
        for (uint i = 0; i < K; ++i)
            // MLX's aligned input adjoint rounds products before reduction.
            carry[i] += C % 16 == 0 ? float(T(grad) * w[channel * K + i])
                                     : grad * float(w[channel * K + i]);
        if (t + 1 >= start + K)
            dx[base + (t + 1 - K) * C] = T(carry[0]);
        for (uint i = 1; i < K; ++i) carry[i-1] = carry[i];
        carry[K-1] = 0;
    }
    ulong offset = (batch * ((L + TILE - 1) / TILE) + tile) * K * C + channel;
    for (uint i = 0; i < K; ++i) partial[offset + i * C] = dw[i];
    """,
)


def _conv_dispatch(x, weight, bias, dy=None):
    batch, length, channels = x.shape
    k = weight.shape[1]
    tile = 16
    tiles = (length + tile - 1) // tile
    args = [x, weight, bias]
    shapes = [x.shape]
    dtypes = [x.dtype]
    if dy is not None:
        args.append(dy)
        shapes.extend([(batch * tiles, k, channels), x.shape])
        dtypes.extend([mx.float32, x.dtype])
    kernel = _CONV if dy is None else _CONV_VJP
    return kernel(
        inputs=args, template=[("T", x.dtype), ("K", k), ("TILE", tile)],
        grid=(channels, tiles, batch), threadgroup=(min(128, channels), 1, 1),
        output_shapes=shapes, output_dtypes=dtypes,
    )


@mx.custom_function
def _conv_silu(x, weight, bias):
    return _conv_dispatch(x, weight, bias)[0]


@_conv_silu.vjp
def _conv_silu_vjp(primals, cotangent, output):
    dx, partial, db = _conv_dispatch(*primals, cotangent)
    grads = partial.sum(axis=0).astype(dx.dtype)
    return dx, grads.T, db.sum(axis=(0, 1))


def causal_conv1d_silu(xbc, weight, bias, *, return_state=False):
    """Fused depthwise cross-correlation and SiLU, with optional raw input tail."""
    k = weight.shape[1]
    if weight.shape[0] != xbc.shape[2] or bias.shape != (xbc.shape[2],) or k < 2:
        raise ValueError("Expected [B,L,C], [C,K] and [C] with K >= 2")
    out = _conv_silu(xbc, weight.astype(xbc.dtype), bias.astype(xbc.dtype)) if xbc.size else xbc
    if not return_state:
        return out
    # A view in the common case. Only short prompts need explicit zeros.
    tail = xbc[:, -(k - 1):]
    if tail.shape[1] < k - 1:
        tail = mx.pad(tail, [(0, 0), (k - 1 - tail.shape[1], 0), (0, 0)])
    return out, tail


# A SIMD group owns a rectangular output tile. On Apple GPUs each lane
# holds two adjacent columns of an 8x8 matrix. Forming fragments directly
# also lets us zero-fill the last chunk and arbitrary P/N tails on load.
_SSD_HEADER = r"""
#include <metal_simdgroup_matrix>
using Frag = simdgroup_float8x8;
inline Frag zero_frag() {
    return make_filled_simdgroup_matrix<float,8,8>(0.0f);
}

template <bool Trans, bool Aligned, typename U>
inline Frag load_frag(U a, ulong stride, uint rows, uint cols,
                     uint i, uint j, uint r, uint c) {
    Frag f;
    #pragma clang loop unroll(full)
    for (uint v = 0; v < 2; ++v) {
        uint row = Trans ? j+c+v : i+r;
        uint col = Trans ? i+r : j+c+v;
        f.thread_elements()[v] = Aligned || (row < rows && col < cols)
            ? float(a[ulong(row)*stride + col]) : 0.0f;
    }
    return f;
}

inline void scale_frag(thread Frag& f, float a, float b) {
    f.thread_elements()[0] *= a;
    f.thread_elements()[1] *= b;
}
"""

_SSD_TILE = r"""
    ulong index = threadgroup_position_in_grid.z;
    ulong batch = index / (H * ulong(CHUNKS));
    ulong h = (index / CHUNKS) % H;
    ulong chunk = index % CHUNKS;
    ulong start = chunk * Q;
    uint length = FULL ? Q : min(ulong(Q), ulong(x_shape[1]) - start);
    ulong token = batch * x_shape[1] + start;
    constexpr ulong stride = ulong(H)*P;
    auto X = x + token*stride + h*P;
    auto DT = dt + token*H + h;
    auto CS = cs + index*Q;
    uint lane = thread_index_in_simdgroup;
    uint r = ((lane >> 1) & 3) + ((lane >> 2) & 4);
    uint c = ((lane & 1) << 1) + ((lane >> 1) & 4);
    uint m = threadgroup_position_in_grid.y * M;
    uint n = threadgroup_position_in_grid.x * W;
    Frag acc[M/8][W/8];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < M/8; ++i)
        #pragma clang loop unroll(full)
        for (uint j = 0; j < W/8; ++j) acc[i][j] = zero_frag();
"""

# Forward: (X * dt * exp(cs[-1]-cs)).T @ B
# Reverse: dY.T @ (exp(cs) * C), the gradient entering the preceding chunk.
_SSD_STATE = mx.fast.metal_kernel(
    name="bitloom_ssd_state",
    input_names=["x", "bc", "dt", "cs"],
    output_names=["out"],
    header=_SSD_HEADER,
    source=_SSD_TILE + r"""
    auto BC = bc + token*N;
    #pragma clang loop unroll(disable)
    for (uint k = 0; k < Q; k += 8) {
        Frag left[M/8], right[W/8];
        float factor[2];
        #pragma clang loop unroll(full)
        for (uint v = 0; v < 2; ++v) {
            uint t = k+c+v;
            factor[v] = t < length ? exp(CS[Q-1] - CS[t]) : 0;
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < M/8; ++i) {
            left[i] = load_frag<true, FAST>(X, stride, length, P, m+i*8, k, r, c);
            if (!BACK) {
                #pragma clang loop unroll(full)
                for (uint v = 0; v < 2; ++v) {
                    uint t = k+c+v;
                    if (t < length)
                        left[i].thread_elements()[v] *= float(DT[ulong(t)*H]);
                }
                scale_frag(left[i], factor[0], factor[1]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint j = 0; j < W/8; ++j) {
            right[j] = load_frag<false, FAST>(BC, N, length, N, k, n+j*8, r, c);
            if (BACK && k+r < length) {
                float scale = exp(CS[k+r]);
                scale_frag(right[j], scale, scale);
            }
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < M/8; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0; j < W/8; ++j)
                simdgroup_multiply_accumulate(acc[i][j], left[i], right[j], acc[i][j]);
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < M/8; ++i) {
        uint row = m+i*8+r;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < W/8; ++j)
            #pragma clang loop unroll(full)
            for (uint v = 0; v < 2; ++v) {
                uint col = n+j*8+c+v;
                if (row < P && col < N)
                    out[(index*P + row)*N + col] = acc[i][j].thread_elements()[v];
            }
    }
    """,
)


# Reverse specialization of _SCAN_VJP. Read the off-diagonal adjoint with
# a one-chunk shift and accumulate the boundary term <dS_end, S_end>.
_SSD_REVERSE = mx.fast.metal_kernel(
    name="bitloom_ssd_reverse",
    input_names=["cs", "states", "dprev", "dend"],
    output_names=["du", "boundary"],
    source=r"""
    ulong bh = thread_position_in_grid.y;
    ulong lane = thread_position_in_grid.x;
    ulong width = ulong(states_shape[3]) * states_shape[4];
    ulong chunks = states_shape[2];
    float carry = 0;
    for (ulong k = chunks; k > 0; --k) {
        ulong chunk = bh * chunks + k-1;
        ulong idx = chunk * width + lane;
        float grad = dend[idx] + carry;
        du[idx] = grad;
        float dot = simd_sum(grad * states[idx]);
        if (!thread_index_in_simdgroup)
            boundary[chunk * ((width+31)/32) + lane/32] = dot;
        carry = dprev[idx] + exp(cs[(chunk+1)*ulong(cs_shape[3])-1]) * grad;
    }
    """,
)


# Four contractions share the same tiled data flow. Let Xs = dt * X,
# G = dY, W_ij = [i>=j] exp(cs_i-cs_j), U = exp(cs_last-cs), V = exp(cs).
# mode  diagonal                         off-diagonal
# Y    ((C B^T) * W) Xs                 (V C) Sprev^T
# dXs  ((B C^T) * W^T) G                U (B dS^T)
# dC   ((G Xs^T) * W) B                 V (G Sprev)
# dB   ((Xs G^T) * W^T) C               (U Xs) dS
# The small score tile never leaves registers, even in reverse mode.
_SSD_OUTPUT = mx.fast.metal_kernel(
    name="bitloom_ssd_output",
    input_names=["x", "b", "c_in", "dt", "cs", "skip", "state", "dy"],
    output_names=["out", "partial"],
    header=_SSD_HEADER,
    source=_SSD_TILE + r"""
    constexpr bool REV = MODE == 1 || MODE == 3;
    constexpr bool BC_GRAD = MODE >= 2;
    constexpr uint D = BC_GRAD ? N : P;
    constexpr uint R = BC_GRAD ? P : N;
    auto B = b + token*N;
    auto C = c_in + token*N;
    auto G = dy + token*stride + h*P;

    // Stream 16 columns of the causal matrix at a time.
    #pragma clang loop unroll(disable)
    for (uint k = REV ? m : 0; k < (REV ? Q : min(uint(Q), m+M)); k += 16) {
        Frag score[M/8][2];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < M/8; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 2; ++j) score[i][j] = zero_frag();
        #pragma clang loop unroll(disable)
        for (uint u = 0; u < R; u += 8) {
            Frag left[M/8], right[2];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < M/8; ++i) {
                uint a = m+i*8;
                if (!BC_GRAD)
                    left[i] = load_frag<false, FAST>(REV ? B : C, N, length, N, a,u,r,c);
                else if (REV) {
                    left[i] = load_frag<false, FAST>(X, stride, length, P, a,u,r,c);
                    float f = a+r < length ? float(DT[ulong(a+r)*H]) : 0;
                    scale_frag(left[i], f, f);
                } else left[i] = load_frag<false, FAST>(G, stride, length, P, a,u,r,c);
            }
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 2; ++j) {
                uint a = k+j*8;
                if (!BC_GRAD)
                    right[j] = load_frag<true, FAST>(REV ? C : B, N, length, N, u,a,r,c);
                else if (REV)
                    right[j] = load_frag<true, FAST>(G, stride, length, P, u,a,r,c);
                else {
                    right[j] = load_frag<true, FAST>(X, stride, length, P, u,a,r,c);
                    #pragma clang loop unroll(full)
                    for (uint v = 0; v < 2; ++v)
                        if (a+c+v < length)
                            right[j].thread_elements()[v] *= float(DT[ulong(a+c+v)*H]);
                }
            }
            #pragma clang loop unroll(full)
            for (uint i = 0; i < M/8; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 2; ++j)
                    simdgroup_multiply_accumulate(score[i][j], left[i], right[j], score[i][j]);
        }
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 2; ++j) {
            uint a = k+j*8;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < M/8; ++i) {
                uint row = m+i*8+r;
                #pragma clang loop unroll(full)
                for (uint v = 0; v < 2; ++v) {
                    uint col = a+c+v;
                    uint hi = REV ? col : row;
                    uint lo = REV ? row : col;
                    // Mamba-3's second tap belongs only to *later* rows.
                    // Exclude the diagonal in all four contractions.
                    float decay = hi < length && (TRAP ? hi > lo : hi >= lo)
                        ? exp(CS[hi] - CS[lo]) : 0;
                    score[i][j].thread_elements()[v] *= decay;
                }
            }
            #pragma clang loop unroll(full)
            for (uint w = 0; w < W/8; ++w) {
                Frag z;
                uint col = n+w*8;
                if (BC_GRAD)
                    z = load_frag<false, FAST>(REV ? C : B, N, length, N, a,col,r,c);
                else if (REV)
                    z = load_frag<false, FAST>(G, stride, length, P, a,col,r,c);
                else {
                    z = load_frag<false, FAST>(X, stride, length, P, a,col,r,c);
                    float f = a+r < length ? float(DT[ulong(a+r)*H]) : 0;
                    scale_frag(z, f, f);
                }
                #pragma clang loop unroll(full)
                for (uint i = 0; i < M/8; ++i)
                    simdgroup_multiply_accumulate(acc[i][w], score[i][j], z, acc[i][w]);
            }
        }
    }

    if (REV || chunk > 0) {
        auto S = state + (REV ? index : index-1)*P*N;
        Frag off[M/8][W/8];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < M/8; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0; j < W/8; ++j) off[i][j] = zero_frag();
        #pragma clang loop unroll(disable)
        for (uint k = 0; k < R; k += 8) {
            Frag left[M/8], right[W/8];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < M/8; ++i) {
                uint a = m+i*8;
                uint t = a+r;
                if (!BC_GRAD)
                    left[i] = load_frag<false, FAST>(REV ? B : C, N, length, N, a,k,r,c);
                else if (REV)
                    left[i] = load_frag<false, FAST>(X, stride, length, P, a,k,r,c);
                else left[i] = load_frag<false, FAST>(G, stride, length, P, a,k,r,c);
                if (MODE == 0 && t < length) {
                    float f = exp(CS[t]);
                    scale_frag(left[i], f, f);
                }
                if (MODE == 3 && t < length) {
                    float f = float(DT[ulong(t)*H]);
                    scale_frag(left[i], f, f);
                    f = exp(CS[Q-1] - CS[t]);
                    scale_frag(left[i], f, f);
                }
            }
            #pragma clang loop unroll(full)
            for (uint j = 0; j < W/8; ++j)
                right[j] = load_frag<!BC_GRAD, FAST>(S, N, P, N, k,n+j*8,r,c);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < M/8; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0; j < W/8; ++j)
                    simdgroup_multiply_accumulate(off[i][j], left[i], right[j], off[i][j]);
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < M/8; ++i) {
            uint t = m+i*8+r;
            if (t >= length) continue;
            float f = MODE == 1 ? exp(CS[Q-1]-CS[t]) : MODE == 2 ? exp(CS[t]) : 1;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < W/8; ++j)
                #pragma clang loop unroll(full)
                for (uint v = 0; v < 2; ++v)
                    acc[i][j].thread_elements()[v] += f * off[i][j].thread_elements()[v];
        }
    }

    #pragma clang loop unroll(full)
    for (uint i = 0; i < M/8; ++i) {
        uint t = m+i*8+r;
        float dot = 0, dskip = 0;
        if (t < length) {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < W/8; ++j)
                #pragma clang loop unroll(full)
                for (uint v = 0; v < 2; ++v) {
                    uint col = n+j*8+c+v;
                    if (col >= D) continue;
                    ulong idx = ulong(t)*stride + col;
                    float val = acc[i][j].thread_elements()[v];
                    if (BC_GRAD) {
                        out[((token+t)*H + h)*N + col] = T(val);
                        dot += val * float((REV ? B : C)[ulong(t)*N + col]);
                    } else if (REV) {
                        float g = float(G[idx]);
                        dot += val * float(X[idx]);
                        dskip += g * float(X[idx]);
                        float dx = val * float(DT[ulong(t)*H]);
                        float direct = g * float(skip[TRAP ? (token+t)*H+h : h]);
                        // Mamba-3 shares one cast of X across both paths.
                        out[token*stride + h*P + idx] = TRAP ? T(dx + direct) : T(dx) + T(direct);
                    } else {
                        float diag = skip[TRAP ? (token+t)*H+h : h];
                        out[token*stride + h*P + idx] = T(val + float(X[idx]) * diag);
                    }
                }
        }
        // Four lanes per fragment row, at offsets 0, 1, 8, 9.
        if (MODE != 0) {
            dot += simd_shuffle_xor(dot, 1);
            dot += simd_shuffle_xor(dot, 8);
            dskip += simd_shuffle_xor(dskip, 1);
            dskip += simd_shuffle_xor(dskip, 8);
            if (c == 0 && t < Q) {
                ulong offset = ((index*Q + t)*((D+W-1)/W) + n/W);
                if (BC_GRAD) partial[offset] = dot;
                else {
                    partial[2*offset] = dot;
                    partial[2*offset+1] = dskip;
                }
            }
        }
    }
    """,
)


def _ssd_dispatch(x, bc, dt, cs, *, back=False, mode=None, extra=()):
    batch, heads, chunks, q = cs.shape
    length, p, n = x.shape[1], x.shape[-1], bc.shape[-1]
    template = [("H", heads), ("P", p), ("N", n), ("Q", q), ("CHUNKS", chunks), ("FULL", length % q == 0)]
    if mode is None:
        kernel = _SSD_STATE
        template.append(("BACK", back))
        rows, cols = p, n
        shapes = [(batch, heads, chunks, p, n)]
        dtypes = [mx.float32]
        inputs = [x, bc, dt, cs]
    else:
        kernel = _SSD_OUTPUT
        template.extend([("MODE", mode), ("T", mx.float32 if mode >= 2 else x.dtype)])
        rows, cols = q, n if mode >= 2 else p
        c, skip, state, dy = extra
        template.append(("TRAP", skip.ndim == 3))
        inputs = [x, bc, c, dt, cs, skip, state, dy]
        shapes = [(batch, length, heads, cols)]
        dtypes = [mx.float32 if mode >= 2 else x.dtype]
    m = 32 if rows >= 32 else 16 if rows >= 16 else 8
    w = 32 if cols >= 32 else 16 if cols >= 16 else 8
    fast = length % q == 0 and q % 16 == 0 and p % 8 == n % 8 == 0 and rows % m == cols % w == 0
    template.extend([("M", m), ("W", w), ("FAST", fast)])
    tiles = (cols + w - 1) // w
    if mode is not None:
        partial = (*cs.shape, tiles, 2) if mode == 1 else (*cs.shape, tiles)
        shapes.append(partial if mode else (1,))
        dtypes.append(mx.float32)
    return kernel(
        inputs=inputs, template=template,
        grid=(32 * tiles, (rows + m - 1) // m, batch * heads * chunks),
        threadgroup=(32, 1, 1), output_shapes=shapes, output_dtypes=dtypes,
    )


@mx.custom_function
def _ssd(x, b, c, dt, cs, skip):
    chunks = _ssd_dispatch(x, b, dt, cs)[0]
    states = linear_recurrence(mx.exp(cs[..., -1])[..., None, None], chunks, axis=2)
    y, _ = _ssd_dispatch(x, b, dt, cs, mode=0, extra=(c, skip, states, x))
    return y, states


@_ssd.vjp
def _ssd_vjp(primals, cotangents, output):
    x, b, c, dt, cs, skip = primals
    dy, dend = cotangents
    states = output[1]
    batch, heads, chunks, q = cs.shape
    width = x.shape[-1] * b.shape[-1]
    dprev = _ssd_dispatch(dy, c, dt, cs, back=True)[0]
    ds, boundary = _SSD_REVERSE(
        inputs=[cs, states, dprev, dend],
        grid=(width, batch * heads, 1), threadgroup=(min(width, 256), 1, 1),
        output_shapes=[states.shape, (batch, heads, chunks, (width+31)//32)],
        output_dtypes=[mx.float32, mx.float32],
    )
    dx, scalar = _ssd_dispatch(x, b, dt, cs, mode=1, extra=(c, skip, ds, dy))
    dc, positive = _ssd_dispatch(x, b, dt, cs, mode=2, extra=(c, skip, states, dy))
    db, negative = _ssd_dispatch(x, b, dt, cs, mode=3, extra=(c, skip, ds, dy))
    # Each local exp(cs_i - cs_j) contributes its product to i and
    # subtracts it from j. Contracting dC*C and dB*B gives those sums
    # including the incoming/outgoing state terms, without a QxQ adjoint.
    dcs = positive.sum(-1) - negative.sum(-1)
    dcs = dcs + mx.where(mx.arange(q) == q-1, boundary.sum(-1, keepdims=True), 0.0)
    ddt = scalar[..., 0].sum(-1).reshape(batch, heads, -1)[:, :, :x.shape[1]]
    if skip.ndim == 3:
        dskip = scalar[..., 1].sum(-1).reshape(batch, heads, -1)[:, :, :x.shape[1]].transpose(0, 2, 1)
    else:
        dskip = scalar[..., 1].sum(axis=(0, 2, 3, 4))
    return (dx, db.sum(2).astype(b.dtype), dc.sum(2).astype(c.dtype),
            ddt.transpose(0, 2, 1), dcs, dskip)


def mamba_ssd(x, b, c, dt, a_log, skip, chunk_size, *, return_state=False):
    """Chunked Mamba-2 SSD. Only scalar log decays require padding."""
    batch, length, heads, p = x.shape
    if (b.shape != c.shape or b.shape[:2] != (batch, length) or b.ndim != 3
            or dt.shape != x.shape[:3] or a_log.shape != (heads,)
            or skip.shape != (heads,) or chunk_size < 1):
        raise ValueError("Incompatible Mamba SSD inputs")
    if not length:
        state = mx.zeros((batch, heads, p, b.shape[-1])) if return_state else None
        return x, state
    dt = dt.astype(mx.float32)
    cs = _chunk_log_decay(dt, a_log, chunk_size)
    y, states = _ssd(x, b, c, dt, cs, skip.astype(mx.float32))
    return y, states[:, :, -1] if return_state else None


def mamba3_ssd(x, b, c, dt, w_eff, a_log, diag_skip, chunk_size, *, return_state=False):
    """Chunked Mamba-3 trapezoidal SSD with strictly lower-triangular intra-chunk mask.

    ``dt`` controls the exponential decay ``cs = cumsum(-exp(a_log) * dt)``,
    ``w_eff`` weights off-diagonal state inputs ``gamma[s] + (1 - lam[s+1]) * dt[s+1]``,
    and ``diag_skip`` ``[B, L, H]`` supplies ``gamma[t] * <b[t], c[t]> + D`` directly
    in the output epilogue so row ``t`` never touches ``t + 1`` (exact BF16 causality).
    """
    batch, length, heads, p = x.shape
    if (b.shape != c.shape or b.shape[:2] != (batch, length) or b.ndim != 3
            or dt.shape != x.shape[:3] or w_eff.shape != x.shape[:3]
            or diag_skip.shape != x.shape[:3] or a_log.shape != (heads,)
            or chunk_size < 1):
        raise ValueError("Incompatible Mamba-3 SSD inputs")
    if not length:
        state = mx.zeros((batch, heads, p, b.shape[-1])) if return_state else None
        return x, state
    dt_f = dt.astype(mx.float32)
    cs = _chunk_log_decay(dt_f, a_log, chunk_size)
    y, states = _ssd(x, b, c, w_eff.astype(mx.float32), cs, diag_skip.astype(mx.float32))
    return y, states[:, :, -1] if return_state else None


def _chunk_log_decay(dt, a_log, chunk_size):
    batch, length, heads = dt.shape
    q = min(chunk_size, length)
    da = (dt * -mx.exp(a_log.astype(mx.float32))).transpose(0, 2, 1)
    if length % q:
        da = mx.pad(da, [(0, 0), (0, 0), (0, q - length % q)])
    # Materialize contiguous [B, H, K, Q] and bypass q <= 1 before last-axis
    # cumsum: MLX 0.32's GPU scan can corrupt SmallSizePool on q == 1 and reads
    # garbage on transposed non-contiguous views with odd chunk size Q.
    da_c = mx.contiguous(da.reshape(batch, heads, -1, q))
    return da_c if q <= 1 else mx.cumsum(da_c, axis=-1)


_MAMBA3_HEADER = r"""
template <typename U>
inline U sigmoid3(U v) {
    auto s = 1 / (1 + metal::exp(metal::abs(v)));
    return U(v < 0 ? s : 1 - s);
}

inline float softplus3(float v) {
    return max(v, 0.0f) + log1p(exp(-abs(v)));
}

template <int Size, typename U>
inline float inv_rms(const device U* a, uint lane) {
    float sum = 0;
    for (uint n = lane; n < Size; n += 32)
        sum += float(a[n]) * float(a[n]);
    return rsqrt(simd_sum(sum) / float(Size) + 1.1920928955078125e-7f);
}

template <typename U>
inline float norm_bias(U v, float inv, U weight, U bias) {
    // MLX rounds the normalized value before applying the learned weight.
    volatile U scaled = U(float(v) * inv) * weight;
    return float(U(scaled + bias));
}

inline float2 rotate3(float re, float im, float co, float si) {
    return float2(re * co + im * si, im * co - re * si);
}
"""

_MAMBA3_PARAMS = ["bw", "cw", "bb", "cb", "dt_bias", "lam_bias", "a_log", "skip"]

_MAMBA3_STEP = mx.fast.metal_kernel(
    name="bitloom_mamba3_step",
    input_names=["proj", "state", "prev_x", "prev_b", "phase", *_MAMBA3_PARAMS],
    output_names=["y", "states", "xs", "bs", "phases"],
    header=_MAMBA3_HEADER,
    source=r"""
    constexpr ulong I = ulong(H)*P, K = N/2, R = 2*I + 2*N + 2*H + K;
    ulong batch = threadgroup_position_in_grid.y;
    ulong first = ulong(threadgroup_position_in_grid.x)*8;
    uint group = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    ulong channel = first + group;
    threadgroup float b[2][N], c[N], dt[H], lam[H];
    float row[(N+31)/32], last_x = 0;
    if (channel < I) {
        last_x = prev_x[batch*I + channel];
        for (uint n = lane; n < N; n += 32)
            row[n/32] = state[(batch*I + channel)*N + n];
    }
    // Ping-pong B so the previous tap stays live through the update.
    if (group == 0)
        for (uint n = lane; n < N; n += 32) b[0][n] = prev_b[batch*N+n];
    float angle[(K+31)/32];
    if (group == 0)
        for (uint n = lane; n < K; n += 32) angle[n/32] = phase[batch*K+n];

    for (ulong t = 0; t < S; ++t) {
        if (t) threadgroup_barrier(mem_flags::mem_threadgroup);
        ulong snap = t*ulong(proj_shape[0]) + batch;
        ulong token = batch*S+t;
        auto a = proj + token*R + 2*I;
        if (group == 0) {
            float total = 0;
            for (uint h = lane; h < H; h += 32) {
                float d = softplus3(float(a[2*N+h]) + float(dt_bias[h]));
                total += d;
                dt[h] = d;
                lam[h] = sigmoid3(float(a[2*N+H+h]) + float(lam_bias[h]));
            }
            float mean = simd_sum(total) / float(H);
            float ib = inv_rms<N>(a, lane), ic = inv_rms<N>(a+N, lane);
            for (uint n = lane; n < K; n += 32) {
                float p = angle[n/32] + mean * float(a[2*N+2*H+n]);
                angle[n/32] = p;
                float co = cos(p), si = sin(p);
                float2 bv = rotate3(norm_bias(a[n], ib, bw[n], bb[n]),
                                    norm_bias(a[n+K], ib, bw[n+K], bb[n+K]), co, si);
                float2 cv = rotate3(norm_bias(a[N+n], ic, cw[n], cb[n]),
                                    norm_bias(a[N+n+K], ic, cw[n+K], cb[n+K]), co, si);
                b[1-(t&1)][n] = bv.x;
                b[1-(t&1)][n+K] = bv.y;
                c[n] = cv.x;
                c[n+K] = cv.y;
                if (first == 0) {
                    phases[snap*K+n] = p;
                    bs[snap*N+n] = bv.x;
                    bs[snap*N+n+K] = bv.y;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (channel >= I) continue;
        ulong h = channel/P;
        T v = proj[token*R+I+channel];
        float x = float(T(v * sigmoid3(v)));
        float alpha = exp(-exp(float(a_log[h])) * dt[h]);
        float beta = (1-lam[h]) * dt[h] * alpha, gamma = lam[h] * dt[h];
        float dot = 0;
        for (uint n = lane; n < N; n += 32) {
            float u = alpha * row[n/32] + beta * (last_x * b[t&1][n])
                    + gamma * (x * b[1-(t&1)][n]);
            row[n/32] = u;
            states[(snap*I+channel)*N+n] = u;
            dot += u * c[n];
        }
        last_x = x;
        float sum = simd_sum(dot);
        if (!lane) {
            xs[snap*I+channel] = x;
            y[token*I+channel] = sum + x * float(skip[h]);
        }
    }
    """,
)


@mx.custom_function
def _mamba3_extend(proj, state, prev_x, prev_b, phase, bw, cw, bb, cb, dt_bias, lam_bias, a_log, skip):
    batch, heads, p, n = state.shape
    steps, inner = proj.shape[1], heads * p
    if (steps < 1 or n % 2 or n < 2
            or proj.shape != (batch, steps, 2*inner + 2*n + 2*heads + n//2)
            or prev_x.shape != state.shape[:-1] or prev_b.shape != (batch, n)
            or phase.shape != (batch, n//2)
            or any(v.shape != (n,) for v in (bw, cw, bb, cb))
            or any(v.shape != (heads,) for v in (dt_bias, lam_bias, a_log, skip))):
        raise ValueError("Incompatible Mamba-3 projection, parameters or streaming state")
    caches = [state, prev_x, prev_b, phase]
    return _MAMBA3_STEP(
        inputs=[proj, *caches, bw, cw, bb, cb, dt_bias, lam_bias, a_log, skip],
        template=[("T", proj.dtype), ("H", heads), ("P", p), ("N", n), ("S", steps)],
        grid=(256*((inner+7)//8), batch, 1), threadgroup=(256, 1, 1),
        output_shapes=[(batch, steps, inner), *((steps, *v.shape) for v in caches)],
        output_dtypes=[mx.float32]*5,
    )


@_mamba3_extend.vjp
def _mamba3_extend_vjp(primals, cotangents, output):
    # Decode does not retain a tape. Replay all four caches for suffix VJPs.
    def replay(proj, state, prev_x, prev_b, phase, bw, cw, bb, cb, dt_bias, lam_bias, a_log, skip):
        batch, heads, p, n = state.shape
        i = heads*p
        a = 2*i + 2*n
        _, raw, b, c, d, l, theta = mx.split(proj, [i, 2*i, 2*i+n, a, a+heads, a+2*heads], axis=-1)
        x = nn.silu(raw).reshape(batch, -1, heads, p).astype(mx.float32)
        dt = nn.softplus(d.astype(mx.float32) + dt_bias.astype(mx.float32))
        lam = mx.sigmoid(l.astype(mx.float32) + lam_bias.astype(mx.float32))
        phi = dt.mean(-1, keepdims=True) * theta.astype(mx.float32)
        alpha = mx.exp(-mx.exp(a_log.astype(mx.float32)) * dt)
        beta, gamma = (1-lam)*dt*alpha, lam*dt

        def rotate(v, w, bias, angle):
            v = (mx.fast.rms_norm(v, w, 1.1920928955078125e-7) + bias).astype(mx.float32)
            re, im = mx.split(v, 2, axis=-1)
            co, si = mx.cos(angle), mx.sin(angle)
            return mx.concatenate([re*co + im*si, im*co - re*si], axis=-1)

        ys, snapshots = [], []
        for t in range(proj.shape[1]):
            phase = phase + phi[:, t]
            bt = rotate(b[:, t], bw, bb, phase)
            ct = rotate(c[:, t], cw, cb, phase)
            state = (alpha[:, t, :, None, None] * state
                     + beta[:, t, :, None, None] * (prev_x[..., None] * prev_b[:, None, None])
                     + gamma[:, t, :, None, None] * (x[:, t, ..., None] * bt[:, None, None]))
            prev_x, prev_b = x[:, t], bt
            y = (state * ct[:, None, None]).sum(-1) + prev_x * skip.astype(mx.float32)[None, :, None]
            ys.append(y.reshape(batch, i))
            snapshots.append((state, prev_x, prev_b, phase))
        return mx.stack(ys, axis=1), *(mx.stack(v) for v in zip(*snapshots))

    return tuple(mx.vjp(replay, primals, cotangents)[1])


def _mamba3_step(proj, *args):
    if proj.shape[1] != 1:
        raise ValueError("Expected a single Mamba-3 projection")
    y, *caches = _mamba3_extend(proj, *args)
    return y[:, 0], *(v[0] for v in caches)


mamba3_step = mx.compile(_mamba3_step)
mamba3_extend_snapshots = mx.compile(_mamba3_extend)
