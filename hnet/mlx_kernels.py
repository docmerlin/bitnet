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
    threadgroup float cs_s[Q];
    for (uint ci = lane; ci < Q; ci += 32) cs_s[ci] = CS[ci];
    simdgroup_barrier(mem_flags::mem_threadgroup);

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
                    // Mamba-3's second tap belongs only to *later* tokens.
                    // For MIMO_R > 1, slots [t*R, t*R+R-1] share token t, so
                    // strictly earlier tokens are lo < (hi & ~(MIMO_R - 1)).
                    float decay = hi < length && (TRAP ? (lo < (hi & ~uint(MIMO_R - 1))) : hi >= lo)
                        ? exp(cs_s[hi] - cs_s[lo]) : 0;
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
                    float f = exp(cs_s[t]);
                    scale_frag(left[i], f, f);
                }
                if (MODE == 3 && t < length) {
                    float f = float(DT[ulong(t)*H]);
                    scale_frag(left[i], f, f);
                    f = exp(cs_s[Q-1] - cs_s[t]);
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
            float f = MODE == 1 ? exp(cs_s[Q-1]-cs_s[t]) : MODE == 2 ? exp(cs_s[t]) : 1;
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


# Fused paired backward kernel computing dC, dB, positive (<dC, C>) and negative (<dB, B>)
# in a single launch by sharing the lower-triangular score matrix M_ij = <G_i, Xs_j> * W_ij
# in threadgroup SRAM (16 KB for Q=64). Cuts G@Xs^T GEMMs and exp() calls in half.
_SSD_BC_GRAD = mx.fast.metal_kernel(
    name="bitloom_ssd_bc_grad",
    input_names=["x", "b", "c_in", "dt", "cs", "states", "ds", "dy"],
    output_names=["dc_out", "db_out", "pos_out", "neg_out"],
    header=_SSD_HEADER,
    source=r"""
    ulong index = threadgroup_position_in_grid.z;
    ulong batch = index / (H * ulong(CHUNKS));
    ulong h = (index / CHUNKS) % H;
    ulong chunk = index % CHUNKS;
    ulong start = chunk * Q;
    uint length = FULL ? Q : min(ulong(Q), ulong(x_shape[1]) - start);
    ulong token = batch * x_shape[1] + start;
    constexpr ulong stride = ulong(H) * P;
    auto X = x + token * stride + h * P;
    auto G = dy + token * stride + h * P;
    auto DT = dt + token * H + h;
    auto B = b + token * N;
    auto C = c_in + token * N;
    auto CS = cs + index * Q;

    uint lane = thread_position_in_threadgroup.x;
    uint sg = thread_position_in_threadgroup.y;
    uint r = ((lane >> 1) & 3) + ((lane >> 2) & 4);
    uint c = ((lane & 1) << 1) + ((lane >> 1) & 4);
    uint n = threadgroup_position_in_grid.x * W;
    constexpr uint NB = Q / 16;
    constexpr uint N_TRI = NB * (NB + 1) / 2;

    threadgroup float cs_s[Q];
    threadgroup float score_sm[Q * Q];
    uint tid = sg * 32 + lane;
    for (uint ci = tid; ci < Q; ci += NB * 32) cs_s[ci] = CS[ci];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 1: Compute lower-triangular M_ij = <G_i, DT_j * X_j> * W_ij once across NB simdgroups.
    for (uint blk_i = sg; blk_i < N_TRI; blk_i += NB) {
        uint rb = 0;
        uint rem = blk_i;
        while (rem > rb) {
            rem -= (rb + 1);
            ++rb;
        }
        uint cb = rem;
        uint row0 = rb * 16;
        uint col0 = cb * 16;
        Frag score[2][2];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 2; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 2; ++j) score[i][j] = zero_frag();

        #pragma clang loop unroll(disable)
        for (uint u = 0; u < P; u += 8) {
            Frag left[2], right[2];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2; ++i)
                left[i] = load_frag<false, FAST>(G, stride, length, P, row0 + i * 8, u, r, c);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 2; ++j) {
                uint a = col0 + j * 8;
                right[j] = load_frag<true, FAST>(X, stride, length, P, u, a, r, c);
                #pragma clang loop unroll(full)
                for (uint v = 0; v < 2; ++v)
                    if (a + c + v < length)
                        right[j].thread_elements()[v] *= float(DT[ulong(a + c + v) * H]);
            }
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 2; ++j)
                    simdgroup_multiply_accumulate(score[i][j], left[i], right[j], score[i][j]);
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 2; ++i) {
            uint row = row0 + i * 8 + r;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 2; ++j) {
                uint col_base = col0 + j * 8 + c;
                #pragma clang loop unroll(full)
                for (uint v = 0; v < 2; ++v) {
                    uint col = col_base + v;
                    float decay = (row < length && (TRAP ? (col < (row & ~uint(MIMO_R - 1))) : row >= col))
                        ? exp(cs_s[row] - cs_s[col]) : 0.0f;
                    score_sm[row * Q + col] = score[i][j].thread_elements()[v] * decay;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint m = sg * 16;
    uint tiles_n = (N + W - 1) / W;

    // Phase 2A: dC[m:m+16] = sum_{cb <= sg} score_sm[m:m+16, cb*16:] @ B[cb*16:] + exp(cs) * (G @ Sprev)
    {
        Frag acc[2][W / 8];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 2; ++i)
            #pragma clang loop unroll(full)
            for (uint w = 0; w < W / 8; ++w) acc[i][w] = zero_frag();

        #pragma clang loop unroll(disable)
        for (uint cb = 0; cb <= sg; ++cb) {
            uint col0 = cb * 16;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 2; ++j) {
                uint a = col0 + j * 8;
                Frag s_f[2];
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 2; ++i)
                    s_f[i] = load_frag<false, true>(score_sm, Q, Q, Q, m + i * 8, a, r, c);
                #pragma clang loop unroll(full)
                for (uint w = 0; w < W / 8; ++w) {
                    Frag bz = load_frag<false, FAST>(B, N, length, N, a, n + w * 8, r, c);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 2; ++i)
                        simdgroup_multiply_accumulate(acc[i][w], s_f[i], bz, acc[i][w]);
                }
            }
        }
        if (chunk > 0) {
            auto Sprev = states + (index - 1) * P * N;
            Frag off[2][W / 8];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2; ++i)
                #pragma clang loop unroll(full)
                for (uint w = 0; w < W / 8; ++w) off[i][w] = zero_frag();
            #pragma clang loop unroll(disable)
            for (uint k = 0; k < P; k += 8) {
                Frag left[2], right[W / 8];
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 2; ++i)
                    left[i] = load_frag<false, FAST>(G, stride, length, P, m + i * 8, k, r, c);
                #pragma clang loop unroll(full)
                for (uint w = 0; w < W / 8; ++w)
                    right[w] = load_frag<false, FAST>(Sprev, N, P, N, k, n + w * 8, r, c);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 2; ++i)
                    #pragma clang loop unroll(full)
                    for (uint w = 0; w < W / 8; ++w)
                        simdgroup_multiply_accumulate(off[i][w], left[i], right[w], off[i][w]);
            }
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2; ++i) {
                uint t = m + i * 8 + r;
                if (t >= length) continue;
                float f = exp(cs_s[t]);
                #pragma clang loop unroll(full)
                for (uint w = 0; w < W / 8; ++w)
                    #pragma clang loop unroll(full)
                    for (uint v = 0; v < 2; ++v)
                        acc[i][w].thread_elements()[v] += f * off[i][w].thread_elements()[v];
            }
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 2; ++i) {
            uint t = m + i * 8 + r;
            float dot = 0.0f;
            if (t < length) {
                #pragma clang loop unroll(full)
                for (uint w = 0; w < W / 8; ++w)
                    #pragma clang loop unroll(full)
                    for (uint v = 0; v < 2; ++v) {
                        uint col = n + w * 8 + c + v;
                        if (col >= N) continue;
                        float val = acc[i][w].thread_elements()[v];
                        dc_out[((token + t) * H + h) * N + col] = val;
                        dot += val * float(C[ulong(t) * N + col]);
                    }
            }
            dot += simd_shuffle_xor(dot, 1);
            dot += simd_shuffle_xor(dot, 8);
            if (c == 0 && t < Q) {
                pos_out[(index * Q + t) * tiles_n + (n / W)] = dot;
            }
        }
    }

    // Phase 2B: dB[m:m+16] = sum_{rb >= sg} score_sm[rb*16:, m:m+16]^T @ C[rb*16:] + DT*exp(cs[Q-1]-cs) * (X @ dS)
    {
        Frag acc[2][W / 8];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 2; ++i)
            #pragma clang loop unroll(full)
            for (uint w = 0; w < W / 8; ++w) acc[i][w] = zero_frag();

        #pragma clang loop unroll(disable)
        for (uint rb = sg; rb < NB; ++rb) {
            uint row0 = rb * 16;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 2; ++j) {
                uint a = row0 + j * 8;
                Frag st_f[2];
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 2; ++i)
                    st_f[i] = load_frag<true, true>(score_sm, Q, Q, Q, m + i * 8, a, r, c);
                #pragma clang loop unroll(full)
                for (uint w = 0; w < W / 8; ++w) {
                    Frag cz = load_frag<false, FAST>(C, N, length, N, a, n + w * 8, r, c);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 2; ++i)
                        simdgroup_multiply_accumulate(acc[i][w], st_f[i], cz, acc[i][w]);
                }
            }
        }
        {
            auto dS = ds + index * P * N;
            Frag off[2][W / 8];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2; ++i)
                #pragma clang loop unroll(full)
                for (uint w = 0; w < W / 8; ++w) off[i][w] = zero_frag();
            #pragma clang loop unroll(disable)
            for (uint k = 0; k < P; k += 8) {
                Frag left[2], right[W / 8];
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 2; ++i) {
                    uint a = m + i * 8;
                    uint t = a + r;
                    left[i] = load_frag<false, FAST>(X, stride, length, P, a, k, r, c);
                    if (t < length) {
                        float f = float(DT[ulong(t) * H]) * exp(cs_s[Q - 1] - cs_s[t]);
                        scale_frag(left[i], f, f);
                    }
                }
                #pragma clang loop unroll(full)
                for (uint w = 0; w < W / 8; ++w)
                    right[w] = load_frag<false, FAST>(dS, N, P, N, k, n + w * 8, r, c);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 2; ++i)
                    #pragma clang loop unroll(full)
                    for (uint w = 0; w < W / 8; ++w)
                        simdgroup_multiply_accumulate(off[i][w], left[i], right[w], off[i][w]);
            }
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2; ++i) {
                uint t = m + i * 8 + r;
                if (t >= length) continue;
                #pragma clang loop unroll(full)
                for (uint w = 0; w < W / 8; ++w)
                    #pragma clang loop unroll(full)
                    for (uint v = 0; v < 2; ++v)
                        acc[i][w].thread_elements()[v] += off[i][w].thread_elements()[v];
            }
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 2; ++i) {
            uint t = m + i * 8 + r;
            float dot = 0.0f;
            if (t < length) {
                #pragma clang loop unroll(full)
                for (uint w = 0; w < W / 8; ++w)
                    #pragma clang loop unroll(full)
                    for (uint v = 0; v < 2; ++v) {
                        uint col = n + w * 8 + c + v;
                        if (col >= N) continue;
                        float val = acc[i][w].thread_elements()[v];
                        db_out[((token + t) * H + h) * N + col] = val;
                        dot += val * float(B[ulong(t) * N + col]);
                    }
            }
            dot += simd_shuffle_xor(dot, 1);
            dot += simd_shuffle_xor(dot, 8);
            if (c == 0 && t < Q) {
                neg_out[(index * Q + t) * tiles_n + (n / W)] = dot;
            }
        }
    }
    """,
)


def _ssd_bc_grad_dispatch(x, b, c, dt, cs, states, ds, dy, *, trap: bool, mimo_rank: int = 1):
    batch, heads, chunks, q = cs.shape
    length, p, n = x.shape[1], x.shape[-1], b.shape[-1]
    w = 32 if n >= 32 else 16 if n >= 16 else 8
    fast = length % q == 0 and q % 16 == 0 and p % 8 == n % 8 == 0 and n % w == 0
    tiles = (n + w - 1) // w
    nb = q // 16
    template = [
        ("H", heads),
        ("P", p),
        ("N", n),
        ("Q", q),
        ("CHUNKS", chunks),
        ("FULL", length % q == 0),
        ("TRAP", trap),
        ("MIMO_R", int(mimo_rank)),
        ("W", w),
        ("FAST", fast),
    ]
    out_shape = (batch, length, heads, n)
    part_shape = (*cs.shape, tiles)
    return _SSD_BC_GRAD(
        inputs=[x, b, c, dt, cs, states, ds, dy],
        template=template,
        grid=(32 * tiles, nb, batch * heads * chunks),
        threadgroup=(32, nb, 1),
        output_shapes=[out_shape, out_shape, part_shape, part_shape],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
    )


def _ssd_dispatch(x, bc, dt, cs, *, back=False, mode=None, extra=(), mimo_rank: int = 1):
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
        template.append(("MIMO_R", int(mimo_rank)))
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


def _make_ssd_fn(mimo_rank: int):
    r_rank = int(mimo_rank)

    @mx.custom_function
    def _ssd_r(x, b, c, dt, cs, skip):
        chunks = _ssd_dispatch(x, b, dt, cs)[0]
        states = linear_recurrence(mx.exp(cs[..., -1])[..., None, None], chunks, axis=2)
        y, _ = _ssd_dispatch(x, b, dt, cs, mode=0, extra=(c, skip, states, x), mimo_rank=r_rank)
        return y, states

    @_ssd_r.vjp
    def _ssd_r_vjp(primals, cotangents, output):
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
        dx, scalar = _ssd_dispatch(x, b, dt, cs, mode=1, extra=(c, skip, ds, dy), mimo_rank=r_rank)
        if q <= 64 and q % 16 == 0 and b.shape[-1] <= 32:
            dc, db, positive, negative = _ssd_bc_grad_dispatch(
                x, b, c, dt, cs, states, ds, dy, trap=(skip.ndim == 3), mimo_rank=r_rank
            )
        else:
            dc, positive = _ssd_dispatch(x, b, dt, cs, mode=2, extra=(c, skip, states, dy), mimo_rank=r_rank)
            db, negative = _ssd_dispatch(x, b, dt, cs, mode=3, extra=(c, skip, ds, dy), mimo_rank=r_rank)
        dcs = positive.sum(-1) - negative.sum(-1)
        dcs = dcs + mx.where(mx.arange(q) == q-1, boundary.sum(-1, keepdims=True), 0.0)
        ddt = scalar[..., 0].sum(-1).reshape(batch, heads, -1)[:, :, :x.shape[1]]
        if skip.ndim == 3:
            dskip = scalar[..., 1].sum(-1).reshape(batch, heads, -1)[:, :, :x.shape[1]].transpose(0, 2, 1)
        else:
            dskip = scalar[..., 1].sum(axis=(0, 2, 3, 4))
        return (dx, db.sum(2).astype(b.dtype), dc.sum(2).astype(c.dtype),
                ddt.transpose(0, 2, 1), dcs, dskip)

    return _ssd_r


_SSD_BY_RANK: dict[int, object] = {1: _make_ssd_fn(1)}
_ssd = _SSD_BY_RANK[1]


def mamba3_ssd(x, b, c, dt, w_eff, a_log, diag_skip, chunk_size, *, return_state=False, mimo_rank: int = 1):
    """Chunked Mamba-3 trapezoidal SSD with strictly lower-triangular intra-chunk mask.

    ``dt`` controls the exponential decay ``cs = cumsum(-exp(a_log) * dt)``,
    ``w_eff`` weights off-diagonal state inputs ``gamma[s] + (1 - lam[s+1]) * dt[s+1]``,
    and ``diag_skip`` ``[B, L, H]`` supplies ``gamma[t] * <b[t], c[t]> + D`` directly
    in the output epilogue so row ``t`` never touches ``t + 1`` (exact BF16 causality).
    When ``mimo_rank > 1`` (power of 2 dividing ``chunk_size``), the intra-chunk mask
    excludes all same-token slots ``lo >= (hi & ~(mimo_rank - 1))``.
    """
    batch, length, heads, p = x.shape
    r_rank = int(mimo_rank)
    if (b.shape != c.shape or b.shape[:2] != (batch, length) or b.ndim != 3
            or dt.shape != x.shape[:3] or w_eff.shape != x.shape[:3]
            or diag_skip.shape != x.shape[:3] or a_log.shape != (heads,)
            or chunk_size < 1 or r_rank < 1 or (r_rank & (r_rank - 1)) != 0):
        raise ValueError("Incompatible Mamba-3 SSD inputs")
    if not length:
        state = mx.zeros((batch, heads, p, b.shape[-1])) if return_state else None
        return x, state
    q = min(chunk_size, length)
    if r_rank > 1 and q % r_rank != 0:
        raise ValueError(f"mimo_rank ({r_rank}) must divide effective chunk size ({q})")
    dt_f = dt.astype(mx.float32)
    cs = _chunk_log_decay(dt_f, a_log, chunk_size)
    fn = _SSD_BY_RANK.get(r_rank)
    if fn is None:
        fn = _make_ssd_fn(r_rank)
        _SSD_BY_RANK[r_rank] = fn
    y, states = fn(x, b, c, w_eff.astype(mx.float32), cs, diag_skip.astype(mx.float32))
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


# ---------------------------------------------------------------------------
# Fused M=1 rolling byte n-gram hash + embedding lookup kernels (inference)
# ---------------------------------------------------------------------------

_NGRAM_HEADER = r"""
inline ulong mod_mersenne31(ulong x) {
    x = (x & 0x7fffffffULL) + (x >> 31);
    x = (x & 0x7fffffffULL) + (x >> 31);
    return (x >= 0x7fffffffULL) ? (x - 0x7fffffffULL) : x;
}
"""

_NGRAM_EMBED_SUM_M1 = mx.fast.metal_kernel(
    name="bitloom_ngram_embed_sum_m1",
    input_names=["tok", "hist", "table", "sizes"],
    output_names=["out"],
    header=_NGRAM_HEADER,
    source=r"""
    uint d = thread_position_in_grid.x;
    uint b = thread_position_in_grid.y;
    if (d >= D) return;
    ulong running = 0ULL;
    ulong power = 1ULL;
    bool all_real = true;
    uint slot = 0;
    T acc = T(0);
    for (uint lag = 0; lag < M; ++lag) {
        int v = (lag == 0) ? tok[b] : ((lag <= H) ? hist[b * H + (H - lag)] : -1);
        bool ok = v >= 0;
        all_real = all_real && ok;
        if (ok) {
            running = mod_mersenne31(running + ulong(uint(v)) * power);
        }
        power = mod_mersenne31(power * 1000003ULL);
        if (slot < S && (lag + 1) == uint(sizes[slot])) {
            if (all_real) {
                ulong idx = ulong(slot) * ulong(V) + (running % ulong(V));
                acc = acc + table[idx * ulong(D) + ulong(d)];
            }
            ++slot;
        }
    }
    out[b * D + d] = acc;
    """,
)

_CORE_ENGRAM_MEM_M1 = mx.fast.metal_kernel(
    name="bitloom_core_engram_mem_m1",
    input_names=["tok", "hist", "table", "sizes", "prev_sum"],
    output_names=["out_sum"],
    header=_NGRAM_HEADER,
    source=r"""
    uint idx_out = thread_position_in_grid.x;
    uint b = thread_position_in_grid.y;
    constexpr uint MEM_DIM = S * D;
    if (idx_out >= MEM_DIM) return;
    uint target_slot = idx_out / D;
    uint d = idx_out % D;
    uint target_size = uint(sizes[target_slot]);
    ulong running = 0ULL;
    ulong power = 1ULL;
    bool all_real = true;
    float val = 0.0f;
    for (uint lag = 0; lag < M; ++lag) {
        int v = (lag == 0) ? tok[b] : ((lag <= H) ? hist[b * H + (H - lag)] : -1);
        bool ok = v >= 0;
        all_real = all_real && ok;
        if (ok) {
            running = mod_mersenne31(running + ulong(uint(v)) * power);
        }
        power = mod_mersenne31(power * 1000003ULL);
        if ((lag + 1) == target_size) {
            if (all_real) {
                ulong row = ulong(target_slot) * ulong(V) + (running % ulong(V));
                val = float(table[row * ulong(D) + ulong(d)]);
            }
            break;
        }
    }
    uint out_pos = b * MEM_DIM + idx_out;
    out_sum[out_pos] = ADD_PREV ? (prev_sum[out_pos] + val) : val;
    """,
)


from functools import lru_cache


@lru_cache(maxsize=64)
def _sizes_array(sizes: tuple[int, ...]) -> mx.array:
    arr = mx.array(sizes, dtype=mx.int32)
    mx.eval(arr)
    return arr


def ngram_embed_sum_m1(
    tok: mx.array,
    hist: mx.array,
    table: mx.array,
    sizes: tuple[int, ...],
    *,
    max_size: int,
    vocab_size: int,
) -> mx.array:
    """Fused M=1 rolling byte n-gram hash + embedding sum -> ``[B, 1, D]``."""
    batch = int(tok.shape[0])
    hist_len = int(hist.shape[1])
    num_sizes = len(sizes)
    dim = int(table.shape[1])
    tg = min(256, max(32, ((dim + 31) // 32) * 32))
    grid_x = ((dim + tg - 1) // tg) * tg
    out = _NGRAM_EMBED_SUM_M1(
        inputs=[tok.reshape(-1).astype(mx.int32), hist.astype(mx.int32), table, _sizes_array(sizes)],
        template=[
            ("T", table.dtype),
            ("H", hist_len),
            ("S", num_sizes),
            ("M", max_size),
            ("V", vocab_size),
            ("D", dim),
        ],
        grid=(grid_x, batch, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(batch, 1, dim)],
        output_dtypes=[table.dtype],
    )[0]
    return out


def core_engram_step_mem_m1(
    tok: mx.array,
    hist: mx.array,
    table: mx.array,
    sizes: tuple[int, ...],
    prev_sum: mx.array | None,
    *,
    vocab_size: int,
) -> mx.array:
    """Fused M=1 rolling byte n-gram lookup + optional FP32 sum accumulation -> ``[B, 1, S*D]``."""
    batch = int(tok.shape[0])
    hist_len = int(hist.shape[1])
    num_sizes = len(sizes)
    head_dim = int(table.shape[1])
    mem_dim = num_sizes * head_dim
    tg = min(256, max(32, ((mem_dim + 31) // 32) * 32))
    grid_x = ((mem_dim + tg - 1) // tg) * tg
    add_prev = prev_sum is not None
    dummy_prev = (
        prev_sum.astype(mx.float32)
        if prev_sum is not None
        else mx.zeros((batch, 1, mem_dim), dtype=mx.float32)
    )
    out = _CORE_ENGRAM_MEM_M1(
        inputs=[tok.reshape(-1).astype(mx.int32), hist.astype(mx.int32), table, _sizes_array(sizes), dummy_prev],
        template=[
            ("T", table.dtype),
            ("H", hist_len),
            ("S", num_sizes),
            ("M", max(sizes)),
            ("V", vocab_size),
            ("D", head_dim),
            ("ADD_PREV", add_prev),
        ],
        grid=(grid_x, batch, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(batch, 1, mem_dim)],
        output_dtypes=[mx.float32],
    )[0]
    return out


# ---------------------------------------------------------------------------
# Fused Mamba-3 training kernels:
#   1. mamba3_split_silu: single-pass proj -> (z, silu(x_raw), meta) + 1-pass VJP
#      (eliminates 7-way slice/slice_update copies of [B, L, proj_dim] in bwd).
#   2. mamba3_gated_rmsnorm: single-pass out_norm(y * silu(z)) + deterministic VJP
#      (eliminates [B, L, d_inner] intermediate buffers).
# ---------------------------------------------------------------------------

_MAMBA3_SPLIT_SILU_FWD = mx.fast.metal_kernel(
    name="mamba3_split_silu_fwd",
    input_names=["proj"],
    output_names=["z_out", "x_act", "meta_out"],
    source=r"""
    constexpr uint DIN = D_INNER;
    constexpr uint MD = META_DIM;
    constexpr uint PD = 2 * DIN + MD;
    uint col = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    if (col >= PD) return;
    T val = proj[ulong(row) * PD + col];
    if (col < DIN) {
        z_out[ulong(row) * DIN + col] = val;
    } else if (col < 2 * DIN) {
        float xf = float(val);
        float sig = 1.0f / (1.0f + exp(-xf));
        x_act[ulong(row) * DIN + (col - DIN)] = T(xf * sig);
    } else {
        meta_out[ulong(row) * MD + (col - 2 * DIN)] = val;
    }
    """,
)

_MAMBA3_SPLIT_SILU_BWD = mx.fast.metal_kernel(
    name="mamba3_split_silu_bwd",
    input_names=["proj", "dz", "dx_act", "dmeta"],
    output_names=["dproj"],
    source=r"""
    constexpr uint DIN = D_INNER;
    constexpr uint MD = META_DIM;
    constexpr uint PD = 2 * DIN + MD;
    uint col = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    if (col >= PD) return;
    ulong p_idx = ulong(row) * PD + col;
    if (col < DIN) {
        dproj[p_idx] = dz[ulong(row) * DIN + col];
    } else if (col < 2 * DIN) {
        uint c = col - DIN;
        float xf = float(proj[p_idx]);
        float sig = 1.0f / (1.0f + exp(-xf));
        float dsilu = sig * (1.0f + xf * (1.0f - sig));
        dproj[p_idx] = T(float(dx_act[ulong(row) * DIN + c]) * dsilu);
    } else {
        dproj[p_idx] = dmeta[ulong(row) * MD + (col - 2 * DIN)];
    }
    """,
)


def mamba3_split_silu(
    proj: mx.array, d_inner: int, meta_dim: int
) -> tuple[mx.array, mx.array, mx.array]:
    """Fused ``proj -> (z, silu(x_raw), meta)`` with single-pass Metal backward."""
    batch, seq_len, proj_dim = proj.shape
    rows = batch * seq_len
    tg = min(256, max(32, ((proj_dim + 31) // 32) * 32))
    grid_x = ((proj_dim + tg - 1) // tg) * tg
    dt = proj.dtype

    @mx.custom_function
    def _op(p_in: mx.array):
        z, xa, meta = _MAMBA3_SPLIT_SILU_FWD(
            inputs=[p_in],
            template=[("T", dt), ("D_INNER", d_inner), ("META_DIM", meta_dim)],
            grid=(grid_x, rows, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(batch, seq_len, d_inner), (batch, seq_len, d_inner), (batch, seq_len, meta_dim)],
            output_dtypes=[dt, dt, dt],
        )
        return z, xa, meta

    @_op.vjp
    def _op_vjp(p_in, cotangents, outputs):
        dz, dxa, dmeta = cotangents
        dz_c = dz.astype(dt) if dz is not None else mx.zeros((batch, seq_len, d_inner), dtype=dt)
        dxa_c = dxa.astype(dt) if dxa is not None else mx.zeros((batch, seq_len, d_inner), dtype=dt)
        dm_c = dmeta.astype(dt) if dmeta is not None else mx.zeros((batch, seq_len, meta_dim), dtype=dt)
        dproj = _MAMBA3_SPLIT_SILU_BWD(
            inputs=[p_in, dz_c, dxa_c, dm_c],
            template=[("T", dt), ("D_INNER", d_inner), ("META_DIM", meta_dim)],
            grid=(grid_x, rows, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[p_in.shape],
            output_dtypes=[dt],
        )[0]
        return dproj

    return _op(proj)


_MAMBA3_GATED_RMSNORM_FWD = mx.fast.metal_kernel(
    name="mamba3_gated_rmsnorm_fwd",
    input_names=["y_in", "z_in", "weight", "eps_arr"],
    output_names=["out", "inv_rms_out"],
    source=r"""
    constexpr uint G = GROUP_SIZE;
    constexpr uint H = NUM_HEADS;
    constexpr uint K = (G + 31) / 32;
    uint lane = thread_index_in_simdgroup;
    uint idx = threadgroup_position_in_grid.x;
    uint w_off = (idx % H) * G;
    ulong base = ulong(idx) * G;
    float eps = float(eps_arr[0]);

    if constexpr (K <= 32) {
        float g_reg[K];
        float ss = 0.0f;
        for (uint k = 0; k < K; ++k) {
            uint d = k * 32 + lane;
            if (d < G) {
                float yf = float(y_in[base + d]);
                float zf = float(z_in[base + d]);
                float g = yf * (zf / (1.0f + exp(-zf)));
                g_reg[k] = g;
                ss += g * g;
            }
        }
        ss = simd_sum(ss);
        float inv_rms = rsqrt(ss / float(G) + eps);
        if (lane == 0) inv_rms_out[idx] = inv_rms;
        for (uint k = 0; k < K; ++k) {
            uint d = k * 32 + lane;
            if (d < G) {
                out[base + d] = T(g_reg[k] * inv_rms * float(weight[w_off + d]));
            }
        }
    } else {
        float ss = 0.0f;
        for (uint d = lane; d < G; d += 32) {
            float yf = float(y_in[base + d]);
            float zf = float(z_in[base + d]);
            float g = yf * (zf / (1.0f + exp(-zf)));
            ss += g * g;
        }
        ss = simd_sum(ss);
        float inv_rms = rsqrt(ss / float(G) + eps);
        if (lane == 0) inv_rms_out[idx] = inv_rms;
        for (uint d = lane; d < G; d += 32) {
            float yf = float(y_in[base + d]);
            float zf = float(z_in[base + d]);
            float g = yf * (zf / (1.0f + exp(-zf)));
            out[base + d] = T(g * inv_rms * float(weight[w_off + d]));
        }
    }
    """,
)

_MAMBA3_GATED_RMSNORM_BWD = mx.fast.metal_kernel(
    name="mamba3_gated_rmsnorm_bwd",
    input_names=["y_in", "z_in", "weight", "inv_rms_in", "dout"],
    output_names=["dy", "dz", "partial_dw"],
    source=r"""
    constexpr uint G = GROUP_SIZE;
    constexpr uint H = NUM_HEADS;
    constexpr uint K = (G + 31) / 32;
    constexpr uint R = ROWS;
    constexpr uint NG = NUM_GROUPS;
    uint lane = thread_index_in_simdgroup;
    uint rg = threadgroup_position_in_grid.x;
    uint h = threadgroup_position_in_grid.y;
    uint w_off = h * G;

    float dw_acc[K <= 32 ? K : 1];
    float w_reg[K <= 32 ? K : 1];
    if constexpr (K <= 32) {
        for (uint k = 0; k < K; ++k) {
            dw_acc[k] = 0.0f;
            uint d = k * 32 + lane;
            w_reg[k] = (d < G) ? float(weight[w_off + d]) : 0.0f;
        }
    }

    for (uint row = rg; row < R; row += NG) {
        ulong gidx = ulong(row) * H + h;
        ulong base = gidx * G;
        float inv_rms = float(inv_rms_in[gidx]);
        if constexpr (K <= 32) {
            float y_r[K], z_r[K], sig_r[K], g_r[K], u_r[K];
            float dot = 0.0f;
            for (uint k = 0; k < K; ++k) {
                uint d = k * 32 + lane;
                if (d < G) {
                    float yf = float(y_in[base + d]);
                    float zf = float(z_in[base + d]);
                    float df = float(dout[base + d]);
                    float sig = 1.0f / (1.0f + exp(-zf));
                    float g = yf * zf * sig;
                    float u = df * w_reg[k];
                    y_r[k] = yf;
                    z_r[k] = zf;
                    sig_r[k] = sig;
                    g_r[k] = g;
                    u_r[k] = u;
                    dot += u * g;
                    dw_acc[k] += df * g * inv_rms;
                }
            }
            dot = simd_sum(dot) * (inv_rms * inv_rms / float(G));
            for (uint k = 0; k < K; ++k) {
                uint d = k * 32 + lane;
                if (d < G) {
                    float dg = inv_rms * (u_r[k] - g_r[k] * dot);
                    float sz = z_r[k] * sig_r[k];
                    dy[base + d] = T(dg * sz);
                    dz[base + d] = T(dg * y_r[k] * sig_r[k] * (1.0f + z_r[k] * (1.0f - sig_r[k])));
                }
            }
        } else {
            float dot = 0.0f;
            for (uint d = lane; d < G; d += 32) {
                float yf = float(y_in[base + d]);
                float zf = float(z_in[base + d]);
                float df = float(dout[base + d]);
                float sig = 1.0f / (1.0f + exp(-zf));
                float g = yf * zf * sig;
                dot += (df * float(weight[w_off + d])) * g;
            }
            dot = simd_sum(dot) * (inv_rms * inv_rms / float(G));
            for (uint d = lane; d < G; d += 32) {
                float yf = float(y_in[base + d]);
                float zf = float(z_in[base + d]);
                float df = float(dout[base + d]);
                float sig = 1.0f / (1.0f + exp(-zf));
                float g = yf * zf * sig;
                float u = df * float(weight[w_off + d]);
                float dg = inv_rms * (u - g * dot);
                dy[base + d] = T(dg * zf * sig);
                dz[base + d] = T(dg * yf * sig * (1.0f + zf * (1.0f - sig)));
            }
        }
    }

    if constexpr (K <= 32) {
        ulong pw_base = (ulong(rg) * H + h) * G;
        for (uint k = 0; k < K; ++k) {
            uint d = k * 32 + lane;
            if (d < G) {
                partial_dw[pw_base + d] = dw_acc[k];
            }
        }
    }
    """,
)


def mamba3_gated_rmsnorm(
    y: mx.array,
    z: mx.array,
    weight: mx.array,
    *,
    group_size: int | None = None,
    eps: float = 1.1920928955078125e-07,
) -> mx.array:
    """Fused ``RMSNorm(y * silu(z), weight, eps)`` with single-pass deterministic Metal VJP.

    When ``group_size`` is set (e.g. ``head_dim=64``), computes independent
    per-head RMSNorm across each ``group_size`` slice while applying per-channel
    ``weight`` of length ``y.shape[-1]``.
    """
    dim = int(y.shape[-1])
    gsize = dim if group_size is None else int(group_size)
    if gsize <= 0 or dim % gsize != 0:
        raise ValueError(f"group_size ({gsize}) must evenly divide dim ({dim})")
    num_heads = dim // gsize
    rows = int(y.size // dim)
    dt = y.dtype
    eps_arr = mx.array([float(eps)], dtype=mx.float32)

    @mx.custom_function
    def _op(y_in: mx.array, z_in: mx.array, w_in: mx.array) -> tuple[mx.array, mx.array]:
        out, inv_rms = _MAMBA3_GATED_RMSNORM_FWD(
            inputs=[y_in, z_in, w_in, eps_arr],
            template=[("T", dt), ("GROUP_SIZE", gsize), ("NUM_HEADS", num_heads)],
            grid=(rows * num_heads * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[y_in.shape, (rows * num_heads,)],
            output_dtypes=[dt, mx.float32],
        )
        return out, inv_rms

    @_op.vjp
    def _op_vjp(primals, cotangents, outputs):
        y_in, z_in, w_in = primals
        dout = cotangents[0].astype(dt)
        inv_rms = outputs[1]
        num_groups = min(rows, 128 if num_heads > 1 else 256)
        dy, dz, partial_dw = _MAMBA3_GATED_RMSNORM_BWD(
            inputs=[y_in, z_in, w_in, inv_rms, dout],
            template=[
                ("T", dt),
                ("GROUP_SIZE", gsize),
                ("NUM_HEADS", num_heads),
                ("ROWS", rows),
                ("NUM_GROUPS", num_groups),
            ],
            grid=(num_groups * 32, num_heads, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[y_in.shape, z_in.shape, (num_groups, dim)],
            output_dtypes=[dt, dt, mx.float32],
        )
        if gsize <= 1024:
            dw = mx.sum(partial_dw, axis=0).astype(w_in.dtype)
        else:
            zf = z_in.astype(mx.float32)
            g = y_in.astype(mx.float32) * (zf * mx.sigmoid(zf))
            scale = inv_rms.reshape(*y_in.shape[:-1], num_heads, 1)
            dw = mx.sum(
                dout.astype(mx.float32).reshape(*y_in.shape[:-1], num_heads, gsize)
                * g.reshape(*y_in.shape[:-1], num_heads, gsize)
                * scale,
                axis=tuple(range(y_in.ndim - 1)),
            ).reshape(dim).astype(w_in.dtype)
        return dy, dz, dw

    out, _ = _op(y, z, weight)
    return out


# ---------------------------------------------------------------------------
# Fused training/prefill Byte N-Gram Engram kernels (#1 sum & #2 core concat):
#   Eliminates 8-lag int64 shift/concat/remainder ops AND the [S, B, L, D]
#   gathered intermediate tensor by computing rolling hashes once per (b, t) in
#   threadgroup memory and gathering/summing directly in one Metal pass.
# ---------------------------------------------------------------------------

_NGRAM_EMBED_SUM_SEQ_FWD = mx.fast.metal_kernel(
    name="bitloom_ngram_embed_sum_seq_fwd",
    input_names=["ids", "hist", "table", "sizes"],
    output_names=["out", "flat_idx"],
    header=_NGRAM_HEADER,
    source=r"""
    constexpr uint K = (D + 31) / 32;
    uint lane = thread_index_in_simdgroup;
    uint t = threadgroup_position_in_grid.x;
    uint b = threadgroup_position_in_grid.y;
    const int sentinel = int(S * V);

    T acc[K];
    for (uint k = 0; k < K; ++k) acc[k] = T(0);

    ulong running = 0ULL;
    ulong power = 1ULL;
    bool all_real = true;
    uint slot = 0;
    for (uint lag = 0; lag < M; ++lag) {
        int v;
        if (lag <= t) {
            v = ids[ulong(b) * L + (t - lag)];
        } else if (H > 0 && (lag - t) <= H) {
            v = hist[ulong(b) * H + (H - (lag - t))];
        } else {
            v = -1;
        }
        bool ok = v >= 0;
        all_real = all_real && ok;
        if (ok) {
            running = mod_mersenne31(running + ulong(uint(v)) * power);
        }
        power = mod_mersenne31(power * 1000003ULL);
        if (slot < S && (lag + 1) == uint(sizes[slot])) {
            int row = all_real ? int(slot * V + (uint(running) % V)) : sentinel;
            if (lane == 0) {
                flat_idx[(ulong(slot) * B + b) * L + t] = row;
            }
            if (all_real) {
                ulong row_base = ulong(row) * D;
                for (uint k = 0; k < K; ++k) {
                    uint d = k * 32 + lane;
                    if (d < D) {
                        acc[k] = acc[k] + table[row_base + d];
                    }
                }
            }
            ++slot;
        }
    }
    ulong out_base = (ulong(b) * L + t) * D;
    for (uint k = 0; k < K; ++k) {
        uint d = k * 32 + lane;
        if (d < D) {
            out[out_base + d] = acc[k];
        }
    }
    """,
)

_CORE_ENGRAM_MEM_SEQ_FWD = mx.fast.metal_kernel(
    name="bitloom_core_engram_mem_seq_fwd",
    input_names=["ids", "hist", "table", "sizes"],
    output_names=["out_mem", "flat_idx"],
    header=_NGRAM_HEADER,
    source=r"""
    constexpr uint K = (D + 31) / 32;
    constexpr uint MEM_DIM = S * D;
    uint lane = thread_index_in_simdgroup;
    uint t = threadgroup_position_in_grid.x;
    uint b = threadgroup_position_in_grid.y;
    const int sentinel = int(S * V);
    ulong out_base = (ulong(b) * L + t) * MEM_DIM;

    ulong running = 0ULL;
    ulong power = 1ULL;
    bool all_real = true;
    uint slot = 0;
    for (uint lag = 0; lag < M; ++lag) {
        int v;
        if (lag <= t) {
            v = ids[ulong(b) * L + (t - lag)];
        } else if (H > 0 && (lag - t) <= H) {
            v = hist[ulong(b) * H + (H - (lag - t))];
        } else {
            v = -1;
        }
        bool ok = v >= 0;
        all_real = all_real && ok;
        if (ok) {
            running = mod_mersenne31(running + ulong(uint(v)) * power);
        }
        power = mod_mersenne31(power * 1000003ULL);
        if (slot < S && (lag + 1) == uint(sizes[slot])) {
            int row = all_real ? int(slot * V + (uint(running) % V)) : sentinel;
            if (lane == 0) {
                flat_idx[(ulong(slot) * B + b) * L + t] = row;
            }
            ulong dst_base = out_base + ulong(slot) * D;
            ulong row_base = ulong(row) * D;
            for (uint k = 0; k < K; ++k) {
                uint d = k * 32 + lane;
                if (d < D) {
                    out_mem[dst_base + d] = all_real ? float(table[row_base + d]) : 0.0f;
                }
            }
            ++slot;
        }
    }
    """,
)


def ngram_embed_sum(
    input_ids: mx.array,
    table: mx.array,
    sizes: tuple[int, ...],
    *,
    max_size: int,
    vocab_size: int,
    history: mx.array | None = None,
    attention_mask: mx.array | None = None,
) -> mx.array:
    """Fused Metal rolling byte n-gram hash + embedding sum -> ``[B, L, D]`` with VJP."""
    batch, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    num_sizes = len(sizes)
    dim = int(table.shape[1])
    ids = input_ids.astype(mx.int32)
    if attention_mask is not None:
        ids = mx.where(attention_mask.astype(mx.bool_), ids, mx.full(ids.shape, -1, dtype=mx.int32))
    ids = mx.stop_gradient(mx.contiguous(ids))
    if history is not None and int(history.shape[1]) > 0:
        hist_len = int(history.shape[1])
        hist_in = mx.stop_gradient(mx.contiguous(history.astype(mx.int32)))
    else:
        hist_len = 0
        hist_in = mx.zeros((1,), dtype=mx.int32)
    sizes_arr = _sizes_array(sizes)
    dt = table.dtype

    @mx.custom_function
    def _op(w_in: mx.array) -> tuple[mx.array, mx.array]:
        out, flat_idx = _NGRAM_EMBED_SUM_SEQ_FWD(
            inputs=[ids, hist_in, w_in, sizes_arr],
            template=[
                ("T", dt),
                ("B", batch),
                ("L", seq_len),
                ("H", hist_len),
                ("S", num_sizes),
                ("M", max_size),
                ("V", vocab_size),
                ("D", dim),
            ],
            grid=(seq_len * 32, batch, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(batch, seq_len, dim), (num_sizes, batch, seq_len)],
            output_dtypes=[dt, mx.int32],
        )
        return out, flat_idx

    @_op.vjp
    def _op_vjp(w_in, cotangents, outputs):
        dout = cotangents[0].astype(dt)
        flat_idx = outputs[1]
        grad_b = mx.broadcast_to(dout[None, ...], (num_sizes, batch, seq_len, dim))
        dtable = mx.zeros((num_sizes * vocab_size + 1, dim), dtype=dt).at[flat_idx].add(grad_b)[:-1]
        return dtable

    out, _ = _op(table)
    return out


def core_engram_byte_memory(
    input_ids: mx.array,
    table: mx.array,
    sizes: tuple[int, ...],
    *,
    vocab_size: int,
    history: mx.array | None = None,
    attention_mask: mx.array | None = None,
) -> mx.array:
    """Fused Metal rolling byte n-gram hash + concatenated FP32 lookup -> ``[B, L, S*D]`` with VJP."""
    batch, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    num_sizes = len(sizes)
    head_dim = int(table.shape[1])
    mem_dim = num_sizes * head_dim
    ids = input_ids.astype(mx.int32)
    if attention_mask is not None:
        ids = mx.where(attention_mask.astype(mx.bool_), ids, mx.full(ids.shape, -1, dtype=mx.int32))
    ids = mx.stop_gradient(mx.contiguous(ids))
    if history is not None and int(history.shape[1]) > 0:
        hist_len = int(history.shape[1])
        hist_in = mx.stop_gradient(mx.contiguous(history.astype(mx.int32)))
    else:
        hist_len = 0
        hist_in = mx.zeros((1,), dtype=mx.int32)
    sizes_arr = _sizes_array(sizes)
    dt = table.dtype

    @mx.custom_function
    def _op(w_in: mx.array) -> tuple[mx.array, mx.array]:
        out_mem, flat_idx = _CORE_ENGRAM_MEM_SEQ_FWD(
            inputs=[ids, hist_in, w_in, sizes_arr],
            template=[
                ("T", dt),
                ("B", batch),
                ("L", seq_len),
                ("H", hist_len),
                ("S", num_sizes),
                ("M", max(sizes)),
                ("V", vocab_size),
                ("D", head_dim),
            ],
            grid=(seq_len * 32, batch, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(batch, seq_len, mem_dim), (num_sizes, batch, seq_len)],
            output_dtypes=[mx.float32, mx.int32],
        )
        return out_mem, flat_idx

    @_op.vjp
    def _op_vjp(w_in, cotangents, outputs):
        dout = cotangents[0]
        flat_idx = outputs[1]
        grad_c = dout.reshape(batch, seq_len, num_sizes, head_dim).transpose(2, 0, 1, 3).astype(dt)
        dtable = mx.zeros((num_sizes * vocab_size + 1, head_dim), dtype=dt).at[flat_idx].add(grad_c)[:-1]
        return dtable

    out_mem, _ = _op(table)
    return out_mem


# ---------------------------------------------------------------------------
# Fused Metal Mamba-3 pre-SSD preparation kernels:
#   Stage A (mamba3_meta_prep): meta -> (b_f, c_f, dt, gamma, boa, diag_skip, phi)
#     Replaces ~18 separate full-L ops (2x RMSNorm, softplus, sigmoid, mask,
#     bc_dot, diag_skip, mean(dt)*theta) with 1 SIMD-group register pass +
#     deterministic 2-stage backward reduction.
#   Stage B (mamba3_rope_weff): (b_f, c_f, phase, gamma, boa) -> (b_tilde, c_tilde, w_eff)
#     Fuses shared cos/sin split-half complex rotation and shifted trapezoidal
#     w_eff = gamma + shift(boa) into 1 pass (eliminates concat/zeros/slice copies).
# ---------------------------------------------------------------------------

_MAMBA3_META_PREP_FWD = mx.fast.metal_kernel(
    name="mamba3_meta_prep_fwd",
    input_names=["meta", "b_w", "c_w", "b_bias", "c_bias", "dt_bias", "lam_bias", "d_param", "mask", "eps_arr"],
    output_names=["b_f_out", "c_f_out", "dt_out", "gamma_out", "boa_out", "diag_out", "phi_out", "inv_b_out", "inv_c_out"],
    source=r"""
    constexpr uint N = D_STATE;
    constexpr uint H = NUM_HEADS;
    constexpr uint HALF = N / 2;
    constexpr uint MD = 2 * N + 2 * H + HALF;
    constexpr uint KN = (N + 31) / 32;
    constexpr uint KH = (H + 31) / 32;
    constexpr uint KT = (HALF + 31) / 32;
    uint lane = thread_index_in_simdgroup;
    uint row = threadgroup_position_in_grid.x;
    float eps = float(eps_arr[0]);
    bool valid = HAS_MASK ? (mask[row] != 0) : true;

    ulong m_base = ulong(row) * MD;
    ulong n_base = ulong(row) * N;
    ulong h_base = ulong(row) * H;
    ulong t_base = ulong(row) * HALF;

    float b_raw[KN], c_raw[KN];
    float b_sq = 0.0f, c_sq = 0.0f;
    for (uint k = 0; k < KN; ++k) {
        uint i = k * 32 + lane;
        if (i < N) {
            float bv = float(meta[m_base + i]);
            float cv = float(meta[m_base + N + i]);
            b_raw[k] = bv;
            c_raw[k] = cv;
            b_sq += bv * bv;
            c_sq += cv * cv;
        }
    }
    float inv_b = rsqrt(simd_sum(b_sq) / float(N) + eps);
    float inv_c = rsqrt(simd_sum(c_sq) / float(N) + eps);
    if (lane == 0) {
        inv_b_out[row] = inv_b;
        inv_c_out[row] = inv_c;
    }

    float bc_dot = 0.0f;
    for (uint k = 0; k < KN; ++k) {
        uint i = k * 32 + lane;
        if (i < N) {
            float bf = b_raw[k] * inv_b * float(b_w[i]) + float(b_bias[i]);
            float cf = c_raw[k] * inv_c * float(c_w[i]) + float(c_bias[i]);
            b_f_out[n_base + i] = bf;
            c_f_out[n_base + i] = cf;
            bc_dot += bf * cf;
        }
    }
    bc_dot = simd_sum(bc_dot);

    float dt_sum = 0.0f;
    for (uint k = 0; k < KH; ++k) {
        uint h = k * 32 + lane;
        if (h < H) {
            float dt_pre = float(meta[m_base + 2 * N + h]) + float(dt_bias[h]);
            float dt_v = valid ? ((dt_pre > 20.0f) ? dt_pre : log(1.0f + exp(dt_pre))) : 0.0f;
            float lam_pre = float(meta[m_base + 2 * N + H + h]) + float(lam_bias[h]);
            float lam_v = 1.0f / (1.0f + exp(-lam_pre));
            float gam_v = lam_v * dt_v;
            float boa_v = (1.0f - lam_v) * dt_v;
            dt_out[h_base + h] = dt_v;
            gamma_out[h_base + h] = gam_v;
            boa_out[h_base + h] = boa_v;
            diag_out[h_base + h] = gam_v * bc_dot + float(d_param[h]);
            dt_sum += dt_v;
        }
    }
    float dt_mean = simd_sum(dt_sum) / float(H);

    for (uint k = 0; k < KT; ++k) {
        uint j = k * 32 + lane;
        if (j < HALF) {
            phi_out[t_base + j] = dt_mean * float(meta[m_base + 2 * N + 2 * H + j]);
        }
    }
    """,
)

_MAMBA3_META_PREP_BWD = mx.fast.metal_kernel(
    name="mamba3_meta_prep_bwd",
    input_names=[
        "meta", "b_w", "c_w", "b_bias", "c_bias", "dt_bias", "lam_bias",
        "mask", "inv_b_in", "inv_c_in",
        "db_f_in", "dc_f_in", "ddt_in", "dgamma_in", "dboa_in", "ddiag_in", "dphi_in",
    ],
    output_names=["dmeta", "partial_params"],
    source=r"""
    constexpr uint N = D_STATE;
    constexpr uint H = NUM_HEADS;
    constexpr uint HALF = N / 2;
    constexpr uint MD = 2 * N + 2 * H + HALF;
    constexpr uint PD = 4 * N + 3 * H;
    constexpr uint KN = (N + 31) / 32;
    constexpr uint KH = (H + 31) / 32;
    constexpr uint KT = (HALF + 31) / 32;
    constexpr uint R = ROWS;
    constexpr uint NG = NUM_GROUPS;
    uint lane = thread_index_in_simdgroup;
    uint rg = threadgroup_position_in_grid.x;

    float bw_r[KN], cw_r[KN], bb_r[KN], cb_r[KN];
    float dbw_acc[KN], dcw_acc[KN], dbb_acc[KN], dcb_acc[KN];
    for (uint k = 0; k < KN; ++k) {
        uint i = k * 32 + lane;
        bw_r[k] = (i < N) ? float(b_w[i]) : 0.0f;
        cw_r[k] = (i < N) ? float(c_w[i]) : 0.0f;
        bb_r[k] = (i < N) ? float(b_bias[i]) : 0.0f;
        cb_r[k] = (i < N) ? float(c_bias[i]) : 0.0f;
        dbw_acc[k] = 0.0f;
        dcw_acc[k] = 0.0f;
        dbb_acc[k] = 0.0f;
        dcb_acc[k] = 0.0f;
    }
    float dtb_r[KH], lamb_r[KH];
    float ddtb_acc[KH], dlamb_acc[KH], dD_acc[KH];
    for (uint k = 0; k < KH; ++k) {
        uint h = k * 32 + lane;
        dtb_r[k] = (h < H) ? float(dt_bias[h]) : 0.0f;
        lamb_r[k] = (h < H) ? float(lam_bias[h]) : 0.0f;
        ddtb_acc[k] = 0.0f;
        dlamb_acc[k] = 0.0f;
        dD_acc[k] = 0.0f;
    }

    for (uint row = rg; row < R; row += NG) {
        bool valid = HAS_MASK ? (mask[row] != 0) : true;
        ulong m_base = ulong(row) * MD;
        ulong n_base = ulong(row) * N;
        ulong h_base = ulong(row) * H;
        ulong t_base = ulong(row) * HALF;

        float inv_b = float(inv_b_in[row]);
        float inv_c = float(inv_c_in[row]);
        float b_raw[KN], c_raw[KN], bf_r[KN], cf_r[KN];
        float bc_dot = 0.0f;
        for (uint k = 0; k < KN; ++k) {
            uint i = k * 32 + lane;
            if (i < N) {
                float bv = float(meta[m_base + i]);
                float cv = float(meta[m_base + N + i]);
                float bf = bv * inv_b * bw_r[k] + bb_r[k];
                float cf = cv * inv_c * cw_r[k] + cb_r[k];
                b_raw[k] = bv;
                c_raw[k] = cv;
                bf_r[k] = bf;
                cf_r[k] = cf;
                bc_dot += bf * cf;
            }
        }
        bc_dot = simd_sum(bc_dot);

        float dt_pre_r[KH], dt_r[KH], lam_r[KH], ddiag_r[KH];
        float dt_sum = 0.0f;
        float dbc_dot = 0.0f;
        for (uint k = 0; k < KH; ++k) {
            uint h = k * 32 + lane;
            if (h < H) {
                float dtp = float(meta[m_base + 2 * N + h]) + dtb_r[k];
                float dtv = valid ? ((dtp > 20.0f) ? dtp : log(1.0f + exp(dtp))) : 0.0f;
                float lamp = float(meta[m_base + 2 * N + H + h]) + lamb_r[k];
                float lamv = 1.0f / (1.0f + exp(-lamp));
                float dd = float(ddiag_in[h_base + h]);
                dt_pre_r[k] = dtp;
                dt_r[k] = dtv;
                lam_r[k] = lamv;
                ddiag_r[k] = dd;
                dt_sum += dtv;
                dbc_dot += dd * (lamv * dtv);
                dD_acc[k] += dd;
            }
        }
        float dt_mean = simd_sum(dt_sum) / float(H);
        dbc_dot = simd_sum(dbc_dot);

        // phi backward -> d_theta_raw + ddt_mean
        float ddt_mean = 0.0f;
        for (uint k = 0; k < KT; ++k) {
            uint j = k * 32 + lane;
            if (j < HALF) {
                float th = float(meta[m_base + 2 * N + 2 * H + j]);
                float dph = float(dphi_in[t_base + j]);
                dmeta[m_base + 2 * N + 2 * H + j] = T(dph * dt_mean);
                ddt_mean += dph * th;
            }
        }
        ddt_mean = simd_sum(ddt_mean) / float(H);

        // B & C RMSNorm + bias backward
        float u_b[KN], u_c[KN];
        float dot_b = 0.0f, dot_c = 0.0f;
        for (uint k = 0; k < KN; ++k) {
            uint i = k * 32 + lane;
            if (i < N) {
                float dbf = float(db_f_in[n_base + i]) + dbc_dot * cf_r[k];
                float dcf = float(dc_f_in[n_base + i]) + dbc_dot * bf_r[k];
                dbb_acc[k] += dbf;
                dcb_acc[k] += dcf;
                dbw_acc[k] += dbf * (b_raw[k] * inv_b);
                dcw_acc[k] += dcf * (c_raw[k] * inv_c);
                float ub = dbf * bw_r[k];
                float uc = dcf * cw_r[k];
                u_b[k] = ub;
                u_c[k] = uc;
                dot_b += ub * b_raw[k];
                dot_c += uc * c_raw[k];
            }
        }
        dot_b = simd_sum(dot_b) * (inv_b * inv_b / float(N));
        dot_c = simd_sum(dot_c) * (inv_c * inv_c / float(N));
        for (uint k = 0; k < KN; ++k) {
            uint i = k * 32 + lane;
            if (i < N) {
                dmeta[m_base + i] = T(inv_b * (u_b[k] - b_raw[k] * dot_b));
                dmeta[m_base + N + i] = T(inv_c * (u_c[k] - c_raw[k] * dot_c));
            }
        }

        // dt & lam backward
        for (uint k = 0; k < KH; ++k) {
            uint h = k * 32 + lane;
            if (h < H) {
                float dgam = float(dgamma_in[h_base + h]) + ddiag_r[k] * bc_dot;
                float dboa = float(dboa_in[h_base + h]);
                float ddt_t = float(ddt_in[h_base + h]) + dgam * lam_r[k] + dboa * (1.0f - lam_r[k]) + ddt_mean;
                float sig_dt = 1.0f / (1.0f + exp(-dt_pre_r[k]));
                float d_dt_raw = valid ? (ddt_t * sig_dt) : 0.0f;
                float d_lam_raw = (dgam - dboa) * dt_r[k] * lam_r[k] * (1.0f - lam_r[k]);
                dmeta[m_base + 2 * N + h] = T(d_dt_raw);
                dmeta[m_base + 2 * N + H + h] = T(d_lam_raw);
                ddtb_acc[k] += d_dt_raw;
                dlamb_acc[k] += d_lam_raw;
            }
        }
    }

    ulong p_base = ulong(rg) * PD;
    for (uint k = 0; k < KN; ++k) {
        uint i = k * 32 + lane;
        if (i < N) {
            partial_params[p_base + i] = dbw_acc[k];
            partial_params[p_base + N + i] = dcw_acc[k];
            partial_params[p_base + 2 * N + i] = dbb_acc[k];
            partial_params[p_base + 3 * N + i] = dcb_acc[k];
        }
    }
    for (uint k = 0; k < KH; ++k) {
        uint h = k * 32 + lane;
        if (h < H) {
            partial_params[p_base + 4 * N + h] = ddtb_acc[k];
            partial_params[p_base + 4 * N + H + h] = dlamb_acc[k];
            partial_params[p_base + 4 * N + 2 * H + h] = dD_acc[k];
        }
    }
    """,
)

_MAMBA3_ROPE_WEFF_FWD = mx.fast.metal_kernel(
    name="mamba3_rope_weff_fwd",
    input_names=["b_f", "c_f", "phase", "gamma", "boa"],
    output_names=["b_tilde", "c_tilde", "w_eff"],
    source=r"""
    constexpr uint N = D_STATE;
    constexpr uint HALF = N / 2;
    constexpr uint H = NUM_HEADS;
    constexpr uint L = SEQ_LEN;
    uint lane = thread_index_in_simdgroup;
    uint t = threadgroup_position_in_grid.x;
    uint b = threadgroup_position_in_grid.y;
    ulong row = ulong(b) * L + t;
    ulong n_base = row * N;
    ulong t_base = row * HALF;
    ulong h_base = row * H;

    for (uint j = lane; j < HALF; j += 32) {
        float ph = float(phase[t_base + j]);
        float cs = cos(ph);
        float sn = sin(ph);
        float bre = float(b_f[n_base + j]);
        float bim = float(b_f[n_base + HALF + j]);
        float cre = float(c_f[n_base + j]);
        float cim = float(c_f[n_base + HALF + j]);
        b_tilde[n_base + j] = T(bre * cs + bim * sn);
        b_tilde[n_base + HALF + j] = T(-bre * sn + bim * cs);
        c_tilde[n_base + j] = T(cre * cs + cim * sn);
        c_tilde[n_base + HALF + j] = T(-cre * sn + cim * cs);
    }
    for (uint h = lane; h < H; h += 32) {
        float next_boa = (t + 1 < L) ? float(boa[(row + 1) * H + h]) : 0.0f;
        w_eff[h_base + h] = float(gamma[h_base + h]) + next_boa;
    }
    """,
)

_MAMBA3_ROPE_WEFF_BWD = mx.fast.metal_kernel(
    name="mamba3_rope_weff_bwd",
    input_names=["b_f", "c_f", "phase", "db_tilde", "dc_tilde", "dw_eff"],
    output_names=["db_f", "dc_f", "dphase", "dgamma", "dboa"],
    source=r"""
    constexpr uint N = D_STATE;
    constexpr uint HALF = N / 2;
    constexpr uint H = NUM_HEADS;
    constexpr uint L = SEQ_LEN;
    uint lane = thread_index_in_simdgroup;
    uint t = threadgroup_position_in_grid.x;
    uint b = threadgroup_position_in_grid.y;
    ulong row = ulong(b) * L + t;
    ulong n_base = row * N;
    ulong t_base = row * HALF;
    ulong h_base = row * H;

    for (uint j = lane; j < HALF; j += 32) {
        float ph = float(phase[t_base + j]);
        float cs = cos(ph);
        float sn = sin(ph);
        float bre = float(b_f[n_base + j]);
        float bim = float(b_f[n_base + HALF + j]);
        float cre = float(c_f[n_base + j]);
        float cim = float(c_f[n_base + HALF + j]);
        float dbr = float(db_tilde[n_base + j]);
        float dbi = float(db_tilde[n_base + HALF + j]);
        float dcr = float(dc_tilde[n_base + j]);
        float dci = float(dc_tilde[n_base + HALF + j]);
        db_f[n_base + j] = dbr * cs - dbi * sn;
        db_f[n_base + HALF + j] = dbr * sn + dbi * cs;
        dc_f[n_base + j] = dcr * cs - dci * sn;
        dc_f[n_base + HALF + j] = dcr * sn + dci * cs;
        dphase[t_base + j] =
            dbr * (-bre * sn + bim * cs) + dbi * (-bre * cs - bim * sn)
            + dcr * (-cre * sn + cim * cs) + dci * (-cre * cs - cim * sn);
    }
    for (uint h = lane; h < H; h += 32) {
        dgamma[h_base + h] = float(dw_eff[h_base + h]);
        dboa[h_base + h] = (t > 0) ? float(dw_eff[(row - 1) * H + h]) : 0.0f;
    }
    """,
)


def mamba3_pre_ssd_prep(
    meta: mx.array,
    b_w: mx.array,
    c_w: mx.array,
    b_bias: mx.array,
    c_bias: mx.array,
    dt_bias: mx.array,
    lam_bias: mx.array,
    d_param: mx.array,
    *,
    d_state: int,
    num_heads: int,
    out_dtype,
    attention_mask: mx.array | None = None,
    eps: float = 1.1920928955078125e-07,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Fused Mamba-3 pre-SSD prep: ``meta -> (b_tilde, c_tilde, dt, w_eff, diag_skip, phase)``."""
    batch, seq_len, _ = meta.shape
    rows = batch * seq_len
    half = d_state // 2
    dt_in = meta.dtype
    eps_arr = mx.array([float(eps)], dtype=mx.float32)
    has_mask = attention_mask is not None
    mask_in = (
        mx.stop_gradient(mx.contiguous(attention_mask.astype(mx.uint8).reshape(-1)))
        if has_mask
        else mx.zeros((1,), dtype=mx.uint8)
    )
    param_dim = 4 * d_state + 3 * num_heads

    @mx.custom_function
    def _meta_op(
        m_in: mx.array,
        bw_in: mx.array,
        cw_in: mx.array,
        bb_in: mx.array,
        cb_in: mx.array,
        dtb_in: mx.array,
        lamb_in: mx.array,
        d_in: mx.array,
    ):
        return _MAMBA3_META_PREP_FWD(
            inputs=[
                m_in,
                bw_in.astype(mx.float32),
                cw_in.astype(mx.float32),
                bb_in.astype(mx.float32),
                cb_in.astype(mx.float32),
                dtb_in.astype(mx.float32),
                lamb_in.astype(mx.float32),
                d_in.astype(mx.float32),
                mask_in,
                eps_arr,
            ],
            template=[
                ("T", dt_in),
                ("D_STATE", d_state),
                ("NUM_HEADS", num_heads),
                ("HAS_MASK", has_mask),
            ],
            grid=(rows * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[
                (batch, seq_len, d_state),
                (batch, seq_len, d_state),
                (batch, seq_len, num_heads),
                (batch, seq_len, num_heads),
                (batch, seq_len, num_heads),
                (batch, seq_len, num_heads),
                (batch, seq_len, half),
                (rows,),
                (rows,),
            ],
            output_dtypes=[mx.float32] * 9,
        )

    @_meta_op.vjp
    def _meta_op_vjp(primals, cotangents, outputs):
        m_in, bw_in, cw_in, bb_in, cb_in, dtb_in, lamb_in, d_in = primals
        inv_b, inv_c = outputs[7], outputs[8]
        def _c(idx, shape):
            g = cotangents[idx]
            return g.astype(mx.float32) if g is not None else mx.zeros(shape, dtype=mx.float32)

        db_f = _c(0, (batch, seq_len, d_state))
        dc_f = _c(1, (batch, seq_len, d_state))
        ddt = _c(2, (batch, seq_len, num_heads))
        dgam = _c(3, (batch, seq_len, num_heads))
        dboa = _c(4, (batch, seq_len, num_heads))
        ddiag = _c(5, (batch, seq_len, num_heads))
        dphi = _c(6, (batch, seq_len, half))
        num_groups = min(rows, 256)
        dmeta, partial_p = _MAMBA3_META_PREP_BWD(
            inputs=[
                m_in,
                bw_in.astype(mx.float32),
                cw_in.astype(mx.float32),
                bb_in.astype(mx.float32),
                cb_in.astype(mx.float32),
                dtb_in.astype(mx.float32),
                lamb_in.astype(mx.float32),
                mask_in,
                inv_b,
                inv_c,
                db_f,
                dc_f,
                ddt,
                dgam,
                dboa,
                ddiag,
                dphi,
            ],
            template=[
                ("T", dt_in),
                ("D_STATE", d_state),
                ("NUM_HEADS", num_heads),
                ("HAS_MASK", has_mask),
                ("ROWS", rows),
                ("NUM_GROUPS", num_groups),
            ],
            grid=(num_groups * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[m_in.shape, (num_groups, param_dim)],
            output_dtypes=[dt_in, mx.float32],
        )
        p_sum = mx.sum(partial_p, axis=0)
        n = d_state
        h = num_heads
        return (
            dmeta,
            p_sum[:n].astype(bw_in.dtype),
            p_sum[n : 2 * n].astype(cw_in.dtype),
            p_sum[2 * n : 3 * n].astype(bb_in.dtype),
            p_sum[3 * n : 4 * n].astype(cb_in.dtype),
            p_sum[4 * n : 4 * n + h].astype(dtb_in.dtype),
            p_sum[4 * n + h : 4 * n + 2 * h].astype(lamb_in.dtype),
            p_sum[4 * n + 2 * h : 4 * n + 3 * h].astype(d_in.dtype),
        )

    b_f, c_f, dt, gamma, boa, diag_skip, phi, _, _ = _meta_op(
        meta, b_w, c_w, b_bias, c_bias, dt_bias, lam_bias, d_param
    )
    phase = phi if seq_len <= 1 else mx.cumsum(phi, axis=1)

    @mx.custom_function
    def _rope_op(
        bf_in: mx.array,
        cf_in: mx.array,
        ph_in: mx.array,
        gam_in: mx.array,
        boa_in: mx.array,
    ):
        return _MAMBA3_ROPE_WEFF_FWD(
            inputs=[bf_in, cf_in, ph_in, gam_in, boa_in],
            template=[
                ("T", out_dtype),
                ("D_STATE", d_state),
                ("NUM_HEADS", num_heads),
                ("SEQ_LEN", seq_len),
            ],
            grid=(seq_len * 32, batch, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[
                (batch, seq_len, d_state),
                (batch, seq_len, d_state),
                (batch, seq_len, num_heads),
            ],
            output_dtypes=[out_dtype, out_dtype, mx.float32],
        )

    @_rope_op.vjp
    def _rope_op_vjp(primals, cotangents, _outputs):
        bf_in, cf_in, ph_in, _, _ = primals
        dbt = cotangents[0].astype(out_dtype) if cotangents[0] is not None else mx.zeros((batch, seq_len, d_state), dtype=out_dtype)
        dct = cotangents[1].astype(out_dtype) if cotangents[1] is not None else mx.zeros((batch, seq_len, d_state), dtype=out_dtype)
        dwe = cotangents[2].astype(mx.float32) if cotangents[2] is not None else mx.zeros((batch, seq_len, num_heads), dtype=mx.float32)
        return _MAMBA3_ROPE_WEFF_BWD(
            inputs=[bf_in, cf_in, ph_in, dbt, dct, dwe],
            template=[
                ("T", out_dtype),
                ("D_STATE", d_state),
                ("NUM_HEADS", num_heads),
                ("SEQ_LEN", seq_len),
            ],
            grid=(seq_len * 32, batch, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[
                (batch, seq_len, d_state),
                (batch, seq_len, d_state),
                (batch, seq_len, half),
                (batch, seq_len, num_heads),
                (batch, seq_len, num_heads),
            ],
            output_dtypes=[mx.float32] * 5,
        )

    b_tilde, c_tilde, w_eff = _rope_op(b_f, c_f, phase, gamma, boa)
    return b_tilde, c_tilde, dt, w_eff, diag_skip, phase


# ---------------------------------------------------------------------------
# Fused Metal MIMO Mamba-3 pre-SSD prep, x-expand, and post-combine gated norm
# ---------------------------------------------------------------------------

_MAMBA3_MIMO_META_PREP_FWD = mx.fast.metal_kernel(
    name="mamba3_mimo_meta_prep_fwd",
    input_names=["meta", "b_w", "c_w", "b_bias", "c_bias", "dt_bias", "lam_bias", "mask", "eps"],
    output_names=["b_f", "c_f", "dt", "gamma", "boa", "cb_self", "phi", "inv_b", "inv_c"],
    source=r"""
    constexpr uint N = D_STATE;
    constexpr uint R = MIMO_R;
    constexpr uint HALF = N / 2;
    constexpr uint H = NUM_HEADS;
    constexpr uint MD = 2 * R * N + 2 * H + HALF;
    constexpr uint KN = (N + 31) / 32;
    constexpr uint KH = (H + 31) / 32;
    constexpr uint KT = (HALF + 31) / 32;
    uint lane = thread_index_in_simdgroup;
    uint row = threadgroup_position_in_grid.x;
    bool valid = HAS_MASK ? (mask[row] != 0) : true;
    ulong m_base = ulong(row) * MD;
    ulong rn_base = ulong(row) * R * N;
    ulong h_base = ulong(row) * H;
    ulong t_base = ulong(row) * HALF;
    float eps_v = eps[0];

    float bw_r[KN], cw_r[KN], bb_r[KN], cb_r[KN];
    for (uint k = 0; k < KN; ++k) {
        uint i = k * 32 + lane;
        bw_r[k] = (i < N) ? float(b_w[i]) : 0.0f;
        cw_r[k] = (i < N) ? float(c_w[i]) : 0.0f;
        bb_r[k] = (i < N) ? float(b_bias[i]) : 0.0f;
        cb_r[k] = (i < N) ? float(c_bias[i]) : 0.0f;
    }

    float bf_s[R][KN], cf_s[R][KN];
    for (uint rk = 0; rk < R; ++rk) {
        float b_raw[KN], c_raw[KN];
        float b_ss = 0.0f, c_ss = 0.0f;
        for (uint k = 0; k < KN; ++k) {
            uint i = k * 32 + lane;
            if (i < N) {
                float bv = float(meta[m_base + rk * N + i]);
                float cv = float(meta[m_base + (R + rk) * N + i]);
                b_raw[k] = bv;
                c_raw[k] = cv;
                b_ss += bv * bv;
                c_ss += cv * cv;
            }
        }
        float ib = rsqrt(simd_sum(b_ss) / float(N) + eps_v);
        float ic = rsqrt(simd_sum(c_ss) / float(N) + eps_v);
        if (lane == 0) {
            inv_b[ulong(row) * R + rk] = ib;
            inv_c[ulong(row) * R + rk] = ic;
        }
        for (uint k = 0; k < KN; ++k) {
            uint i = k * 32 + lane;
            if (i < N) {
                float bf = b_raw[k] * ib * bw_r[k] + bb_r[k];
                float cf = c_raw[k] * ic * cw_r[k] + cb_r[k];
                bf_s[rk][k] = bf;
                cf_s[rk][k] = cf;
                b_f[rn_base + rk * N + i] = bf;
                c_f[rn_base + rk * N + i] = cf;
            }
        }
    }

    // Orthogonal RoPE preserves inner products: <R(-phi) b_j, R(-phi) c_k> == <b_j, c_k>.
    ulong cb_base = ulong(row) * R * R;
    for (uint rk = 0; rk < R; ++rk) {
        for (uint rj = 0; rj < R; ++rj) {
            float dot = 0.0f;
            for (uint k = 0; k < KN; ++k) {
                uint i = k * 32 + lane;
                if (i < N) dot += cf_s[rk][k] * bf_s[rj][k];
            }
            dot = simd_sum(dot);
            if (lane == 0) cb_self[cb_base + rk * R + rj] = dot;
        }
    }

    float dt_sum = 0.0f;
    for (uint k = 0; k < KH; ++k) {
        uint h = k * 32 + lane;
        if (h < H) {
            float dtp = float(meta[m_base + 2 * R * N + h]) + float(dt_bias[h]);
            float dtv = valid ? ((dtp > 20.0f) ? dtp : log(1.0f + exp(dtp))) : 0.0f;
            float lamp = float(meta[m_base + 2 * R * N + H + h]) + float(lam_bias[h]);
            float lamv = 1.0f / (1.0f + exp(-lamp));
            dt[h_base + h] = dtv;
            gamma[h_base + h] = lamv * dtv;
            boa[h_base + h] = (1.0f - lamv) * dtv;
            dt_sum += dtv;
        }
    }
    float dt_mean = simd_sum(dt_sum) / float(H);
    for (uint k = 0; k < KT; ++k) {
        uint j = k * 32 + lane;
        if (j < HALF) {
            phi[t_base + j] = dt_mean * float(meta[m_base + 2 * R * N + 2 * H + j]);
        }
    }
    """,
)

_MAMBA3_MIMO_META_PREP_BWD = mx.fast.metal_kernel(
    name="mamba3_mimo_meta_prep_bwd",
    input_names=[
        "meta", "b_w", "c_w", "b_bias", "c_bias", "dt_bias", "lam_bias",
        "mask", "inv_b_in", "inv_c_in",
        "db_f_in", "dc_f_in", "ddt_in", "dgamma_in", "dboa_in", "dcb_self_in", "dphi_in",
    ],
    output_names=["dmeta", "partial_params"],
    source=r"""
    constexpr uint N = D_STATE;
    constexpr uint R = MIMO_R;
    constexpr uint HALF = N / 2;
    constexpr uint H = NUM_HEADS;
    constexpr uint MD = 2 * R * N + 2 * H + HALF;
    constexpr uint PD = 4 * N + 2 * H;
    constexpr uint KN = (N + 31) / 32;
    constexpr uint KH = (H + 31) / 32;
    constexpr uint KT = (HALF + 31) / 32;
    constexpr uint TOT_ROWS = ROWS;
    constexpr uint NG = NUM_GROUPS;
    uint lane = thread_index_in_simdgroup;
    uint rg = threadgroup_position_in_grid.x;

    float bw_r[KN], cw_r[KN], bb_r[KN], cb_r[KN];
    float dbw_acc[KN], dcw_acc[KN], dbb_acc[KN], dcb_acc[KN];
    for (uint k = 0; k < KN; ++k) {
        uint i = k * 32 + lane;
        bw_r[k] = (i < N) ? float(b_w[i]) : 0.0f;
        cw_r[k] = (i < N) ? float(c_w[i]) : 0.0f;
        bb_r[k] = (i < N) ? float(b_bias[i]) : 0.0f;
        cb_r[k] = (i < N) ? float(c_bias[i]) : 0.0f;
        dbw_acc[k] = 0.0f;
        dcw_acc[k] = 0.0f;
        dbb_acc[k] = 0.0f;
        dcb_acc[k] = 0.0f;
    }
    float dtb_r[KH], lamb_r[KH], ddtb_acc[KH], dlamb_acc[KH];
    for (uint k = 0; k < KH; ++k) {
        uint h = k * 32 + lane;
        dtb_r[k] = (h < H) ? float(dt_bias[h]) : 0.0f;
        lamb_r[k] = (h < H) ? float(lam_bias[h]) : 0.0f;
        ddtb_acc[k] = 0.0f;
        dlamb_acc[k] = 0.0f;
    }

    for (uint row = rg; row < TOT_ROWS; row += NG) {
        bool valid = HAS_MASK ? (mask[row] != 0) : true;
        ulong m_base = ulong(row) * MD;
        ulong rn_base = ulong(row) * R * N;
        ulong h_base = ulong(row) * H;
        ulong t_base = ulong(row) * HALF;
        ulong cb_base = ulong(row) * R * R;

        float b_raw[R][KN], c_raw[R][KN], bf_s[R][KN], cf_s[R][KN];
        float ib_s[R], ic_s[R];
        for (uint rk = 0; rk < R; ++rk) {
            ib_s[rk] = float(inv_b_in[ulong(row) * R + rk]);
            ic_s[rk] = float(inv_c_in[ulong(row) * R + rk]);
            for (uint k = 0; k < KN; ++k) {
                uint i = k * 32 + lane;
                if (i < N) {
                    float bv = float(meta[m_base + rk * N + i]);
                    float cv = float(meta[m_base + (R + rk) * N + i]);
                    b_raw[rk][k] = bv;
                    c_raw[rk][k] = cv;
                    bf_s[rk][k] = bv * ib_s[rk] * bw_r[k] + bb_r[k];
                    cf_s[rk][k] = cv * ic_s[rk] * cw_r[k] + cb_r[k];
                }
            }
        }
        float dcb_s[R * R];
        for (uint idx = 0; idx < R * R; ++idx) dcb_s[idx] = float(dcb_self_in[cb_base + idx]);

        // B & C RMSNorm + bias + cb_self backward per rank slot
        for (uint rk = 0; rk < R; ++rk) {
            float u_b[KN], u_c[KN];
            float dot_b = 0.0f, dot_c = 0.0f;
            for (uint k = 0; k < KN; ++k) {
                uint i = k * 32 + lane;
                if (i < N) {
                    float dbf = float(db_f_in[rn_base + rk * N + i]);
                    float dcf = float(dc_f_in[rn_base + rk * N + i]);
                    for (uint r2 = 0; r2 < R; ++r2) {
                        dbf += dcb_s[r2 * R + rk] * cf_s[r2][k];
                        dcf += dcb_s[rk * R + r2] * bf_s[r2][k];
                    }
                    dbb_acc[k] += dbf;
                    dcb_acc[k] += dcf;
                    dbw_acc[k] += dbf * (b_raw[rk][k] * ib_s[rk]);
                    dcw_acc[k] += dcf * (c_raw[rk][k] * ic_s[rk]);
                    float ub = dbf * bw_r[k];
                    float uc = dcf * cw_r[k];
                    u_b[k] = ub;
                    u_c[k] = uc;
                    dot_b += ub * b_raw[rk][k];
                    dot_c += uc * c_raw[rk][k];
                }
            }
            dot_b = simd_sum(dot_b) * (ib_s[rk] * ib_s[rk] / float(N));
            dot_c = simd_sum(dot_c) * (ic_s[rk] * ic_s[rk] / float(N));
            for (uint k = 0; k < KN; ++k) {
                uint i = k * 32 + lane;
                if (i < N) {
                    dmeta[m_base + rk * N + i] = T(ib_s[rk] * (u_b[k] - b_raw[rk][k] * dot_b));
                    dmeta[m_base + (R + rk) * N + i] = T(ic_s[rk] * (u_c[k] - c_raw[rk][k] * dot_c));
                }
            }
        }

        // dt, lam, phi backward
        float dt_pre_r[KH], dt_r[KH], lam_r[KH];
        float dt_sum = 0.0f;
        for (uint k = 0; k < KH; ++k) {
            uint h = k * 32 + lane;
            if (h < H) {
                float dtp = float(meta[m_base + 2 * R * N + h]) + dtb_r[k];
                float dtv = valid ? ((dtp > 20.0f) ? dtp : log(1.0f + exp(dtp))) : 0.0f;
                float lamp = float(meta[m_base + 2 * R * N + H + h]) + lamb_r[k];
                dt_pre_r[k] = dtp;
                dt_r[k] = dtv;
                lam_r[k] = 1.0f / (1.0f + exp(-lamp));
                dt_sum += dtv;
            }
        }
        float dt_mean = simd_sum(dt_sum) / float(H);
        float ddt_mean = 0.0f;
        for (uint k = 0; k < KT; ++k) {
            uint j = k * 32 + lane;
            if (j < HALF) {
                float th = float(meta[m_base + 2 * R * N + 2 * H + j]);
                float dph = float(dphi_in[t_base + j]);
                dmeta[m_base + 2 * R * N + 2 * H + j] = T(dph * dt_mean);
                ddt_mean += dph * th;
            }
        }
        ddt_mean = simd_sum(ddt_mean) / float(H);
        for (uint k = 0; k < KH; ++k) {
            uint h = k * 32 + lane;
            if (h < H) {
                float dgam = float(dgamma_in[h_base + h]);
                float dboa = float(dboa_in[h_base + h]);
                float ddt_t = float(ddt_in[h_base + h]) + dgam * lam_r[k] + dboa * (1.0f - lam_r[k]) + ddt_mean;
                float sig_dt = 1.0f / (1.0f + exp(-dt_pre_r[k]));
                float d_dt_raw = valid ? (ddt_t * sig_dt) : 0.0f;
                float d_lam_raw = (dgam - dboa) * dt_r[k] * lam_r[k] * (1.0f - lam_r[k]);
                dmeta[m_base + 2 * R * N + h] = T(d_dt_raw);
                dmeta[m_base + 2 * R * N + H + h] = T(d_lam_raw);
                ddtb_acc[k] += d_dt_raw;
                dlamb_acc[k] += d_lam_raw;
            }
        }
    }

    ulong p_base = ulong(rg) * PD;
    for (uint k = 0; k < KN; ++k) {
        uint i = k * 32 + lane;
        if (i < N) {
            partial_params[p_base + i] = dbw_acc[k];
            partial_params[p_base + N + i] = dcw_acc[k];
            partial_params[p_base + 2 * N + i] = dbb_acc[k];
            partial_params[p_base + 3 * N + i] = dcb_acc[k];
        }
    }
    for (uint k = 0; k < KH; ++k) {
        uint h = k * 32 + lane;
        if (h < H) {
            partial_params[p_base + 4 * N + h] = ddtb_acc[k];
            partial_params[p_base + 4 * N + H + h] = dlamb_acc[k];
        }
    }
    """,
)

_MAMBA3_MIMO_ROPE_INTER_FWD = mx.fast.metal_kernel(
    name="mamba3_mimo_rope_inter_fwd",
    input_names=["b_f", "c_f", "phase", "dt", "gamma", "boa"],
    output_names=["b_inter", "c_inter", "dt_inter", "w_inter"],
    source=r"""
    constexpr uint N = D_STATE;
    constexpr uint R = MIMO_R;
    constexpr uint HALF = N / 2;
    constexpr uint H = NUM_HEADS;
    constexpr uint L = SEQ_LEN;
    uint lane = thread_index_in_simdgroup;
    uint t = threadgroup_position_in_grid.x;
    uint b = threadgroup_position_in_grid.y;
    ulong row = ulong(b) * L + t;
    ulong rn_base = row * R * N;
    ulong t_base = row * HALF;
    ulong h_base = row * H;

    for (uint j = lane; j < HALF; j += 32) {
        float ph = float(phase[t_base + j]);
        float cs = cos(ph);
        float sn = sin(ph);
        for (uint rk = 0; rk < R; ++rk) {
            ulong idx = rn_base + rk * N;
            float bre = float(b_f[idx + j]);
            float bim = float(b_f[idx + HALF + j]);
            float cre = float(c_f[idx + j]);
            float cim = float(c_f[idx + HALF + j]);
            b_inter[idx + j] = T(bre * cs + bim * sn);
            b_inter[idx + HALF + j] = T(-bre * sn + bim * cs);
            c_inter[idx + j] = T(cre * cs + cim * sn);
            c_inter[idx + HALF + j] = T(-cre * sn + cim * cs);
        }
    }
    for (uint h = lane; h < H; h += 32) {
        float dtv = float(dt[h_base + h]);
        float next_boa = (t + 1 < L) ? float(boa[(row + 1) * H + h]) : 0.0f;
        float we = float(gamma[h_base + h]) + next_boa;
        for (uint rk = 0; rk < R; ++rk) {
            ulong oidx = (row * R + rk) * H + h;
            dt_inter[oidx] = (rk == 0) ? dtv : 0.0f;
            w_inter[oidx] = we;
        }
    }
    """,
)

_MAMBA3_MIMO_ROPE_INTER_BWD = mx.fast.metal_kernel(
    name="mamba3_mimo_rope_inter_bwd",
    input_names=["b_f", "c_f", "phase", "db_inter", "dc_inter", "ddt_inter", "dw_inter"],
    output_names=["db_f", "dc_f", "dphase", "ddt", "dgamma", "dboa"],
    source=r"""
    constexpr uint N = D_STATE;
    constexpr uint R = MIMO_R;
    constexpr uint HALF = N / 2;
    constexpr uint H = NUM_HEADS;
    constexpr uint L = SEQ_LEN;
    uint lane = thread_index_in_simdgroup;
    uint t = threadgroup_position_in_grid.x;
    uint b = threadgroup_position_in_grid.y;
    ulong row = ulong(b) * L + t;
    ulong rn_base = row * R * N;
    ulong t_base = row * HALF;
    ulong h_base = row * H;

    for (uint j = lane; j < HALF; j += 32) {
        float ph = float(phase[t_base + j]);
        float cs = cos(ph);
        float sn = sin(ph);
        float dph = 0.0f;
        for (uint rk = 0; rk < R; ++rk) {
            ulong idx = rn_base + rk * N;
            float bre = float(b_f[idx + j]);
            float bim = float(b_f[idx + HALF + j]);
            float cre = float(c_f[idx + j]);
            float cim = float(c_f[idx + HALF + j]);
            float dbr = float(db_inter[idx + j]);
            float dbi = float(db_inter[idx + HALF + j]);
            float dcr = float(dc_inter[idx + j]);
            float dci = float(dc_inter[idx + HALF + j]);
            db_f[idx + j] = dbr * cs - dbi * sn;
            db_f[idx + HALF + j] = dbr * sn + dbi * cs;
            dc_f[idx + j] = dcr * cs - dci * sn;
            dc_f[idx + HALF + j] = dcr * sn + dci * cs;
            dph += dbr * (-bre * sn + bim * cs) + dbi * (-bre * cs - bim * sn)
                 + dcr * (-cre * sn + cim * cs) + dci * (-cre * cs - cim * sn);
        }
        dphase[t_base + j] = dph;
    }
    for (uint h = lane; h < H; h += 32) {
        ddt[h_base + h] = float(ddt_inter[(row * R) * H + h]);
        float dw_cur = 0.0f;
        float dw_prev = 0.0f;
        for (uint rk = 0; rk < R; ++rk) {
            dw_cur += float(dw_inter[(row * R + rk) * H + h]);
            if (t > 0) dw_prev += float(dw_inter[((row - 1) * R + rk) * H + h]);
        }
        dgamma[h_base + h] = dw_cur;
        dboa[h_base + h] = dw_prev;
    }
    """,
)


def mamba3_mimo_pre_ssd_prep(
    meta: mx.array,
    b_w: mx.array,
    c_w: mx.array,
    b_bias: mx.array,
    c_bias: mx.array,
    dt_bias: mx.array,
    lam_bias: mx.array,
    *,
    d_state: int,
    num_heads: int,
    mimo_rank: int,
    out_dtype,
    attention_mask: mx.array | None = None,
    eps: float = 1.1920928955078125e-07,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Fused MIMO Mamba-3 pre-SSD prep.

    Returns ``(b_inter, c_inter, dt_inter, w_inter, cb_self, gamma, phase)``.
    """
    batch, seq_len, _ = meta.shape
    rows = batch * seq_len
    r = int(mimo_rank)
    half = d_state // 2
    dt_in = meta.dtype
    eps_arr = mx.array([float(eps)], dtype=mx.float32)
    has_mask = attention_mask is not None
    mask_in = (
        mx.stop_gradient(mx.contiguous(attention_mask.astype(mx.uint8).reshape(-1)))
        if has_mask
        else mx.zeros((1,), dtype=mx.uint8)
    )
    param_dim = 4 * d_state + 2 * num_heads

    @mx.custom_function
    def _meta_op(m_in, bw_in, cw_in, bb_in, cb_in, dtb_in, lamb_in):
        return _MAMBA3_MIMO_META_PREP_FWD(
            inputs=[
                m_in,
                bw_in.astype(mx.float32),
                cw_in.astype(mx.float32),
                bb_in.astype(mx.float32),
                cb_in.astype(mx.float32),
                dtb_in.astype(mx.float32),
                lamb_in.astype(mx.float32),
                mask_in,
                eps_arr,
            ],
            template=[
                ("T", dt_in),
                ("D_STATE", d_state),
                ("MIMO_R", r),
                ("NUM_HEADS", num_heads),
                ("HAS_MASK", has_mask),
            ],
            grid=(rows * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[
                (batch, seq_len, r, d_state),
                (batch, seq_len, r, d_state),
                (batch, seq_len, num_heads),
                (batch, seq_len, num_heads),
                (batch, seq_len, num_heads),
                (batch, seq_len, r, r),
                (batch, seq_len, half),
                (rows, r),
                (rows, r),
            ],
            output_dtypes=[mx.float32] * 9,
        )

    @_meta_op.vjp
    def _meta_op_vjp(primals, cotangents, outputs):
        m_in, bw_in, cw_in, bb_in, cb_in, dtb_in, lamb_in = primals
        inv_b, inv_c = outputs[7], outputs[8]

        def _c(idx, shape):
            g = cotangents[idx]
            return g.astype(mx.float32) if g is not None else mx.zeros(shape, dtype=mx.float32)

        db_f = _c(0, (batch, seq_len, r, d_state))
        dc_f = _c(1, (batch, seq_len, r, d_state))
        ddt = _c(2, (batch, seq_len, num_heads))
        dgam = _c(3, (batch, seq_len, num_heads))
        dboa = _c(4, (batch, seq_len, num_heads))
        dcb = _c(5, (batch, seq_len, r, r))
        dphi = _c(6, (batch, seq_len, half))
        num_groups = min(rows, 256)
        dmeta, partial_p = _MAMBA3_MIMO_META_PREP_BWD(
            inputs=[
                m_in,
                bw_in.astype(mx.float32),
                cw_in.astype(mx.float32),
                bb_in.astype(mx.float32),
                cb_in.astype(mx.float32),
                dtb_in.astype(mx.float32),
                lamb_in.astype(mx.float32),
                mask_in,
                inv_b,
                inv_c,
                db_f,
                dc_f,
                ddt,
                dgam,
                dboa,
                dcb,
                dphi,
            ],
            template=[
                ("T", dt_in),
                ("D_STATE", d_state),
                ("MIMO_R", r),
                ("NUM_HEADS", num_heads),
                ("HAS_MASK", has_mask),
                ("ROWS", rows),
                ("NUM_GROUPS", num_groups),
            ],
            grid=(num_groups * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[m_in.shape, (num_groups, param_dim)],
            output_dtypes=[dt_in, mx.float32],
        )
        p_sum = mx.sum(partial_p, axis=0)
        n = d_state
        h = num_heads
        return (
            dmeta,
            p_sum[:n].astype(bw_in.dtype),
            p_sum[n : 2 * n].astype(cw_in.dtype),
            p_sum[2 * n : 3 * n].astype(bb_in.dtype),
            p_sum[3 * n : 4 * n].astype(cb_in.dtype),
            p_sum[4 * n : 4 * n + h].astype(dtb_in.dtype),
            p_sum[4 * n + h : 4 * n + 2 * h].astype(lamb_in.dtype),
        )

    b_f, c_f, dt, gamma, boa, cb_self, phi, _, _ = _meta_op(
        meta, b_w, c_w, b_bias, c_bias, dt_bias, lam_bias
    )
    phase = phi if seq_len <= 1 else mx.cumsum(phi, axis=1)

    @mx.custom_function
    def _rope_op(bf_in, cf_in, ph_in, dt_in_, gam_in, boa_in):
        return _MAMBA3_MIMO_ROPE_INTER_FWD(
            inputs=[bf_in, cf_in, ph_in, dt_in_, gam_in, boa_in],
            template=[
                ("T", out_dtype),
                ("D_STATE", d_state),
                ("MIMO_R", r),
                ("NUM_HEADS", num_heads),
                ("SEQ_LEN", seq_len),
            ],
            grid=(seq_len * 32, batch, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[
                (batch, seq_len * r, d_state),
                (batch, seq_len * r, d_state),
                (batch, seq_len * r, num_heads),
                (batch, seq_len * r, num_heads),
            ],
            output_dtypes=[out_dtype, out_dtype, mx.float32, mx.float32],
        )

    @_rope_op.vjp
    def _rope_op_vjp(primals, cotangents, _outputs):
        bf_in, cf_in, ph_in, _, _, _ = primals

        def _c(idx, shape, dtype):
            g = cotangents[idx]
            return g.astype(dtype) if g is not None else mx.zeros(shape, dtype=dtype)

        dbi = _c(0, (batch, seq_len * r, d_state), out_dtype)
        dci = _c(1, (batch, seq_len * r, d_state), out_dtype)
        ddti = _c(2, (batch, seq_len * r, num_heads), mx.float32)
        dwi = _c(3, (batch, seq_len * r, num_heads), mx.float32)
        return _MAMBA3_MIMO_ROPE_INTER_BWD(
            inputs=[bf_in, cf_in, ph_in, dbi, dci, ddti, dwi],
            template=[
                ("T", out_dtype),
                ("D_STATE", d_state),
                ("MIMO_R", r),
                ("NUM_HEADS", num_heads),
                ("SEQ_LEN", seq_len),
            ],
            grid=(seq_len * 32, batch, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[
                (batch, seq_len, r, d_state),
                (batch, seq_len, r, d_state),
                (batch, seq_len, half),
                (batch, seq_len, num_heads),
                (batch, seq_len, num_heads),
                (batch, seq_len, num_heads),
            ],
            output_dtypes=[mx.float32] * 6,
        )

    b_inter, c_inter, dt_inter, w_inter = _rope_op(b_f, c_f, phase, dt, gamma, boa)
    return b_inter, c_inter, dt_inter, w_inter, cb_self, gamma, phase


_MAMBA3_MIMO_X_EXPAND_FWD = mx.fast.metal_kernel(
    name="mamba3_mimo_x_expand_fwd",
    input_names=["x_base", "mimo_x"],
    output_names=["x_inter"],
    source=r"""
    constexpr uint R = MIMO_R;
    constexpr uint H = NUM_HEADS;
    constexpr uint P = HEAD_DIM;
    uint lane = thread_index_in_simdgroup;
    uint row = threadgroup_position_in_grid.x;
    uint h = threadgroup_position_in_grid.y;
    ulong base_hp = (ulong(row) * H + h) * P;
    for (uint p = lane; p < P; p += 32) {
        float xb = float(x_base[base_hp + p]);
        for (uint rk = 0; rk < R; ++rk) {
            float mw = float(mimo_x[(ulong(rk) * H + h) * P + p]);
            x_inter[((ulong(row) * R + rk) * H + h) * P + p] = T(xb * mw);
        }
    }
    """,
)

_MAMBA3_MIMO_X_EXPAND_BWD = mx.fast.metal_kernel(
    name="mamba3_mimo_x_expand_bwd",
    input_names=["x_base", "mimo_x", "dx_inter"],
    output_names=["dx_base", "partial_dmx"],
    source=r"""
    constexpr uint R = MIMO_R;
    constexpr uint H = NUM_HEADS;
    constexpr uint P = HEAD_DIM;
    constexpr uint KP = (P + 31) / 32;
    constexpr uint TOT_ROWS = ROWS;
    constexpr uint NG = NUM_GROUPS;
    uint lane = thread_index_in_simdgroup;
    uint rg = threadgroup_position_in_grid.x;
    uint h = threadgroup_position_in_grid.y;

    float mx_w[R][KP];
    float dmx_acc[R][KP];
    for (uint rk = 0; rk < R; ++rk) {
        for (uint kp = 0; kp < KP; ++kp) {
            uint p = kp * 32 + lane;
            mx_w[rk][kp] = (p < P) ? float(mimo_x[(ulong(rk) * H + h) * P + p]) : 0.0f;
            dmx_acc[rk][kp] = 0.0f;
        }
    }
    for (uint row = rg; row < TOT_ROWS; row += NG) {
        ulong base_hp = (ulong(row) * H + h) * P;
        for (uint kp = 0; kp < KP; ++kp) {
            uint p = kp * 32 + lane;
            if (p < P) {
                float xb = float(x_base[base_hp + p]);
                float dxb = 0.0f;
                for (uint rk = 0; rk < R; ++rk) {
                    float dxi = float(dx_inter[((ulong(row) * R + rk) * H + h) * P + p]);
                    dxb += dxi * mx_w[rk][kp];
                    dmx_acc[rk][kp] += dxi * xb;
                }
                dx_base[base_hp + p] = T(dxb);
            }
        }
    }
    for (uint rk = 0; rk < R; ++rk) {
        for (uint kp = 0; kp < KP; ++kp) {
            uint p = kp * 32 + lane;
            if (p < P) {
                partial_dmx[((ulong(rg) * R + rk) * H + h) * P + p] = dmx_acc[rk][kp];
            }
        }
    }
    """,
)


def mamba3_mimo_x_expand(x_base: mx.array, mimo_x: mx.array) -> mx.array:
    """Expand ``x_base [B, L, H, P]`` with ``mimo_x [R, H, P]`` -> ``[B, L*R, H, P]``."""
    batch, seq_len, num_heads, head_dim = x_base.shape
    r = int(mimo_x.shape[0])
    rows = batch * seq_len
    dt_x = x_base.dtype

    @mx.custom_function
    def _expand_op(xb_in: mx.array, mx_in: mx.array):
        return _MAMBA3_MIMO_X_EXPAND_FWD(
            inputs=[xb_in, mx_in.astype(mx.float32)],
            template=[("T", dt_x), ("MIMO_R", r), ("NUM_HEADS", num_heads), ("HEAD_DIM", head_dim)],
            grid=(rows * 32, num_heads, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(batch, seq_len * r, num_heads, head_dim)],
            output_dtypes=[dt_x],
        )[0]

    @_expand_op.vjp
    def _expand_op_vjp(primals, cotangent, _output):
        xb_in, mx_in = primals
        dxi = cotangent.astype(dt_x)
        num_groups = min(rows, 256)
        dxb, partial_dmx = _MAMBA3_MIMO_X_EXPAND_BWD(
            inputs=[xb_in, mx_in.astype(mx.float32), dxi],
            template=[
                ("T", dt_x),
                ("MIMO_R", r),
                ("NUM_HEADS", num_heads),
                ("HEAD_DIM", head_dim),
                ("ROWS", rows),
                ("NUM_GROUPS", num_groups),
            ],
            grid=(num_groups * 32, num_heads, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[xb_in.shape, (num_groups, r, num_heads, head_dim)],
            output_dtypes=[dt_x, mx.float32],
        )
        return dxb, mx.sum(partial_dmx, axis=0).astype(mx_in.dtype)

    return _expand_op(x_base, mimo_x)


_MAMBA3_MIMO_POST_NORM_FWD = mx.fast.metal_kernel(
    name="mamba3_mimo_post_norm_fwd",
    input_names=["y_inter", "x_base", "z", "cb_self", "gamma", "mimo_x", "mimo_o", "d_param", "out_norm_w", "eps"],
    output_names=["out", "inv_rms"],
    source=r"""
    constexpr uint R = MIMO_R;
    constexpr uint H = NUM_HEADS;
    constexpr uint P = HEAD_DIM;
    constexpr uint KP = (P + 31) / 32;
    uint lane = thread_index_in_simdgroup;
    uint row = threadgroup_position_in_grid.x;
    uint h = threadgroup_position_in_grid.y;
    ulong base_hp = (ulong(row) * H + h) * P;
    ulong cb_base = ulong(row) * R * R;

    float cb[R * R];
    for (uint idx = 0; idx < R * R; ++idx) cb[idx] = float(cb_self[cb_base + idx]);
    float gam = float(gamma[ulong(row) * H + h]);
    float dv = float(d_param[h]);

    float g_reg[KP];
    float nw_reg[KP];
    float ss = 0.0f;
    for (uint kp = 0; kp < KP; ++kp) {
        uint p = kp * 32 + lane;
        if (p < P) {
            float xb = float(x_base[base_hp + p]);
            float mx_v[R], mo_v[R];
            for (uint rk = 0; rk < R; ++rk) {
                ulong wp = (ulong(rk) * H + h) * P + p;
                mx_v[rk] = float(mimo_x[wp]);
                mo_v[rk] = float(mimo_o[wp]);
            }
            float y_tot = xb * dv;
            float s_eff = 0.0f;
            for (uint rk = 0; rk < R; ++rk) {
                float yi = float(y_inter[((ulong(row) * R + rk) * H + h) * P + p]);
                y_tot += mo_v[rk] * yi;
                float rsum = 0.0f;
                for (uint rj = 0; rj < R; ++rj) rsum += cb[rk * R + rj] * mx_v[rj];
                s_eff += mo_v[rk] * rsum;
            }
            y_tot += xb * gam * s_eff;
            float zv = float(z[base_hp + p]);
            float sig_z = 1.0f / (1.0f + exp(-zv));
            float gv = y_tot * (zv * sig_z);
            g_reg[kp] = gv;
            nw_reg[kp] = float(out_norm_w[ulong(h) * P + p]);
            ss += gv * gv;
        }
    }
    float inv = rsqrt(simd_sum(ss) / float(P) + eps[0]);
    if (lane == 0) inv_rms[ulong(row) * H + h] = inv;
    for (uint kp = 0; kp < KP; ++kp) {
        uint p = kp * 32 + lane;
        if (p < P) {
            out[base_hp + p] = T(g_reg[kp] * inv * nw_reg[kp]);
        }
    }
    """,
)

_MAMBA3_MIMO_POST_NORM_BWD = mx.fast.metal_kernel(
    name="mamba3_mimo_post_norm_bwd",
    input_names=[
        "y_inter", "x_base", "z", "cb_self", "gamma",
        "mimo_x", "mimo_o", "d_param", "out_norm_w", "inv_rms", "dout",
    ],
    output_names=[
        "dy_inter", "dx_base", "dz", "dcb_h", "dgamma",
        "partial_dmx", "partial_dmo", "partial_dD", "partial_dnw",
    ],
    source=r"""
    constexpr uint R = MIMO_R;
    constexpr uint H = NUM_HEADS;
    constexpr uint P = HEAD_DIM;
    constexpr uint KP = (P + 31) / 32;
    constexpr uint TOT_ROWS = ROWS;
    constexpr uint NG = NUM_GROUPS;
    uint lane = thread_index_in_simdgroup;
    uint rg = threadgroup_position_in_grid.x;
    uint h = threadgroup_position_in_grid.y;

    float dv = float(d_param[h]);
    float mx_w[R][KP], mo_w[R][KP], nw[KP];
    float dmx_acc[R][KP], dmo_acc[R][KP], dnw_acc[KP];
    float dD_acc = 0.0f;
    for (uint kp = 0; kp < KP; ++kp) {
        uint p = kp * 32 + lane;
        nw[kp] = (p < P) ? float(out_norm_w[ulong(h) * P + p]) : 0.0f;
        dnw_acc[kp] = 0.0f;
        for (uint rk = 0; rk < R; ++rk) {
            ulong wp = (ulong(rk) * H + h) * P + p;
            mx_w[rk][kp] = (p < P) ? float(mimo_x[wp]) : 0.0f;
            mo_w[rk][kp] = (p < P) ? float(mimo_o[wp]) : 0.0f;
            dmx_acc[rk][kp] = 0.0f;
            dmo_acc[rk][kp] = 0.0f;
        }
    }

    for (uint row = rg; row < TOT_ROWS; row += NG) {
        ulong base_hp = (ulong(row) * H + h) * P;
        ulong cb_base = ulong(row) * R * R;
        float cb[R * R];
        for (uint idx = 0; idx < R * R; ++idx) cb[idx] = float(cb_self[cb_base + idx]);
        float gam = float(gamma[ulong(row) * H + h]);
        float inv = float(inv_rms[ulong(row) * H + h]);

        float xb_r[KP], ytot_r[KP], seff_r[KP], g_r[KP], sz_r[KP], dsz_r[KP], u_r[KP];
        float yi_r[R][KP], row_mx[R][KP], col_mo[R][KP];
        float dot_ug = 0.0f;
        for (uint kp = 0; kp < KP; ++kp) {
            uint p = kp * 32 + lane;
            if (p < P) {
                float xb = float(x_base[base_hp + p]);
                xb_r[kp] = xb;
                float yt = xb * dv;
                float se = 0.0f;
                for (uint rk = 0; rk < R; ++rk) {
                    float yi = float(y_inter[((ulong(row) * R + rk) * H + h) * P + p]);
                    yi_r[rk][kp] = yi;
                    yt += mo_w[rk][kp] * yi;
                    float rsum = 0.0f;
                    float csum = 0.0f;
                    for (uint rj = 0; rj < R; ++rj) {
                        rsum += cb[rk * R + rj] * mx_w[rj][kp];
                        csum += mo_w[rj][kp] * cb[rj * R + rk];
                    }
                    row_mx[rk][kp] = rsum;
                    col_mo[rk][kp] = csum;
                    se += mo_w[rk][kp] * rsum;
                }
                yt += xb * gam * se;
                ytot_r[kp] = yt;
                seff_r[kp] = se;
                float zv = float(z[base_hp + p]);
                float sig_z = 1.0f / (1.0f + exp(-zv));
                float sz = zv * sig_z;
                float dsz = sig_z * (1.0f + zv * (1.0f - sig_z));
                float gv = yt * sz;
                sz_r[kp] = sz;
                dsz_r[kp] = dsz;
                g_r[kp] = gv;
                float dy = float(dout[base_hp + p]);
                dnw_acc[kp] += dy * (gv * inv);
                float uv = dy * nw[kp];
                u_r[kp] = uv;
                dot_ug += uv * gv;
            }
        }
        float coeff = simd_sum(dot_ug) * (inv * inv / float(P));
        float dgam_row = 0.0f;
        float dcb_row[R * R];
        for (uint idx = 0; idx < R * R; ++idx) dcb_row[idx] = 0.0f;

        for (uint kp = 0; kp < KP; ++kp) {
            uint p = kp * 32 + lane;
            if (p < P) {
                float dg = inv * (u_r[kp] - g_r[kp] * coeff);
                float dyt = dg * sz_r[kp];
                dz[base_hp + p] = T(dg * ytot_r[kp] * dsz_r[kp]);
                dx_base[base_hp + p] = T(dyt * (dv + gam * seff_r[kp]));
                float xb = xb_r[kp];
                float dyt_xb = dyt * xb;
                float dyt_xb_gam = dyt_xb * gam;
                dD_acc += dyt_xb;
                dgam_row += dyt_xb * seff_r[kp];
                for (uint rk = 0; rk < R; ++rk) {
                    dy_inter[((ulong(row) * R + rk) * H + h) * P + p] = T(dyt * mo_w[rk][kp]);
                    dmo_acc[rk][kp] += dyt * (yi_r[rk][kp] + xb * gam * row_mx[rk][kp]);
                    dmx_acc[rk][kp] += dyt_xb_gam * col_mo[rk][kp];
                    float scale_k = dyt_xb_gam * mo_w[rk][kp];
                    for (uint rj = 0; rj < R; ++rj) {
                        dcb_row[rk * R + rj] += scale_k * mx_w[rj][kp];
                    }
                }
            }
        }
        float dgam_sum = simd_sum(dgam_row);
        if (lane == 0) dgamma[ulong(row) * H + h] = dgam_sum;
        ulong dcb_out_base = (ulong(row) * H + h) * R * R;
        for (uint idx = 0; idx < R * R; ++idx) {
            float v = simd_sum(dcb_row[idx]);
            if (lane == 0) dcb_h[dcb_out_base + idx] = v;
        }
    }

    float dD_sum = simd_sum(dD_acc);
    if (lane == 0) partial_dD[ulong(rg) * H + h] = dD_sum;
    for (uint kp = 0; kp < KP; ++kp) {
        uint p = kp * 32 + lane;
        if (p < P) {
            partial_dnw[(ulong(rg) * H + h) * P + p] = dnw_acc[kp];
            for (uint rk = 0; rk < R; ++rk) {
                partial_dmx[((ulong(rg) * R + rk) * H + h) * P + p] = dmx_acc[rk][kp];
                partial_dmo[((ulong(rg) * R + rk) * H + h) * P + p] = dmo_acc[rk][kp];
            }
        }
    }
    """,
)


def mamba3_mimo_post_combine_norm(
    y_inter: mx.array,
    x_base: mx.array,
    z: mx.array,
    cb_self: mx.array,
    gamma: mx.array,
    mimo_x: mx.array,
    mimo_o: mx.array,
    d_param: mx.array,
    out_norm_w: mx.array,
    *,
    eps: float = 1.1920928955078125e-07,
) -> mx.array:
    """Fused MIMO same-token trapezoidal combine + rank reduction + skip + per-head gated RMSNorm.

    Replaces all post-SSD FP32 temporaries with a single SIMD-group pass returning ``[B, L, H*P]``.
    """
    batch, seq_len, num_heads, head_dim = x_base.shape
    r = int(mimo_x.shape[0])
    rows = batch * seq_len
    dt_x = x_base.dtype
    eps_arr = mx.array([float(eps)], dtype=mx.float32)

    @mx.custom_function
    def _post_op(yi_in, xb_in, z_in, cb_in, gam_in, mx_in, mo_in, d_in, nw_in):
        out, inv_rms = _MAMBA3_MIMO_POST_NORM_FWD(
            inputs=[
                yi_in,
                xb_in,
                z_in,
                cb_in.astype(mx.float32),
                gam_in.astype(mx.float32),
                mx_in.astype(mx.float32),
                mo_in.astype(mx.float32),
                d_in.astype(mx.float32),
                nw_in.astype(mx.float32),
                eps_arr,
            ],
            template=[("T", dt_x), ("MIMO_R", r), ("NUM_HEADS", num_heads), ("HEAD_DIM", head_dim)],
            grid=(rows * 32, num_heads, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(batch, seq_len, num_heads * head_dim), (rows, num_heads)],
            output_dtypes=[dt_x, mx.float32],
        )
        return out, inv_rms

    @_post_op.vjp
    def _post_op_vjp(primals, cotangents, outputs):
        yi_in, xb_in, z_in, cb_in, gam_in, mx_in, mo_in, d_in, nw_in = primals
        inv_rms = outputs[1]
        dout = cotangents[0].astype(dt_x)
        num_groups = min(rows, 256)
        (
            dyi,
            dxb,
            dz,
            dcb_h,
            dgam,
            p_dmx,
            p_dmo,
            p_dD,
            p_dnw,
        ) = _MAMBA3_MIMO_POST_NORM_BWD(
            inputs=[
                yi_in,
                xb_in,
                z_in,
                cb_in.astype(mx.float32),
                gam_in.astype(mx.float32),
                mx_in.astype(mx.float32),
                mo_in.astype(mx.float32),
                d_in.astype(mx.float32),
                nw_in.astype(mx.float32),
                inv_rms,
                dout,
            ],
            template=[
                ("T", dt_x),
                ("MIMO_R", r),
                ("NUM_HEADS", num_heads),
                ("HEAD_DIM", head_dim),
                ("ROWS", rows),
                ("NUM_GROUPS", num_groups),
            ],
            grid=(num_groups * 32, num_heads, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[
                yi_in.shape,
                xb_in.shape,
                z_in.shape,
                (batch, seq_len, num_heads, r, r),
                (batch, seq_len, num_heads),
                (num_groups, r, num_heads, head_dim),
                (num_groups, r, num_heads, head_dim),
                (num_groups, num_heads),
                (num_groups, num_heads * head_dim),
            ],
            output_dtypes=[
                dt_x,
                dt_x,
                dt_x,
                mx.float32,
                mx.float32,
                mx.float32,
                mx.float32,
                mx.float32,
                mx.float32,
            ],
        )
        return (
            dyi,
            dxb,
            dz,
            mx.sum(dcb_h, axis=2),
            dgam,
            mx.sum(p_dmx, axis=0).astype(mx_in.dtype),
            mx.sum(p_dmo, axis=0).astype(mo_in.dtype),
            mx.sum(p_dD, axis=0).astype(d_in.dtype),
            mx.sum(p_dnw, axis=0).astype(nw_in.dtype),
        )

    out, _ = _post_op(
        y_inter, x_base, z, cb_self, gamma, mimo_x, mimo_o, d_param, out_norm_w
    )
    return out


_MAMBA3_MIMO_STEP = mx.fast.metal_kernel(
    name="bitloom_mamba3_mimo_step",
    input_names=[
        "proj", "state", "prev_x", "prev_b", "phase",
        *_MAMBA3_PARAMS, "mimo_x", "mimo_o",
    ],
    output_names=["y", "states", "xs", "bs", "phases"],
    header=_MAMBA3_HEADER,
    source=r"""
    constexpr ulong I = ulong(H) * P;
    constexpr uint K = N / 2;
    constexpr uint MR = MIMO_R;
    constexpr ulong ROW_STRIDE = 2 * I + 2 * MR * N + 2 * H + K;
    ulong batch = threadgroup_position_in_grid.y;
    ulong first = ulong(threadgroup_position_in_grid.x) * 8;
    uint group = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    ulong channel = first + group;

    threadgroup float b[2][MR * N], c[MR * N], dt[H], lam[H];
    float row[(N + 31) / 32], last_x = 0.0f;
    float mx_w[MR], mo_w[MR];
    if (channel < I) {
        last_x = prev_x[batch * I + channel];
        for (uint n = lane; n < N; n += 32)
            row[n / 32] = state[(batch * I + channel) * N + n];
        for (uint rk = 0; rk < MR; ++rk) {
            mx_w[rk] = float(mimo_x[ulong(rk) * I + channel]);
            mo_w[rk] = float(mimo_o[ulong(rk) * I + channel]);
        }
    }
    if (group == 0) {
        for (uint idx = lane; idx < MR * N; idx += 32)
            b[0][idx] = prev_b[batch * (MR * N) + idx];
    }
    float angle[(K + 31) / 32];
    if (group == 0) {
        for (uint n = lane; n < K; n += 32)
            angle[n / 32] = phase[batch * K + n];
    }

    for (ulong t = 0; t < S; ++t) {
        if (t) threadgroup_barrier(mem_flags::mem_threadgroup);
        ulong snap = t * ulong(proj_shape[0]) + batch;
        ulong token = batch * S + t;
        auto a = proj + token * ROW_STRIDE + 2 * I;
        if (group == 0) {
            float total = 0.0f;
            for (uint h = lane; h < H; h += 32) {
                float d = softplus3(float(a[2 * MR * N + h]) + float(dt_bias[h]));
                total += d;
                dt[h] = d;
                lam[h] = sigmoid3(float(a[2 * MR * N + H + h]) + float(lam_bias[h]));
            }
            float mean = simd_sum(total) / float(H);
            float co_r[(K + 31) / 32], si_r[(K + 31) / 32];
            for (uint n = lane; n < K; n += 32) {
                float p = angle[n / 32] + mean * float(a[2 * MR * N + 2 * H + n]);
                angle[n / 32] = p;
                co_r[n / 32] = cos(p);
                si_r[n / 32] = sin(p);
                if (first == 0) phases[snap * K + n] = p;
            }
            for (uint rk = 0; rk < MR; ++rk) {
                auto ab = a + rk * N;
                auto ac = a + (MR + rk) * N;
                float ib = inv_rms<N>(ab, lane);
                float ic = inv_rms<N>(ac, lane);
                for (uint n = lane; n < K; n += 32) {
                    float co = co_r[n / 32], si = si_r[n / 32];
                    float2 bv = rotate3(
                        norm_bias(ab[n], ib, bw[n], bb[n]),
                        norm_bias(ab[n + K], ib, bw[n + K], bb[n + K]),
                        co, si
                    );
                    float2 cv = rotate3(
                        norm_bias(ac[n], ic, cw[n], cb[n]),
                        norm_bias(ac[n + K], ic, cw[n + K], cb[n + K]),
                        co, si
                    );
                    b[1 - (t & 1)][rk * N + n] = bv.x;
                    b[1 - (t & 1)][rk * N + n + K] = bv.y;
                    c[rk * N + n] = cv.x;
                    c[rk * N + n + K] = cv.y;
                    if (first == 0) {
                        bs[(snap * MR + rk) * N + n] = bv.x;
                        bs[(snap * MR + rk) * N + n + K] = bv.y;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (channel >= I) continue;
        ulong h = channel / P;
        T v = proj[token * ROW_STRIDE + I + channel];
        float x = float(T(v * sigmoid3(v)));
        float alpha = exp(-exp(float(a_log[h])) * dt[h]);
        float beta = (1.0f - lam[h]) * dt[h] * alpha;
        float gamma = lam[h] * dt[h];
        float dot = 0.0f;
        for (uint n = lane; n < N; n += 32) {
            float u = alpha * row[n / 32];
            float c_comb = 0.0f;
            for (uint rk = 0; rk < MR; ++rk) {
                float bp = b[t & 1][rk * N + n];
                float bc = b[1 - (t & 1)][rk * N + n];
                u += beta * (last_x * mx_w[rk]) * bp + gamma * (x * mx_w[rk]) * bc;
                c_comb += mo_w[rk] * c[rk * N + n];
            }
            row[n / 32] = u;
            states[(snap * I + channel) * N + n] = u;
            dot += u * c_comb;
        }
        last_x = x;
        float sum = simd_sum(dot);
        if (!lane) {
            xs[snap * I + channel] = x;
            y[token * I + channel] = sum + x * float(skip[h]);
        }
    }
    """,
)


def mamba3_mimo_extend_snapshots(
    proj, state, prev_x, prev_b, phase,
    bw, cw, bb, cb, dt_bias, lam_bias, a_log, skip,
    mimo_x, mimo_o,
):
    """Fused multi-step Metal MIMO Mamba-3 decode returning per-step rollback snapshots."""
    batch, heads, p, n = state.shape
    r = int(mimo_x.shape[0])
    steps, inner = proj.shape[1], heads * p
    if (
        steps < 1 or n % 2 or n < 2 or r < 2 or r > 4
        or proj.shape != (batch, steps, 2 * inner + 2 * r * n + 2 * heads + n // 2)
        or prev_x.shape != state.shape[:-1]
        or prev_b.shape != (batch, r, n)
        or phase.shape != (batch, n // 2)
        or mimo_x.shape != (r, heads, p)
        or mimo_o.shape != (r, heads, p)
    ):
        raise ValueError("Incompatible MIMO Mamba-3 projection, parameters, or streaming state")
    caches = [state, prev_x, prev_b, phase]
    return _MAMBA3_MIMO_STEP(
        inputs=[
            proj, *caches, bw, cw, bb, cb, dt_bias, lam_bias, a_log, skip,
            mimo_x.astype(mx.float32), mimo_o.astype(mx.float32),
        ],
        template=[("T", proj.dtype), ("H", heads), ("P", p), ("N", n), ("S", steps), ("MIMO_R", r)],
        grid=(256 * ((inner + 7) // 8), batch, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(batch, steps, inner), *((steps, *v.shape) for v in caches)],
        output_dtypes=[mx.float32] * 5,
    )


def mamba3_mimo_step(
    proj, state, prev_x, prev_b, phase,
    bw, cw, bb, cb, dt_bias, lam_bias, a_log, skip,
    mimo_x, mimo_o,
):
    """Fused single-step Metal MIMO Mamba-3 decode."""
    y, *caches = mamba3_mimo_extend_snapshots(
        proj, state, prev_x, prev_b, phase,
        bw, cw, bb, cb, dt_bias, lam_bias, a_log, skip,
        mimo_x, mimo_o,
    )
    return (y[:, 0], *(v[0] for v in caches))




