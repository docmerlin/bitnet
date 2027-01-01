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
                    // Mamba-3's second tap belongs only to *later* rows.
                    // Exclude the diagonal in all four contractions.
                    float decay = hi < length && (TRAP ? hi > lo : hi >= lo)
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
                    float decay = (row < length && (TRAP ? row > col : row >= col))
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


def _ssd_bc_grad_dispatch(x, b, c, dt, cs, states, ds, dy, *, trap: bool):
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
    if q <= 64 and q % 16 == 0 and b.shape[-1] <= 32:
        dc, db, positive, negative = _ssd_bc_grad_dispatch(
            x, b, c, dt, cs, states, ds, dy, trap=(skip.ndim == 3)
        )
    else:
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

