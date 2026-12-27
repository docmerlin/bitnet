"""Differentiable sparse grouped linear Metal kernels for MLX RFMoE."""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

from mlx_ternary_kernel import M1_PREP_MAX_DIM, _M1_HEADER


# One SIMD group per expert. Keep token order for the weight-gradient reduction.
# Place inactive rows at the back so the MMA kernel can zero them in place.
_COMPACT = mx.fast.metal_kernel(
    name="rfmoe_compact",
    input_names=["active"],
    output_names=["indices", "counts"],
    source=r"""
        uint e = threadgroup_position_in_grid.y;
        uint lane = thread_index_in_simdgroup;
        uint tokens = active_shape[1];
        ulong base = ulong(e) * tokens;
        uint count = 0;
        for (uint start = 0; start < tokens; start += 32) {
            uint t = start + lane;
            uint take = t < tokens && active[base + t];
            uint index = count + simd_prefix_exclusive_sum(take);
            if (t < tokens) {
                uint dest = take ? index : tokens - 1 - (t - index);
                indices[base + dest] = t;
            }
            count += simd_sum(take);
        }
        if (lane == 0) counts[e] = count;
    """,
)

_GEMV = mx.fast.metal_kernel(
    name="rfmoe_gemv",
    input_names=["x", "weight", "active"],
    output_names=["output"],
    source=r"""
        uint e = threadgroup_position_in_grid.y;
        uint o = thread_position_in_grid.x / 32;
        uint lane = thread_index_in_simdgroup;
        if (o >= O) return;
        ulong row = ulong(e) * O + o;
        float acc = 0;
        if (active[e]) {
            ulong offset = x_shape[0] == 1 ? 0 : ulong(e) * I;
            for (uint i = lane * 4; i < I; i += 128) {
                for (uint j = 0; j < 4; ++j)
                    acc += float(x[offset + i+j]) * float(weight[row * I + i+j]);
            }
            for (ushort step = 16; step > 0; step >>= 1)
                acc += simd_shuffle_down(acc, step);
        }
        if (lane == 0) output[row] = T(acc);
    """,
)


# One SIMD group owns a 32 x 32 register tile. In the forward pass B is
# transposed, in dX neither operand is transposed, and in dW A is transposed.
# Gathering fragments directly lets dW skip inactive tokens along K, while
# forward and dX scatter to the original rows. Inactive tiles only store zeros.
_MMA = mx.fast.metal_kernel(
    name="rfmoe_mma",
    input_names=["a", "b", "indices", "counts"],
    output_names=["out"],
    header="#include <metal_simdgroup_matrix>\n",
    source=r"""
        uint e = threadgroup_position_in_grid.z;
        constexpr uint M = 32, N = 32;
        uint m = threadgroup_position_in_grid.y * M;
        uint n = threadgroup_position_in_grid.x * N;
        uint count = counts[e];

        // Apple 8x8 fragments hold two adjacent columns per lane.
        uint lane = thread_index_in_simdgroup;
        uint r = ((lane >> 1) & 3) + ((lane >> 2) & 4);
        uint c = ((lane & 1) << 1) + ((lane >> 1) & 4);
        auto ids = indices + ulong(e) * L;
        auto A = a + (a_shape[0] == 1 ? 0 : ulong(e) * L * K);
        auto B = b + (b_shape[0] == 1 ? 0 : ulong(e) * (DW ? L : K) * D);
        auto C = out + ulong(e) * (DW ? K : L) * D;
        using Frag = simdgroup_float8x8;
        Frag acc[M/8][N/8];
        uint rows[M/8];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < M/8; ++i) {
            uint idx = m + i * 8 + r;
            if (!DW) rows[i] = idx < L ? ids[idx] : 0;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < N/8; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        }

        uint end = DW ? count : (m < count ? K : 0);
        for (uint k = 0; k < end; k += 8) {
            Frag left[M/8], right[N/8];
            uint t0 = 0, t1 = 0, tr = 0;
            if (DW) {
                if (k+c < count) t0 = ids[k+c];
                if (k+c+1 < count) t1 = ids[k+c+1];
                if (k+r < count) tr = ids[k+r];
            }
            #pragma clang loop unroll(full)
            for (uint i = 0; i < M/8; ++i) {
                if (DW) {
                    uint o = m + i * 8 + r;
                    left[i].thread_elements()[0] = k+c < count ? float(A[ulong(t0)*K + o]) : 0;
                    left[i].thread_elements()[1] = k+c+1 < count ? float(A[ulong(t1)*K + o]) : 0;
                } else {
                    ulong p = ulong(rows[i]) * K + k + c;
                    left[i].thread_elements()[0] = float(A[p]);
                    left[i].thread_elements()[1] = float(A[p+1]);
                }
            }
            #pragma clang loop unroll(full)
            for (uint j = 0; j < N/8; ++j) {
                uint col = n + j * 8 + c;
                if (FWD) {
                    right[j].thread_elements()[0] = float(B[ulong(col)*K + k+r]);
                    right[j].thread_elements()[1] = float(B[ulong(col+1)*K + k+r]);
                } else {
                    ulong p = ulong(DW ? tr : k+r) * D + col;
                    right[j].thread_elements()[0] = DW && k+r >= count ? 0 : float(B[p]);
                    right[j].thread_elements()[1] = DW && k+r >= count ? 0 : float(B[p+1]);
                }
            }
            #pragma clang loop unroll(full)
            for (uint i = 0; i < M/8; ++i) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < N/8; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], left[i], right[j], acc[i][j]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < M/8; ++i) {
            uint idx = m + i * 8 + r;
            if (DW || idx < L) {
                ulong base = ulong(DW ? idx : rows[i]) * D + n + c;
                #pragma clang loop unroll(full)
                for (uint j = 0; j < N/8; ++j) {
                    C[base + j*8] = !DW && idx >= count ? T(0) : T(acc[i][j].thread_elements()[0]);
                    C[base + j*8+1] = !DW && idx >= count ? T(0) : T(acc[i][j].thread_elements()[1]);
                }
            }
        }
    """,
)

_COMPACTED_GROUPED_WEIGHT_GRAD = mx.fast.metal_kernel(
    name="rfmoe_compacted_grouped_weight_grad",
    input_names=["x", "cotangent", "expert_offsets", "token_indices"],
    output_names=["grad_weight"],
    source=r"""
        uint input_index = thread_position_in_grid.x;
        uint output_index = thread_position_in_grid.y;
        uint expert = thread_position_in_grid.z;
        uint tokens = cotangent_shape[1];
        uint output_size = cotangent_shape[2];
        uint input_size = x_shape[2];
        float value = 0.0f;
        for (uint route = expert_offsets[expert]; route < expert_offsets[expert + 1]; ++route) {
            uint token = token_indices[route];
            ulong input_row = x_shape[0] == 1 ? token : ulong(expert) * tokens + token;
            ulong cotangent_offset = (ulong(expert) * tokens + token) * output_size + output_index;
            value += float(cotangent[cotangent_offset])
                * float(x[input_row * input_size + input_index]);
        }
        ulong offset = (ulong(expert) * output_size + output_index) * input_size + input_index;
        grad_weight[offset] = T(value);
    """,
)


def _run_compacted_weight_grad(
    x: mx.array,
    cotangent: mx.array,
    expert_offsets: mx.array,
    token_indices: mx.array,
) -> mx.array:
    experts, _, outputs = cotangent.shape
    inputs = x.shape[2]
    return _COMPACTED_GROUPED_WEIGHT_GRAD(
        inputs=[x, cotangent, expert_offsets, token_indices],
        template=[("T", x.dtype)],
        grid=(inputs, outputs, experts),
        threadgroup=(min(inputs, 256), 1, 1),
        output_shapes=[(experts, outputs, inputs)],
        output_dtypes=[x.dtype],
    )[0]


def compact_routes(active: mx.array) -> tuple[mx.array, mx.array] | None:
    """Build a static routing table for long aligned sequences, shared across projections."""
    experts, tokens = active.shape
    # Native MLX wins on short sequences and preserves the reduction order
    # of its tail handling for non-tiled lengths.
    if tokens <= 128 or tokens % 32:
        return None
    indices, counts = _COMPACT(
        inputs=[mx.stop_gradient(active)],
        grid=(32, experts, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(experts, tokens), (experts,)],
        output_dtypes=[mx.uint32, mx.uint32],
    )
    return indices, counts


def _mma(a: mx.array, b: mx.array, indices: mx.array, counts: mx.array, mode: str) -> mx.array:
    experts, tokens = indices.shape
    k = a.shape[-1]
    d = b.shape[1] if mode == "forward" else b.shape[2]
    dw = mode == "dw"
    rows = k if dw else tokens
    return _MMA(
        inputs=[a, b, indices, counts],
        template=[
            ("T", a.dtype), ("FWD", mode == "forward"), ("DW", dw),
            ("K", k), ("D", d), ("L", tokens),
        ],
        grid=(d, rows // 32, experts),
        threadgroup=(32, 1, 1),
        output_shapes=[(experts, rows, d)],
        output_dtypes=[a.dtype],
    )[0]


@mx.custom_function
def _sparse_linear(x, weight, indices, counts):
    return _mma(x, weight, indices, counts, "forward")


@_sparse_linear.vjp
def _sparse_vjp(primals, cotangent, _output):
    x, weight, indices, counts = primals
    cotangent = cotangent.astype(x.dtype)
    dx = _mma(cotangent, weight, indices, counts, "dx")
    if x.shape[0] == 1:
        dx = mx.sum(dx, axis=0, keepdims=True)
    dw = _mma(cotangent, x, indices, counts, "dw")
    return dx, dw, mx.zeros_like(indices), mx.zeros_like(counts)


@mx.custom_function
def _gemv(x, weight, active):
    experts, outputs, inputs = weight.shape
    return _GEMV(
        inputs=[x, weight, active],
        template=[("T", x.dtype), ("I", inputs), ("O", outputs)],
        grid=(128 * ((outputs + 3) // 4), experts, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(experts, 1, outputs)],
        output_dtypes=[x.dtype],
    )[0]


@_gemv.vjp
def _gemv_vjp(primals, cotangent, _output):
    x, weight, active = primals
    dy = mx.where(active[..., None], cotangent.astype(x.dtype), 0)
    dx = dy @ weight
    if x.shape[0] == 1:
        dx = mx.sum(dx, axis=0, keepdims=True)
    return dx, dy.swapaxes(-1, -2) * x, mx.zeros_like(active)


def _validate_grouped_linear_inputs(x: mx.array, weight: mx.array, active: mx.array) -> None:
    if x.ndim != 3 or weight.ndim != 3 or active.ndim != 2:
        raise ValueError("expected x [E,T,I], weight [E,O,I], and active [E,T]")
    if x.shape[0] not in (1, weight.shape[0]) or x.shape[1] != active.shape[1]:
        raise ValueError("masked grouped linear shapes do not match")
    if weight.shape[0] != active.shape[0] or x.shape[2] != weight.shape[2]:
        raise ValueError("masked grouped linear shapes do not match")
    if x.dtype != weight.dtype or active.dtype != mx.bool_:
        raise ValueError("inputs and weights must share dtype and active must be bool")


def routed_grouped_linear(
    x: mx.array,
    weight: mx.array,
    active: mx.array,
    routes: tuple[mx.array, mx.array] | None,
) -> mx.array:
    """Dispatch by static shape only. Both feature axes must contain whole MMA tiles."""
    _validate_grouped_linear_inputs(x, weight, active)
    if routes is not None:
        if not isinstance(routes, tuple) or len(routes) != 2:
            raise ValueError("routes must be a (indices, counts) tuple or None")
        indices, counts = routes
        if (
            indices.shape != active.shape
            or indices.dtype != mx.uint32
            or counts.shape != (active.shape[0],)
            or counts.dtype != mx.uint32
        ):
            raise ValueError("routes must be uint32 arrays with shapes (E, T) and (E,)")
    if active.shape[1] == 1 and weight.shape[2] % 4 == 0:
        return _gemv(x, weight, active)
    if routes is None or active.shape[1] % 32 or weight.shape[1] % 32 or weight.shape[2] % 32:
        return mx.where(active[..., None], x @ weight.swapaxes(-1, -2), 0)
    return _sparse_linear(x, weight, *routes)


def masked_grouped_linear(x: mx.array, weight: mx.array, active: mx.array) -> mx.array:
    _validate_grouped_linear_inputs(x, weight, active)
    return routed_grouped_linear(x, weight, active, compact_routes(active))


def _run_compacted_grouped_linear(
    x: mx.array,
    weight: mx.array,
    active: mx.array,
    expert_indices: mx.array,
    token_indices: mx.array,
) -> mx.array:
    experts, tokens = active.shape
    outputs = weight.shape[1]
    if expert_indices.size == 0:
        return mx.zeros((experts, tokens, outputs), dtype=x.dtype)
    selected_x = x[0, token_indices] if x.shape[0] == 1 else x[expert_indices, token_indices]
    selected = mx.squeeze(
        mx.gather_mm(
            selected_x[:, None, :],
            weight.swapaxes(-1, -2),
            rhs_indices=expert_indices,
        ),
        axis=1,
    )
    return mx.zeros((experts, tokens, outputs), dtype=x.dtype).at[expert_indices, token_indices].add(selected)


@mx.custom_function
def compacted_grouped_linear(
    x: mx.array,
    weight: mx.array,
    active: mx.array,
    expert_indices: mx.array,
    token_indices: mx.array,
    expert_offsets: mx.array,
) -> mx.array:
    """Compact host-selected rows forward; use sparse Metal kernels backward."""
    return _run_compacted_grouped_linear(x, weight, active, expert_indices, token_indices)


@compacted_grouped_linear.vjp
def _compacted_grouped_linear_vjp(primals, cotangent, _output):
    x, weight, active, expert_indices, token_indices, expert_offsets = primals
    if expert_indices.size == 0:
        return tuple(mx.zeros_like(value) for value in primals)
    cotangent = cotangent.astype(x.dtype)
    selected_cotangent = cotangent[expert_indices, token_indices]
    selected_grad_x = mx.squeeze(
        mx.gather_mm(
            selected_cotangent[:, None, :],
            weight,
            rhs_indices=expert_indices,
        ),
        axis=1,
    )
    if x.shape[0] == 1:
        grad_x = mx.zeros_like(x[0]).at[token_indices].add(selected_grad_x)[None]
    else:
        grad_x = mx.zeros_like(x).at[expert_indices, token_indices].add(selected_grad_x)
    grad_weight = _run_compacted_weight_grad(x, cotangent, expert_offsets, token_indices)
    return (
        grad_x,
        grad_weight,
        mx.zeros_like(active),
        mx.zeros_like(expert_indices),
        mx.zeros_like(token_indices),
        mx.zeros_like(expert_offsets),
    )


# ---------------------------------------------------------------------------
# Fused M=1 decode path for RFMoE: 4-launch sparse early-exit (packed 2-bit
# ternary or pre-stacked dense weights). Inactive experts exit before reading
# any weight or activation of b_gate / w_up / w_mid / w_down, and without
# running Hadamard/FP8 input preparation.
# ---------------------------------------------------------------------------

_RFMOE_M1_HEADER = _M1_HEADER + r"""
template <bool Hadamard, uint DIM, typename XT>
inline void rfmoe_prep_from_reg(
    thread float *v,
    threadgroup float *xs,
    uint tid,
    uint sg,
    uint lane
) {
    constexpr uint EPT = (DIM + 255u) / 256u;
    constexpr uint SPAN = 32u * EPT;
    constexpr uint XGROUPS = (Hadamard && DIM > SPAN) ? (DIM / SPAN) : 1u;
    if (Hadamard) {
        for (uint h = 1u; h < EPT; h <<= 1u) {
            for (uint k = 0u; k < EPT; ++k) {
                if ((k & h) == 0u) {
                    float a = v[k];
                    float c = v[k + h];
                    v[k] = a + c;
                    v[k + h] = a - c;
                }
            }
        }
        for (uint m = 1u; m < 32u && m * EPT < DIM; m <<= 1u) {
            bool upper = (lane & m) != 0u;
            for (uint k = 0u; k < EPT; ++k) {
                float other = simd_shuffle_xor(v[k], ushort(m));
                v[k] = upper ? other - v[k] : v[k] + other;
            }
        }
        if (XGROUPS > 1u) {
            for (uint k = 0u; k < EPT; ++k) {
                uint i = tid * EPT + k;
                if (i < DIM) xs[i] = v[k];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < XGROUPS) {
                for (uint k = 0u; k < EPT; ++k) {
                    uint offset = (tid * EPT + k) % SPAN;
                    float acc = 0.0f;
                    for (uint g = 0u; g < XGROUPS; ++g) {
                        float term = xs[g * SPAN + offset];
                        acc += (popcount(g & sg) & 1u) ? -term : term;
                    }
                    v[k] = acc;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    float scale = Hadamard ? rsqrt(float(DIM)) : 1.0f;
    for (uint k = 0u; k < EPT; ++k) {
        uint i = tid * EPT + k;
        if (i < DIM) {
            xs[i] = fp8_e4m3_roundtrip(float(XT(v[k] * scale)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <bool Packed, uint DIM, uint GROUP_SIZE, uint ROWS>
struct RfmoeDot;

template <uint DIM, uint GROUP_SIZE, uint ROWS>
struct RfmoeDot<true, DIM, GROUP_SIZE, ROWS> {
    template <typename WtPtr, typename ScPtr>
    static inline void run(
        WtPtr pk,
        ScPtr sc,
        const threadgroup float *xs,
        const thread uint (&rows)[ROWS],
        uint lane,
        thread float (&val)[ROWS]
    ) {
        constexpr uint WORDS = DIM / 16u;
        constexpr uint GROUPS = DIM / GROUP_SIZE;
        float acc[ROWS];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < ROWS; ++r) acc[r] = 0.0f;
        float xsum = 0.0f;
        for (uint w = lane; w < WORDS; w += 32u) {
            float xv[16];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 16u; ++i) {
                float v = xs[w * 16u + i];
                xsum += v;
                xv[i] = v * (1.0f / float(1u << (2u * i)));
            }
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < ROWS; ++r) {
                uint word = pk[ulong(rows[r]) * WORDS + w];
                float s = 0.0f;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 16u; ++i) {
                    s = fma(xv[i], float(word & (3u << (2u * i))), s);
                }
                acc[r] += s;
            }
        }
        xsum = simd_sum(xsum);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < ROWS; ++r) {
            val[r] = (simd_sum(acc[r]) - xsum) * float(sc[ulong(rows[r]) * GROUPS]);
        }
    }
};

template <uint DIM, uint GROUP_SIZE, uint ROWS>
struct RfmoeDot<false, DIM, GROUP_SIZE, ROWS> {
    template <typename WtPtr, typename ScPtr>
    static inline void run(
        WtPtr wt,
        ScPtr sc,
        const threadgroup float *xs,
        const thread uint (&rows)[ROWS],
        uint lane,
        thread float (&val)[ROWS]
    ) {
        (void)sc;
        float acc[ROWS];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < ROWS; ++r) acc[r] = 0.0f;
        if (DIM % 4u == 0u) {
            for (uint i = lane * 4u; i < DIM; i += 128u) {
                float x0 = xs[i];
                float x1 = xs[i + 1u];
                float x2 = xs[i + 2u];
                float x3 = xs[i + 3u];
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < ROWS; ++r) {
                    ulong base = ulong(rows[r]) * DIM + i;
                    float s = fma(x0, float(wt[base]), 0.0f);
                    s = fma(x1, float(wt[base + 1u]), s);
                    s = fma(x2, float(wt[base + 2u]), s);
                    s = fma(x3, float(wt[base + 3u]), s);
                    acc[r] += s;
                }
            }
        } else {
            for (uint i = lane; i < DIM; i += 32u) {
                float xv = xs[i];
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < ROWS; ++r) {
                    acc[r] = fma(xv, float(wt[ulong(rows[r]) * DIM + i]), acc[r]);
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < ROWS; ++r) {
            val[r] = simd_sum(acc[r]);
        }
    }
};
"""


_RFMOE_M1_SCORE = mx.fast.metal_kernel(
    name="rfmoe_m1_score",
    input_names=["x", "a_w", "a_s", "biases", "theta"],
    output_names=["x_prep", "z_prep", "gate_out", "active_out", "raw_out"],
    header=_RFMOE_M1_HEADER,
    source=r"""
        uint e = threadgroup_position_in_grid.y;
        uint lane = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;
        uint tid = sg * 32u + lane;

        constexpr uint EPT_D = (D + 255u) / 256u;
        constexpr uint EPT_R = (R + 255u) / 256u;
        constexpr uint A_W_STRIDE = PACKED ? (D / 16u) : D;
        constexpr uint A_S_STRIDE = PACKED ? (D / GROUP_D) : 1u;

        threadgroup float xs[D];
        threadgroup float tg_z[R];
        threadgroup float red[8];
        threadgroup uint tg_act;

        float vx[EPT_D];
        for (uint k = 0u; k < EPT_D; ++k) {
            uint i = tid * EPT_D + k;
            vx[k] = i < D ? float(x[i]) : 0.0f;
        }
        if (NORM_SCORES) {
            if (e == 0u) {
                float raw_v[EPT_D];
                for (uint k = 0u; k < EPT_D; ++k) raw_v[k] = vx[k];
                rfmoe_prep_from_reg<HADAMARD_X, D, T>(raw_v, xs, tid, sg, lane);
                for (uint i = tid; i < D; i += 256u) x_prep[i] = xs[i];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            float ss = 0.0f;
            for (uint k = 0u; k < EPT_D; ++k) ss += vx[k] * vx[k];
            ss = simd_sum(ss);
            if (lane == 0u) red[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float total = 0.0f;
            for (uint j = 0u; j < 8u; ++j) total += red[j];
            float inv = rsqrt(total / float(D) + 1e-6f);
            for (uint k = 0u; k < EPT_D; ++k) {
                uint i = tid * EPT_D + k;
                vx[k] = i < D ? float(T(vx[k] * inv)) : 0.0f;
            }
            rfmoe_prep_from_reg<HADAMARD_X, D, T>(vx, xs, tid, sg, lane);
        } else {
            rfmoe_prep_from_reg<HADAMARD_X, D, T>(vx, xs, tid, sg, lane);
            if (e == 0u) {
                for (uint i = tid; i < D; i += 256u) x_prep[i] = xs[i];
            }
        }

        auto aw_e = a_w + ulong(e) * R * A_W_STRIDE;
        auto as_e = a_s + ulong(e) * R * A_S_STRIDE;
        for (uint r = sg; r < R; r += 8u) {
            uint rows[1] = {r};
            float val[1];
            RfmoeDot<PACKED, D, GROUP_D, 1u>::run(aw_e, as_e, xs, rows, lane, val);
            if (lane == 0u) tg_z[r] = float(T(val[0]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float zss = 0.0f;
        for (uint i = tid; i < R; i += 256u) {
            float zv = tg_z[i];
            zss += zv * zv;
        }
        zss = simd_sum(zss);
        if (lane == 0u) red[sg] = zss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float total = 0.0f;
            for (uint j = 0u; j < 8u; ++j) total += red[j];
            float raw_s = sqrt(total + 1e-12f);
            float gate_e = float(T(max(raw_s - biases[e], 0.0f)));
            bool act_e = gate_e >= theta[0];
            gate_out[e] = T(gate_e);
            raw_out[e] = T(raw_s);
            active_out[e] = act_e;
            tg_act = act_e ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!tg_act) return;

        float vz[EPT_R];
        for (uint k = 0u; k < EPT_R; ++k) {
            uint i = tid * EPT_R + k;
            vz[k] = i < R ? tg_z[i] : 0.0f;
        }
        rfmoe_prep_from_reg<HADAMARD_Z, R, T>(vz, tg_z, tid, sg, lane);
        for (uint i = tid; i < R; i += 256u) {
            z_prep[ulong(e) * R + i] = tg_z[i];
        }
    """,
)


_RFMOE_M1_UP_BGATE = mx.fast.metal_kernel(
    name="rfmoe_m1_up_bgate",
    input_names=["x_prep", "z_prep", "b_w", "b_s", "u_w", "u_s", "active"],
    output_names=["h_raw"],
    header=_RFMOE_M1_HEADER,
    source=r"""
        uint e = threadgroup_position_in_grid.y;
        if (!active[e]) return;

        constexpr uint ROWS = 4u;
        constexpr uint B_W_STRIDE = PACKED ? (R / 16u) : R;
        constexpr uint B_S_STRIDE = PACKED ? (R / GROUP_R) : 1u;
        constexpr uint U_W_STRIDE = PACKED ? (D / 16u) : D;
        constexpr uint U_S_STRIDE = PACKED ? (D / GROUP_D) : 1u;

        uint lane = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;
        uint tid = sg * 32u + lane;
        uint o0 = (threadgroup_position_in_grid.x * 8u + sg) * ROWS;

        threadgroup float xs[D];
        threadgroup float zs[R];
        for (uint i = tid; i < D; i += 256u) xs[i] = x_prep[i];
        for (uint i = tid; i < R; i += 256u) zs[i] = z_prep[ulong(e) * R + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint rows[ROWS];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < ROWS; ++r) rows[r] = min(o0 + r, uint(EXP_DIM - 1u));

        auto bw_e = b_w + ulong(e) * EXP_DIM * B_W_STRIDE;
        auto bs_e = b_s + ulong(e) * EXP_DIM * B_S_STRIDE;
        auto uw_e = u_w + ulong(e) * EXP_DIM * U_W_STRIDE;
        auto us_e = u_s + ulong(e) * EXP_DIM * U_S_STRIDE;

        float b_val[ROWS];
        float u_val[ROWS];
        RfmoeDot<PACKED, R, GROUP_R, ROWS>::run(bw_e, bs_e, zs, rows, lane, b_val);
        RfmoeDot<PACKED, D, GROUP_D, ROWS>::run(uw_e, us_e, xs, rows, lane, u_val);

        if (lane == 0u) {
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < ROWS; ++r) {
                uint o = o0 + r;
                if (o < EXP_DIM) {
                    float bv = float(T(b_val[r]));
                    float g = float(T(1.0f / (1.0f + exp(-bv))));
                    float uv = float(T(u_val[r]));
                    h_raw[ulong(e) * EXP_DIM + o] = T(g * uv);
                }
            }
        }
    """,
)


_RFMOE_M1_MID = mx.fast.metal_kernel(
    name="rfmoe_m1_mid",
    input_names=["h_raw", "m_w", "m_s", "active"],
    output_names=["m_raw"],
    header=_RFMOE_M1_HEADER,
    source=r"""
        uint e = threadgroup_position_in_grid.y;
        if (!active[e]) return;

        constexpr uint ROWS = 4u;
        constexpr uint EPT_H = (EXP_DIM + 255u) / 256u;
        constexpr uint M_W_STRIDE = PACKED ? (EXP_DIM / 16u) : EXP_DIM;
        constexpr uint M_S_STRIDE = PACKED ? (EXP_DIM / GROUP_H) : 1u;

        uint lane = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;
        uint tid = sg * 32u + lane;
        uint o0 = (threadgroup_position_in_grid.x * 8u + sg) * ROWS;

        threadgroup float xs[EXP_DIM];
        const device T *he = h_raw + ulong(e) * EXP_DIM;
        float vh[EPT_H];
        for (uint k = 0u; k < EPT_H; ++k) {
            uint i = tid * EPT_H + k;
            vh[k] = i < EXP_DIM ? float(he[i]) : 0.0f;
        }
        rfmoe_prep_from_reg<HADAMARD_H, EXP_DIM, T>(vh, xs, tid, sg, lane);

        uint rows[ROWS];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < ROWS; ++r) rows[r] = min(o0 + r, uint(EXP_DIM - 1u));

        auto mw_e = m_w + ulong(e) * EXP_DIM * M_W_STRIDE;
        auto ms_e = m_s + ulong(e) * EXP_DIM * M_S_STRIDE;

        float m_val[ROWS];
        RfmoeDot<PACKED, EXP_DIM, GROUP_H, ROWS>::run(mw_e, ms_e, xs, rows, lane, m_val);

        if (lane == 0u) {
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < ROWS; ++r) {
                uint o = o0 + r;
                if (o < EXP_DIM) {
                    float mv = float(T(m_val[r]));
                    m_raw[ulong(e) * EXP_DIM + o] = T(mv / (1.0f + exp(-mv)));
                }
            }
        }
    """,
)


_RFMOE_M1_DOWN_SUM = mx.fast.metal_kernel(
    name="rfmoe_m1_down_sum",
    input_names=["m_raw", "d_w", "d_s", "gate", "active"],
    output_names=["out"],
    header=_RFMOE_M1_HEADER,
    source=r"""
        constexpr uint ROWS = 4u;
        constexpr uint EPT_H = (EXP_DIM + 255u) / 256u;
        constexpr uint D_W_STRIDE = PACKED ? (EXP_DIM / 16u) : EXP_DIM;
        constexpr uint D_S_STRIDE = PACKED ? (EXP_DIM / GROUP_H) : 1u;

        uint lane = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;
        uint tid = sg * 32u + lane;
        uint o0 = (threadgroup_position_in_grid.x * 8u + sg) * ROWS;

        uint rows[ROWS];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < ROWS; ++r) rows[r] = min(o0 + r, uint(D - 1u));

        threadgroup float xs[EXP_DIM];
        float total[ROWS];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < ROWS; ++r) total[r] = 0.0f;

        for (uint e = 0u; e < E; ++e) {
            if (!active[e]) continue;
            const device T *me = m_raw + ulong(e) * EXP_DIM;
            float vm[EPT_H];
            for (uint k = 0u; k < EPT_H; ++k) {
                uint i = tid * EPT_H + k;
                vm[k] = i < EXP_DIM ? float(me[i]) : 0.0f;
            }
            rfmoe_prep_from_reg<HADAMARD_M, EXP_DIM, T>(vm, xs, tid, sg, lane);

            auto dw_e = d_w + ulong(e) * D * D_W_STRIDE;
            auto ds_e = d_s + ulong(e) * D * D_S_STRIDE;
            float d_val[ROWS];
            RfmoeDot<PACKED, EXP_DIM, GROUP_H, ROWS>::run(dw_e, ds_e, xs, rows, lane, d_val);

            float ge = float(gate[e]);
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < ROWS; ++r) {
                total[r] += float(T(ge * float(T(d_val[r]))));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane == 0u) {
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < ROWS; ++r) {
                uint o = o0 + r;
                if (o < D) out[o] = T(total[r]);
            }
        }
    """,
)


@lru_cache(maxsize=64)
def _theta_scalar(value: float) -> mx.array:
    return mx.array([value], dtype=mx.float32)


def rfmoe_m1_forward(
    x: mx.array,
    a_w: mx.array,
    a_s: mx.array,
    b_w: mx.array,
    b_s: mx.array,
    u_w: mx.array,
    u_s: mx.array,
    m_w: mx.array,
    m_s: mx.array,
    d_w: mx.array,
    d_s: mx.array,
    biases: mx.array,
    theta: float,
    *,
    num_experts: int,
    hidden_dim: int,
    expert_dim: int,
    rank: int,
    packed: bool,
    group_d: int,
    group_r: int,
    group_h: int,
    norm_scores: bool,
    hadamard_x: bool,
    hadamard_z: bool,
    hadamard_h: bool,
    hadamard_m: bool,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Fused 4-launch sparse early-exit RFMoE forward for single-token decode (M=1).

    Returns ``(output [1, D], gate_stack [E, 1], hard_density [], raw_score [E, 1])``.
    """
    if max(hidden_dim, expert_dim, rank) > M1_PREP_MAX_DIM:
        raise ValueError(f"rfmoe_m1_forward supports dims <= {M1_PREP_MAX_DIM}")
    dtype = x.dtype
    w_dtype = a_w.dtype
    theta_arr = _theta_scalar(float(theta))

    x_prep, z_prep, gate_stack, active, raw_score = _RFMOE_M1_SCORE(
        inputs=[x, a_w, a_s, biases, theta_arr],
        template=[
            ("T", dtype),
            ("WT", w_dtype),
            ("PACKED", packed),
            ("D", hidden_dim),
            ("R", rank),
            ("GROUP_D", group_d),
            ("NORM_SCORES", norm_scores),
            ("HADAMARD_X", hadamard_x),
            ("HADAMARD_Z", hadamard_z),
        ],
        grid=(256, num_experts, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[
            (hidden_dim,),
            (num_experts, rank),
            (num_experts, 1),
            (num_experts, 1),
            (num_experts, 1),
        ],
        output_dtypes=[mx.float32, mx.float32, dtype, mx.bool_, dtype],
    )

    h_tiles = (expert_dim + 31) // 32
    h_raw = _RFMOE_M1_UP_BGATE(
        inputs=[x_prep, z_prep, b_w, b_s, u_w, u_s, active],
        template=[
            ("T", dtype),
            ("WT", w_dtype),
            ("PACKED", packed),
            ("D", hidden_dim),
            ("R", rank),
            ("EXP_DIM", expert_dim),
            ("GROUP_D", group_d),
            ("GROUP_R", group_r),
        ],
        grid=(256 * h_tiles, num_experts, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(num_experts, expert_dim)],
        output_dtypes=[dtype],
    )[0]

    m_raw = _RFMOE_M1_MID(
        inputs=[h_raw, m_w, m_s, active],
        template=[
            ("T", dtype),
            ("WT", w_dtype),
            ("PACKED", packed),
            ("EXP_DIM", expert_dim),
            ("GROUP_H", group_h),
            ("HADAMARD_H", hadamard_h),
        ],
        grid=(256 * h_tiles, num_experts, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(num_experts, expert_dim)],
        output_dtypes=[dtype],
    )[0]

    d_tiles = (hidden_dim + 31) // 32
    out = _RFMOE_M1_DOWN_SUM(
        inputs=[m_raw, d_w, d_s, gate_stack, active],
        template=[
            ("T", dtype),
            ("WT", w_dtype),
            ("PACKED", packed),
            ("E", num_experts),
            ("D", hidden_dim),
            ("EXP_DIM", expert_dim),
            ("GROUP_H", group_h),
            ("HADAMARD_M", hadamard_m),
        ],
        grid=(256 * d_tiles, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, hidden_dim)],
        output_dtypes=[dtype],
    )[0]

    return out, gate_stack, mx.mean(active), raw_score
