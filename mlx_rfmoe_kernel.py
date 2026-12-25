"""Differentiable sparse grouped linear Metal kernels for MLX RFMoE."""

from __future__ import annotations

import mlx.core as mx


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
    if active.shape[1] == 1 and weight.shape[2] % 128 == 0:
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
