"""Custom MLX Metal triangular solve used by PaTH-FoX."""

from __future__ import annotations

import mlx.core as mx


_SOLVE_HEADER = r"""
#include <metal_simdgroup_matrix>

// Lane bits 0 and 3 select the column pair. Replace the remaining bits
// with the pivot row to broadcast both solved values down those columns.
template <bool Unit>
inline float2 solve_diagonal(float2 y, float d, thread const float* coeff, uint lane) {
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 7; ++k) {
        ushort pivot = (lane & 9) | ((k & 3) << 1) | ((k & 4) << 2);
        float2 z = simd_shuffle(Unit ? y : y / d, pivot);
        y = fma(-coeff[k], z, y);
    }
    return Unit ? y : y / d;
}
"""

# One SIMD group owns eight RHS columns throughout the solve. The two
# elements of an Apple 8x8 fragment in each lane stay in that lane across
# iterations, including when the solution becomes the right operand of MMA.
_SOLVE_SOURCE = r"""
    constexpr ulong N = SIZE;
    uint lane = thread_index_in_simdgroup;
    uint r = ((lane >> 1) & 3) + ((lane >> 2) & 4);
    uint c = ((lane & 1) << 1) + ((lane >> 1) & 4);
    uint column = threadgroup_position_in_grid.x * 8;
    ulong batch = threadgroup_position_in_grid.y;
    ulong base = batch * N * N;
    auto L = matrix + base;
    auto B = rhs + (DIAG ? batch * N : base);
    auto X = solution + base;
    constexpr uint blocks = (N + 7) / 8;
    constexpr bool full = N % 8 == 0;
    using Frag = simdgroup_float8x8;

    // Eight columns use 32 bytes per row. Beyond 32 KiB, read our own
    // output pairs back instead. Neither path reads another lane's stores.
    constexpr bool cache = N <= 1024;
    threadgroup float2 solved[cache ? blocks * 32 : 1];

    // For diagonal RHS the entire panel above the diagonal is zero.
    uint start = DIAG ? column : 0;
    for (uint i = 0; i < start; i += 8) {
        if (full || i+r < N) {
            if (full || column+c < N) X[(i+r)*N + column+c] = 0;
            if (full || column+c+1 < N) X[(i+r)*N + column+c+1] = 0;
        }
    }
    // Reverse both axes of L^T and the rows of B for backward substitution.
    // Pad partial diagonal tiles with identity and all other tails with zero.
    for (uint i = start; i < blocks*8; i += 8) {
        uint row = TRANS ? N-1-i-r : i+r;
        bool valid = full || i+r < N;
        float d = UNIT || !valid ? 1.0f : L[row*N + row];
        float coeff[7];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 7; ++k) {
            uint j = TRANS ? N-1-i-k : i+k;
            coeff[k] = valid && k < r ? L[TRANS ? j*N + row : row*N + j] : 0;
        }
        Frag acc;
        #pragma clang loop unroll(full)
        for (uint v = 0; v < 2; ++v) {
            uint col = column+c+v;
            acc.thread_elements()[v] = DIAG
                ? (valid && row == col ? B[row] : 0)
                : (valid && (full || col < N) ? B[row*N + col] : 0);
        }

        // Residual B_i - sum(L_ij X_j), for fully solved blocks j < i.
        for (uint j = start; j < i; j += 8) {
            Frag a, x;
            uint prev = TRANS ? N-1-j-r : j+r;
            #pragma clang loop unroll(full)
            for (uint v = 0; v < 2; ++v) {
                uint k = TRANS ? N-1-j-c-v : j+c+v;
                a.thread_elements()[v] = valid ? -L[TRANS ? k*N + row : row*N + k] : 0;
                x.thread_elements()[v] = cache ? solved[(j/8)*32 + lane][v]
                    : (full || column+c+v < N ? X[prev*N + column+c+v] : 0);
            }
            simdgroup_multiply_accumulate(acc, a, x, acc);
        }

        // The common PaTH case skips divisions even with a dense RHS.
        // The branch must be uniform across the SIMD group for the shuffles.
        float2 y = float2(acc.thread_elements()[0], acc.thread_elements()[1]);
        if (UNIT || simd_all(d == 1.0f))
            y = solve_diagonal<true>(y, d, coeff, lane);
        else
            y = solve_diagonal<false>(y, d, coeff, lane);
        if (cache) solved[(i/8)*32 + lane] = y;
        if (valid) {
            if (full || column+c < N) X[row*N + column+c] = y.x;
            if (full || column+c+1 < N) X[row*N + column+c+1] = y.y;
        }
    }
"""


def _make_solve(name, *, transpose=False, unit=False):
    kernel = mx.fast.metal_kernel(
        name=name,
        input_names=["matrix", "rhs"],
        output_names=["solution"],
        header=_SOLVE_HEADER,
        source=(
            f"constexpr bool TRANS = {int(transpose)}, UNIT = {int(unit)};\n"
            "constexpr bool DIAG = UNIT && !TRANS;\n"
            + _SOLVE_SOURCE
        ),
    )

    # Keep the original Metal callable's per-column grid interface for callers
    # that launch _LOWER_SOLVE / _UPPER_TRANSPOSE_SOLVE directly.
    def launch(*, inputs, grid, threadgroup, template=None, **kwargs):
        size = inputs[0].shape[-1]
        return kernel(
            inputs=inputs,
            template=[*(template or ()), ("SIZE", size)],
            grid=(32 * ((size + 7) // 8), grid[1], grid[2]),
            threadgroup=(32, 1, 1),
            **kwargs,
        )

    return launch


_LOWER_SOLVE = _make_solve("path_lower_triangular_solve")
_UPPER_TRANSPOSE_SOLVE = _make_solve("path_upper_transpose_triangular_solve", transpose=True)
_UNIT_DIAG_SOLVE = _make_solve("path_unit_diag_solve", unit=True)
_UNIT_TRANSPOSE_SOLVE = _make_solve("path_unit_transpose_solve", transpose=True, unit=True)


def _run_kernel(kernel, matrix: mx.array, rhs: mx.array) -> mx.array:
    if matrix.dtype != mx.float32 or rhs.dtype != mx.float32:
        raise ValueError("PaTH Metal solve requires float32 inputs")
    if matrix.ndim < 2 or matrix.shape[-1] != matrix.shape[-2]:
        raise ValueError("matrix must have shape [..., N, N]")
    if kernel is _UNIT_DIAG_SOLVE:
        if rhs.shape != matrix.shape[:-1]:
            raise ValueError("beta_diag must have shape [..., N]")
    elif matrix.shape != rhs.shape:
        raise ValueError("matrix and rhs must have matching [..., N, N] shapes")
    size = matrix.shape[-1]
    if size < 1:
        raise ValueError("matrix size must be positive")
    if not matrix.size:
        return mx.zeros_like(matrix)
    batches = matrix.size // (size * size)
    return kernel(
        inputs=[matrix, rhs],
        template=[("T", mx.float32)],
        grid=(size, batches, 1),
        threadgroup=(min(size, 256), 1, 1),
        output_shapes=[matrix.shape],
        output_dtypes=[mx.float32],
    )[0]


@mx.custom_function
def path_triangular_solve(matrix: mx.array, rhs: mx.array) -> mx.array:
    return _run_kernel(_LOWER_SOLVE, matrix, rhs)


@path_triangular_solve.vjp
def _path_triangular_solve_vjp(primals, cotangent, output):
    matrix, _ = primals
    grad_rhs = _run_kernel(_UPPER_TRANSPOSE_SOLVE, matrix, cotangent)
    grad_matrix = mx.tril(-(grad_rhs @ output.swapaxes(-1, -2)))
    return grad_matrix, grad_rhs


@mx.custom_function
def path_triangular_solve_unit_diag(matrix: mx.array, beta_diag: mx.array) -> mx.array:
    """Solve (I + tril(matrix, -1)) X = diag(beta_diag) for beta_diag [..., N].

    Only the strict lower triangle of matrix participates in the solve and VJP.
    """
    return _run_kernel(_UNIT_DIAG_SOLVE, matrix, beta_diag)


@path_triangular_solve_unit_diag.vjp
def _path_triangular_solve_unit_diag_vjp(primals, cotangent, output):
    matrix, _ = primals
    grad_rhs = _run_kernel(_UNIT_TRANSPOSE_SOLVE, matrix, cotangent)
    grad_matrix = mx.tril(-(grad_rhs @ output.swapaxes(-1, -2)), k=-1)
    return grad_matrix, mx.diagonal(grad_rhs, axis1=-2, axis2=-1)


@mx.custom_function
def path_triangular_solve_transpose(matrix: mx.array, rhs: mx.array) -> mx.array:
    """Solve ``L^T X = B`` for lower-triangular ``L`` (inference last-row path)."""
    return _run_kernel(_UPPER_TRANSPOSE_SOLVE, matrix, rhs)


@path_triangular_solve_transpose.vjp
def _path_triangular_solve_transpose_vjp(primals, cotangent, output):
    matrix, _ = primals
    grad_rhs = _run_kernel(_LOWER_SOLVE, matrix, cotangent)
    grad_matrix = mx.tril(-(output @ grad_rhs.swapaxes(-1, -2)))
    return grad_matrix, grad_rhs


def reference_triangular_solve(matrix: mx.array, rhs: mx.array) -> mx.array:
    """Differentiable MLX fallback used for parity tests."""
    rows = []
    for index in range(matrix.shape[-1]):
        row = rhs[..., index : index + 1, :]
        if rows:
            previous = mx.stack(rows, axis=-2)
            row = row - matrix[..., index : index + 1, :index] @ previous
        row = row / matrix[..., index : index + 1, index : index + 1]
        rows.append(mx.squeeze(row, axis=-2))
    return mx.stack(rows, axis=-2)


def reference_triangular_solve_transpose(matrix: mx.array, rhs: mx.array) -> mx.array:
    """Solve ``L^T X = B`` with a pure-MLX fallback."""
    # Substitute whole rows, just as in the forward reference. Building one
    # MLX graph per column makes large parity checks prohibitively expensive.
    rows = []
    for index in reversed(range(matrix.shape[-1])):
        row = rhs[..., index : index + 1, :]
        if rows:
            previous = mx.stack(rows[::-1], axis=-2)
            tail = matrix[..., index + 1 :, index : index + 1]
            row = row - tail.swapaxes(-1, -2) @ previous
        row = row / matrix[..., index : index + 1, index : index + 1]
        rows.append(mx.squeeze(row, axis=-2))
    return mx.stack(rows[::-1], axis=-2)


# ---------------------------------------------------------------------------
# Fused PaTH causal logits + forget-prefix + FP32 softmax -> probs (BF16/FP32)
# ---------------------------------------------------------------------------

_PATH_CAUSAL_SOFTMAX_FWD = mx.fast.metal_kernel(
    name="path_causal_softmax_fwd",
    input_names=["qk", "corr", "prefix", "scale_arr", "seg_ids"],
    output_names=["probs"],
    source=r"""
    constexpr uint N = SIZE;
    uint lane = thread_index_in_simdgroup;
    uint row = threadgroup_position_in_grid.x;
    uint bh = threadgroup_position_in_grid.y;
    ulong row_base = (ulong(bh) * N + row) * N;
    ulong p_base = ulong(bh) * N;
    ulong seg_base = ulong(bh / HEADS) * N;
    int seg_i = HAS_SEG ? seg_ids[seg_base + row] : 0;
    float sc = float(scale_arr[0]);
    float pi = float(prefix[p_base + row]);

    // Fast register-cached path when N <= 256 (at most 8 elements per SIMD lane).
    if constexpr (N <= 256) {
        float vals[8];
        float m = -INFINITY;
        uint cnt = 0;
        for (uint j = lane; j <= row; j += 32) {
            if constexpr (HAS_SEG) {
                if (seg_ids[seg_base + j] != seg_i) {
                    vals[cnt++] = -INFINITY;
                    continue;
                }
            }
            float l = (float(qk[row_base + j]) - float(corr[row_base + j])) * sc
                      + (pi - float(prefix[p_base + j]));
            vals[cnt++] = l;
            m = max(m, l);
        }
        m = simd_max(m);
        float s = 0.0f;
        for (uint k = 0; k < cnt; ++k) {
            float e = (vals[k] == -INFINITY) ? 0.0f : exp(vals[k] - m);
            vals[k] = e;
            s += e;
        }
        s = simd_sum(s);
        float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
        uint idx = 0;
        for (uint j = lane; j < N; j += 32) {
            probs[row_base + j] = (j <= row) ? T_OUT(vals[idx++] * inv_s) : T_OUT(0.0f);
        }
    } else {
        float m = -INFINITY;
        for (uint j = lane; j <= row; j += 32) {
            if constexpr (HAS_SEG) {
                if (seg_ids[seg_base + j] != seg_i) continue;
            }
            float l = (float(qk[row_base + j]) - float(corr[row_base + j])) * sc
                      + (pi - float(prefix[p_base + j]));
            m = max(m, l);
        }
        m = simd_max(m);
        float s = 0.0f;
        for (uint j = lane; j <= row; j += 32) {
            if constexpr (HAS_SEG) {
                if (seg_ids[seg_base + j] != seg_i) continue;
            }
            float l = (float(qk[row_base + j]) - float(corr[row_base + j])) * sc
                      + (pi - float(prefix[p_base + j]));
            s += exp(l - m);
        }
        s = simd_sum(s);
        float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
        for (uint j = lane; j < N; j += 32) {
            if (j <= row && (!HAS_SEG || seg_ids[seg_base + j] == seg_i)) {
                float l = (float(qk[row_base + j]) - float(corr[row_base + j])) * sc
                          + (pi - float(prefix[p_base + j]));
                probs[row_base + j] = T_OUT(exp(l - m) * inv_s);
            } else {
                probs[row_base + j] = T_OUT(0.0f);
            }
        }
    }
    """,
)

_PATH_CAUSAL_SOFTMAX_BWD = mx.fast.metal_kernel(
    name="path_causal_softmax_bwd",
    input_names=["probs", "dprobs"],
    output_names=["dlogits"],
    source=r"""
    constexpr uint N = SIZE;
    uint lane = thread_index_in_simdgroup;
    uint row = threadgroup_position_in_grid.x;
    uint bh = threadgroup_position_in_grid.y;
    ulong row_base = (ulong(bh) * N + row) * N;

    if constexpr (N <= 256) {
        float ps[8], ds[8];
        float dot = 0.0f;
        uint cnt = 0;
        for (uint j = lane; j <= row; j += 32) {
            float p = float(probs[row_base + j]);
            float d = float(dprobs[row_base + j]);
            ps[cnt] = p;
            ds[cnt] = d;
            cnt++;
            dot += p * d;
        }
        dot = simd_sum(dot);
        uint idx = 0;
        for (uint j = lane; j < N; j += 32) {
            if (j <= row) {
                dlogits[row_base + j] = ps[idx] * (ds[idx] - dot);
                idx++;
            } else {
                dlogits[row_base + j] = 0.0f;
            }
        }
    } else {
        float dot = 0.0f;
        for (uint j = lane; j <= row; j += 32) {
            dot += float(probs[row_base + j]) * float(dprobs[row_base + j]);
        }
        dot = simd_sum(dot);
        for (uint j = lane; j < N; j += 32) {
            if (j <= row) {
                float p = float(probs[row_base + j]);
                dlogits[row_base + j] = p * (float(dprobs[row_base + j]) - dot);
            } else {
                dlogits[row_base + j] = 0.0f;
            }
        }
    }
    """,
)


def path_causal_softmax(
    qk: mx.array,
    corr: mx.array,
    prefix: mx.array,
    scale: float,
    out_dtype,
    segment_ids: mx.array | None = None,
) -> mx.array:
    """Fused causal ``softmax((qk - corr) * scale + prefix_i - prefix_j)`` -> ``out_dtype``.

    Optionally enforces per-batch ``segment_ids`` (``[B, N]`` int32) inside the
    same Metal pass so padded/packed H-Net sequences never fall back to unfused
    FP32 softmax.
    """
    scale_arr = mx.array([float(scale)], dtype=mx.float32)
    has_seg = segment_ids is not None
    seg_in = (
        mx.contiguous(segment_ids.astype(mx.int32))
        if has_seg
        else mx.zeros((1,), dtype=mx.int32)
    )
    heads = int(qk.shape[1]) if qk.ndim >= 4 else 1

    @mx.custom_function
    def _op(qk_in: mx.array, corr_in: mx.array, pref_in: mx.array) -> mx.array:
        n = qk_in.shape[-1]
        bh = qk_in.size // (n * n)
        return _PATH_CAUSAL_SOFTMAX_FWD(
            inputs=[qk_in, corr_in, pref_in.astype(mx.float32), scale_arr, seg_in],
            template=[
                ("T_IN", qk_in.dtype),
                ("T_OUT", out_dtype),
                ("SIZE", n),
                ("HEADS", heads),
                ("HAS_SEG", has_seg),
            ],
            grid=(n * 32, bh, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[qk_in.shape],
            output_dtypes=[out_dtype],
        )[0]

    @_op.vjp
    def _op_vjp(primals, cotangent, output):
        qk_in, corr_in, pref_in = primals
        n = qk_in.shape[-1]
        bh = qk_in.size // (n * n)
        dlogits = _PATH_CAUSAL_SOFTMAX_BWD(
            inputs=[output, cotangent.astype(output.dtype)],
            template=[("T_OUT", output.dtype), ("SIZE", n)],
            grid=(n * 32, bh, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[qk_in.shape],
            output_dtypes=[mx.float32],
        )[0]
        dqk = (dlogits * scale_arr).astype(qk_in.dtype)
        dcorr = (-dqk).astype(corr_in.dtype)
        # sum_j dlogits[i, j] == 0 identically (softmax shift invariance), so
        # d/d(prefix[k]) = 0 - sum_{i >= k} dlogits[i, k] = -sum_i dlogits[i, k].
        dpref = (-mx.sum(dlogits, axis=-2)).astype(pref_in.dtype)
        return dqk, dcorr, dpref

    return _op(qk, corr, prefix)
