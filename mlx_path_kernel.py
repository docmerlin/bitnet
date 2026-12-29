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
