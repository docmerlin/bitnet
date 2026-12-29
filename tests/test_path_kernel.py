"""Compiled PaTH solves and their pullbacks against differentiable MLX."""

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_path_kernel import (
    _LOWER_SOLVE,
    _UPPER_TRANSPOSE_SOLVE,
    _run_kernel,
    path_triangular_solve,
    path_triangular_solve_transpose,
    path_triangular_solve_unit_diag,
    reference_triangular_solve,
    reference_triangular_solve_transpose,
)


SIZES = (1, 7, 16, 32, 48, 64, 80, 96, 120, 128, 256)


def _compiled_vjp(solve):
    @mx.compile
    def run(matrix, rhs, cotangent):
        (output,), (grad_matrix, grad_rhs) = mx.vjp(solve, [matrix, rhs], [cotangent])
        return output, grad_matrix, grad_rhs

    return run


_forward = _compiled_vjp(path_triangular_solve)
_transpose = _compiled_vjp(path_triangular_solve_transpose)
_unit_diag = _compiled_vjp(path_triangular_solve_unit_diag)


def _check(actual, expected):
    for value, ref in zip(actual, expected, strict=True):
        assert value.shape == ref.shape
        assert value.dtype == mx.float32
        assert mx.allclose(value, ref, atol=1e-4, rtol=1e-4).item()
        # Also bound the relative error across the whole tensor, including
        # cancellation-prone entries of the aligned system's matrix gradient.
        error = mx.linalg.norm(value - ref)
        assert (error <= 1e-5 * mx.linalg.norm(ref)).item()
    assert mx.all(mx.triu(actual[1], k=1) == 0).item()


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("aligned", [False, True], ids=["dense", "aligned"])
def test_path_compiled_solves_and_vjps(size, aligned):
    mx.random.seed(size)
    if aligned:
        # Nearly parallel Householder vectors make the strict lower entries
        # approach beta. This is unstable for powers of the lower triangle.
        w = mx.random.normal((1, 8)) + 0.01 * mx.random.normal((size, 8))
        w = w / mx.linalg.norm(w, axis=-1, keepdims=True)
        beta = mx.random.uniform(low=1.94, high=1.96, shape=(size,))
        matrix = mx.eye(size) + mx.tril(beta[:, None] * (w @ w.T), k=-1)
        rhs = mx.eye(size) * beta[:, None]
    else:
        # Non-unit pivots and a nonzero upper triangle, which must be ignored.
        diagonal = mx.random.uniform(low=0.75, high=1.25, shape=(size,))
        matrix = mx.eye(size) * diagonal + 0.04 * mx.random.normal((size, size))
        rhs = mx.random.normal(matrix.shape)
    cotangent = mx.random.normal(matrix.shape) / size**0.5
    for solve, reference in (
        (_forward, reference_triangular_solve),
        (_transpose, reference_triangular_solve_transpose),
    ):
        (output,), (da, db) = mx.vjp(reference, [matrix, rhs], [cotangent])
        _check(solve(matrix, rhs, cotangent), (output, da, db))
        if aligned and solve is _forward:
            actual = _unit_diag(matrix, beta, cotangent)
            _check(actual, (output, mx.tril(da, k=-1), mx.diagonal(db)))
            assert mx.all(mx.triu(actual[0], k=1) == 0).item()


def test_path_batched_strided_partial_tiles():
    mx.random.seed(17)
    n = 17
    shape = (2, 1, 3, n, n)
    matrix = (mx.eye(n) + 0.03 * mx.random.normal(shape)).swapaxes(-1, -2)
    rhs = mx.random.normal(shape).swapaxes(-1, -2)
    beta = mx.random.normal(shape[:-1])
    cotangent = mx.random.normal(shape)

    @mx.compile
    def direct(a, b):
        return _run_kernel(_LOWER_SOLVE, a, b), _run_kernel(_UPPER_TRANSPOSE_SOLVE, a, b)

    x, xt = direct(matrix, rhs)
    assert mx.allclose(x, reference_triangular_solve(matrix, rhs), atol=1e-5).item()
    assert mx.allclose(xt, reference_triangular_solve_transpose(matrix, rhs), atol=1e-5).item()

    def unit_reference(a, b):
        return reference_triangular_solve(mx.eye(n) + mx.tril(a, k=-1), mx.eye(n) * b[..., None])

    (output,), grads = mx.vjp(unit_reference, [matrix, beta], [cotangent])
    _check(_unit_diag(matrix, beta, cotangent), (output, *grads))


def test_path_large_partial_tile_without_threadgroup_cache():
    n = 1025
    matrix = mx.eye(n) + 0.25 * mx.eye(n, k=-1)
    rhs = mx.eye(n)
    x = mx.compile(path_triangular_solve)(matrix, rhs)
    xt = mx.compile(path_triangular_solve_transpose)(matrix, rhs)
    assert mx.allclose(matrix @ x, rhs, atol=1e-6).item()
    assert mx.allclose(xt, x.T, atol=1e-6).item()


def test_path_mixed_pivots():
    # A reciprocal can underflow even when the quotient is well scaled.
    diagonal = mx.array([1.0, -2.0, 1e38, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0])
    matrix = mx.eye(9) * diagonal
    for solve in (path_triangular_solve, path_triangular_solve_transpose):
        assert mx.allclose(mx.compile(solve)(matrix, matrix), mx.eye(9)).item()
