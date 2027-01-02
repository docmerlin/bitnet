"""Parity and correctness checks for MLX C-MUD/C-Lion."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

import mlx.nn as nn
from mlx.utils import tree_flatten

from mlx_optim import (
    CMUD,
    CLion,
    MUD,
    _fused_mud_momentum,
    cautious_mask,
    dequantize_blockwise,
    lower_solve,
    mud_decorrelate,
    quantize_blockwise,
)


def _np_lower_solve(matrix: np.ndarray, rhs: np.ndarray, epsilon: float) -> np.ndarray:
    """Reference lower-triangular forward substitution in float64."""
    rows = matrix.shape[-1]
    lower = np.tril(matrix.astype(np.float64))
    lower[..., np.arange(rows), np.arange(rows)] += float(epsilon)
    return np.linalg.solve(lower, rhs.astype(np.float64)).astype(np.float32)


def _np_mud_decorrelate(update: np.ndarray, passes: int = 1, eps: float = 1e-8, block_size: int | None = None) -> np.ndarray:
    """Reference pure-NumPy triangular whitening for 2D matrices."""
    q = update.astype(np.float32)
    transposed = q.shape[0] > q.shape[1]
    if transposed:
        q = q.T
    rows = q.shape[0]
    bs = rows if block_size is None else block_size

    def _whiten_block(blk: np.ndarray) -> np.ndarray:
        cur = blk.astype(np.float32)
        for _ in range(passes):
            cur = cur / np.maximum(np.linalg.norm(cur, axis=1, keepdims=True), eps)
            gram = cur @ cur.T
            cur = _np_lower_solve(gram, cur, eps)
            cur = cur / np.maximum(np.linalg.norm(cur, axis=1, keepdims=True), eps)
        return cur

    if bs < rows:
        chunks = [_whiten_block(q[s : s + bs]) for s in range(0, rows, bs)]
        out = np.concatenate(chunks, axis=0)
    else:
        out = _whiten_block(q)
    return out.T if transposed else out


def _np_cautious_mask(update: np.ndarray, gradient: np.ndarray) -> np.ndarray:
    mask = ((update * gradient) > 0).astype(np.float32)
    scale = np.maximum(np.mean(mask), 1e-3)
    return update * (mask / scale)


@pytest.mark.parametrize("batch", [(), (3,)], ids=["single", "batched"])
@pytest.mark.parametrize(
    "rows, columns",
    [
        (1, 1), (1, 13), (7, 5), (8, 8), (8, 13), (15, 1), (15, 16),
        (16, 64), (17, 13), (128, 768), (128, 1024), (128, 3072),
        (1024, 5), (1025, 13),
    ],
)
def test_mlx_lower_solve_matches_reference(batch, rows, columns):
    rng = np.random.default_rng(rows + columns)
    # Leave noise above the diagonal to catch accidental reads of that triangle.
    matrix = rng.normal(0, 0.01, (*batch, rows, rows)).astype(np.float32)
    diagonal = np.arange(rows)
    matrix[..., diagonal, diagonal] = rng.uniform(0.75, 1.25, (*batch, rows))
    rhs = rng.normal(size=(*batch, rows, columns)).astype(np.float32)
    epsilon = 0.125
    expected = _np_lower_solve(matrix, rhs, epsilon)
    actual = mx.compile(lower_solve)(mx.array(matrix), mx.array(rhs), mx.array(epsilon))
    assert actual.dtype == mx.float32
    np.testing.assert_allclose(np.array(actual), expected, rtol=1e-5, atol=1e-5)


def test_mlx_lower_solve_strided_bfloat16_and_zero_pivot():
    matrix = mx.array([[2, 3], [8, 0]], dtype=mx.bfloat16).T
    rhs = mx.array([[1, 2], [3, 4], [5, 6]], dtype=mx.bfloat16).T
    solve = mx.compile(lower_solve)
    for eps in (0.125, 0.25):
        actual = solve(matrix, rhs, mx.array(eps))
        first = rhs[0].astype(mx.float32) / (2 + eps)
        second = (rhs[1].astype(mx.float32) - 3 * first) / eps
        assert actual.dtype == mx.float32
        assert mx.allclose(actual, mx.stack([first, second]), atol=1e-5).item()


@pytest.mark.parametrize("shape", [(2, 32, 41), (2, 41, 31), (41, 31)])
def test_mlx_compiled_mud_blocks_match_reference(shape):
    values = np.random.default_rng(42).normal(size=shape).astype(np.float32)
    # A zero row after orientation needs the epsilon on the Gram diagonal.
    if shape[-2] > shape[-1]:
        values[..., 9] = 0
    else:
        values[..., 9, :] = 0
    expected = np.stack([
        _np_mud_decorrelate(x, passes=2, block_size=16)
        for x in values.reshape(-1, *shape[-2:])
    ]).reshape(shape)
    whiten = mx.compile(lambda x: mud_decorrelate(x, passes=2, block_size=16))
    actual = whiten(mx.array(values))
    assert mx.all(mx.isfinite(actual)).item()
    np.testing.assert_allclose(np.array(actual), expected, rtol=2e-4, atol=2e-5)


def test_mlx_mud_and_cautious_mask_match_reference() -> None:
    values = np.random.default_rng(4).normal(size=(12, 8)).astype(np.float32)
    mlx_update = mud_decorrelate(mx.array(values), passes=2)
    ref_update = _np_mud_decorrelate(values, passes=2)
    mx.eval(mlx_update)
    assert np.allclose(np.array(mlx_update), ref_update, rtol=2e-4, atol=2e-4)

    gradient = np.random.default_rng(5).normal(size=(12, 8)).astype(np.float32)
    mlx_masked = cautious_mask(mx.array(values), mx.array(gradient))
    ref_masked = _np_cautious_mask(values, gradient)
    mx.eval(mlx_masked)
    assert np.allclose(np.array(mlx_masked), ref_masked, rtol=1e-6, atol=1e-6)


def test_mlx_mud_blocking_matches_independent_blocks() -> None:
    update = mx.random.normal((8, 12))
    expected = mx.concatenate(
        [mud_decorrelate(update[start : start + 4], passes=2) for start in range(0, 8, 4)]
    )
    actual = mud_decorrelate(update, passes=2, block_size=4)
    mx.eval(expected, actual)

    assert mx.allclose(actual, expected, rtol=1e-5, atol=1e-5).item()


def test_mlx_clion_block_quantization_and_routing() -> None:
    values = mx.random.normal((5000,))
    quantized, scale = quantize_blockwise(values)
    restored = dequantize_blockwise(quantized, scale, values.shape)
    mx.eval(restored)
    relative_error = mx.mean(mx.abs(restored - values)) / mx.mean(mx.abs(values))
    assert relative_error.item() < 0.02

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(512, 8)
            self.projection = nn.Linear(8, 8)

        def __call__(self, tokens):
            return self.projection(self.embedding(tokens))

    model = Model()
    optimizer = CMUD(
        mud_learning_rate=0.05,
        fallback_learning_rate=0.02,
        weight_decay=0.0,
        block_size=4,
    )
    optimizer.init(model.trainable_parameters())
    mud_keys = {key for key, _ in tree_flatten(optimizer.state["states"][0])}
    lion_state = dict(tree_flatten(optimizer.state["states"][1]))
    assert "projection.weight.momentum_buffer" in mud_keys
    assert "embedding.weight.exp_avg_q" in lion_state
    assert lion_state["embedding.weight.exp_avg_q"].dtype == mx.int8
    assert optimizer.checkpoint_config()["block_size"] == 4
    assert not optimizer.checkpoint_config()["mud_eight_bit"]
    assert optimizer.checkpoint_config()["mud_master_dtype"] == "float16"


def test_mlx_mud_block_quantization() -> None:
    parameter = mx.ones((64, 64), dtype=mx.bfloat16)
    gradient = mx.random.normal(parameter.shape).astype(mx.bfloat16)
    mud = MUD(learning_rate=0.1, weight_decay=0.0, eight_bit=True)
    state = {}
    mud.init_single(parameter, state)

    updated = mud.apply_single(gradient, parameter, state)
    restored = dequantize_blockwise(
        state["momentum_buffer_q"],
        state["momentum_buffer_scale"],
        parameter.shape,
    )
    mx.eval(updated, restored)

    assert state["momentum_buffer_q"].dtype == mx.int8
    assert "momentum_buffer" not in state
    relative_error = mx.mean(mx.abs(restored - gradient.astype(mx.float32))) / mx.mean(mx.abs(gradient))
    assert relative_error.item() < 0.02


@pytest.mark.parametrize("momentum", [0.0, 0.5, 0.95, -0.25, 1.0])
def test_mlx_fused_mud_momentum_matches_native_operations(momentum: float) -> None:
    gradient = mx.random.normal((50, 100))
    previous_q, previous_scale = quantize_blockwise(mx.random.normal(gradient.shape))
    previous = dequantize_blockwise(previous_q, previous_scale, gradient.shape)
    expected_momentum = momentum * previous + gradient
    expected = (
        gradient + momentum * expected_momentum,
        *quantize_blockwise(expected_momentum),
    )
    actual = _fused_mud_momentum(gradient, previous_q, previous_scale, momentum)
    mx.eval(expected, actual)

    assert all(mx.array_equal(left, right).item() for left, right in zip(expected, actual))


def test_mlx_cmud_reduces_loss() -> None:
    model = nn.Linear(8, 8)
    optimizer = CMUD(
        mud_learning_rate=0.05,
        fallback_learning_rate=0.02,
        weight_decay=0.0,
        eight_bit=False,
    )
    inputs = mx.random.normal((8, 8))
    targets = mx.random.normal((8, 8))

    def loss_fn():
        return mx.mean(mx.square(model(inputs) - targets))

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    first = None
    for _ in range(30):
        loss, gradients = loss_and_grad()
        optimizer.update(model, gradients)
        mx.eval(loss, model.state, optimizer.state)
        first = loss.item() if first is None else first
    assert loss.item() < first


def test_mlx_optimizer_state_stays_float32_for_bfloat16_parameters() -> None:
    parameter = mx.ones((64, 64), dtype=mx.bfloat16)
    gradient = mx.ones_like(parameter)

    mud = MUD(learning_rate=0.1, weight_decay=0.1, master_dtype="float32")
    mud_state = {}
    mud.init_single(parameter, mud_state)
    updated = mud.apply_single(gradient, parameter, mud_state)

    lion = CLion(learning_rate=0.1, eight_bit=True)
    lion_state = {}
    lion.init_single(parameter, lion_state)
    lion.apply_single(gradient, parameter, lion_state)
    mx.eval(updated, mud_state, lion_state)

    assert mud_state["momentum_buffer"].dtype == mx.float32
    assert mud_state["master_parameter"].dtype == mx.float32
    assert lion_state["exp_avg_scale"].dtype == mx.float32
    assert lion_state["master_parameter"].dtype == mx.float32
    # any, not all: whitening an all-ones matrix leaves every row but the first
    # linearly dependent and so zero-update, and cautious weight decay does not
    # shrink a coordinate the step is not already moving.
    assert mx.any(updated < parameter).item()

    small_step_lion = CLion(learning_rate=1e-3, eight_bit=False)
    small_state = {}
    small_step_lion.init_single(parameter, small_state)
    small_update = parameter
    for _ in range(8):
        small_update = small_step_lion.apply_single(gradient, small_update, small_state)
    mx.eval(small_update)
    assert mx.all(small_update < parameter).item()


def test_mlx_optimizer_can_store_bfloat16_mud_master_parameters() -> None:
    model = nn.Linear(64, 64)
    model.set_dtype(mx.bfloat16)
    optimizer = CMUD(
        mud_learning_rate=0.1,
        fallback_learning_rate=0.1,
        weight_decay=0.0,
        eight_bit=True,
        mud_master_dtype="bfloat16",
    )
    parameters = model.trainable_parameters()
    optimizer.init(parameters)
    optimizer.update(model, {key: mx.ones_like(value) for key, value in parameters.items()})
    mx.eval(optimizer.state)

    state = dict(tree_flatten(optimizer.state))
    mud_masters = [
        value for key, value in state.items()
        if key.startswith("states.0") and key.endswith("master_parameter")
    ]
    # states.1 is the embedding group; a bare Linear has nothing in it, so the
    # bias lands in the states.2 fallback.
    clion_masters = [
        value for key, value in state.items()
        if key.startswith("states.2") and key.endswith("master_parameter")
    ]
    assert not [key for key in state if key.endswith("master_parameter") and key.startswith("states.1.")]
    assert len(mud_masters) == len(clion_masters) == 1
    assert mud_masters[0].dtype == mx.bfloat16
    assert clion_masters[0].dtype == mx.float32
    assert optimizer.checkpoint_config()["mud_master_dtype"] == "bfloat16"


def test_mlx_optimizer_defaults_to_float16_mud_master_parameters_and_clamps() -> None:
    model = nn.Linear(64, 64)
    model.set_dtype(mx.bfloat16)
    optimizer = CMUD(
        mud_learning_rate=0.05,
        fallback_learning_rate=0.05,
        weight_decay=0.0,
        eight_bit=True,
    )
    parameters = model.trainable_parameters()
    optimizer.init(parameters)
    optimizer.update(model, {key: mx.ones_like(value) for key, value in parameters.items()})
    mx.eval(optimizer.state)

    state = dict(tree_flatten(optimizer.state))
    mud_masters = [
        value for key, value in state.items()
        if key.startswith("states.0") and key.endswith("master_parameter")
    ]
    clion_masters = [
        value for key, value in state.items()
        if key.startswith("states.2") and key.endswith("master_parameter")
    ]
    assert len(mud_masters) == len(clion_masters) == 1
    assert mud_masters[0].dtype == mx.float16
    assert clion_masters[0].dtype == mx.float32
    assert optimizer.checkpoint_config()["mud_master_dtype"] == "float16"

    # Huge step must clamp safely to finite float16 max rather than overflowing to inf.
    mud = MUD(learning_rate=1e6, weight_decay=0.0, master_dtype="float16")
    p = mx.ones((8, 8), dtype=mx.bfloat16)
    g = mx.ones((8, 8), dtype=mx.bfloat16)
    st = {}
    mud.init_single(p, st)
    out = mud.apply_single(g, p, st)
    mx.eval(out, st["master_parameter"])
    assert st["master_parameter"].dtype == mx.float16
    assert bool(mx.all(mx.isfinite(st["master_parameter"])).item())
    assert bool(mx.all(mx.isfinite(out)).item())


def test_bf16_sr_mud_and_sparse_fused_clion() -> None:
    """Verify #5 (zero-master BF16 stochastic rounding in MUD) and #6 (fused sparse BF16-SR CLion)."""
    from mlx_optim import bf16_stochastic_round

    # 1. BF16 stochastic rounding is unbiased for sub-ULP increments (positive & negative)
    for base in (1.0, -1.0):
        delta = 0.001  # ~1/8 of a BF16 ULP at |x|=1.0 (ULP = 0.0078125)
        x = mx.full((65536,), base + delta, dtype=mx.float32)
        r = bf16_stochastic_round(x, mx.array([7], dtype=mx.uint32))
        mx.eval(r)
        mean_val = float(mx.mean(r.astype(mx.float32)).item())
        assert abs(mean_val - (base + delta)) < 2e-4
        # Deterministic cast would stall completely at `base`; SR must move fraction ~delta/ULP
        assert float(mx.mean((r.astype(mx.float32) != base).astype(mx.float32)).item()) > 0.08

    # 2. MUD(master_dtype="bf16_sr") stores zero master_parameter and moves sub-ULP BF16 weights
    mud_sr = MUD(learning_rate=5e-4, weight_decay=0.0, eight_bit=True, master_dtype="bf16_sr")
    mud_f16 = MUD(learning_rate=5e-4, weight_decay=0.0, eight_bit=True, master_dtype="float16")
    w_sr = mx.ones((64, 64), dtype=mx.bfloat16)
    w_f16 = mx.ones((64, 64), dtype=mx.bfloat16)
    mx.random.seed(11)
    g = (mx.eye(64, dtype=mx.float32) + 0.25 * mx.abs(mx.random.normal((64, 64)))).astype(mx.bfloat16)
    st_sr, st_f16 = {}, {}
    mud_sr.init_single(w_sr, st_sr)
    mud_f16.init_single(w_f16, st_f16)
    assert "master_parameter" not in st_sr
    assert "master_parameter" in st_f16
    bytes_sr = sum(v.nbytes for _, v in tree_flatten(st_sr))
    bytes_f16 = sum(v.nbytes for _, v in tree_flatten(st_f16))
    assert bytes_sr < bytes_f16 * 0.45  # >55% optimizer state reduction

    mud_det = MUD(learning_rate=5e-4, weight_decay=0.0, eight_bit=True, master_dtype="bfloat16")
    w_det = mx.ones((64, 64), dtype=mx.bfloat16)
    st_det = {}
    mud_det.init_single(w_det, st_det)
    for _ in range(10):
        w_sr = mud_sr.apply_single(g, w_sr, st_sr)
        w_f16 = mud_f16.apply_single(g, w_f16, st_f16)
        w_det = mud_det.apply_single(g, w_det, st_det)
    mx.eval(w_sr, w_f16, w_det, st_sr)
    assert "master_parameter" not in st_sr
    m_sr = float(mx.mean(w_sr.astype(mx.float32)).item())
    m_f16 = float(mx.mean(w_f16.astype(mx.float32)).item())
    m_det = float(mx.mean(w_det.astype(mx.float32)).item())
    assert abs(m_sr - m_f16) < 5e-4  # matches FP16 master weight descent
    assert m_sr < m_det  # beats stalled deterministic BF16 rounding

    # 3. Fused sparse BF16-SR CLion: zero master copy, untouched blocks stay bit-identical
    lion = CLion(learning_rate=1e-2, eight_bit=True, master_dtype="bf16_sr", sparse_momentum=True)
    emb = mx.ones((128, 32), dtype=mx.bfloat16)  # 4096 elems = 2 QUANT_BLOCK_SIZE blocks
    st_e = {}
    lion.init_single(emb, st_e)
    assert "master_parameter" not in st_e
    # Touch only rows 0..3 (inside block 0); block 1 (rows 64..127) has zero grad
    g_emb = mx.concatenate([mx.ones((4, 32), dtype=mx.bfloat16), mx.zeros((124, 32), dtype=mx.bfloat16)], axis=0)
    emb_1 = lion.apply_single(g_emb, emb, st_e)
    mx.eval(emb_1, st_e)
    assert "master_parameter" not in st_e
    # Active rows moved down; untouched rows stayed bit-exact 1.0 and untouched block scale stayed 0.0
    assert float(mx.mean(emb_1[:4].astype(mx.float32)).item()) < 0.995
    assert bool(mx.array_equal(emb_1[4:], emb[4:]).item())
    assert float(st_e["exp_avg_scale"][1].item()) == 0.0

    # Second step with zero grad on row 0..3 must preserve block 0 momentum (sparse_momentum=True)
    prev_q0 = mx.array(st_e["exp_avg_q"][0])
    prev_s0 = float(st_e["exp_avg_scale"][0].item())
    emb_2 = lion.apply_single(mx.zeros_like(emb), emb_1, st_e)
    mx.eval(emb_2, st_e, prev_q0)
    assert bool(mx.array_equal(emb_2, emb_1).item())
    assert bool(mx.array_equal(st_e["exp_avg_q"][0], prev_q0).item())
    assert float(st_e["exp_avg_scale"][0].item()) == prev_s0

