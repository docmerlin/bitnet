"""Forward, reverse-mode and compiled parity for the BitLoom Metal kernels."""

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

from hnet import mlx_kernels
from hnet.config import TernaryHNetConfig
from hnet.mlx_layers import (
    MLXTernaryMamba2Block,
    parallel_linear_recurrence,
    reference_linear_recurrence,
)

pytestmark = pytest.mark.skipif(not mlx_kernels.enabled(), reason="requires MLX Metal")


def _check(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    diff = mx.max(mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32)))
    assert diff.item() < 1e-4


@pytest.mark.parametrize("shape,decay_shape,axis", [
    ((2, 3, 17, 8, 33), (2, 3, 17, 1, 1), 2),  # SSD, partial threadgroup
    ((3, 257, 31), (3, 257, 1), 1),           # EMA
    ((19, 3, 7), (19, 3, 1), 0),
    ((2, 11, 3, 5), (11, 1, 5), -3),
    ((2, 4, 13), (2, 4, 13), -1),
    ((13,), (13,), 0),
    ((2, 4, 3), (1, 1, 1), 1),
])
def test_scan_vjp(shape, decay_shape, axis):
    mx.random.seed(123)
    a = mx.random.uniform(shape=decay_shape)
    a = mx.where(a < 0.15, 0.0, mx.where(a > 0.85, 1.0, a))
    u = mx.random.normal((*shape, 2))[..., 0]  # strided input
    g = mx.random.normal(shape)

    def evaluate(scan, a, u, g):
        return mx.vjp(lambda a, u: scan(a, u, axis=axis), [a, u], [g])

    expected, grads = evaluate(reference_linear_recurrence, a, u, g)
    fast = mx.compile(lambda a, u, g: evaluate(parallel_linear_recurrence, a, u, g))
    actual, actual_grads = fast(a, u, g)
    for result, ref in zip([*actual, *actual_grads], [*expected, *grads], strict=True):
        _check(result, ref)


@pytest.mark.parametrize("length", [0, 1])
def test_trivial_scan_preserves_input(length):
    u = mx.ones((2, length, 5), dtype=mx.bfloat16)
    assert parallel_linear_recurrence(mx.zeros((2, length, 1)), u) is u


def _block(state_size=8, conv=4):
    cfg = TernaryHNetConfig(
        stage_dims=(32, 64), mamba_d_state=state_size, mamba_d_conv=conv,
        mamba_head_dim=16, mamba_chunk_size=8,
    )
    return MLXTernaryMamba2Block(32, config=cfg)


@pytest.mark.parametrize("stream", [False, True])
def test_compiled_block_parameter_gradients(monkeypatch, stream):
    mx.random.seed(17)
    block = _block()
    x = mx.random.normal((2, 1 if stream else 37, 32))
    _, state = block.prefill(mx.random.normal((2, 13, 32)))
    mx.eval(block.parameters(), state.conv_state, state.ssm_state)

    def loss(m, x):
        if stream:
            out, updated = m.step(x, state)
            return mx.square(out).mean() + mx.square(updated.ssm_state).mean()
        return mx.square(m(x)).mean()

    def run(use_metal):
        monkeypatch.setattr(mlx_kernels, "USE_METAL", use_metal)
        value_grad = nn.value_and_grad(block, loss)
        fn = mx.compile(lambda x: value_grad(block, x), inputs=block.state, outputs=block.state)
        value, grads = fn(x)
        mx.eval(value, grads)
        return value, dict(tree_flatten(grads))

    ref, ref_grads = run(False)
    value, grads = run(True)
    _check(value, ref)
    assert grads.keys() == ref_grads.keys()
    for name in grads:
        _check(grads[name], ref_grads[name])


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
@pytest.mark.parametrize("state_size,conv", [(8, 4), (37, 3)])
def test_stream_update_and_cache(monkeypatch, dtype, state_size, conv):
    mx.random.seed(9)
    block = _block(state_size, conv)
    block.conv_bias = mx.random.normal(block.conv_bias.shape) * 0.1
    block.set_dtype(dtype)
    x = mx.random.normal((2, 18, 32)).astype(dtype)
    _, state = block.prefill(x[:, :13])
    mx.eval(state.conv_state, state.ssm_state)

    def run(use_metal, cache):
        monkeypatch.setattr(mlx_kernels, "USE_METAL", use_metal)
        ys = []
        for t in range(13, 18):
            y, cache = block.step(x[:, t:t + 1], cache)
            ys.append(y)
        assert cache.ssm_state.dtype == mx.float32
        return mx.concatenate(ys, axis=1), cache.conv_state, cache.ssm_state

    for fast, ref in zip(run(True, state), run(False, state), strict=True):
        _check(fast, ref)


def test_step_input_and_state_vjp():
    # Odd channel count exercises a partial tile. Include cotangents for both
    # caches, since a later byte can depend on them even when dy is zero.
    mx.random.seed(99)
    batch, heads, head_dim, state_size = 2, 3, 5, 7
    inner = heads * head_dim
    channels = inner + 2 * state_size
    args = [
        mx.random.normal((batch, 1, inner + channels + heads)),
        mx.random.normal((batch, 3, channels)),
        mx.random.normal((batch, heads, head_dim, state_size)),
        mx.random.normal((channels, 4)) * 0.2,
        mx.random.normal((channels,)) * 0.1,
        mx.array([-30.0, 0.0, 20.0]),
        mx.random.normal((heads,)),
        mx.random.normal((heads,)),
    ]
    cotangents = [
        mx.random.normal((batch, inner)),
        mx.random.normal(args[1].shape),
        mx.random.normal(args[2].shape),
    ]
    ref, grads = mx.vjp(mlx_kernels.reference_mamba_step, args, cotangents)
    actual, actual_grads = mx.vjp(mlx_kernels.mamba_step, args, cotangents)
    for result, expected in zip([*actual, *actual_grads], [*ref, *grads], strict=True):
        _check(result, expected)
