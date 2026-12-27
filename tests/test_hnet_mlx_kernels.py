"""Forward, reverse-mode and compiled parity for the BitLoom Metal kernels."""

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

from hnet import mlx_kernels
from hnet.config import TernaryHNetConfig
from hnet.mlx_layers import (
    MLXTernaryMamba2Block,
    MLXTernaryMamba3Block,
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
        stage_dims=(32, 64), mixer="mamba2", mamba_d_state=state_size, mamba_d_conv=conv,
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


_DTYPES = [mx.float32, mx.bfloat16, mx.float16]


def _check_numeric(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    # A different FP32 contraction order can move a value across a rounding
    # boundary. Allow one low-precision ulp, with an FP32 floor near zero.
    rtol = {mx.bfloat16: 0.008, mx.float16: 0.001, mx.float32: 1e-5}[expected.dtype]
    assert mx.allclose(actual.astype(mx.float32), expected.astype(mx.float32),
                       rtol=rtol, atol=3e-5).item()


def _compare_vjp(reference, fused, inputs, cotangents):
    def evaluate(fn, *args):
        outputs, grads = mx.vjp(fn, args[:len(inputs)], args[len(inputs):])
        return [*outputs, *grads]

    args = [*inputs, *cotangents]
    expected = evaluate(reference, *args)
    for fn in (fused,):
        eager = evaluate(fn, *args)
        compiled = mx.compile(lambda *a: evaluate(fn, *a))(*args)
        for value, traced, ref in zip(eager, compiled, expected, strict=True):
            _check_numeric(value, ref)
            _check_numeric(traced, ref)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("length,channels,k", [(2, 7, 5), (19, 13, 2), (35, 32, 4)])
def test_conv_silu_tail_and_vjp(dtype, length, channels, k):
    mx.random.seed(47)
    x = mx.random.normal((2, length, 2 * channels)).astype(dtype)[..., ::2]
    weight = (mx.random.normal((channels, k)) * 0.3).astype(dtype)
    bias = (mx.random.normal((channels,)) * 0.1).astype(dtype)

    def reference(x, weight, bias):
        padded = mx.pad(x, [(0, 0), (k - 1, 0), (0, 0)])
        y = mx.conv1d(padded, weight[..., None], groups=channels)
        return nn.silu(y + bias), padded[:, 1-k:]

    def fused(x, weight, bias):
        return mlx_kernels.causal_conv1d_silu(x, weight, bias, return_state=True)

    _compare_vjp(reference, fused, [x, weight, bias], [
        mx.random.normal(x.shape).astype(dtype),
        mx.random.normal((2, k - 1, channels)).astype(dtype),
    ])


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("length,p,n,q", [
    (1, 3, 5, 8), (35, 13, 7, 11), (19, 16, 8, 8), (128, 64, 64, 64),
])
def test_ssd_all_adjoints_and_state(monkeypatch, dtype, length, p, n, q):
    mx.random.seed(83)
    block = _block(n)
    block.chunk_size = q
    batch, heads = 2, 3

    def rand(*shape):
        return (mx.random.normal(shape) * 0.25).astype(dtype)

    keep = mx.random.uniform(shape=(batch, length, 1)) > 0.25
    inputs = [
        rand(batch, length, heads, p) * keep[..., None],
        rand(batch, length, n), rand(batch, length, n),
        mx.random.uniform(shape=(batch, length, heads)) * 0.2 * keep,
        rand(heads), rand(heads),
    ]

    def reference(x, b, c, dt, a_log, skip):
        block.A_log, block.D = a_log, skip
        return block._ssd_chunked(x, b, c, dt, return_state=True)

    def fused(*args):
        return mlx_kernels.mamba_ssd(*args, chunk_size=q, return_state=True)

    monkeypatch.setattr(mlx_kernels, "USE_METAL", False)
    _compare_vjp(reference, fused, inputs, [
        rand(batch, length, heads, p), mx.random.normal((batch, heads, p, n)) * 0.25,
    ])


@pytest.mark.parametrize("dtype", _DTYPES)
def test_masked_block_forward_and_input_vjp(monkeypatch, dtype):
    mx.random.seed(12)
    block = _block(9, 3)
    block.set_dtype(dtype)
    x = mx.random.normal((2, 23, 32)).astype(dtype)
    mask = mx.random.uniform(shape=x.shape[:2]) > 0.35
    g = (mx.random.normal(x.shape) * 0.01).astype(dtype)
    mx.eval(x, g, mask, block.parameters())

    def run(enabled):
        monkeypatch.setattr(mlx_kernels, "USE_METAL", enabled)
        fn = mx.compile(lambda x, g: mx.vjp(lambda v: block(v, attention_mask=mask), [x], [g]))
        (out,), (dx,) = fn(x, g)
        mx.eval(out, dx)
        assert mx.all(mx.where(mask[..., None], 0, out) == 0).item()
        return out, dx

    for actual, expected in zip(run(True), run(False), strict=True):
        _check_numeric(actual, expected)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("steps,n,k", [(1, 8, 4), (4, 37, 3), (7, 8, 4)])
def test_compiled_extend_every_snapshot(monkeypatch, dtype, steps, n, k):
    mx.random.seed(101)
    block = _block(n, k)
    block.set_dtype(dtype)
    x = mx.random.normal((2, 11 + steps, 32)).astype(dtype)
    prefix, suffix = x[:, :11], x[:, 11:]
    _, initial = block.prefill(prefix)
    mx.eval(initial.conv_state, initial.ssm_state, block.parameters())

    def extend(x):
        out, snaps = block.extend_with_snapshots(x, initial)
        return [out, *[v for s in snaps for v in (s.conv_state, s.ssm_state)]]

    actual = mx.compile(extend)(suffix)
    cache = initial
    ys = []
    for t in range(steps):
        y, cache = block.step(suffix[:, t:t+1], cache)
        ys.append(y)
        assert mx.array_equal(actual[1+2*t], cache.conv_state).item()
        assert mx.array_equal(actual[2+2*t], cache.ssm_state).item()
    _check(actual[0], mx.concatenate(ys, axis=1))

    monkeypatch.setattr(mlx_kernels, "USE_METAL", False)
    for fast, ref in zip(actual, extend(suffix), strict=True):
        _check(fast, ref)


def _block3(state_size=8):
    cfg = TernaryHNetConfig(
        stage_dims=(32, 64), mixer="mamba3", mamba_d_state=state_size,
        mamba_head_dim=16, mamba_chunk_size=8,
    )
    return MLXTernaryMamba3Block(32, config=cfg)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("length,p,n,q", [
    (1, 3, 6, 8), (35, 13, 8, 11), (19, 16, 8, 8), (64, 64, 32, 64),
])
def test_mamba3_block_forward_vjp_and_mask_parity(monkeypatch, dtype, length, p, n, q):
    mx.random.seed(131)
    dim = 2 * p
    cfg = TernaryHNetConfig(
        stage_dims=(dim, max(64, ((dim + 15) // 16) * 16)), mixer="mamba3", mamba_d_state=n,
        mamba_head_dim=p, mamba_chunk_size=q,
    )
    block = MLXTernaryMamba3Block(dim, config=cfg)
    block.set_dtype(dtype)
    x = (mx.random.normal((2, length, dim)) * 0.25).astype(dtype)
    mask = mx.random.uniform(shape=(2, length)) > 0.25
    g = (mx.random.normal(x.shape) * 0.05).astype(dtype)
    mx.eval(x, mask, g, block.parameters())

    def run(use_metal):
        monkeypatch.setattr(mlx_kernels, "USE_METAL", use_metal)
        vg = nn.value_and_grad(block, lambda inp: mx.sum(block(inp, attention_mask=mask).astype(mx.float32) * g.astype(mx.float32)))
        fn = mx.compile(lambda inp: vg(inp), inputs=block.state, outputs=block.state)
        val, grads = fn(x)
        out = block(x, attention_mask=mask)
        mx.eval(val, out, grads)
        return out, val, dict(tree_flatten(grads))

    out_m, val_m, grads_m = run(True)
    out_r, val_r, grads_r = run(False)
    rtol = {mx.bfloat16: 0.025, mx.float16: 0.005, mx.float32: 1e-4}[dtype]
    atol = {mx.bfloat16: 3e-2, mx.float16: 3e-3, mx.float32: 1e-4}[dtype]
    assert mx.allclose(out_m.astype(mx.float32), out_r.astype(mx.float32), rtol=rtol, atol=atol).item()
    assert abs(float(val_m.item()) - float(val_r.item())) < atol * 10
    assert grads_m.keys() == grads_r.keys()
    for name in grads_m:
        assert mx.allclose(
            grads_m[name].astype(mx.float32), grads_r[name].astype(mx.float32), rtol=rtol, atol=atol
        ).item(), f"Mamba-3 Metal grad mismatch on {name} ({dtype})"


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("steps,n", [(1, 8), (4, 32), (6, 10)])
def test_mamba3_compiled_extend_and_step_snapshots(monkeypatch, dtype, steps, n):
    mx.random.seed(149)
    block = _block3(n)
    block.set_dtype(dtype)
    x = (mx.random.normal((2, 11 + steps, 32)) * 0.25).astype(dtype)
    prefix, suffix = x[:, :11], x[:, 11:]
    _, initial = block.prefill(prefix)
    mx.eval(initial.ssm_state, initial.prev_x, initial.prev_b, initial.phase, block.parameters())

    def extend(inp):
        out, snaps = block.extend_with_snapshots(inp, initial)
        return [out, *[v for s in snaps for v in (s.ssm_state, s.prev_x, s.prev_b, s.phase)]]

    actual = mx.compile(extend)(suffix)
    cache = initial
    ys = []
    for t in range(steps):
        y, cache = block.step(suffix[:, t : t + 1], cache)
        ys.append(y)
        for offset, ref_arr in enumerate((cache.ssm_state, cache.prev_x, cache.prev_b, cache.phase)):
            assert mx.array_equal(actual[1 + 4 * t + offset], ref_arr).item()
    _check(actual[0], mx.concatenate(ys, axis=1))

    monkeypatch.setattr(mlx_kernels, "USE_METAL", False)
    rtol = {mx.bfloat16: 0.02, mx.float16: 0.005, mx.float32: 1e-4}[dtype]
    atol = {mx.bfloat16: 2e-2, mx.float16: 2e-3, mx.float32: 1e-4}[dtype]
    for fast, ref in zip(actual, extend(suffix), strict=True):
        assert fast.shape == ref.shape and fast.dtype == ref.dtype
        assert mx.allclose(fast.astype(mx.float32), ref.astype(mx.float32), rtol=rtol, atol=atol).item()
