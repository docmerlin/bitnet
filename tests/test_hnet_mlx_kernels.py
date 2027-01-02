"""Forward, reverse-mode and compiled parity for the BitLoom Mamba-3 Metal kernels."""

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

from hnet import mlx_kernels
from hnet.config import TernaryHNetConfig
from hnet.mlx_layers import (
    MLXTernaryMamba3Block,
    parallel_linear_recurrence,
    reference_linear_recurrence,
)

pytestmark = pytest.mark.skipif(not mlx_kernels.enabled(), reason="requires MLX Metal")

_DTYPES = [mx.float32, mx.bfloat16, mx.float16]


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


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_ngram_and_core_engram_m1_metal_kernels_match_reference(monkeypatch, dtype):
    """Fused M=1 rolling n-gram & core-Engram Metal kernels must match reference bit-for-bit."""
    from hnet.mlx_layers import MLXByteNgramEmbedding, MLXCoreByteEngram

    mx.random.seed(2026)
    bn = MLXByteNgramEmbedding(32, sizes=(3, 4, 5, 6, 7, 8), vocab_size=256, ngram_dim=16)
    ce = MLXCoreByteEngram(64, sizes=(3, 4, 5, 6), vocab_size=256, head_dim=8, kernel_size=3)
    bn.set_dtype(dtype)
    ce.set_dtype(dtype)
    bn.eval()
    ce.eval()
    mx.eval(bn.parameters(), ce.parameters())

    emb = mx.random.normal((2, 1, 32)).astype(dtype)
    prev_sum = mx.random.normal((2, 1, ce.mem_dim)).astype(mx.float32)
    tok = mx.array([[42], [115]], dtype=mx.int32)
    for hist in (
        mx.array([[-1, -1, -1, -1, -1, 10, 20], [-1, -1, 7, 8, 9, 10, 11]], dtype=mx.int32),
        mx.array([[5, 6, 7, 8, 9, 10, 20], [31, 32, 33, 34, 35, 36, 37]], dtype=mx.int32),
    ):
        bn_fast = bn(emb, tok, history=hist)
        ce_fast = ce.step_accumulate_memory(tok, prev_sum, history=hist)
        mx.eval(bn_fast, ce_fast)

        monkeypatch.setattr(mlx_kernels, "USE_METAL", False)
        bn_ref = bn(emb, tok, history=hist)
        ce_ref = ce.step_accumulate_memory(tok, prev_sum, history=hist)
        mx.eval(bn_ref, ce_ref)
        monkeypatch.setattr(mlx_kernels, "USE_METAL", True)

        assert mx.array_equal(bn_fast, bn_ref).item(), f"byte_ngrams mismatch ({dtype})"
        assert mx.allclose(ce_fast, ce_ref, rtol=1e-6, atol=1e-6).item(), f"core_engram mismatch ({dtype})"


@pytest.mark.parametrize("mimo_rank", [2, 4])
@pytest.mark.parametrize("use_mask", [False, True])
def test_mamba3_mimo_fused_metal_forward_vjp_causality_and_decode(monkeypatch, mimo_rank, use_mask):
    """Fused Metal MIMO Mamba-3 (prep, expand, SSD, post-norm, decode) matches reference & is bit-exact causal."""
    from mlx.utils import tree_flatten

    mx.random.seed(700 + mimo_rank)
    cfg = TernaryHNetConfig(
        stage_dims=(64, 128),
        encoder_layers=(1,),
        decoder_layers=(1,),
        target_ratios=(4.0,),
        mixer="mamba3",
        mamba_d_state=16,
        mamba_head_dim=32,
        mamba_chunk_size=16,
        mamba_mimo_rank=mimo_rank,
    )
    blk = MLXTernaryMamba3Block(64, config=cfg)
    mx.eval(blk.parameters())
    x = (mx.random.normal((2, 20, 64)) * 0.25).astype(mx.float32)
    mask = mx.array([[1] * 17 + [0] * 3, [1] * 14 + [0] * 6], dtype=mx.bool_) if use_mask else None

    def loss_fn(m, inp):
        y = m(inp, attention_mask=mask)
        return mx.mean(y * y)

    monkeypatch.setattr(mlx_kernels, "USE_METAL", True)
    val_m, grads_m = nn.value_and_grad(blk, loss_fn)(blk, x)
    y_m = blk(x, attention_mask=mask)
    monkeypatch.setattr(mlx_kernels, "USE_METAL", False)
    val_r, grads_r = nn.value_and_grad(blk, loss_fn)(blk, x)
    y_r = blk(x, attention_mask=mask)
    monkeypatch.setattr(mlx_kernels, "USE_METAL", True)
    mx.eval(val_m, grads_m, y_m, val_r, grads_r, y_r)

    assert mx.allclose(y_m, y_r, rtol=1e-4, atol=1e-4).item()
    for (k, gm), (_, gr) in zip(tree_flatten(grads_m), tree_flatten(grads_r), strict=True):
        assert float(mx.max(mx.abs(gm)).item()) > 0.0, f"zero grad on {k}"
        assert mx.allclose(gm, gr, rtol=1e-3, atol=1e-4).item(), f"MIMO grad mismatch on {k}"

    if not use_mask:
        # Bit-exact BF16 causality (forward & backward)
        blk_bf = MLXTernaryMamba3Block(64, config=cfg)
        blk_bf.set_dtype(mx.bfloat16)
        mx.eval(blk_bf.parameters())
        x1 = (mx.random.normal((2, 20, 64)) * 0.25).astype(mx.bfloat16)
        x2 = mx.concatenate([x1[:, :10], (mx.random.normal((2, 10, 64)) * 0.25).astype(mx.bfloat16)], axis=1)
        y1, y2 = blk_bf(x1), blk_bf(x2)
        gx = mx.grad(lambda inp: mx.sum(blk_bf(inp)[:, :10].astype(mx.float32)))(x1)
        mx.eval(y1, y2, gx)
        assert float(mx.max(mx.abs(y1[:, :10] - y2[:, :10])).item()) == 0.0
        assert float(mx.max(mx.abs(gx[:, 10:])).item()) == 0.0

        # Prefill vs fused Metal step & extend_with_snapshots parity
        y_full, st_full = blk.prefill(x)
        y_pre, st_cur = blk.prefill(x[:, :12])
        ys = [y_pre]
        for t in range(12, 20):
            yt, st_cur = blk.step(x[:, t : t + 1], st_cur)
            ys.append(yt)
        y_stream = mx.concatenate(ys, axis=1)
        _, st_ext = blk.prefill(x[:, :12])
        y_ext, snaps = blk.extend_with_snapshots(x[:, 12:], st_ext)
        mx.eval(y_full, y_stream, y_ext, st_full.ssm_state, st_cur.ssm_state, snaps[-1].ssm_state)
        assert mx.allclose(y_full, y_stream, rtol=1e-4, atol=1e-4).item()
        assert mx.allclose(y_full[:, 12:], y_ext, rtol=1e-4, atol=1e-4).item()
        assert mx.allclose(st_full.ssm_state, st_cur.ssm_state, rtol=1e-4, atol=1e-4).item()
        assert mx.allclose(st_full.ssm_state, snaps[-1].ssm_state, rtol=1e-4, atol=1e-4).item()

