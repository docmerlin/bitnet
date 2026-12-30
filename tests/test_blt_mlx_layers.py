"""Unit and numerical contract tests for the MLX BLT layers."""

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from blt.config import TernaryBLTConfig
from blt.mlx_layers import (
    MLXHBitLinear,
    MLXTernaryCrossAttention,
    MLXTernaryMLP,
    MLXTernaryPatchGather,
    MLXTernarySelfAttention,
    MLXTransformerBlock,
    rope,
)


def _config(**overrides) -> TernaryBLTConfig:
    base = dict(local_dim=64, global_dim=64, decoder_dim=64, n_heads_cross=4)
    base.update(overrides)
    return TernaryBLTConfig(**base)


def _numpy_rope(x: np.ndarray, theta: float = 10000.0) -> np.ndarray:
    """Interleaved RoPE reference in float64."""
    seq_len, head_dim = x.shape[2], x.shape[3]
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    angles = np.outer(np.arange(seq_len, dtype=np.float64), inv_freq)
    cos = np.cos(angles)[None, None, :, :]
    sin = np.sin(angles)[None, None, :, :]
    x_even = x[..., 0::2].astype(np.float64)
    x_odd = x[..., 1::2].astype(np.float64)
    out = np.empty_like(x, dtype=np.float64)
    out[..., 0::2] = x_even * cos - x_odd * sin
    out[..., 1::2] = x_even * sin + x_odd * cos
    return out.astype(np.float32)


def test_rope_matches_numpy_reference_with_offsets():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 4, 16, 8)).astype(np.float32)
    expected = _numpy_rope(x, theta=10000.0)
    assert np.allclose(np.asarray(rope(mx.array(x), theta=10000.0)), expected, atol=1e-5)
    # Decode path: positions 10..15 rotated at an offset match the full table rows.
    assert np.allclose(
        np.asarray(rope(mx.array(x[:, :, 10:]), theta=10000.0, offset=10)),
        expected[:, :, 10:],
        atol=1e-5,
    )
    # Single-position batched decode: the shape a scalar mx.fast.rope offset gets wrong.
    assert np.allclose(
        np.asarray(rope(mx.array(np.ascontiguousarray(x[:, :, 12:13])), theta=10000.0, offset=12)),
        expected[:, :, 12:13],
        atol=1e-5,
    )


@pytest.mark.parametrize("in_features,out_features", [(64, 64), (64, 256), (48, 64)])
def test_hbitlinear_shapes_and_non_power_of_two(in_features, out_features):
    # 48 is not a power of two, so the Hadamard branch must switch itself off cleanly.
    layer = MLXHBitLinear(in_features, out_features, config=_config())
    x = mx.random.normal((2, 6, in_features))
    out = layer(x)
    mx.eval(out)
    assert out.shape == (2, 6, out_features)
    assert bool(mx.all(mx.isfinite(out)).item())


def test_shared_projections_prepare_inputs_once(monkeypatch):
    config = _config()
    attention = MLXTernarySelfAttention(64, 4, config=config)
    mlp = MLXTernaryMLP(64, 4.0, config=config)
    cross_attention = MLXTernaryCrossAttention(64, 64, hidden_dim=64, num_heads=4, config=config)
    tracked = {
        id(attention.q_proj): "attention_q",
        id(attention.k_proj): "attention_k",
        id(attention.v_proj): "attention_v",
        id(mlp.gate_proj): "mlp_gate",
        id(mlp.up_proj): "mlp_up",
        id(cross_attention.k_proj): "cross_k",
        id(cross_attention.v_proj): "cross_v",
    }
    calls = dict.fromkeys(tracked.values(), 0)
    original = MLXHBitLinear.prepare_input

    def counted(layer, values):
        if name := tracked.get(id(layer)):
            calls[name] += 1
        return original(layer, values)

    monkeypatch.setattr(MLXHBitLinear, "prepare_input", counted)
    x = mx.random.normal((2, 8, 64))
    outputs = (attention(x), mlp(x), cross_attention(x, x))
    mx.eval(*outputs)

    assert calls == {
        "attention_q": 1,
        "attention_k": 0,
        "attention_v": 0,
        "mlp_gate": 1,
        "mlp_up": 0,
        "cross_k": 1,
        "cross_v": 0,
    }


def test_mid_proj_starts_as_identity():
    # The MLP seeds mid_proj to a true forward-pass identity so a fresh model
    # behaves like the classic two-matrix SwiGLU: H when use_hadamard=True
    # ((x @ H) @ H.T == x), or eye(N)*N when use_hadamard=False.
    mlx_mlp = MLXTernaryMLP(64, 4.0, config=_config())
    x = mx.random.normal((2, 8, 256))
    out = mlx_mlp.mid_proj(x)
    mx.eval(x, out)
    assert np.allclose(np.asarray(out), np.asarray(x), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("local_window", [None, 4])
@pytest.mark.parametrize("causal", [True, False])
def test_self_attention_and_transformer_block_shapes(local_window, causal):
    config = _config()
    attn = MLXTernarySelfAttention(64, 4, config=config, local_window=local_window, causal=causal)
    block = MLXTransformerBlock(64, 4, config=config, ffn_multiplier=4.0, local_window=local_window)
    x = mx.random.normal((2, 10, 64))
    y_attn = attn(x)
    y_block = block(x)
    mx.eval(y_attn, y_block)
    assert y_attn.shape == (2, 10, 64) and bool(mx.all(mx.isfinite(y_attn)).item())
    assert y_block.shape == (2, 10, 64) and bool(mx.all(mx.isfinite(y_block)).item())


def test_self_attention_honours_a_padding_mask():
    config = _config()
    mlx_attn = MLXTernarySelfAttention(64, 4, config=config, causal=True)
    rng = np.random.default_rng(4)
    x = rng.standard_normal((2, 10, 64)).astype(np.float32)
    mask = np.array([[True] * 10, [True] * 7 + [False] * 3])
    out_a = mlx_attn(mx.array(x), attention_mask=mx.array(mask))
    x_poisoned = x.copy()
    x_poisoned[1, 7:] = 999.0
    out_b = mlx_attn(mx.array(x_poisoned), attention_mask=mx.array(mask))
    mx.eval(out_a, out_b)
    # Valid prefix of row 1 must be completely unaffected by masked suffix values.
    assert np.allclose(np.asarray(out_a)[1, :7], np.asarray(out_b)[1, :7], atol=1e-5)


@pytest.mark.parametrize("query_dim,kv_dim,output_dim", [(64, 64, None), (64, 32, None), (32, 64, 64)])
def test_cross_attention_output_shapes(query_dim, kv_dim, output_dim):
    config = _config()
    mlx_attn = MLXTernaryCrossAttention(query_dim, kv_dim, hidden_dim=64, num_heads=4, config=config, output_dim=output_dim)
    query = mx.random.normal((2, 5, query_dim))
    kv = mx.random.normal((2, 9, kv_dim))
    out = mlx_attn(query, kv)
    mx.eval(out)
    assert out.shape == (2, 5, output_dim or query_dim)
    assert bool(mx.all(mx.isfinite(out)).item())


@pytest.mark.parametrize("with_padding", [False, True])
def test_patch_gather_equals_the_cross_attention_it_replaced(with_padding):
    # The decoder used to run cross-attention here with a one-hot mask. Softmax
    # over a single permitted key is 1 regardless of the query and key
    # projections, so the gather must reproduce it exactly -- which is also the
    # proof that dropping query_norm/q_proj/k_proj changed no output.
    config = _config()
    attn = MLXTernaryCrossAttention(64, 64, hidden_dim=64, num_heads=4, config=config)
    gather = MLXTernaryPatchGather(64, 64, hidden_dim=64, num_heads=4, config=config)
    mx.eval(attn.parameters(), gather.parameters())
    # Share the projections the gather kept; the rest exist only in `attn`.
    gather.update(
        tree_unflatten(
            [(name, value) for name, value in tree_flatten(attn.parameters()) if name.split(".")[0] in
             ("kv_norm", "v_proj", "out_proj")]
        )
    )
    mx.eval(gather.parameters())

    rng = np.random.default_rng(11)
    query = mx.array(rng.standard_normal((2, 12, 64)).astype(np.float32))
    latents = mx.array(rng.standard_normal((2, 4, 64)).astype(np.float32))
    ids = np.repeat(np.arange(4), 3)[None].repeat(2, axis=0).astype(np.int32)
    if with_padding:
        ids[1, 9:] = -1  # padded bytes carry no patch
    patch_ids = mx.array(ids)
    valid = patch_ids >= 0

    one_hot = (patch_ids[..., None] == mx.arange(4, dtype=patch_ids.dtype).reshape(1, 1, 4)) & valid[..., None]
    expected = attn(query, latents, mask=one_hot)
    actual = gather(query, latents, patch_ids, valid=valid)
    assert np.abs(np.asarray(actual) - np.asarray(expected)).max() < 1e-5

    if with_padding:
        # A byte with no patch keeps only its residual, never a gathered value.
        residual_only = gather.out_proj(mx.zeros((1, 1, 64)))
        assert np.allclose(
            np.asarray(actual)[1, 9:], np.asarray(query[1, 9:] + residual_only), atol=1e-5
        )


def test_patch_gather_drops_the_inert_projections():
    gather = MLXTernaryPatchGather(64, 64, hidden_dim=64, num_heads=4, config=_config())
    names = {name.split(".")[0] for name, _ in tree_flatten(gather.parameters())}
    assert names == {"kv_norm", "v_proj", "out_proj"}
    assert not hasattr(gather, "q_proj")


def test_cross_attention_zeroes_fully_masked_queries():
    # A query row with no permitted key still softmaxes to a uniform distribution
    # over the floor-filled logits, which is not zero. Cross-attention must zero it
    # so only the residual survives.
    config = _config()
    mlx_attn = MLXTernaryCrossAttention(64, 64, hidden_dim=64, num_heads=4, config=config)

    rng = np.random.default_rng(7)
    query = mx.array(rng.standard_normal((1, 4, 64)).astype(np.float32))
    kv = mx.array(rng.standard_normal((1, 6, 64)).astype(np.float32))
    mask = np.zeros((1, 4, 6), dtype=bool)
    mask[0, :3] = True  # row 3 attends to nothing

    actual = mlx_attn(query, kv, mask=mx.array(mask))
    residual_only = query[0, 3] + mlx_attn.out_proj(mx.zeros((1, 1, 64)))[0, 0]
    mx.eval(actual, residual_only)
    assert np.allclose(np.asarray(actual)[0, 3], np.asarray(residual_only), atol=1e-5)
    assert not np.allclose(np.asarray(actual)[0, 3], 0.0)


def test_cross_attention_reuses_projected_kv():
    config = _config()
    attn = MLXTernaryCrossAttention(64, 64, hidden_dim=64, num_heads=4, config=config)
    gather = MLXTernaryPatchGather(64, 64, hidden_dim=64, num_heads=4, config=config)
    rng = np.random.default_rng(8)
    query = mx.array(rng.standard_normal((2, 3, 64)).astype(np.float32))
    kv = mx.array(rng.standard_normal((2, 5, 64)).astype(np.float32))
    projected = attn.project_kv(kv)
    live = attn(query, kv)
    cached = attn(query, kv, projected_kv=projected)
    assert np.allclose(np.asarray(live), np.asarray(cached), atol=1e-5)
    values = gather.project_values(kv)
    patch_ids = mx.array([[0, 1, 4], [2, 2, 0]], dtype=mx.int32)
    live_g = gather(query, kv, patch_ids)
    cached_g = gather(query, kv, patch_ids, values=values)
    assert np.allclose(np.asarray(live_g), np.asarray(cached_g), atol=1e-5)


@pytest.mark.parametrize("length,span", [(8, 4), (10, 4), (15, 5)])
def test_cross_attention_uniform_spans_matches_dense(length, span):
    config = _config()
    attn = MLXTernaryCrossAttention(64, 64, hidden_dim=64, num_heads=4, config=config)
    rng = np.random.default_rng(length + span)
    query = mx.array(rng.standard_normal((2, (length + span - 1) // span, 64)).astype(np.float32))
    kv = mx.array(rng.standard_normal((2, length, 64)).astype(np.float32))
    patches = query.shape[1]
    lengths = np.full((2, patches), span, dtype=np.int32)
    lengths[:, -1] = length - span * (patches - 1)
    lengths = mx.array(lengths)
    ids = mx.sum(
        mx.arange(length, dtype=mx.int32).reshape(1, 1, length)
        >= mx.cumsum(lengths, axis=-1)[..., None],
        axis=1,
    )
    dense_mask = mx.arange(patches, dtype=mx.int32).reshape(1, patches, 1) == ids[:, None, :]
    dense = attn(query, kv, mask=dense_mask)
    spans = attn(query, kv, uniform_span_size=span, span_lengths=lengths)
    mx.eval(dense, spans)
    assert np.allclose(np.asarray(dense), np.asarray(spans), atol=3e-5, rtol=3e-5)
