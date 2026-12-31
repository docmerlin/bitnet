"""Rolling byte n-gram hash agreement, causality, and H-Net embedding tests."""

from __future__ import annotations

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from hnet.mlx_layers import MLXByteNgramEmbedding, _rolling_byte_ngram_hashes
from hnet.ngram_hash import hash_bases, reference_ngram_hashes


def _tokens(batch=3, length=24, seed=0):
    return np.random.default_rng(seed).integers(4, 260, size=(batch, length), dtype=np.int64)


def test_rolling_hash_matches_reference() -> None:
    sizes = (3, 4, 5, 6, 7, 8)
    vocab_size = 97
    ids = _tokens()
    expected_idx, expected_valid = reference_ngram_hashes(ids, sizes, vocab_size)

    actual_idx, actual_valid = _rolling_byte_ngram_hashes(
        mx.array(ids), sizes, vocab_size, tuple(hash_bases(max(sizes)))
    )
    mx.eval(actual_idx, actual_valid)
    actual_idx_np = np.asarray(actual_idx)
    actual_valid_np = np.asarray(actual_valid)
    assert np.array_equal(actual_valid_np, expected_valid)
    assert np.array_equal(actual_idx_np[expected_valid], expected_idx[expected_valid])
    assert (actual_idx_np[~expected_valid] == 0).all()


def test_hash_is_causal() -> None:
    sizes = (3, 4, 5, 6)
    vocab_size = 97
    bases = tuple(hash_bases(max(sizes)))
    ids = _tokens()
    before, _ = _rolling_byte_ngram_hashes(mx.array(ids), sizes, vocab_size, bases)
    bumped = ids.copy()
    bumped[:, 17:] = (bumped[:, 17:] + 7) % 260
    after, _ = _rolling_byte_ngram_hashes(mx.array(bumped), sizes, vocab_size, bases)
    mx.eval(before, after)
    assert np.array_equal(np.asarray(before)[:, :, :17], np.asarray(after)[:, :, :17])


def test_short_prefixes_are_dropped_not_hashed() -> None:
    sizes = (3, 4, 5, 6, 7, 8)
    _, valid = reference_ngram_hashes(_tokens(), sizes, 97)
    for slot, size in enumerate(sizes):
        assert not valid[slot, :, : size - 1].any()
        assert valid[slot, :, size - 1 :].all()


def test_byte_ngram_embedding_respects_mask() -> None:
    ids = mx.array(_tokens(batch=2, length=16), dtype=mx.int32)
    layer = MLXByteNgramEmbedding(32, sizes=(3, 4, 5, 6), vocab_size=97, ngram_dim=8)
    mx.eval(layer.parameters())
    base = mx.random.normal((2, 16, 32))
    mask = mx.concatenate(
        [mx.ones((2, 10), dtype=mx.bool_), mx.zeros((2, 6), dtype=mx.bool_)], axis=1
    )
    out = layer(base, ids, attention_mask=mask)
    mx.eval(out)
    assert out.shape == base.shape
    assert float(mx.max(mx.abs(out[:, 10:] - base[:, 10:]))) < 1e-5
