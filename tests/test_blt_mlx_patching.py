"""Unit and reference-equivalence tests for the MLX patch utilities.

Vectorized cumsum arithmetic and membership-matmul pooling are checked against
straightforward per-row NumPy reference loops across ragged cases (empty rows,
trailing zero-length patches, over- and under-long totals).
"""

import mlx.core as mx
import numpy as np
import pytest

from blt import mlx_patching as mlx_p

CASES = [
    [[4, 4, 4]],
    [[6, 1]],
    [[4, 4, 0]],  # trailing empty patch
    [[0, 0, 0]],  # wholly empty row
    [[3, 5, 2], [10, 0, 0], [1, 1, 1]],  # ragged batch
    [[7]],
]


def _ref_normalize_row(row: list[int], target: int) -> list[int]:
    if not row or target == 0:
        return [0] * len(row)
    out = []
    remaining = target
    for length in row:
        keep = max(0, min(length, remaining))
        out.append(keep)
        remaining -= keep
    if remaining > 0:
        last = max((i for i, v in enumerate(out) if v > 0), default=0)
        out[last] += remaining
    return out


def _ref_patch_ids(lengths: np.ndarray, seq_len: int) -> np.ndarray:
    batch = lengths.shape[0]
    ids = np.full((batch, seq_len), lengths.shape[1], dtype=np.int32)
    for b in range(batch):
        pos = 0
        for p, length in enumerate(lengths[b]):
            end = min(pos + int(length), seq_len)
            ids[b, pos:end] = p
            pos = end
    return ids


def _ref_pool(hidden: np.ndarray, lengths: np.ndarray, *, token_mask: np.ndarray | None = None, pooling: str = "mean") -> np.ndarray:
    batch, seq_len, dim = hidden.shape
    num_patches = lengths.shape[1]
    ids = _ref_patch_ids(lengths, seq_len)
    mask = np.ones((batch, seq_len), dtype=bool) if token_mask is None else token_mask
    out = np.zeros((batch, num_patches, dim), dtype=np.float32)
    counts = np.zeros((batch, num_patches, 1), dtype=np.float32)
    for b in range(batch):
        for t in range(seq_len):
            p = int(ids[b, t])
            if mask[b, t] and 0 <= p < num_patches:
                out[b, p] += hidden[b, t]
                counts[b, p, 0] += 1.0
    if pooling == "mean":
        out /= np.maximum(counts, 1.0)
    return out


@pytest.mark.parametrize("lengths", CASES)
@pytest.mark.parametrize("target", [0, 1, 5, 12, 20])
def test_normalize_patch_lengths_matches_reference(lengths, target):
    arr = np.asarray(lengths, dtype=np.int32)
    expected = np.asarray([_ref_normalize_row(list(row), target) for row in arr], dtype=np.int32)
    actual = mlx_p.normalize_patch_lengths(mx.array(arr), target)
    assert np.array_equal(np.asarray(actual), expected)
    # The contract the callers rely on: rows sum to the target.
    assert np.all(np.asarray(mx.sum(actual, axis=-1)) == target)


@pytest.mark.parametrize("lengths", CASES)
def test_normalize_to_targets_matches_reference(lengths):
    arr = np.asarray(lengths, dtype=np.int32)
    rows = arr.shape[0]
    for targets in ([0] * rows, [5] * rows, list(range(rows))):
        expected = np.asarray(
            [_ref_normalize_row(list(row), t) for row, t in zip(arr, targets)], dtype=np.int32
        )
        actual = mlx_p.normalize_patch_lengths_to_targets(
            mx.array(arr), mx.array(np.asarray(targets, np.int32))
        )
        assert np.array_equal(np.asarray(actual), expected)


@pytest.mark.parametrize("lengths", CASES)
def test_patch_ids_and_masks_match_reference(lengths):
    arr = np.asarray(lengths, dtype=np.int32)
    seq_len = int(arr.sum(axis=-1).max()) or 1

    expected_ids = _ref_patch_ids(arr, seq_len)
    mlx_ids = mlx_p.patch_ids_from_lengths(mx.array(arr), seq_len)
    assert np.array_equal(np.asarray(mlx_ids), expected_ids)

    num_patches = arr.shape[1]
    for as_queries in (True, False):
        p_range = np.arange(num_patches, dtype=np.int32)
        if as_queries:
            expected_mask = p_range.reshape(1, num_patches, 1) == expected_ids[:, None, :]
        else:
            expected_mask = expected_ids[..., None] == p_range.reshape(1, 1, num_patches)
        actual = mlx_p.patch_membership_mask(mlx_ids, num_patches, patches_as_queries=as_queries)
        assert np.array_equal(np.asarray(actual), expected_mask)

    assert np.array_equal(np.asarray(mlx_p.patch_presence_mask(mx.array(arr))), arr > 0)


def test_uniform_patch_lengths_matches_reference():
    for seq_len in (1, 7, 8, 13):
        for patch_size in (1, 4, 6):
            num_patches = (seq_len + patch_size - 1) // patch_size
            row = [patch_size] * (num_patches - 1) + [seq_len - patch_size * (num_patches - 1)]
            expected = np.broadcast_to(np.asarray(row, dtype=np.int32), (3, num_patches))
            actual = mlx_p.build_uniform_patch_lengths(3, seq_len, patch_size)
            assert np.array_equal(np.asarray(actual), expected)


@pytest.mark.parametrize("pooling", ["mean", "sum"])
@pytest.mark.parametrize("lengths", CASES)
def test_pooling_matches_reference(pooling, lengths):
    arr = np.asarray(lengths, dtype=np.int32)
    batch, num_patches = arr.shape
    seq_len = int(arr.sum(axis=-1).max()) or 1
    norm_arr = np.asarray([_ref_normalize_row(list(row), seq_len) for row in arr], dtype=np.int32)
    mlx_lengths = mlx_p.normalize_patch_lengths(mx.array(arr), seq_len)

    rng = np.random.default_rng(0)
    hidden = rng.standard_normal((batch, seq_len, 8)).astype(np.float32)

    expected = _ref_pool(hidden, norm_arr, pooling=pooling)
    actual = mlx_p.pool_patch_representations(mx.array(hidden), mlx_lengths, pooling=pooling)
    assert np.allclose(np.asarray(actual), expected, atol=1e-5)
    assert actual.shape == (batch, num_patches, 8)


def test_pooling_honours_the_token_mask():
    arr = np.asarray([[4, 4]], dtype=np.int32)
    rng = np.random.default_rng(1)
    hidden = rng.standard_normal((1, 8, 8)).astype(np.float32)
    mask = np.array([[True] * 6 + [False] * 2])

    expected = _ref_pool(hidden, arr, token_mask=mask)
    actual = mlx_p.pool_patch_representations(
        mx.array(hidden), mx.array(arr), token_mask=mx.array(mask)
    )
    assert np.allclose(np.asarray(actual), expected, atol=1e-5)


def test_patch_start_mask_matches_reference():
    for lengths in ([[4, 4, 4]], [[6, 1]], [[3, 5, 2], [10, 0, 0]]):
        arr = np.asarray(lengths, dtype=np.int32)
        seq_len = int(arr.sum(axis=-1).max())
        expected = np.zeros((arr.shape[0], seq_len), dtype=bool)
        for b in range(arr.shape[0]):
            pos = 0
            for length in arr[b]:
                if length > 0 and pos < seq_len:
                    expected[b, pos] = True
                pos += int(length)
        actual = mlx_p.patch_start_mask_from_lengths(mx.array(arr), seq_len)
        assert np.array_equal(np.asarray(actual), expected)


def test_normalize_rejects_a_negative_target():
    with pytest.raises(ValueError, match="target_length must be non-negative"):
        mlx_p.normalize_patch_lengths(mx.array([[4, 4]], dtype=mx.int32), -1)
