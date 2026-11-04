"""Regression tests for BLT patch utilities."""


import torch

from blt.patching.teacher_patcher import (
    build_uniform_patch_lengths,
    normalize_patch_lengths,
    patch_ids_from_lengths,
    patch_membership_mask,
    patch_start_mask_from_lengths,
    pool_patch_representations,
)
from blt.patching.student_entropy import StudentEntropyModel
from blt.config import TernaryBLTConfig


def test_patch_length_normalization_and_ids() -> bool:
    patch_lengths = torch.tensor([[3, 3, 2], [4, 4, 0]], dtype=torch.long)
    normalized = normalize_patch_lengths(patch_lengths, target_length=7)
    assert normalized.tolist() == [[3, 3, 1], [4, 3, 0]], normalized.tolist()

    trailing_trim = normalize_patch_lengths(torch.tensor([[1, 1, 1, 1, 1]], dtype=torch.long), target_length=4)
    assert trailing_trim.tolist() == [[1, 1, 1, 1, 0]], trailing_trim.tolist()

    patch_ids = patch_ids_from_lengths(normalized, seq_len=7)
    assert patch_ids.tolist() == [[0, 0, 0, 1, 1, 1, 2], [0, 0, 0, 0, 1, 1, 1]], patch_ids.tolist()

    query_mask = patch_membership_mask(patch_ids, num_patches=3, patches_as_queries=True)
    key_mask = patch_membership_mask(patch_ids, num_patches=3, patches_as_queries=False)
    assert query_mask.shape == (2, 3, 7)
    assert key_mask.shape == (2, 7, 3)
    assert query_mask[0, 2].sum().item() == 1
    assert key_mask[1, :, 2].sum().item() == 0

    uniform = build_uniform_patch_lengths(2, 10, 4, device=torch.device("cpu"))
    assert uniform.tolist() == [[4, 4, 2], [4, 4, 2]], uniform.tolist()

    start_mask = patch_start_mask_from_lengths(torch.tensor([[6, 1, 0]], dtype=torch.long), seq_len=7)
    assert start_mask.tolist() == [[True, False, False, False, False, False, True]], start_mask.tolist()

    patcher = StudentEntropyModel(
        TernaryBLTConfig(max_patch_length=3),
        dim=32,
        num_layers=1,
        num_heads=4,
    )
    boundary_logits = torch.full((1, 10), -1.0)
    boundary_logits[:, 0] = 1.0
    capped_patch_lengths = patcher.predict_patch_lengths_from_logits(boundary_logits)
    assert capped_patch_lengths.tolist() == [[3, 3, 3, 1]], capped_patch_lengths.tolist()

    print("BLT patching utility tests passed")
    return True


def _reference_fit(row: list[int], target: int) -> list[int]:
    """The original per-row loop, kept as the oracle for the vectorized version."""
    row = list(row)
    total = sum(row)
    if total == target:
        return row
    if target == 0:
        return [0] * len(row)
    valid = [i for i, v in enumerate(row) if v > 0]
    if not valid:
        row[0] = target
        return row
    if total > target:
        overflow = total - target
        for i in reversed(valid):
            take = min(row[i], overflow)
            row[i] -= take
            overflow -= take
    else:
        row[valid[-1]] += target - total
    return row


def test_vectorized_patching_matches_loop_reference() -> None:
    from blt.patching.teacher_patcher import normalize_patch_lengths_to_targets

    generator = torch.Generator().manual_seed(0)
    for _ in range(200):
        batch, patches = 3, int(torch.randint(1, 7, (1,), generator=generator))
        lengths = torch.randint(0, 5, (batch, patches), generator=generator)
        targets = torch.randint(0, 20, (batch,), generator=generator)
        actual = normalize_patch_lengths_to_targets(lengths, targets).tolist()
        expected = [_reference_fit(r, t) for r, t in zip(lengths.tolist(), targets.tolist())]
        assert actual == expected, (lengths.tolist(), targets.tolist(), actual)

    # Pooling: per-row index_add_ over valid bytes, as the loop did.
    hidden = torch.randn(2, 7, 4, generator=generator)
    lengths = torch.tensor([[3, 3, 1], [4, 3, 0]])
    mask = torch.tensor([[1] * 7, [1] * 5 + [0] * 2], dtype=torch.bool)
    ids = patch_ids_from_lengths(lengths, 7).masked_fill(~mask, -1)
    expected = torch.zeros(2, 3, 4)
    for b in range(2):
        for p in range(3):
            members = (ids[b] == p) & mask[b]
            if members.any():
                expected[b, p] = hidden[b][members].mean(dim=0)
    actual = pool_patch_representations(hidden, lengths, patch_ids=ids, token_mask=mask)
    assert torch.allclose(actual, expected, atol=1e-6)


if __name__ == "__main__":
    test_patch_length_normalization_and_ids()
