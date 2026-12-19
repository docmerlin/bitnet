"""Teacher-forced patch utilities for BLT distillation."""

from __future__ import annotations

from dataclasses import dataclass

import torch


def build_uniform_patch_lengths(
    batch_size: int,
    seq_len: int,
    patch_size: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    num_patches = (seq_len + patch_size - 1) // patch_size
    patch_lengths = torch.zeros(batch_size, num_patches, dtype=torch.long, device=device)
    if num_patches == 0:
        return patch_lengths
    patch_lengths[:, :-1] = patch_size
    patch_lengths[:, -1] = seq_len - patch_size * (num_patches - 1)
    return patch_lengths


def patch_ids_from_lengths(patch_lengths: torch.Tensor, seq_len: int) -> torch.Tensor:
    if patch_lengths.ndim != 2:
        raise ValueError("patch_lengths must be shaped [batch, num_patches]")
    if patch_lengths.size(1) == 0 or seq_len == 0:
        return torch.zeros(patch_lengths.size(0), seq_len, dtype=torch.long, device=patch_lengths.device)
    cumulative = patch_lengths.cumsum(dim=-1).contiguous()
    positions = torch.arange(seq_len, device=patch_lengths.device, dtype=cumulative.dtype)
    positions = positions.unsqueeze(0).expand(patch_lengths.size(0), seq_len).contiguous()
    return torch.searchsorted(cumulative, positions, right=True)


def _fit_rows(lengths: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Trim or extend each row of ``lengths`` to sum to its ``targets`` entry.

    Same algorithm as :func:`blt.mlx_patching.normalize_patch_lengths_to_targets`:
    patch ``i`` keeps ``clip(target - offset_i, 0, len_i)``, then any shortfall
    lands on the last non-empty patch (patch 0 for an empty row). No per-row loop
    and no host sync, so ``torch.compile`` sees no graph break here.
    """
    offsets = lengths.cumsum(dim=-1) - lengths
    trimmed = torch.minimum((targets - offsets).clamp_min(0), lengths)
    shortfall = targets - trimmed.sum(dim=-1, keepdim=True)
    columns = torch.arange(lengths.size(1), device=lengths.device).view(1, -1)
    last = torch.where(trimmed > 0, columns, -1).amax(dim=-1, keepdim=True).clamp_min(0)
    extended = trimmed + torch.where(columns == last, shortfall, 0)
    return torch.where(targets == 0, 0, extended)


def normalize_patch_lengths_to_targets(
    patch_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
) -> torch.Tensor:
    if patch_lengths.ndim != 2:
        raise ValueError("patch_lengths must be shaped [batch, num_patches]")
    if target_lengths.ndim != 1 or target_lengths.size(0) != patch_lengths.size(0):
        raise ValueError("target_lengths must be shaped [batch]")

    lengths = patch_lengths.to(dtype=torch.long)
    if lengths.size(1) == 0:
        return lengths.clone()
    # No negative-target check: reading the values would sync. Targets are
    # attention-mask row sums, which cannot be negative.
    targets = target_lengths.to(device=lengths.device, dtype=torch.long).view(-1, 1)
    return _fit_rows(lengths, targets)


def patch_presence_mask(patch_lengths: torch.Tensor) -> torch.Tensor:
    return patch_lengths > 0


def patch_start_mask_from_lengths(patch_lengths: torch.Tensor, seq_len: int) -> torch.Tensor:
    if patch_lengths.ndim != 2:
        raise ValueError("patch_lengths must be shaped [batch, num_patches]")
    mask = torch.zeros(patch_lengths.size(0), seq_len, dtype=torch.bool, device=patch_lengths.device)
    if seq_len == 0:
        return mask

    starts = torch.cat(
        [
            torch.zeros(patch_lengths.size(0), 1, dtype=torch.long, device=patch_lengths.device),
            patch_lengths.cumsum(dim=-1)[:, :-1],
        ],
        dim=1,
    )
    valid = patch_lengths > 0
    if torch.any(valid):
        batch_indices, patch_indices = torch.nonzero(valid, as_tuple=True)
        start_indices = starts[batch_indices, patch_indices]
        if torch.any(start_indices >= seq_len):
            raise ValueError("valid patch starts must be within the sequence length")
        mask[batch_indices, start_indices] = True
    return mask


def patch_membership_mask(
    patch_ids: torch.Tensor,
    num_patches: int,
    *,
    patches_as_queries: bool,
) -> torch.Tensor:
    patch_range = torch.arange(num_patches, device=patch_ids.device)
    if patches_as_queries:
        return patch_range.view(1, num_patches, 1) == patch_ids.unsqueeze(1)
    return patch_ids.unsqueeze(-1) == patch_range.view(1, 1, num_patches)


def normalize_patch_lengths(patch_lengths: torch.Tensor, target_length: int) -> torch.Tensor:
    """Trim or extend trailing patches so lengths sum to ``target_length``."""
    if target_length < 0:
        raise ValueError("target_length must be non-negative")
    lengths = patch_lengths.to(dtype=torch.long)
    if lengths.size(1) == 0:
        return lengths.clone()
    targets = torch.full((lengths.size(0), 1), target_length, dtype=torch.long, device=lengths.device)
    return _fit_rows(lengths, targets)


def pool_patch_representations(
    hidden_states: torch.Tensor,
    patch_lengths: torch.Tensor,
    *,
    patch_ids: torch.Tensor | None = None,
    token_mask: torch.Tensor | None = None,
    pooling: str = "mean",
) -> torch.Tensor:
    if pooling not in {"mean", "sum"}:
        raise ValueError(f"unsupported pooling mode: {pooling}")

    batch_size, seq_len, hidden_dim = hidden_states.shape
    if patch_ids is None:
        patch_ids = patch_ids_from_lengths(patch_lengths, seq_len)

    if token_mask is None:
        token_mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device=hidden_states.device)
    else:
        token_mask = token_mask.to(device=hidden_states.device, dtype=torch.bool)

    # One scatter over the whole batch rather than a per-row index_add_ loop.
    # Masked bytes, ids of -1 (padding) and ids past the last patch get weight 0.
    max_num_patches = patch_lengths.size(1)
    in_range = token_mask & (patch_ids >= 0) & (patch_ids < max_num_patches)
    weights = in_range.to(hidden_states.dtype)
    index = patch_ids.clamp(0, max(max_num_patches - 1, 0))
    pooled = hidden_states.new_zeros(batch_size, max_num_patches, hidden_dim)
    counts = hidden_states.new_zeros(batch_size, max_num_patches)
    if max_num_patches:
        pooled = pooled.scatter_add(
            1, index.unsqueeze(-1).expand(-1, -1, hidden_dim), hidden_states * weights.unsqueeze(-1)
        )
        counts = counts.scatter_add(1, index, weights)
    counts = counts.unsqueeze(-1)

    if pooling == "mean":
        pooled = pooled / counts.clamp_min(1.0)
    return pooled


@dataclass(slots=True)
class UniformPatcher:
    patch_size: int

    def patch(self, tokens: torch.Tensor) -> torch.Tensor:
        return build_uniform_patch_lengths(tokens.size(0), tokens.size(1), self.patch_size, device=tokens.device)
