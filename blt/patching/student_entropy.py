"""Student-side boundary model for future standalone BLT patching."""

from __future__ import annotations

import torch
import torch.nn as nn

from blt.config import TernaryBLTConfig
from blt.patching.entropy_model import cap_patch_lengths, patch_lengths_from_starts


def _causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    mask = torch.full((seq_len, seq_len), float("-inf"), device=device)
    return torch.triu(mask, diagonal=1)


class StudentEntropyModel(nn.Module):
    """Small full-precision boundary model for later student-driven patching.

    The first distillation path uses teacher patching directly. This module exists
    so the separate BLT package already has a place for future boundary learning.
    """

    def __init__(
        self,
        config: TernaryBLTConfig,
        *,
        dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("StudentEntropyModel dim must be divisible by num_heads")
        self.max_patch_length = config.max_patch_length
        self.embedding = nn.Embedding(config.vocab_size, dim)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=dim * 4,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.RMSNorm(dim)
        self.boundary_head = nn.Linear(dim, 1)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.embedding(input_ids)
        hidden = self.encoder(hidden, mask=_causal_mask(input_ids.size(1), input_ids.device))
        hidden = self.norm(hidden)
        return self.boundary_head(hidden).squeeze(-1)

    def predict_patch_lengths_from_logits(
        self,
        boundary_logits: torch.Tensor,
        *,
        threshold: float = 0.0,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        boundary_mask = boundary_logits > threshold
        boundary_mask[:, 0] = True
        # Vectorized: one cap scan + one scatter, rows already sum to seq_len.
        starts = cap_patch_lengths(boundary_mask, self.max_patch_length or 0)
        lengths = patch_lengths_from_starts(starts)
        if attention_mask is not None:
            from blt.patching.teacher_patcher import normalize_patch_lengths_to_targets

            valid_lengths = attention_mask.to(dtype=torch.long).sum(dim=1)
            lengths = normalize_patch_lengths_to_targets(lengths, valid_lengths)
        return lengths

    def predict_patch_lengths(
        self,
        input_ids: torch.Tensor,
        *,
        threshold: float = 0.0,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        boundary_logits = self.forward(input_ids)
        return self.predict_patch_lengths_from_logits(
            boundary_logits, threshold=threshold, attention_mask=attention_mask
        )
