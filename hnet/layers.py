"""PyTorch primitives for ternary H-Net (Dynamic Chunking).

Structural and numerical mirror of :mod:`hnet.mlx_layers`, implementing
arXiv:2507.07955 (Hwang, Wang, Gu) with identical parameter names so weights
transfer 1:1 between PyTorch and MLX.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def ste_ones(p: torch.Tensor) -> torch.Tensor:
    """Straight-through estimator with forward value 1.0 and unit gradient w.r.t. ``p``."""
    return p + (torch.ones_like(p) - p).detach()


def ratio_loss(
    boundary_mask: torch.Tensor,
    boundary_prob: torch.Tensor,
    target_ratio: float,
    *,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Auxiliary ratio loss (arXiv:2507.07955 Eq. 10) targeting compression ratio ``N``."""
    n = float(target_ratio)
    b = boundary_mask.float().detach()
    p = boundary_prob.float()
    if attention_mask is not None:
        valid = attention_mask.float()
        denom = valid.sum().clamp_min(1.0)
        f = (b * valid).sum() / denom
        g = (p * valid).sum() / denom
    else:
        f = b.mean()
        g = p.mean()
    return (n / (n - 1.0)) * ((n - 1.0) * f * g + (1.0 - f) * (1.0 - g))


def parallel_linear_recurrence(a: torch.Tensor, u: torch.Tensor, *, dim: int = 1) -> torch.Tensor:
    """Exact ``O(log L)`` parallel associative scan for ``y[t] = a[t] * y[t-1] + u[t]``."""
    length = a.size(dim)
    if length <= 1:
        return u

    if dim != 1:
        a = a.transpose(dim, 1)
        u = u.transpose(dim, 1)

    a_cur = a.float()
    u_cur = u.float()
    offset = 1
    while offset < length:
        a_prev = a_cur[:, :-offset]
        u_prev = u_cur[:, :-offset]
        a_hi = a_cur[:, offset:]
        u_hi = u_cur[:, offset:]
        u_new = torch.cat([u_cur[:, :offset], a_hi * u_prev + u_hi], dim=1)
        a_new = torch.cat([a_cur[:, :offset], a_hi * a_prev], dim=1)
        a_cur, u_cur = a_new, u_new
        offset *= 2

    if dim != 1:
        u_cur = u_cur.transpose(dim, 1)
    return u_cur


@dataclass(slots=True)
class RoutingOutput:
    boundary_prob: torch.Tensor
    boundary_mask: torch.Tensor
    selected_prob: torch.Tensor


class RoutingModule(nn.Module):
    """PyTorch mirror of :class:`hnet.mlx_layers.MLXRoutingModule`."""

    def __init__(self, dim: int, *, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        nn.init.eye_(self.q_proj.weight)
        nn.init.eye_(self.k_proj.weight)

    @staticmethod
    def _l2_normalize(x: torch.Tensor, eps: float) -> torch.Tensor:
        x_f = x.float()
        norm = torch.sqrt((x_f * x_f).sum(dim=-1, keepdim=True).clamp_min(eps * eps))
        return x_f / norm

    def forward(
        self,
        hidden: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
    ) -> RoutingOutput:
        batch_size, seq_len, _ = hidden.shape
        device = hidden.device
        if seq_len == 0:
            empty_f = torch.zeros(batch_size, 0, dtype=torch.float32, device=device)
            empty_b = torch.zeros(batch_size, 0, dtype=torch.bool, device=device)
            return RoutingOutput(empty_f, empty_b, empty_f)

        ones_first = torch.ones(batch_size, 1, dtype=torch.float32, device=device)
        if seq_len == 1:
            p = ones_first
        else:
            q = self._l2_normalize(self.q_proj(hidden[:, :-1]), self.eps)
            k = self._l2_normalize(self.k_proj(hidden[:, 1:]), self.eps)
            cos_sim = (q * k).sum(dim=-1)
            p_rest = (0.5 * (1.0 - cos_sim)).clamp(0.0, 1.0)
            p = torch.cat([ones_first, p_rest], dim=1)

        if attention_mask is not None:
            valid = attention_mask.bool()
            p = p.masked_fill(~valid, 0.0)
            b = (p >= 0.5) & valid
        else:
            b = p >= 0.5

        selected = torch.where(b, p, 1.0 - p)
        if attention_mask is not None:
            selected = selected.masked_fill(~attention_mask.bool(), 0.0)
        return RoutingOutput(boundary_prob=p, boundary_mask=b, selected_prob=selected)


@dataclass(slots=True)
class ChunkOutput:
    chunk_hidden: torch.Tensor
    chunk_probs: torch.Tensor
    chunk_mask: torch.Tensor
    token_chunk_idx: torch.Tensor


class ChunkLayer(nn.Module):
    """PyTorch mirror of :class:`hnet.mlx_layers.MLXChunkLayer`."""

    def forward(
        self,
        hidden: torch.Tensor,
        boundary_mask: torch.Tensor,
        boundary_prob: torch.Tensor,
        *,
        capacity: int | None = None,
    ) -> ChunkOutput:
        batch_size, seq_len, dim = hidden.shape
        device = hidden.device
        b = boundary_mask.bool()
        b_safe = torch.cat([torch.ones(batch_size, 1, dtype=torch.bool, device=device), b[:, 1:]], dim=1)

        if capacity is None:
            cap = max(1, int(b_safe.sum(dim=1).max().item()))
        else:
            cap = min(max(1, int(capacity)), seq_len)

        raw_pos = b_safe.long().cumsum(dim=1) - 1
        effective_b = b_safe & (raw_pos < cap)
        effective_counts = effective_b.long().sum(dim=1)
        token_chunk_idx = (effective_b.long().cumsum(dim=1) - 1).clamp(0, cap - 1)

        positions = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
        sort_key = torch.where(effective_b, positions, positions + seq_len)
        order = torch.argsort(sort_key, dim=1)[:, :cap].detach()

        chunk_mask = torch.arange(cap, device=device).unsqueeze(0) < effective_counts.unsqueeze(1)
        chunk_hidden = torch.gather(hidden, 1, order.unsqueeze(-1).expand(batch_size, cap, dim))
        chunk_hidden = chunk_hidden.masked_fill(~chunk_mask.unsqueeze(-1), 0.0)
        chunk_probs = torch.gather(boundary_prob.float(), 1, order)
        chunk_probs = chunk_probs.masked_fill(~chunk_mask, 0.0)

        return ChunkOutput(
            chunk_hidden=chunk_hidden,
            chunk_probs=chunk_probs,
            chunk_mask=chunk_mask,
            token_chunk_idx=token_chunk_idx,
        )


class DeChunkLayer(nn.Module):
    """PyTorch mirror of :class:`hnet.mlx_layers.MLXDeChunkLayer`."""

    def forward(
        self,
        chunk_hidden: torch.Tensor,
        chunk_probs: torch.Tensor,
        token_chunk_idx: torch.Tensor,
        *,
        chunk_mask: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dtype = chunk_hidden.dtype
        z = chunk_hidden.float()
        p = chunk_probs.float().clamp(0.0, 1.0)
        if chunk_mask is not None:
            p = p.masked_fill(~chunk_mask.bool(), 0.0)

        if p.size(1) > 0:
            p_eff = torch.cat([torch.ones(p.size(0), 1, dtype=torch.float32, device=p.device), p[:, 1:]], dim=1)
        else:
            p_eff = p

        a = (1.0 - p_eff).unsqueeze(-1)
        u = p_eff.unsqueeze(-1) * z
        z_bar = parallel_linear_recurrence(a, u, dim=1).to(dtype=dtype)

        gather_idx = token_chunk_idx.unsqueeze(-1).expand(-1, -1, z_bar.size(-1))
        expanded = torch.gather(z_bar, 1, gather_idx)
        if attention_mask is not None:
            expanded = expanded.masked_fill(~attention_mask.bool().unsqueeze(-1), 0.0)
        return expanded
