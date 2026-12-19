"""Helpers for FFN square-mid identity init (fresh start + soft resume)."""

from __future__ import annotations

from typing import Iterable, List, Sequence

import torch
import torch.nn as nn


FFN_MID_KEY_TOKENS = ("ffn_mid", "w_mid", "mid_proj")

# The BLT local decoder's cross-attention had a one-hot mask by construction --
# every byte reads exactly the patch it belongs to -- so softmax over its single
# permitted key was a constant 1 and these three could not affect the output.
# They received exactly zero gradient. TernaryPatchGather replaced the module
# with the gather it always was; checkpoints written before that still carry
# these tensors and must be allowed to load past them.
RETIRED_DECODER_CROSS_ATTN_TOKENS = ("query_norm", "q_proj", "k_proj")


def is_ffn_mid_key(key: str) -> bool:
    """True for the 3-stage FFN mid mats (dense / RFMoE / BLT)."""
    return any(token in key for token in FFN_MID_KEY_TOKENS)


def filter_ffn_mid_keys(keys: Iterable[str]) -> List[str]:
    return [k for k in keys if is_ffn_mid_key(k)]


def is_retired_decoder_cross_attn_key(key: str) -> bool:
    """True for a query/key tensor of the retired BLT decoder cross-attention."""
    if "local_decoder.cross_attn_layers" not in key:
        return False
    return any(f".{token}." in key for token in RETIRED_DECODER_CROSS_ATTN_TOKENS)


def filter_retired_decoder_cross_attn_keys(keys: Iterable[str]) -> List[str]:
    return [k for k in keys if is_retired_decoder_cross_attn_key(k)]


@torch.no_grad()
def copy_square_identity_(weight: torch.Tensor, *, hadamard: bool = False) -> bool:
    """In-place set a square 2D master weight so the layer's forward is ``I``.

    When ``hadamard=True`` (and ``N`` is a power of 2), ``HBitLinear`` applies
    the orthogonal Walsh-Hadamard transform ``H`` to its input before the linear
    matmul. Setting ``weight = H`` (entries ``±1/sqrt(N)``) has exact per-row
    abs-mean ``1/sqrt(N)``, so ternary quantization lands on ``H`` with zero
    error, ``(x @ H) @ H.T == x`` is a true pass-through, and master weights
    stay at normal ``1/sqrt(N)`` magnitude rather than freezing at ``0`` vs ``N``.

    When ``hadamard=False``, ``eye(N) * N`` gives ``mean(|row|) = 1`` so the
    ternary-quantised weight is ``eye(N)`` and ``x @ I == x``.

    Returns whether applied.
    """
    if weight.ndim != 2 or weight.size(0) != weight.size(1):
        return False
    size = weight.size(0)
    if hadamard and size > 0 and (size & (size - 1)) == 0:
        from layers.h_bitlinear import get_hadamard_tensor

        weight.copy_(get_hadamard_tensor(size, weight.device, weight.dtype))
    else:
        weight.copy_(torch.eye(size, device=weight.device, dtype=weight.dtype) * size)
    return True


def _module_uses_hadamard(model: nn.Module, param_name: str) -> bool:
    owner_path = param_name.rsplit(".", 1)[0] if "." in param_name else ""
    if not owner_path:
        return False
    try:
        owner = model.get_submodule(owner_path)
    except AttributeError:
        return False
    return getattr(owner, "hadamard_size", None) is not None


@torch.no_grad()
def init_all_ffn_mid_identity(model: nn.Module) -> List[str]:
    """Set every square FFN mid master weight on ``model`` to forward identity.

    Used for cold starts so 3-mat FFN begins near the classic 2-mat path:
    ``silu(mid(h)) == silu(h)``. Non-square mid tensors are left unchanged.
    """
    upgraded: List[str] = []
    for name, param in model.named_parameters():
        if not is_ffn_mid_key(name):
            continue
        if copy_square_identity_(param, hadamard=_module_uses_hadamard(model, name)):
            upgraded.append(name)
    return upgraded


@torch.no_grad()
def init_missing_ffn_mid_identity(
    model: nn.Module,
    missing_keys: Sequence[str],
) -> List[str]:
    """Initialize missing square mid weights to forward identity (continuity-friendly).

    Random Kaiming mid + ternary quantization scrambles a warm-started FFN body.
    Identity master weights make mid a true pass-through before training adapts
    them (accounting for Hadamard preconditioning when enabled).

    Returns the parameter names that were upgraded (subset of ``missing_keys``).
    Non-square mid tensors (unexpected) are left unchanged.
    """
    mid_missing = set(filter_ffn_mid_keys(missing_keys))
    if not mid_missing:
        return []

    upgraded: List[str] = []
    # state_dict keys use the module path; parameters share those names.
    for name, param in model.named_parameters():
        if name not in mid_missing:
            continue
        if copy_square_identity_(param, hadamard=_module_uses_hadamard(model, name)):
            upgraded.append(name)
    return upgraded
