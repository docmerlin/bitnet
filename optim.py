"""C-MUD optimizer: cautious MomentUm Decorrelation with an 8-bit C-Lion fallback.

This implements the optimizer plan documented in the README:

- **C-MUD** for 2D matrix weights (the bulk of the model). MUD (MomentUm
  Decorrelation, Southworth & Thomas 2026) *decorrelates* heavy-ball momentum with a
  triangular whitening surrogate rather than Muon's polar / Newton-Schulz iteration:
  each pass row-normalizes the matrix, forms the row Gram ``G = Q Qᵀ``, takes its
  lower triangle ``T = tril(G)`` as a cheap Cholesky-like factor, applies a forward
  triangular solve ``Q <- T⁻¹ Q``, and re-normalizes. New runs batch independent
  32-row blocks (default; 64 still fine for step time); ``block_size=None`` keeps
  full-matrix whitening. The ``C-`` prefix
  is the cautious-optimizer mask from *Cautious Optimizers: Improving Training with
  One Line of Code*, which zeroes any per-coordinate update whose sign disagrees
  with the current gradient and rescales the survivors to preserve average step size.

- **8-bit C-Lion** for every other parameter (embeddings, norms, biases, scalar
  gates, AttnRes scales). This is the cautious variant of Lion; its single momentum
  buffer is stored as block-wise int8 to keep optimizer memory low. Lion's
  sign-based update is robust to the quantization noise, which is what makes 8-bit
  Lion practical.

The two paths live in one :class:`Optimizer` so they compose with ``LambdaLR`` and
``torch.cuda.amp.GradScaler`` exactly like a normal optimizer: each parameter group
carries a ``kind`` of ``"mud"`` or ``"clion"`` and :meth:`CMUD.step` dispatches on it.
"""

from __future__ import annotations

from typing import Any, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim.optimizer import Optimizer

_QUANT_BLOCK_SIZE = 2048


def mud_decorrelate(
    update: torch.Tensor,
    passes: int = 1,
    eps: float = 1e-8,
    block_size: int | None = None,
) -> torch.Tensor:
    """MUD triangular whitening of a momentum matrix (Algorithm 2 of the MUD paper).

    Decorrelates ``update`` toward row-orthonormal blocks using a lower-triangular
    Gram surrogate and a forward triangular solve instead of Muon's polar iteration.
    ``block_size=None`` whitens the full smaller dimension ``k = min(n, m)``; a block
    size batches independent row groups. Each of ``passes`` iterations:

    1. row-normalize ``Q = diag((r + ε)⁻¹) M``     (``r`` = per-row L2 norms),
    2. form the row Gram ``G = Q Qᵀ``,
    3. take its lower triangle ``T = tril(G)``,
    4. forward-solve ``Q = T⁻¹ Q``,
    5. row-normalize again from ``Q``'s recomputed norms.

    Work is done in fp32 on the ``k×d`` orientation (transposing tall matrices so the
    triangular solve is over the smaller dimension), then transposed back.
    """
    if update.ndim != 2:
        raise ValueError("mud_decorrelate expects a 2D matrix")
    if passes < 1:
        raise ValueError("passes must be >= 1")
    if block_size is not None and block_size < 1:
        raise ValueError("block_size must be positive")

    q = update.to(torch.float32)
    transposed = q.size(0) > q.size(1)
    if transposed:
        q = q.t()  # now k x d with k = min(n, m) <= d

    rows = q.size(0)
    blocked = block_size is not None and rows > block_size
    if blocked:
        pad = (-rows) % block_size
        if pad:
            q = torch.cat((q, q.new_zeros(pad, q.size(1))))
        q = q.reshape(-1, block_size, q.size(1))

    for _ in range(passes):
        row_norm = q.norm(dim=-1, keepdim=True)
        q = q / (row_norm + eps)
        gram = q @ q.transpose(-1, -2)
        tri = torch.tril(gram)
        # Guard the triangular solve: an all-zero momentum row normalizes to zero,
        # leaving a zero on the Gram diagonal that would make the solve divide by
        # zero and emit NaNs. A small ridge keeps T invertible (rows are unit-norm
        # so the diagonal is otherwise ~1, making this negligible).
        tri.diagonal(dim1=-2, dim2=-1).add_(eps)
        q = torch.linalg.solve_triangular(tri, q, upper=False)
        row_norm = q.norm(dim=-1, keepdim=True)
        q = q / (row_norm + eps)

    if blocked:
        q = q.reshape(-1, q.size(-1))[:rows]
    if transposed:
        q = q.t()
    return q.to(update.dtype)


def cautious_mask(update: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    """Apply the cautious-optimizer mask to a proposed (pre-``lr``) update.

    Coordinates where the update and gradient share a sign are kept; the rest are
    zeroed. Survivors are rescaled by ``active / kept`` (counting only coordinates
    with a non-zero gradient, so sparse lookup tables are not inflated by unseen
    rows) so the mean step magnitude on active coordinates is preserved. The
    descent step is ``param -= lr * update``, so sign agreement means the step
    moves against the gradient.
    """
    mask = update * grad > 0
    active = grad != 0
    scale = active.sum(dtype=torch.float32) / mask.sum(dtype=torch.float32).clamp_min(1.0)
    return update.mul(mask.to(update.dtype)).mul_(scale.to(update.dtype))


def _quantize_blockwise(tensor: torch.Tensor, block_size: int = _QUANT_BLOCK_SIZE) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric block-wise int8 quantization with a per-block fp32 scale."""
    flat = tensor.reshape(-1)
    pad = (-flat.numel()) % block_size
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    blocks = flat.view(-1, block_size)
    scale = blocks.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
    quantized = torch.clamp(torch.round(blocks / scale), -127, 127).to(torch.int8)
    return quantized, scale.squeeze(1)


def _dequantize_blockwise(
    quantized: torch.Tensor,
    scale: torch.Tensor,
    shape: torch.Size,
) -> torch.Tensor:
    blocks = quantized.to(torch.float32) * scale.unsqueeze(1)
    return blocks.reshape(-1)[: shape.numel()].view(shape)


def split_parameters_for_cmud(model: nn.Module) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
    """Route parameters into ``(mud_params, fallback_params)``.

    2D weights take the MUD path, except embedding tables (which are handled by the
    C-Lion fallback, matching Muon recipes that keep embeddings on an Adam/Lion-style
    optimizer). Tied weights are de-duplicated by identity so a shared embedding /
    output projection is only optimized once.
    """
    embedding_param_ids = {
        id(module.weight)
        for module in model.modules()
        if isinstance(module, nn.Embedding)
    }
    # An untied output head is a token-indexed table too, so it belongs with the
    # embeddings rather than in MUD's whitening -- the split modded-nanogpt uses.
    # When tied it is the same tensor and the id is already in the set.
    for head_name in ("lm_head", "output_head"):
        head = getattr(model, head_name, None)
        if head is not None and getattr(head, "weight", None) is not None:
            embedding_param_ids.add(id(head.weight))

    mud_params: List[nn.Parameter] = []
    fallback_params: List[nn.Parameter] = []
    seen: set[int] = set()
    non_mud_suffixes = (
        "path_conv_weight",
        "attn_res_mix.proj.weight",
        "mlp_res_mix.proj.weight",
    )
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or id(parameter) in seen:
            continue
        seen.add(id(parameter))
        is_non_mud = any(name == suffix or name.endswith("." + suffix) for suffix in non_mud_suffixes)
        if parameter.ndim == 2 and id(parameter) not in embedding_param_ids and not is_non_mud:
            mud_params.append(parameter)
        else:
            fallback_params.append(parameter)
    return mud_params, fallback_params


class CMUD(Optimizer):
    """Cautious MUD with an 8-bit Cautious-Lion fallback, dispatched per group.

    Each parameter group must set ``kind`` to ``"mud"`` or ``"clion"``. MUD groups use
    ``momentum``/``nesterov``/``passes``; C-Lion groups use ``betas`` and ``eight_bit``.
    The cautious sign-agreement mask and ``weight_decay`` apply to both.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        *,
        momentum: float = 0.95,
        nesterov: bool = True,
        passes: int = 1,
        block_size: int | None = 32,
        betas: Tuple[float, float] = (0.95, 0.98),
        weight_decay: float = 0.0,
        eight_bit: bool = True,
    ) -> None:
        if lr <= 0.0:
            raise ValueError("C-MUD learning rate must be positive")
        if not 0.0 <= momentum < 1.0:
            raise ValueError("C-MUD momentum must be in [0, 1)")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError("C-Lion betas must be in [0, 1)")
        if passes < 1:
            raise ValueError("passes must be >= 1")
        if block_size is not None and block_size < 1:
            raise ValueError("block_size must be positive")

        defaults = {
            "lr": lr,
            "momentum": momentum,
            "nesterov": nesterov,
            "passes": passes,
            "block_size": block_size,
            "betas": betas,
            "weight_decay": weight_decay,
            "eight_bit": eight_bit,
            "kind": "clion",
        }
        super().__init__(params, defaults)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        # Optimizer's default loader casts all buffers to the parameter dtype.
        # Keep quantized buffers out of that cast to avoid a transient 4x expansion
        # and preserve scales before loading into reduced-precision parameters.
        quantized_keys = {"exp_avg_q": torch.int8, "exp_avg_scale": torch.float32}
        ordinary_state = {
            key: {name: value for name, value in state.items() if name not in quantized_keys}
            for key, state in state_dict["state"].items()
        }
        super().load_state_dict({**state_dict, "state": ordinary_state})
        for saved_group, group in zip(state_dict["param_groups"], self.param_groups):
            for saved_id, param in zip(saved_group["params"], group["params"]):
                saved_state = state_dict["state"].get(saved_id, {})
                for name, dtype in quantized_keys.items():
                    if name in saved_state:
                        self.state[param][name] = saved_state[name].to(device=param.device, dtype=dtype)

    @torch.no_grad()
    def step(self, closure: Optional[Any] = None) -> Optional[torch.Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group.get("kind", "clion") == "mud":
                self._step_mud(group)
            else:
                self._step_clion(group)

        return loss

    def _step_mud(self, group: dict) -> None:
        lr = group["lr"]
        momentum = group["momentum"]
        nesterov = group["nesterov"]
        passes = group["passes"]
        block_size = group.get("block_size")
        weight_decay = group["weight_decay"]

        for param in group["params"]:
            if param.grad is None:
                continue
            grad = param.grad
            if grad.is_sparse:
                raise RuntimeError("C-MUD does not support sparse gradients")
            if grad.ndim != 2:
                raise RuntimeError("MUD groups only accept 2D matrix parameters")

            state = self.state[param]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(grad)
            buffer = state["momentum_buffer"]
            buffer.mul_(momentum).add_(grad)

            direction = grad.add(buffer, alpha=momentum) if nesterov else buffer
            update = mud_decorrelate(direction, passes=passes, block_size=block_size)
            # s(W) in the MUD weight update (Eq. 10) is left generic in the body
            # ("shape-dependent scaling"); the concrete 0.2 * sqrt(max(n, m)) is the
            # Appendix A code constant, from Liu et al. 2025 (Muon RMS-matching scale).
            update = update * (0.2 * (max(param.size(0), param.size(1)) ** 0.5))

            update = cautious_mask(update, grad)
            if weight_decay != 0.0:
                param.mul_(1.0 - lr * weight_decay)
            param.add_(update, alpha=-lr)

    def _step_clion(self, group: dict) -> None:
        lr = group["lr"]
        beta1, beta2 = group["betas"]
        weight_decay = group["weight_decay"]
        eight_bit = group["eight_bit"]

        for param in group["params"]:
            if param.grad is None:
                continue
            grad = param.grad
            if grad.is_sparse:
                raise RuntimeError("C-Lion does not support sparse gradients")

            state = self.state[param]
            use_8bit = eight_bit and grad.numel() >= _QUANT_BLOCK_SIZE
            exp_avg = self._load_exp_avg(state, grad, use_8bit)

            if weight_decay != 0.0:
                param.mul_(1.0 - lr * weight_decay)

            # ``exp_avg.mul(beta1)`` allocates a fresh tensor, so the momentum buffer
            # is left intact for the beta2 EMA update below.
            update = exp_avg.mul(beta1).add_(grad, alpha=1.0 - beta1).sign_()
            update = cautious_mask(update, grad)
            param.add_(update, alpha=-lr)

            exp_avg.mul_(beta2).add_(grad, alpha=1.0 - beta2)
            self._store_exp_avg(state, exp_avg, use_8bit)

    @staticmethod
    def _load_exp_avg(state: dict, grad: torch.Tensor, use_8bit: bool) -> torch.Tensor:
        # Read whichever format the resumed state holds, converting if the current
        # 8-bit setting differs, so toggling 8-bit (or crossing the block-size
        # threshold) never silently discards momentum.
        if "exp_avg_q" in state:
            stored = _dequantize_blockwise(state["exp_avg_q"], state["exp_avg_scale"], grad.shape).to(
                device=grad.device, dtype=grad.dtype
            )
        elif "exp_avg" in state:
            stored = state["exp_avg"]
        else:
            stored = torch.zeros_like(grad)
        if not use_8bit and "exp_avg_q" not in state:
            # Keep the canonical fp32 buffer in state for in-place EMA updates.
            state["exp_avg"] = stored
        return stored

    @staticmethod
    def _store_exp_avg(state: dict, exp_avg: torch.Tensor, use_8bit: bool) -> None:
        if use_8bit:
            quantized, scale = _quantize_blockwise(exp_avg)
            state["exp_avg_q"] = quantized
            state["exp_avg_scale"] = scale
            state.pop("exp_avg", None)
        else:
            state["exp_avg"] = exp_avg
            state.pop("exp_avg_q", None)
            state.pop("exp_avg_scale", None)


def build_cmud(
    model: nn.Module,
    *,
    lr: float,
    fallback_lr: float,
    weight_decay: float,
    momentum: float = 0.95,
    passes: int = 1,
    block_size: int | None = 32,
    betas: Tuple[float, float] = (0.95, 0.98),
    eight_bit: bool = True,
) -> CMUD:
    """Build a :class:`CMUD` with MUD and C-Lion parameter groups for ``model``."""
    mud_params, fallback_params = split_parameters_for_cmud(model)
    groups = [
        {
            "params": mud_params,
            "kind": "mud",
            "lr": lr,
            "weight_decay": weight_decay,
        },
        {
            "params": fallback_params,
            "kind": "clion",
            "lr": fallback_lr,
            "weight_decay": 0.0,
        },
    ]
    return CMUD(
        groups,
        lr=lr,
        momentum=momentum,
        passes=passes,
        block_size=block_size,
        betas=betas,
        weight_decay=weight_decay,
        eight_bit=eight_bit,
    )
