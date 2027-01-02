"""MLX end-to-end training for ternary H-Net from raw byte corpora.

- Consumes :class:`hnet.data.ByteCorpus` directly (no separate entropy model
  required).
- Compiles forward+backward and CMUD optimizer updates via ``mx.compile`` using
  static chunk capacities (zero GPU->CPU syncs in the hot loop).
- Optimizes ``L_CE + ratio_loss_weight * sum_s L_ratio^(s)`` (arXiv:2507.07955
  Eq. 10) with ``HNetCMUD``.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map, tree_unflatten
import numpy as np

from hnet.config import TernaryHNetConfig
from hnet.data import ByteCorpus
from hnet.mlx_model import MLXTernaryHNetModel
from mlx_optim import CMUD
from training.token_progress import scheduled_int

MUD_BLOCK_SIZE = 64


def masked_mean(values: mx.array, mask: mx.array) -> mx.array:
    mask = mask.astype(values.dtype)
    while mask.ndim < values.ndim:
        mask = mask[..., None]
    return mx.sum(values * mask) / mx.maximum(mx.sum(mask), 1.0)


def clip_gradients(gradients, max_norm: float):
    """Global-norm clip. Returns ``(gradients, norm)``; norm is pre-clip."""
    flat = [g for _, g in tree_flatten(gradients)]
    total = mx.sqrt(sum(mx.sum(g.astype(mx.float32) ** 2) for g in flat))
    if max_norm <= 0.0:
        return gradients, total
    scale = mx.minimum(max_norm / mx.maximum(total, 1e-6), 1.0)
    return tree_unflatten([(name, g * scale) for name, g in tree_flatten(gradients)]), total


def shifted_labels(tokens: mx.array, mask: mx.array, pad_id: int) -> tuple[mx.array, mx.array]:
    """Next-byte targets, with the final position dropped from the loss."""
    labels = mx.concatenate([tokens[:, 1:], mx.full((tokens.shape[0], 1), pad_id, tokens.dtype)], axis=1)
    loss_mask = mx.concatenate([mask[:, 1:], mx.zeros((mask.shape[0], 1), dtype=mx.bool_)], axis=1)
    return labels.astype(mx.int32), loss_mask & mask


def mtp_head_index(step_index: int, microbatch_index: int, accumulation_steps: int, depth: int) -> int:
    return (step_index * accumulation_steps + microbatch_index) % depth


def shifted_mtp_labels(
    labels: mx.array,
    loss_mask: mx.array,
    index: int,
) -> tuple[mx.array, mx.array]:
    shift = index + 1
    shifted = mx.concatenate(
        [labels[:, shift:], mx.zeros_like(labels[:, :shift])],
        axis=1,
    )
    valid = mx.concatenate(
        [loss_mask[:, shift:], mx.zeros(loss_mask[:, :shift].shape, dtype=mx.bool_)],
        axis=1,
    )
    return mx.where(valid, shifted, 0).astype(mx.int32), valid


class HNetCMUD(CMUD):
    """CMUD optimizer configured for H-Net / BitLoom parameter geometry.

    Routes:
    - ``byte_embeddings.weight`` and ``output_head.weight`` -> embedding C-Lion
    - ``short_conv_weight`` (Engram depthwise conv), ``q_proj``/``k_proj``
      (identity-init cosine router), ``residual_proj`` (zero-init residual),
      BitLoom's tiny ``loop_hc``/``span_cond``/``loop_gate`` projections, and
      all 1D SSM/norm params -> fallback C-Lion (never MUD-whitened)
    - 2D ternary projections in encoder/decoder/main network -> MUD
    """

    def __init__(self, *, block_size: int | None = MUD_BLOCK_SIZE, **kwargs) -> None:
        super().__init__(block_size=block_size, **kwargs)

    @staticmethod
    def _is_embedding_parameter(path: str, parameter: mx.array) -> bool:
        if (
            path.endswith("byte_embeddings.weight")
            or path.endswith("output_head.weight")
            or path.endswith("byte_ngrams.embedding.weight")
            or path.endswith("core_engram.embedding.weight")
            or (path.startswith("cold_engrams.") and path.endswith(".embedding.weight"))
        ):
            return True
        return CMUD._is_embedding_parameter(path, parameter)

    @classmethod
    def _is_mud_parameter(cls, path: str, parameter: mx.array) -> bool:
        if cls._is_embedding_parameter(path, parameter):
            return False
        if (
            path.endswith(".short_conv_weight")
            or path.endswith(".router.q_proj.weight")
            or path.endswith(".router.k_proj.weight")
            or path.endswith(".residual_proj.weight")
            or path.endswith(".loop_hc.w_pre.weight")
            or path.endswith(".loop_hc.w_post.weight")
            or path.endswith(".loop_hc.w_res.weight")
            or path.endswith(".span_cond_in.weight")
            or path.endswith(".span_cond_out.weight")
            or path.endswith(".loop_gate_proj.weight")
            or path.endswith(".loop_hidden_gate.weight")
            or path.endswith(".dechunker.offset_scale")
            or path.endswith(".dechunker.offset_shift")
            or path.startswith("cold_engrams.")
            or path.startswith("mtp_drafter.")
        ):
            return False
        return CMUD._is_mud_parameter(path, parameter)


@dataclass
class HNetTrainingConfig:
    steps: int = 1000
    batch_size: int = 8
    learning_rate: float = 2e-3
    fallback_learning_rate: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 50
    lr_schedule: str = "wsd"
    wsd_decay_ratio: float = 0.15
    grad_clip: float = 1.0
    log_every: int = 10
    seed: int = 0
    mud_block_size: int = MUD_BLOCK_SIZE
    mud_eight_bit: bool = False
    mud_master_dtype: str = "bf16_sr"
    clion_master_dtype: str = "bf16_sr"
    clion_sparse_embeddings: bool = True
    mud_momentum_start: float = 0.85
    mud_momentum_warmup: int = 0
    mud_max_row_rms: float | None = None
    clion_interval: int = 1
    compile_step: bool = True
    grad_accumulation_steps: int = 1
    mtp_loss_coef: float = 0.3
    ratio_loss_weight: float | None = None
    mod_ratio_loss_weight: float = 0.03
    loop_gate_coef: float = 0.0
    loop_gate_warmup_steps: int = 0
    min_loops: int | None = None
    loop_curriculum_ratio: float = 0.0
    capacity_anneal_factor: float | None = None
    capacity_anneal_after: float = 0.25
    capacity_buckets: tuple[float, ...] | None = None
    capacity_overflow_tolerance: float = 0.02
    rfmoe_density_target: float = 0.25
    rfmoe_density_eta: float = 0.01
    rfmoe_density_lambda_init: float = 1e-3
    rfmoe_bias_controller: bool = True
    rfmoe_bias_lr: float = 0.05
    rfmoe_use_zipf_bias: bool = False
    rfmoe_locality_coef: float = 0.0
    rfmoe_diversity_coef: float = 0.0
    rfmoe_zipf_s: float = 1.0
    rfmoe_uniform_alpha: float = 0.1
    rfmoe_curriculum_ratio: float = 0.0
    rfmoe_packed_cap_buckets: tuple[float, ...] | None = (0.35, 0.45, 0.65, 1.0)
    distill_alpha: float = 0.0
    distill_temperature: float = 1.0
    seq_len_start: int | None = None
    seq_len_warmup_steps: int = 0
    seq_len_schedule: tuple[tuple[float, int], ...] | None = None
    constant_bytes_per_step: bool | None = None
    step_ste_weight_cache: bool | None = None


def build_seq_len_schedule(
    lengths: list[int] | tuple[int, ...],
    fracs: list[float] | tuple[float, ...] | None = None,
) -> tuple[tuple[float, int], ...]:
    """Build a monotonic ``((start_frac, seq_len), ...)`` curriculum schedule.

    When ``fracs`` is omitted, divides training evenly across the stages
    (e.g. ``[1024, 2048, 4096] -> ((0.0, 1024), (0.333, 2048), (0.667, 4096))``).
    """
    seq = [int(x) for x in lengths]
    if not seq or any(x < 16 for x in seq):
        raise ValueError(f"seq_len_schedule lengths must be >= 16, got {lengths}")
    if fracs is None:
        n = len(seq)
        return tuple((i / n, L) for i, L in enumerate(seq))
    if len(fracs) != len(seq):
        raise ValueError(f"fracs length ({len(fracs)}) must match lengths ({len(seq)})")
    pairs = sorted((float(f), L) for f, L in zip(fracs, seq))
    return tuple(pairs)


def default_long_context_schedule(seq_len: int) -> tuple[tuple[float, int], ...]:
    """Build a power-of-2 context ramp from 1024 up to ``seq_len`` (supports 4K..128K+)."""
    target = int(seq_len)
    if target <= 2048:
        return build_seq_len_schedule([min(1024, target), target] if target > 1024 else [target])
    stages: list[int] = []
    cur = 1024
    while cur * 4 <= target:
        stages.append(cur)
        cur *= 4
    if cur < target:
        stages.append(cur)
    half = target // 2
    if half > stages[-1] and half < target and len(stages) < 4:
        stages.append(half)
    stages.append(target)
    return build_seq_len_schedule(stages)


def auto_checkpoint_policy(
    hnet_cfg: TernaryHNetConfig,
    *,
    batch_size: int,
    seq_len: int,
    num_params: int | None = None,
    num_loops: int = 1,
    mod_loop_capacity: float | None = None,
    budget_gib: float | None = None,
) -> tuple[str, bool | str, float, float]:
    """Select minimal activation checkpointing from the hardware GPU working-set budget.

    Returns ``(stage_ckpt, core_ckpt, est_peak_gib, budget_gib)`` where
    ``stage_ckpt`` is ``'none' | 'stage0' | 'all'`` and ``core_ckpt`` is
    ``False | 'every2'``.

    Calibrated on M1 Max (32 GiB, 24.96 GiB working-set limit) across 65M-600M
    and 16K-128K contexts:
    - ``< 62%`` budget: zero checkpointing (``+14-23%`` faster, e.g. 65M@64K = 63.5 KB/s)
    - ``62-80%`` budget: ``('stage0', 'every2')`` (~35% RAM cut for ~5-6% speed cost)
    - ``>= 80%`` budget: ``('all', 'every2')`` (avoids 4.2x macOS GPU paging cliff)
    """
    if budget_gib is None:
        try:
            info = mx.device_info()
            ws = int(info.get("max_recommended_working_set_size") or 0)
            mem = int(info.get("memory_size") or 0)
            budget_bytes = ws if ws > 0 else int(mem * 0.75)
            budget_gib = max(budget_bytes / (1024**3), 4.0)
        except Exception:
            budget_gib = 24.0

    outer_ch_per_byte = 0.0
    comp = 1.0
    for s in range(hnet_cfg.num_stages):
        n_stage_layers = int(hnet_cfg.encoder_layers[s]) + int(hnet_cfg.decoder_layers[s])
        outer_ch_per_byte += (n_stage_layers * int(hnet_cfg.stage_dims[s])) / comp
        comp *= float(hnet_cfg.target_ratios[s])

    eff_loops = 1.0
    if num_loops > 1:
        cap = 1.0 if mod_loop_capacity is None else float(mod_loop_capacity)
        eff_loops = 1.0 + (int(num_loops) - 1) * max(cap, 0.25)
    core_ch_per_byte = (int(hnet_cfg.n_layers_main) * eff_loops * int(hnet_cfg.main_dim)) / comp

    if num_params is None:
        d_m = int(hnet_cfg.main_dim)
        est_params = int(hnet_cfg.n_layers_main) * 14 * d_m * d_m
    else:
        est_params = int(num_params)
    static_gib = (est_params * 11.5) / (1024**3) + 0.25
    act_gib = (
        int(batch_size)
        * int(seq_len)
        * (72.0 * outer_ch_per_byte + 285.0 * core_ch_per_byte)
    ) / (1024**3)
    est_gib = static_gib + act_gib
    frac = est_gib / max(budget_gib, 1e-6)

    if frac < 0.62:
        return "none", False, est_gib, budget_gib
    if frac < 0.80:
        return "stage0", "every2", est_gib, budget_gib
    return "all", "every2", est_gib, budget_gib


def learning_rate_at(step: int, config: HNetTrainingConfig) -> float:
    """Linear warmup into WSD (Warmup-Stable-Decay) or cosine cooldown."""
    if config.lr_schedule not in ("wsd", "cosine"):
        raise ValueError(f"unsupported lr_schedule: {config.lr_schedule!r} (expected 'wsd' or 'cosine')")
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / max(config.warmup_steps, 1)
    span = max(config.steps - config.warmup_steps, 1)
    if config.lr_schedule == "wsd":
        ratio = float(config.wsd_decay_ratio)
        if ratio <= 0.0:
            return float(config.learning_rate)
        decay_steps = max(1, int(round(span * ratio)))
        stable_end = max(config.warmup_steps, config.steps - decay_steps)
        if step < stable_end:
            return float(config.learning_rate)
        frac = min(max((step - stable_end) / max(decay_steps, 1), 0.0), 1.0)
        return float(config.learning_rate) * (1.0 - frac)
    progress = min((step - config.warmup_steps) / span, 1.0)
    return config.learning_rate * 0.5 * (1.0 + math.cos(math.pi * progress))


class MLXHNetTrainer:
    """End-to-end compiled MLX trainer for :class:`MLXTernaryHNetModel`."""

    def __init__(
        self,
        model: MLXTernaryHNetModel,
        corpus: ByteCorpus,
        config: HNetTrainingConfig | None = None,
    ) -> None:
        self.model = model
        self.corpus = corpus
        self.config = config or HNetTrainingConfig()
        if self.config.grad_accumulation_steps < 1:
            raise ValueError("grad_accumulation_steps must be >= 1")
        if self.config.compile_step and model.config.capacity_factor is None:
            raise ValueError(
                "compile_step=True requires TernaryHNetConfig.capacity_factor to be set "
                "for static chunk shapes (set capacity_factor=1.5 or compile_step=False)"
            )

        self.ratio_weight = (
            model.config.ratio_loss_weight
            if self.config.ratio_loss_weight is None
            else self.config.ratio_loss_weight
        )
        inner_main = self.model.inner_main_network
        self._use_rfmoe = bool(
            hasattr(inner_main, "main_config")
            and getattr(inner_main.main_config, "use_rfmoe", False)
        )
        if (
            self.config.compile_step
            and self._use_rfmoe
            and getattr(inner_main.main_config, "rfmoe_backend", "auto") != "metal"
        ):
            raise ValueError(
                "compiled RFMoE training requires rfmoe_backend='metal' "
                f"(got {inner_main.main_config.rfmoe_backend!r}, which syncs to CPU)"
            )
        self.rfmoe_density_lambda = float(self.config.rfmoe_density_lambda_init)
        if self._use_rfmoe:
            inner_main.backbone.ensure_rfmoe_fp32_state()
            # Explicitly freeze/unfreeze expert biases so reusing a model across
            # bias-controller and legacy gradient modes never leaves stale freezes.
            for blk in inner_main.backbone.blocks:
                if blk.moe is not None:
                    if self.config.rfmoe_bias_controller:
                        blk.moe.bank.freeze(keys=["bias"], recurse=False)
                        for exp in blk.moe.cold_experts:
                            exp.freeze(keys=["bias"], recurse=False)
                    else:
                        if tree_flatten(blk.moe.bank.trainable_parameters()):
                            blk.moe.bank.unfreeze(keys=["bias"], recurse=False)
                        for exp in blk.moe.cold_experts:
                            if tree_flatten(exp.trainable_parameters()):
                                exp.unfreeze(keys=["bias"], recurse=False)
        self.optimizer = HNetCMUD(
            mud_learning_rate=self.config.learning_rate,
            fallback_learning_rate=self.config.fallback_learning_rate,
            weight_decay=self.config.weight_decay,
            block_size=self.config.mud_block_size,
            mud_eight_bit=self.config.mud_eight_bit,
            mud_master_dtype=self.config.mud_master_dtype,
            clion_master_dtype=self.config.clion_master_dtype,
            clion_sparse_embeddings=self.config.clion_sparse_embeddings,
            mud_momentum_start=self.config.mud_momentum_start,
            mud_max_row_rms=self.config.mud_max_row_rms,
            clion_interval=self.config.clion_interval,
        )
        self.optimizer.init(self.model.trainable_parameters())
        self._rng = np.random.default_rng(self.config.seed)
        self._recent_max_boundaries: deque[int] = deque(maxlen=16)
        self._recent_overflows: deque[float] = deque(maxlen=8)
        self._recent_rfmoe_densities: deque[float] = deque(maxlen=8)
        self._active_rfmoe_cap_factor: float | None = None
        self._base_lrs = [
            float(self.optimizer.mud_learning_rate),
            float(self.optimizer.embedding_learning_rate),
            float(self.optimizer.fallback_learning_rate),
        ]
        self._max_loops = (
            int(inner_main.main_config.num_loops)
            if hasattr(inner_main, "main_config")
            else None
        )
        ckpt_val = getattr(inner_main, "checkpoint_activations", False)
        stage_ckpt_val = getattr(self.model, "checkpoint_stages", False)
        has_ckpt = (bool(ckpt_val) and ckpt_val != "none") or (
            bool(stage_ckpt_val) and stage_ckpt_val != "none"
        )
        use_step_ste = (
            bool(self.config.step_ste_weight_cache)
            if self.config.step_ste_weight_cache is not None
            else bool(
                self.config.grad_accumulation_steps > 1
                or has_ckpt
                or (self._max_loops is not None and self._max_loops > 1)
            )
        )
        if use_step_ste:
            from mlx_model import (
                _quantize_ternary_detached,
                _step_ste_weight_cache,
                collect_step_ste_targets,
            )

            self._ste_cache_targets = collect_step_ste_targets(self.model)
            self._ste_cache_keys = tuple((id(mod), attr) for mod, attr, _ in self._ste_cache_targets)
            self._ste_cache_var = _step_ste_weight_cache
            self._ste_quant_fn = _quantize_ternary_detached
        else:
            self._ste_cache_targets = []
            self._ste_cache_keys = ()
            self._ste_cache_var = None
            self._ste_quant_fn = None
        self._compiled_prequant = None
        if self._ste_cache_targets:
            def _prequant_impl() -> tuple[mx.array, ...]:
                qfn = self._ste_quant_fn
                return tuple(
                    qfn(getattr(mod, attr), per_tensor, getattr(mod, attr).dtype)
                    for mod, attr, per_tensor in self._ste_cache_targets
                )

            self._compiled_prequant = (
                mx.compile(_prequant_impl, inputs=[self.model.state])
                if self.config.compile_step
                else _prequant_impl
            )

        self._use_distill = bool(
            self.config.distill_alpha > 0.0 and hasattr(self.corpus, "k_bytes")
        )
        if self._use_distill:
            from hnet.distill import soft_byte_kl_loss as _soft_byte_kl_loss
        else:
            _soft_byte_kl_loss = None

        def loss_fn(
            tokens: mx.array,
            mask: mx.array,
            gate_coef: mx.array,
            rfmoe_lam: mx.array,
            rfmoe_s: mx.array,
            rfmoe_alpha: mx.array,
            mtp_index: int | None = None,
            active_loops: int | None = None,
            cap_factor: float | None = None,
            teacher_ids: mx.array | None = None,
            teacher_probs: mx.array | None = None,
        ):
            output = self.model(
                tokens,
                attention_mask=None,  # ByteCorpus is unpadded
                use_static_capacity=self.config.compile_step,
                num_loops=active_loops,
                capacity_factor_override=cap_factor,
            )
            labels, loss_mask = shifted_labels(tokens, mask, pad_id=0)
            if self._use_distill and teacher_ids is not None and teacher_probs is not None:
                lm_loss, ce_loss, _ = _soft_byte_kl_loss(
                    output.logits,
                    labels,
                    teacher_ids,
                    teacher_probs,
                    loss_mask=loss_mask,
                    alpha=self.config.distill_alpha,
                    temperature=self.config.distill_temperature,
                )
            else:
                ce_per_token = nn.losses.cross_entropy(
                    output.logits.astype(mx.float32), labels, reduction="none"
                )
                ce_loss = masked_mean(ce_per_token, loss_mask)
                lm_loss = ce_loss
            ratio_loss = output.total_ratio_loss
            total = lm_loss + self.ratio_weight * ratio_loss

            loop_gate_mean = (
                output.loop_gate_mean
                if output.loop_gate_mean is not None
                else mx.array(1.0, dtype=mx.float32)
            )
            if output.loop_gate_mean is not None and self.config.loop_gate_coef > 0.0:
                total = total + gate_coef * output.loop_gate_mean

            mod_ratio_loss = (
                output.mod_ratio_loss
                if output.mod_ratio_loss is not None
                else mx.array(0.0, dtype=mx.float32)
            )
            mod_overflow = (
                output.mod_overflow_fraction
                if output.mod_overflow_fraction is not None
                else mx.array(0.0, dtype=mx.float32)
            )
            if output.mod_ratio_loss is not None and self.config.mod_ratio_loss_weight > 0.0:
                total = total + self.config.mod_ratio_loss_weight * output.mod_ratio_loss

            mtp_loss = mx.array(0.0, dtype=mx.float32)
            if self.model.mtp_drafter is not None and self.model.config.mtp_depth > 0 and self.config.mtp_loss_coef > 0.0:
                mtp_loss = self.model.mtp_drafter.rollout_loss(
                    output.decoder_hidden,
                    labels,
                    loss_mask,
                    self.model.byte_embeddings,
                    self.model.output_head,
                    steps=self.model.config.mtp_depth,
                    stride=self.model.config.mtp_depth,
                )
                total = total + self.config.mtp_loss_coef * mtp_loss
            elif mtp_index is not None and self.config.mtp_loss_coef > 0.0:
                m_labels, m_mask = shifted_mtp_labels(labels, loss_mask, mtp_index)
                m_logits = self.model.mtp_logits(output.decoder_hidden, mtp_index)
                mtp_loss = masked_mean(
                    nn.losses.cross_entropy(m_logits.astype(mx.float32), m_labels, reduction="none"),
                    m_mask,
                )
                total = total + self.config.mtp_loss_coef * mtp_loss

            rf_hard_density = mx.array(0.0, dtype=mx.float32)
            rf_locality = mx.array(0.0, dtype=mx.float32)
            rf_diversity = mx.array(0.0, dtype=mx.float32)
            if self._use_rfmoe:
                rf_density, rf_locality, rf_diversity, rf_hard_density = (
                    inner_main.backbone.rfmoe_aux_losses(rfmoe_s, rfmoe_alpha, average=True)
                )
                rf_hard_density = rf_hard_density.astype(mx.float32)
                rf_locality = rf_locality.astype(mx.float32)
                rf_diversity = rf_diversity.astype(mx.float32)
                if not self.config.rfmoe_bias_controller:
                    total = total + rfmoe_lam * rf_density.astype(mx.float32)
                    if self.config.rfmoe_locality_coef > 0.0:
                        total = total + self.config.rfmoe_locality_coef * rf_locality
                if self.config.rfmoe_diversity_coef > 0.0:
                    total = total + self.config.rfmoe_diversity_coef * rf_diversity

            stage0 = output.stage_metrics[0]
            comp_ratio = mx.array(1.0, dtype=mx.float32)
            overflow_frac = stage0.overflow_fraction
            for sm in output.stage_metrics:
                comp_ratio = comp_ratio * sm.compression_ratio
                overflow_frac = mx.maximum(overflow_frac, sm.overflow_fraction)
            b_frac = stage0.boundary_fraction
            max_b_count = stage0.max_boundary_count
            return total, (
                ce_loss,
                ratio_loss,
                mtp_loss,
                comp_ratio,
                b_frac,
                loop_gate_mean,
                overflow_frac,
                max_b_count,
                mod_ratio_loss,
                mod_overflow,
                rf_hard_density,
                rf_locality,
                rf_diversity,
            )

        self._raw_loss_and_grad = nn.value_and_grad(self.model, loss_fn)
        self._compiled_steps: dict[tuple, object] = {}
        self._last_compiled_seq_batch: tuple[int, int, float | None] | None = None

        def _scale_and_clip(gradients, inv_accum: mx.array):
            """Fuse gradient averaging (1/accum) with global-norm clipping in one pass."""
            flat = tree_flatten(gradients)
            sq_norms = [mx.sum(g.astype(mx.float32) ** 2) for _, g in flat]
            raw_norm = mx.sqrt(mx.sum(mx.stack(sq_norms)))
            grad_norm = raw_norm * inv_accum
            if self.config.grad_clip <= 0.0:
                eff_scale = inv_accum
            else:
                clip_scale = mx.minimum(
                    mx.array(self.config.grad_clip, dtype=mx.float32) / mx.maximum(grad_norm, 1e-6),
                    mx.array(1.0, dtype=mx.float32),
                )
                eff_scale = inv_accum * clip_scale
            scaled = tree_unflatten([(name, (g * eff_scale).astype(g.dtype)) for name, g in flat])
            return scaled, grad_norm

        self._scale_and_clip = _scale_and_clip

        if self.config.compile_step:
            state = [self.model.state, self.optimizer.state]

            def apply_fn(gradients, lr_scale, mud_mom, inv_accum):
                self.optimizer.set_lr_multiplier(lr_scale)
                self.optimizer.set_mud_momentum(mud_mom)
                clipped, grad_norm = _scale_and_clip(gradients, inv_accum)
                self.optimizer.update(self.model, clipped)
                return grad_norm

            def apply_mud_only_fn(gradients, lr_scale, mud_mom, inv_accum):
                self.optimizer.set_lr_multiplier(lr_scale)
                self.optimizer.set_mud_momentum(mud_mom)
                clipped, grad_norm = _scale_and_clip(gradients, inv_accum)
                self.optimizer.update_mud_only(self.model, clipped)
                return grad_norm

            self._apply_step = mx.compile(apply_fn, inputs=state, outputs=state)
            self._apply_mud_only_step = (
                mx.compile(apply_mud_only_fn, inputs=state, outputs=state)
                if self.config.clion_interval > 1
                else None
            )
            self._compiled_grad_add = (
                mx.compile(lambda a, b: tree_map(lambda x, y: x + y, a, b))
                if (self.config.grad_accumulation_steps > 1 or self.config.seq_len_schedule)
                else None
            )
        else:
            self._apply_step = None
            self._apply_mud_only_step = None
            self._compiled_grad_add = None

    def active_loops_at(self, step_index: int) -> int | None:
        if self._max_loops is None or self._max_loops <= 1:
            return self._max_loops
        if self.config.min_loops is None or self.config.loop_curriculum_ratio <= 0.0:
            return self._max_loops
        progress = step_index / max(self.config.steps, 1)
        return min(
            self._max_loops,
            scheduled_int(
                self.config.min_loops,
                self._max_loops,
                progress,
                self.config.loop_curriculum_ratio,
            ),
        )

    def loop_gate_coef_at(self, step_index: int) -> float:
        if self.config.loop_gate_coef <= 0.0:
            return 0.0
        if self.config.loop_gate_warmup_steps <= 0:
            return float(self.config.loop_gate_coef)
        frac = min(step_index / max(self.config.loop_gate_warmup_steps, 1), 1.0)
        return float(self.config.loop_gate_coef) * frac

    def rfmoe_schedule_at(self, step_index: int) -> tuple[float, float]:
        """Flat-to-skew Zipfian locality curriculum ``(s, alpha)`` for RFMoE."""
        if self.config.rfmoe_curriculum_ratio <= 0.0:
            rf_fraction = 1.0
        else:
            progress = step_index / max(self.config.steps, 1)
            rf_fraction = min(progress / max(self.config.rfmoe_curriculum_ratio, 1e-8), 1.0)
        rf_s = rf_fraction * self.config.rfmoe_zipf_s
        rf_alpha = 1.0 + rf_fraction * (self.config.rfmoe_uniform_alpha - 1.0)
        return float(rf_s), float(rf_alpha)

    def _capacity_for_factor(self, factor: float) -> int:
        seq_len = self.corpus.seq_len
        ratio = self.model.config.target_ratios[0]
        raw = max(1, int((seq_len * factor + ratio - 1e-6) // ratio) + 1)
        align = self.model.config.capacity_align
        return min(seq_len, max(1, ((raw + align - 1) // align) * align))

    def active_capacity_factor_at(self, step_index: int) -> float | None:
        if not self.config.compile_step:
            return None
        if self.config.capacity_buckets:
            buckets = tuple(sorted(float(b) for b in self.config.capacity_buckets))
            threshold = int(self.config.steps * self.config.capacity_anneal_after)
            if (
                step_index < threshold
                or not self._recent_max_boundaries
                or (
                    self._recent_overflows
                    and max(self._recent_overflows) > self.config.capacity_overflow_tolerance
                )
            ):
                return buckets[-1]
            peak = max(self._recent_max_boundaries)
            for factor in buckets:
                if self._capacity_for_factor(factor) >= peak:
                    return factor
            return buckets[-1]

        if self.config.capacity_anneal_factor is None:
            return None
        threshold = int(self.config.steps * self.config.capacity_anneal_after)
        if step_index < threshold:
            return None
        # Overflow-aware guard: only anneal if observed boundary counts fit inside
        # the tighter capacity and recent overflow stays within tolerance.
        if self._recent_overflows and max(self._recent_overflows) > self.config.capacity_overflow_tolerance:
            return None
        if self._recent_max_boundaries:
            annealed_cap = self._capacity_for_factor(self.config.capacity_anneal_factor)
            if max(self._recent_max_boundaries) > annealed_cap:
                return None
        return float(self.config.capacity_anneal_factor)

    def active_seq_len_at(self, step_index: int) -> int:
        """Active sequence length at ``step_index`` from ``seq_len_schedule`` or warmup."""
        full_len = int(self.corpus.seq_len)
        if self.config.seq_len_schedule:
            progress = step_index / max(self.config.steps, 1)
            chosen = self.config.seq_len_schedule[0][1]
            for start_frac, length in sorted(self.config.seq_len_schedule, key=lambda p: p[0]):
                if progress >= float(start_frac):
                    chosen = int(length)
            return min(max(int(chosen), 16), full_len)
        if (
            self.config.seq_len_start is not None
            and self.config.seq_len_warmup_steps > 0
            and step_index < self.config.seq_len_warmup_steps
        ):
            return min(max(int(self.config.seq_len_start), 16), full_len)
        return full_len

    def active_batch_config_at(self, step_index: int) -> tuple[int, int, int]:
        """Return ``(seq_len, micro_batch_size, grad_accum)`` for ``step_index``.

        When ``constant_bytes_per_step`` is enabled (default True when
        ``seq_len_schedule`` is set), scales ``micro_batch_size`` inversely with
        ``seq_len`` so both microbatch activation RAM (``B * L``) and effective
        step bytes (``B * accum * L``) stay constant across context ramps
        (e.g. ``16x4x1024 -> 8x4x2048 -> 4x4x4096``).
        """
        full_len = int(self.corpus.seq_len)
        cur_len = self.active_seq_len_at(step_index)
        base_b = int(self.config.batch_size)
        base_acc = int(self.config.grad_accumulation_steps)
        keep_const = (
            bool(self.config.constant_bytes_per_step)
            if self.config.constant_bytes_per_step is not None
            else bool(self.config.seq_len_schedule)
        )
        if not keep_const or cur_len >= full_len:
            return cur_len, base_b, base_acc
        target_step_bytes = base_b * base_acc * full_len
        max_micro_b = max(base_b, 16)
        cur_batch = min(max_micro_b, max(1, int(round(base_b * (full_len / cur_len)))))
        cur_accum = max(1, int(round(target_step_bytes / max(cur_batch * cur_len, 1))))
        return cur_len, cur_batch, cur_accum

    def active_rfmoe_cap_factor_at(self, step_index: int) -> float | None:
        """Select a safe compact RFMoE packed-buffer capacity bucket from live density.

        Starts at full ``1.0`` (zero truncation during initial bias warmup), then
        tightens to the smallest bucket with ``>= 1.30x + 0.02`` headroom above
        recent peak density (e.g. ``0.35`` at ``d=0.25`` → ~2.86x smaller RFMoE
        packed activation buffers and Apple Steel ``gather_mm`` on 600M+).
        """
        if not self._use_rfmoe or not self.config.rfmoe_packed_cap_buckets:
            return None
        buckets = tuple(sorted(float(b) for b in self.config.rfmoe_packed_cap_buckets))
        if step_index < 8 or len(self._recent_rfmoe_densities) < 4:
            return None
        need = max(self._recent_rfmoe_densities) * 1.25 + 0.02
        for b in buckets:
            if b >= need:
                return None if b >= 0.999 else b
        return None

    def _apply_rfmoe_cap_factor(self, cap_factor: float | None) -> None:
        if not self._use_rfmoe or cap_factor == self._active_rfmoe_cap_factor:
            return
        for blk in self.model.inner_main_network.backbone.blocks:
            if blk.moe is not None:
                blk.moe.packed_cap_factor = cap_factor
        self._active_rfmoe_cap_factor = cap_factor

    def _get_grad_step(
        self,
        mtp_index: int | None,
        active_loops: int | None,
        cap_factor: float | None,
        seq_len: int | None = None,
        batch_size: int | None = None,
        rfmoe_cap: float | None = None,
    ):
        use_ste = bool(self._ste_cache_keys)
        ste_keys = self._ste_cache_keys
        ste_var = self._ste_cache_var

        def _call_with_ste(fn_call, cached_ste):
            if not use_ste or cached_ste is None:
                return fn_call()
            tok = ste_var.set(dict(zip(ste_keys, cached_ste)))
            try:
                return fn_call()
            finally:
                ste_var.reset(tok)

        if self._use_distill:
            if not self.config.compile_step:
                return (
                    lambda tokens, mask, t_ids, t_probs, gate_coef, rfmoe_lam, rfmoe_s, rfmoe_alpha, cached_ste=None: _call_with_ste(
                        lambda: self._raw_loss_and_grad(
                            tokens,
                            mask,
                            gate_coef,
                            rfmoe_lam,
                            rfmoe_s,
                            rfmoe_alpha,
                            mtp_index,
                            active_loops,
                            cap_factor,
                            t_ids,
                            t_probs,
                        ),
                        cached_ste,
                    )
                )
            key = ("distill", mtp_index, active_loops, cap_factor, seq_len, batch_size, rfmoe_cap, use_ste)
            fn = self._compiled_steps.get(key)
            if fn is None:
                if use_ste:
                    def _distill_step(
                        tokens, mask, t_ids, t_probs, gate_coef, rfmoe_lam, rfmoe_s, rfmoe_alpha, cached_ste
                    ):
                        return _call_with_ste(
                            lambda: self._raw_loss_and_grad(
                                tokens,
                                mask,
                                gate_coef,
                                rfmoe_lam,
                                rfmoe_s,
                                rfmoe_alpha,
                                mtp_index,
                                active_loops,
                                cap_factor,
                                t_ids,
                                t_probs,
                            ),
                            cached_ste,
                        )
                else:
                    def _distill_step(tokens, mask, t_ids, t_probs, gate_coef, rfmoe_lam, rfmoe_s, rfmoe_alpha):
                        return self._raw_loss_and_grad(
                            tokens,
                            mask,
                            gate_coef,
                            rfmoe_lam,
                            rfmoe_s,
                            rfmoe_alpha,
                            mtp_index,
                            active_loops,
                            cap_factor,
                            t_ids,
                            t_probs,
                        )

                fn = mx.compile(_distill_step, inputs=[self.model.state], outputs=[self.model.state])
                self._compiled_steps[key] = fn
            return fn
        if not self.config.compile_step:
            return lambda tokens, mask, gate_coef, rfmoe_lam, rfmoe_s, rfmoe_alpha, cached_ste=None: _call_with_ste(
                lambda: self._raw_loss_and_grad(
                    tokens,
                    mask,
                    gate_coef,
                    rfmoe_lam,
                    rfmoe_s,
                    rfmoe_alpha,
                    mtp_index,
                    active_loops,
                    cap_factor,
                ),
                cached_ste,
            )
        key = (mtp_index, active_loops, cap_factor, seq_len, batch_size, rfmoe_cap, use_ste)
        fn = self._compiled_steps.get(key)
        if fn is None:
            if seq_len is not None and batch_size is not None:
                sb = (int(seq_len), int(batch_size), rfmoe_cap)
                if self._last_compiled_seq_batch is not None and self._last_compiled_seq_batch != sb:
                    # Evict old seq_len/batch/rfmoe_cap compiled graphs so transitions don't leak RAM.
                    self._compiled_steps.clear()
                    if self._last_compiled_seq_batch[:2] != (int(seq_len), int(batch_size)):
                        inner_main = self.model.inner_main_network
                        if hasattr(inner_main, "backbone") and hasattr(inner_main.backbone, "reset_memory"):
                            inner_main.backbone.reset_memory(int(batch_size))
                self._last_compiled_seq_batch = sb
            if use_ste:
                def _step(tokens, mask, gate_coef, rfmoe_lam, rfmoe_s, rfmoe_alpha, cached_ste):
                    return _call_with_ste(
                        lambda: self._raw_loss_and_grad(
                            tokens,
                            mask,
                            gate_coef,
                            rfmoe_lam,
                            rfmoe_s,
                            rfmoe_alpha,
                            mtp_index,
                            active_loops,
                            cap_factor,
                        ),
                        cached_ste,
                    )
            else:
                def _step(tokens, mask, gate_coef, rfmoe_lam, rfmoe_s, rfmoe_alpha):
                    return self._raw_loss_and_grad(
                        tokens,
                        mask,
                        gate_coef,
                        rfmoe_lam,
                        rfmoe_s,
                        rfmoe_alpha,
                        mtp_index,
                        active_loops,
                        cap_factor,
                    )

            fn = mx.compile(_step, inputs=[self.model.state], outputs=[self.model.state])
            self._compiled_steps[key] = fn
        return fn

    def sample_batch(
        self,
        *,
        seq_len: int | None = None,
        batch_size: int | None = None,
    ) -> tuple[mx.array, ...]:
        bsz = int(self.config.batch_size) if batch_size is None else int(batch_size)
        indices = self._rng.integers(0, len(self.corpus), size=bsz)
        raw = self.corpus.batch(indices)
        full_len = int(self.corpus.seq_len)
        cur_len = full_len if seq_len is None else min(int(seq_len), full_len)
        if cur_len < full_len:
            # Random crop offset inside each window so short-context warmup covers the entire corpus.
            offset = int(self._rng.integers(0, full_len - cur_len + 1))
            sl = slice(offset, offset + cur_len)
        else:
            sl = slice(0, full_len)
        if self._use_distill:
            return (
                mx.array(raw["tokens"][:, sl], dtype=mx.int32),
                mx.array(raw["mask"][:, sl], dtype=mx.bool_),
                mx.array(raw["teacher_ids"][:, sl], dtype=mx.int32),
                mx.array(raw["teacher_probs"][:, sl], dtype=mx.float32),
            )
        return (
            mx.array(raw["tokens"][:, sl], dtype=mx.int32),
            mx.array(raw["mask"][:, sl], dtype=mx.bool_),
        )

    def _mean_infini_gate(self) -> float:
        inner_main = self.model.inner_main_network
        if not hasattr(inner_main, "backbone") or not hasattr(inner_main.backbone, "blocks"):
            return 0.0
        gates = []
        for blk in inner_main.backbone.blocks:
            attn = getattr(blk, "attn", None)
            mg = getattr(attn, "memory_gate", None)
            if mg is not None:
                gates.append(mx.mean(mx.sigmoid(mg.astype(mx.float32))))
        if not gates:
            return 0.0
        mean_g = mx.mean(mx.stack(gates))
        mx.eval(mean_g)
        return float(mean_g.item())

    def step(self, step_index: int) -> dict[str, float]:
        cur_seq_len, cur_batch, accum = self.active_batch_config_at(step_index)
        mtp_depth = self.model.config.mtp_depth
        active_loops = self.active_loops_at(step_index)
        cap_factor = self.active_capacity_factor_at(step_index)
        rfmoe_cap = self.active_rfmoe_cap_factor_at(step_index)
        self._apply_rfmoe_cap_factor(rfmoe_cap)
        gate_coef_val = self.loop_gate_coef_at(step_index)
        gate_coef_arr = mx.array(gate_coef_val, dtype=mx.float32)
        rf_s_val, rf_alpha_val = self.rfmoe_schedule_at(step_index)
        rf_lam_arr = mx.array(self.rfmoe_density_lambda, dtype=mx.float32)
        rf_s_arr = mx.array(rf_s_val, dtype=mx.float32)
        rf_alpha_arr = mx.array(rf_alpha_val, dtype=mx.float32)

        total_grad = None
        loss_acc = mx.array(0.0, dtype=mx.float32)
        ce_acc = mx.array(0.0, dtype=mx.float32)
        ratio_acc = mx.array(0.0, dtype=mx.float32)
        comp_acc = mx.array(0.0, dtype=mx.float32)
        b_frac_acc = mx.array(0.0, dtype=mx.float32)
        gate_acc = mx.array(0.0, dtype=mx.float32)
        overflow_acc = mx.array(0.0, dtype=mx.float32)
        max_b_acc = mx.array(0, dtype=mx.int32)
        mod_ratio_acc = mx.array(0.0, dtype=mx.float32)
        mod_ovf_acc = mx.array(0.0, dtype=mx.float32)
        rf_density_acc = mx.array(0.0, dtype=mx.float32)
        rf_locality_acc = mx.array(0.0, dtype=mx.float32)
        rf_diversity_acc = mx.array(0.0, dtype=mx.float32)

        defer_rf_ema = self._use_rfmoe and accum > 1
        rf_moes = (
            [blk.moe for blk in self.model.inner_main_network.backbone.blocks if blk.moe is not None]
            if defer_rf_ema
            else []
        )
        rf_fire_acc: list[mx.array] | None = None
        rf_usage_acc: list[mx.array] | None = None
        rf_score_acc: list[mx.array] | None = None
        defer_tok = None
        if defer_rf_ema:
            from mlx_model import _rfmoe_defer_ema

            defer_tok = _rfmoe_defer_ema.set(True)
        cached_ste: tuple[mx.array, ...] | None = None
        if self._compiled_prequant is not None:
            cached_ste = self._compiled_prequant()
            if accum > 1:
                mx.async_eval(*cached_ste)

        try:
            for micro in range(accum):
                batch_tup = self.sample_batch(seq_len=cur_seq_len, batch_size=cur_batch)
                mtp_idx = (
                    mtp_head_index(step_index, micro, accum, mtp_depth)
                    if mtp_depth > 0 and self.model.mtp_drafter is None and self.config.mtp_loss_coef > 0.0
                    else None
                )
                grad_fn = self._get_grad_step(mtp_idx, active_loops, cap_factor, cur_seq_len, cur_batch, rfmoe_cap)
                if self._use_distill:
                    tokens, mask, t_ids, t_probs = batch_tup
                    if cached_ste is not None:
                        (loss, aux), grads = grad_fn(
                            tokens, mask, t_ids, t_probs, gate_coef_arr, rf_lam_arr, rf_s_arr, rf_alpha_arr, cached_ste
                        )
                    else:
                        (loss, aux), grads = grad_fn(
                            tokens, mask, t_ids, t_probs, gate_coef_arr, rf_lam_arr, rf_s_arr, rf_alpha_arr
                        )
                else:
                    tokens, mask = batch_tup
                    if cached_ste is not None:
                        (loss, aux), grads = grad_fn(
                            tokens, mask, gate_coef_arr, rf_lam_arr, rf_s_arr, rf_alpha_arr, cached_ste
                        )
                    else:
                        (loss, aux), grads = grad_fn(
                            tokens, mask, gate_coef_arr, rf_lam_arr, rf_s_arr, rf_alpha_arr
                        )
                (
                    ce_loss,
                    ratio_loss,
                    _,
                    comp_ratio,
                    b_frac,
                    loop_gate,
                    overflow_frac,
                    max_b_count,
                    mod_ratio_loss,
                    mod_overflow,
                    rf_hard_density,
                    rf_locality,
                    rf_diversity,
                ) = aux
                if total_grad is None:
                    total_grad = grads
                elif self._compiled_grad_add is not None:
                    total_grad = self._compiled_grad_add(total_grad, grads)
                else:
                    total_grad = tree_map(lambda a, b: a + b, total_grad, grads)
                del grads
                loss_acc = loss_acc + loss
                ce_acc = ce_acc + ce_loss
                ratio_acc = ratio_acc + ratio_loss
                comp_acc = comp_acc + comp_ratio
                b_frac_acc = b_frac_acc + b_frac
                gate_acc = gate_acc + loop_gate
                overflow_acc = overflow_acc + overflow_frac
                max_b_acc = mx.maximum(max_b_acc, max_b_count)
                mod_ratio_acc = mod_ratio_acc + mod_ratio_loss
                mod_ovf_acc = mod_ovf_acc + mod_overflow
                rf_density_acc = rf_density_acc + rf_hard_density
                rf_locality_acc = rf_locality_acc + rf_locality
                rf_diversity_acc = rf_diversity_acc + rf_diversity
                if defer_rf_ema and rf_moes:
                    cur_fire = [m.last_fire_rate.astype(mx.float32) for m in rf_moes]
                    cur_usage = [mx.stop_gradient(m.last_usage.astype(mx.float32)) for m in rf_moes]
                    cur_score = [m.last_score_mean.astype(mx.float32) for m in rf_moes]
                    if rf_fire_acc is None:
                        rf_fire_acc, rf_usage_acc, rf_score_acc = cur_fire, cur_usage, cur_score
                    else:
                        rf_fire_acc = [a + b for a, b in zip(rf_fire_acc, cur_fire)]
                        rf_usage_acc = [a + b for a, b in zip(rf_usage_acc, cur_usage)]
                        rf_score_acc = [a + b for a, b in zip(rf_score_acc, cur_score)]
                # Async launch across microbatches keeps peak memory bounded with zero CPU sync.
                # Include accumulated scalars and deferred RFMoE stats so the prior microbatch's
                # forward graph can be freed immediately instead of staying live until step end.
                if accum > 1 and micro + 1 < accum:
                    async_items = [
                        total_grad,
                        loss_acc,
                        ce_acc,
                        ratio_acc,
                        comp_acc,
                        b_frac_acc,
                        gate_acc,
                        overflow_acc,
                        max_b_acc,
                        mod_ratio_acc,
                        mod_ovf_acc,
                        rf_density_acc,
                        rf_locality_acc,
                        rf_diversity_acc,
                    ]
                    if (
                        rf_fire_acc is not None
                        and rf_usage_acc is not None
                        and rf_score_acc is not None
                    ):
                        async_items.extend(rf_fire_acc)
                        async_items.extend(rf_usage_acc)
                        async_items.extend(rf_score_acc)
                    mx.async_eval(*async_items)
        finally:
            cached_ste = None
            if defer_tok is not None:
                from mlx_model import _rfmoe_defer_ema

                _rfmoe_defer_ema.reset(defer_tok)

        inv_accum = 1.0 / accum if accum > 1 else 1.0
        if accum > 1:
            loss_acc = loss_acc * inv_accum
            ce_acc = ce_acc * inv_accum
            ratio_acc = ratio_acc * inv_accum
            comp_acc = comp_acc * inv_accum
            b_frac_acc = b_frac_acc * inv_accum
            gate_acc = gate_acc * inv_accum
            overflow_acc = overflow_acc * inv_accum
            mod_ratio_acc = mod_ratio_acc * inv_accum
            mod_ovf_acc = mod_ovf_acc * inv_accum
            rf_density_acc = rf_density_acc * inv_accum
            rf_locality_acc = rf_locality_acc * inv_accum
            rf_diversity_acc = rf_diversity_acc * inv_accum
            if rf_fire_acc is not None and rf_usage_acc is not None and rf_score_acc is not None:
                rf_fire_acc = [v * inv_accum for v in rf_fire_acc]
                rf_usage_acc = [v * inv_accum for v in rf_usage_acc]
                rf_score_acc = [v * inv_accum for v in rf_score_acc]

        lr = learning_rate_at(step_index, self.config)
        lr_scale = lr / max(self.config.learning_rate, 1e-12)
        mud_mom = self.optimizer.momentum_at(step_index, self.config.mud_momentum_warmup)
        full_update = self.optimizer.should_update_clion(step_index)
        inv_accum_arr = mx.array(inv_accum, dtype=mx.float32)
        if self._apply_step is not None:
            lr_arr = mx.array(lr_scale, dtype=mx.float32)
            mom_arr = mx.array(mud_mom, dtype=mx.float32)
            if full_update or self._apply_mud_only_step is None:
                grad_norm = self._apply_step(total_grad, lr_arr, mom_arr, inv_accum_arr)
            else:
                grad_norm = self._apply_mud_only_step(total_grad, lr_arr, mom_arr, inv_accum_arr)
        else:
            self.optimizer.set_lr_multiplier(lr_scale)
            self.optimizer.set_mud_momentum(mud_mom)
            clipped, grad_norm = self._scale_and_clip(total_grad, inv_accum_arr)
            if full_update:
                self.optimizer.update(self.model, clipped)
            else:
                self.optimizer.update_mud_only(self.model, clipped)
            del clipped
        del total_grad

        eval_items = [
            self.model.state,
            self.optimizer.state,
            grad_norm,
            loss_acc,
            ce_acc,
            ratio_acc,
            comp_acc,
            b_frac_acc,
            gate_acc,
            overflow_acc,
            max_b_acc,
            mod_ratio_acc,
            mod_ovf_acc,
            rf_density_acc,
            rf_locality_acc,
            rf_diversity_acc,
        ]
        if rf_fire_acc is not None and rf_usage_acc is not None and rf_score_acc is not None:
            eval_items.extend(rf_fire_acc)
            eval_items.extend(rf_usage_acc)
            eval_items.extend(rf_score_acc)
        mx.eval(*eval_items)
        overflow_val = float(overflow_acc.item())
        max_b_val = int(max_b_acc.item())
        rf_density_val = float(rf_density_acc.item())
        rf_locality_val = float(rf_locality_acc.item())
        rf_diversity_val = float(rf_diversity_acc.item())
        self._recent_overflows.append(overflow_val)
        self._recent_max_boundaries.append(max_b_val)
        if self._use_rfmoe:
            self._recent_rfmoe_densities.append(rf_density_val)

        if self._use_rfmoe:
            backbone = self.model.inner_main_network.backbone
            if rf_fire_acc is not None:
                backbone.commit_rfmoe_ema(rf_fire_acc)
            if self.config.rfmoe_bias_controller:
                use_zipf = bool(
                    self.config.rfmoe_use_zipf_bias or self.config.rfmoe_locality_coef > 0.0
                )
                backbone.update_rfmoe_biases(
                    density_target=self.config.rfmoe_density_target,
                    bias_lr=self.config.rfmoe_bias_lr,
                    use_zipf=use_zipf,
                    s=rf_s_val,
                    alpha=rf_alpha_val,
                    fire_rates=rf_fire_acc,
                    usages=rf_usage_acc,
                    score_means=rf_score_acc,
                )
            else:
                factor = 1.0 + self.config.rfmoe_density_eta
                if rf_density_val > self.config.rfmoe_density_target:
                    self.rfmoe_density_lambda = min(self.rfmoe_density_lambda * factor, 1e3)
                elif rf_density_val < self.config.rfmoe_density_target:
                    self.rfmoe_density_lambda = max(self.rfmoe_density_lambda / factor, 1e-6)

        return {
            "step": float(step_index),
            "loss": float(loss_acc.item()),
            "ce_loss": float(ce_acc.item()),
            "ratio_loss": float(ratio_acc.item()),
            "compression_ratio": float(comp_acc.item()),
            "boundary_fraction": float(b_frac_acc.item()),
            "overflow_fraction": overflow_val,
            "max_boundary_count": float(max_b_val),
            "loop_gate_mean": float(gate_acc.item()),
            "mod_ratio_loss": float(mod_ratio_acc.item()),
            "mod_overflow_fraction": float(mod_ovf_acc.item()),
            "rfmoe_density": rf_density_val,
            "rfmoe_lambda": float(self.rfmoe_density_lambda),
            "rfmoe_locality": rf_locality_val,
            "rfmoe_diversity": rf_diversity_val,
            "active_loops": float(active_loops or 1),
            "active_seq_len": float(cur_seq_len),
            "active_batch_size": float(cur_batch),
            "active_grad_accum": float(accum),
            "step_bytes": float(cur_batch * accum * cur_seq_len),
            "infini_gate_mean": self._mean_infini_gate(),
            "mud_momentum": float(mud_mom),
            "grad_norm": float(grad_norm.item()),
            "lr": lr,
        }

    def train(self, *, log_fn=print) -> list[dict[str, float]]:
        history: list[dict[str, float]] = []
        for step_index in range(self.config.steps):
            t0 = time.perf_counter()
            metrics = self.step(step_index)
            elapsed = time.perf_counter() - t0
            metrics["bytes_per_second"] = metrics["step_bytes"] / max(elapsed, 1e-9)
            history.append(metrics)
            if (
                step_index == 0
                or (step_index + 1) % max(self.config.log_every, 1) == 0
                or step_index + 1 == self.config.steps
            ):
                ovf_str = (
                    f" ovf={metrics['overflow_fraction'] * 100:.1f}%"
                    if metrics.get("overflow_fraction", 0.0) > 0.0
                    else ""
                )
                mod_ovf_str = (
                    f" mod_ovf={metrics['mod_overflow_fraction'] * 100:.1f}%"
                    if metrics.get("mod_overflow_fraction", 0.0) > 0.0
                    else ""
                )
                if self._use_rfmoe:
                    if self.config.rfmoe_bias_controller:
                        rf_str = (
                            f" | rf_d={metrics['rfmoe_density']:.3f} "
                            f"loc={metrics['rfmoe_locality']:.3f}"
                        )
                    else:
                        rf_str = (
                            f" | rf_d={metrics['rfmoe_density']:.3f} "
                            f"lam={metrics['rfmoe_lambda']:.2e}"
                        )
                else:
                    rf_str = ""
                log_fn(
                    f"step {step_index + 1}/{self.config.steps} | "
                    f"loss={metrics['loss']:.4f} (ce={metrics['ce_loss']:.4f}, "
                    f"ratio={metrics['ratio_loss']:.4f}) | "
                    f"comp={metrics['compression_ratio']:.2f}x{ovf_str}{mod_ovf_str}{rf_str} | "
                    f"B/s={metrics['bytes_per_second']:.0f}"
                )
        return history

    def save(self, directory: str | Path) -> Path:
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        weights = {
            k: v for k, v in tree_flatten(self.model.parameters())
            if not _is_transient_memory_state(k)
        }
        mx.save_safetensors(str(out_dir / "model.safetensors"), weights)
        (out_dir / "config.json").write_text(
            json.dumps(asdict(self.model.config), indent=2) + "\n",
            encoding="utf-8",
        )
        (out_dir / "training_config.json").write_text(
            json.dumps(asdict(self.config), indent=2) + "\n",
            encoding="utf-8",
        )
        inner_main = self.model.inner_main_network
        if hasattr(inner_main, "main_config"):
            (out_dir / "main_config.json").write_text(
                json.dumps(asdict(inner_main.main_config), indent=2) + "\n",
                encoding="utf-8",
            )
            if hasattr(inner_main, "adapter_config"):
                (out_dir / "bitloom_adapter.json").write_text(
                    json.dumps(inner_main.adapter_config(), indent=2) + "\n",
                    encoding="utf-8",
                )
        if getattr(self.model, "cold_engrams", None):
            (out_dir / "cold_engrams.json").write_text(
                json.dumps([a.adapter_config() for a in self.model.cold_engrams], indent=2) + "\n",
                encoding="utf-8",
            )
        return out_dir


_MEMORY_STATE_NAMES = (".memory_m", ".memory_z", ".memory_initialized")
_RFMOE_RUNTIME_STATE_NAMES = (
    ".last_gate",
    ".last_gate_mask",
    ".last_usage",
    ".last_fire_rate",
    ".last_density",
    ".last_score_mean",
)
_TRANSIENT_STATE_NAMES = _MEMORY_STATE_NAMES + _RFMOE_RUNTIME_STATE_NAMES


def _is_transient_memory_state(name: str) -> bool:
    return name.endswith(_TRANSIENT_STATE_NAMES)


def _migrate_legacy_rfmoe_weights(
    loaded: dict[str, mx.array],
    model: MLXTernaryHNetModel,
) -> dict[str, mx.array]:
    """Auto-convert legacy per-expert ``.moe.experts.{i}.*`` checkpoint keys to stacked 3D ``.moe.bank.*``."""
    has_legacy = any(".moe.experts." in k for k in loaded)
    if not has_legacy:
        return loaded
    out: dict[str, mx.array] = {}
    grouped: dict[tuple[str, str], dict[int, mx.array]] = {}
    for k, v in loaded.items():
        if ".moe.experts." not in k:
            out[k] = v
            continue
        prefix, rest = k.split(".moe.experts.", 1)
        idx_str, field = rest.split(".", 1)
        grouped.setdefault((prefix, field), {})[int(idx_str)] = v
    field_map = {
        "a_gate.weight": "a_gate",
        "b_gate.weight": "b_gate",
        "w_up.weight": "w_up",
        "w_down.weight": "w_down",
        "bias": "bias",
    }
    for (prefix, field), by_idx in grouped.items():
        if field not in field_map:
            continue
        ordered = [by_idx[i] for i in sorted(by_idx)]
        target_name = field_map[field]
        if target_name == "bias":
            out[f"{prefix}.moe.bank.bias"] = mx.concatenate([x.reshape(-1) for x in ordered], axis=0)
        else:
            out[f"{prefix}.moe.bank.{target_name}"] = mx.stack(ordered, axis=0)
    return out


def _sync_cold_rfmoe_experts_for_load(
    loaded: dict[str, mx.array],
    model: MLXTernaryHNetModel,
) -> None:
    """Attach matching cold_experts slots when a saved checkpoint has ``.moe.cold_experts.{i}.*`` keys."""
    inner = model.inner_main_network
    if not hasattr(inner, "backbone"):
        return
    # Count cold_experts present per block in loaded weights.
    cold_counts: dict[int, int] = {}
    for k in loaded:
        if ".moe.cold_experts." not in k:
            continue
        # e.g. "...blocks.0.moe.cold_experts.0.w_up.weight"
        before, after = k.split(".moe.cold_experts.", 1)
        blk_idx = int(before.rsplit(".blocks.", 1)[-1])
        ce_idx = int(after.split(".", 1)[0])
        cold_counts[blk_idx] = max(cold_counts.get(blk_idx, 0), ce_idx + 1)
    if not cold_counts:
        return
    # Note: config.rfmoe_num_experts in main_config.json may already include cold_experts!
    # Reconcile bank size vs cold_experts size by inspecting loaded bank.w_up.shape[0].
    for blk_idx, n_cold in cold_counts.items():
        blk = inner.backbone.blocks[blk_idx]
        if blk.moe is None:
            continue
        bank_key = next(
            (k for k in loaded if k.endswith(f".blocks.{blk_idx}.moe.bank.w_up")),
            None,
        )
        if bank_key is not None:
            n_bank = int(loaded[bank_key].shape[0])
            if blk.moe.bank.num_experts != n_bank:
                from mlx_model import MLXRFMoEBank

                blk.moe.bank = MLXRFMoEBank(
                    blk.moe._config, n_bank, blk.moe._expert_dim, blk.moe._rank
                )
                blk.moe.usage_ema = mx.full((n_bank,), 1.0 / max(n_bank, 1))
                blk.moe.last_usage = mx.zeros((n_bank,))
                blk.moe.last_fire_rate = mx.zeros((n_bank,))
                blk.moe.last_gate = mx.zeros((n_bank, 1))
        while len(blk.moe.cold_experts) < n_cold:
            blk.moe.add_expert(bias=1e-6)


def load_hnet_model(directory: str | Path, *, dtype=mx.bfloat16) -> MLXTernaryHNetModel:
    """Load an exported :class:`MLXTernaryHNetModel` from ``directory``."""
    src = Path(directory)
    raw_cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    # Preserve checkpoints saved before Engram defaults or with retired mamba_d_conv.
    raw_cfg.pop("mamba_d_conv", None)
    raw_cfg.setdefault("mixer", "mamba3")
    raw_cfg.setdefault("byte_ngram_embeddings", False)
    raw_cfg.setdefault("core_engram", False)
    raw_cfg.setdefault("stage_capacity_factors", None)
    raw_cfg.setdefault("mtp_mode", "parallel")
    raw_cfg.setdefault("mtp_drafter_ffn_mult", 2.0)
    for key in (
        "stage_dims",
        "encoder_layers",
        "decoder_layers",
        "target_ratios",
        "stage_heads",
        "stage_capacity_factors",
        "byte_ngram_sizes",
        "core_engram_sizes",
    ):
        if raw_cfg.get(key) is not None:
            raw_cfg[key] = tuple(raw_cfg[key])
    cfg = TernaryHNetConfig(**raw_cfg)
    main_network = None
    main_cfg_path = src / "main_config.json"
    if main_cfg_path.exists():
        from hnet.mlx_main import MLXBitNetMainNetwork
        from mlx_train import config_from_saved

        raw_main = json.loads(main_cfg_path.read_text(encoding="utf-8"))
        main_cfg = config_from_saved(raw_main)
        adapter_path = src / "bitloom_adapter.json"
        if adapter_path.exists():
            adapter_kwargs = json.loads(adapter_path.read_text(encoding="utf-8"))
            adapter_kwargs.setdefault("loop_skip_threshold", 0.0)
            adapter_kwargs.setdefault("identity_path_gate", False)
            adapter_kwargs.setdefault("hard_concrete_gate", False)
            adapter_kwargs.setdefault("mod_loop_capacity", None)
            adapter_kwargs.setdefault("hidden_loop_gate", False)
        else:
            adapter_kwargs = {
                "span_conditioning": False,
                "adaptive_looping": False,
                "loop_skip_threshold": 0.0,
                "identity_path_gate": False,
                "hard_concrete_gate": False,
                "mod_loop_capacity": None,
                "hidden_loop_gate": False,
            }
        main_network = MLXBitNetMainNetwork(cfg, main_cfg, **adapter_kwargs)
    model = MLXTernaryHNetModel(cfg, main_network=main_network)
    cold_engrams_path = src / "cold_engrams.json"
    if cold_engrams_path.exists():
        from hnet.mlx_layers import MLXColdByteEngramAdapter

        for raw_ce in json.loads(cold_engrams_path.read_text(encoding="utf-8")):
            adapter = MLXColdByteEngramAdapter(
                int(raw_ce.get("dim", cfg.byte_dim)),
                sizes=tuple(int(s) for s in raw_ce["sizes"]),
                vocab_size=int(raw_ce["vocab_size"]),
                head_dim=int(raw_ce["head_dim"]),
                init_bias=float(raw_ce.get("init_bias", 0.25)),
                name=str(raw_ce.get("name", "")),
            )
            model.attach_cold_engram(adapter)
    loaded = {
        k: v for k, v in mx.load(str(src / "model.safetensors")).items()
        if not _is_transient_memory_state(k)
    }
    loaded = _migrate_legacy_rfmoe_weights(loaded, model)
    _sync_cold_rfmoe_experts_for_load(loaded, model)
    expected_shapes = {
        k: tuple(v.shape)
        for k, v in tree_flatten(model.parameters())
        if not _is_transient_memory_state(k)
    }
    if loaded.keys() != expected_shapes.keys():
        missing = sorted(expected_shapes.keys() - loaded.keys())
        extra = sorted(loaded.keys() - expected_shapes.keys())
        raise ValueError(f"checkpoint weight mismatch (missing={missing[:5]}, extra={extra[:5]})")
    bad_shapes = [
        (k, tuple(loaded[k].shape), expected_shapes[k])
        for k in sorted(expected_shapes)
        if tuple(loaded[k].shape) != expected_shapes[k]
    ]
    if bad_shapes:
        raise ValueError(f"checkpoint tensor shape mismatch: {bad_shapes[:5]}")
    model.set_dtype(dtype)
    cast_loaded = [
        (
            k,
            v.astype(mx.float32)
            if (
                k.endswith(".moe.usage_ema")
                or (".moe." in k and k.endswith(".bias"))
                or (k.startswith("cold_engrams.") and k.endswith(".bias"))
            )
            else (v.astype(dtype) if mx.issubdtype(v.dtype, mx.floating) else v),
        )
        for k, v in loaded.items()
    ]
    model.load_weights(cast_loaded, strict=False)
    for adapter in getattr(model, "cold_engrams", ()):
        adapter.ensure_fp32_state()
    inner_main = model.inner_main_network
    if (
        hasattr(inner_main, "main_config")
        and getattr(inner_main.main_config, "use_rfmoe", False)
    ):
        inner_main.backbone.ensure_rfmoe_fp32_state()
    mx.eval(model.parameters())
    return model


def load_hnet_weights_into(
    model: MLXTernaryHNetModel,
    directory: str | Path,
    *,
    dtype=mx.bfloat16,
) -> tuple[list[str], list[str]]:
    """Warm-start ``model`` from a saved checkpoint, allowing new heads/gates (e.g. R=1->4, MTP-0->3).

    Loads every weight key shared with ``directory/model.safetensors`` (validating
    exact tensor shapes and preserving FP32 RFMoE/cold-Engram state) and leaves
    newly added parameters (such as ``loop_gate_proj``, ``loop_hidden_gate``, or
    ``mtp_transforms``) at their fresh initializations. Returns
    ``(loaded_keys, newly_initialized_keys)``.
    """
    src = Path(directory)
    loaded = {
        k: v
        for k, v in mx.load(str(src / "model.safetensors")).items()
        if not _is_transient_memory_state(k)
    }
    loaded = _migrate_legacy_rfmoe_weights(loaded, model)
    _sync_cold_rfmoe_experts_for_load(loaded, model)
    expected = {
        k: tuple(v.shape)
        for k, v in tree_flatten(model.parameters())
        if not _is_transient_memory_state(k)
    }
    shared = sorted(expected.keys() & loaded.keys())
    newly_init = sorted(expected.keys() - loaded.keys())
    bad_shapes = [
        (k, tuple(loaded[k].shape), expected[k])
        for k in shared
        if tuple(loaded[k].shape) != expected[k]
    ]
    if bad_shapes:
        raise ValueError(f"warm-start shape mismatch on shared keys: {bad_shapes[:5]}")

    model.set_dtype(dtype)
    cast_loaded = [
        (
            k,
            loaded[k].astype(mx.float32)
            if (
                k.endswith(".moe.usage_ema")
                or (".moe.experts." in k and k.endswith(".bias"))
                or (".moe." in k and k.endswith(".bias"))
                or (k.startswith("cold_engrams.") and k.endswith(".bias"))
            )
            else (loaded[k].astype(dtype) if mx.issubdtype(loaded[k].dtype, mx.floating) else loaded[k]),
        )
        for k in shared
    ]
    model.load_weights(cast_loaded, strict=False)
    inner_main = model.inner_main_network
    if (
        hasattr(inner_main, "main_config")
        and getattr(inner_main.main_config, "use_rfmoe", False)
    ):
        inner_main.backbone.ensure_rfmoe_fp32_state()
    for adapter in getattr(model, "cold_engrams", ()):
        adapter.ensure_fp32_state()
    mx.eval(model.parameters())
    return shared, newly_init


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a ternary H-Net / BitLoom byte-level model on MLX.")
    parser.add_argument("--corpus", type=str, nargs="+", default=None, help="Raw byte file(s) (optional if --distill-shard is provided)")
    parser.add_argument("--seq-len", type=int, default=None, help="Sequence length (default: 1024 for bitnet, 512 for transformer)")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--grad-accumulation-steps",
        "--grad-accum",
        dest="grad_accumulation_steps",
        type=int,
        default=None,
        help="Microbatches accumulated per optimizer step (default: 4 for bitnet, 1 for transformer)",
    )
    parser.add_argument("--bitloom-stages", type=int, choices=(1, 2, 3), default=3, help="Default H-Net stage count for --main-backend bitnet (default: 3)")
    parser.add_argument("--stage-dims", type=int, nargs="+", default=None)
    parser.add_argument("--encoder-layers", type=int, nargs="+", default=None)
    parser.add_argument("--decoder-layers", type=int, nargs="+", default=None)
    parser.add_argument("--target-ratios", type=float, nargs="+", default=None)
    parser.add_argument("--n-layers-main", type=int, default=8)
    parser.add_argument("--n-heads-main", type=int, default=8)
    parser.add_argument("--main-backend", choices=("transformer", "bitnet"), default="transformer")
    parser.add_argument("--bitnet-loops", type=int, default=None, help="Recurrent loops for BitNet core (default: 4 for bitnet)")
    parser.add_argument("--bitnet-min-loops", type=int, default=None)
    parser.add_argument("--bitnet-loop-curriculum-ratio", type=float, default=0.0)
    parser.add_argument("--bitnet-block-size", type=int, default=1)
    parser.add_argument("--bitnet-path-window", type=int, default=256)
    parser.add_argument("--bitnet-rfmoe", action="store_true")
    parser.add_argument("--rfmoe-num-experts", type=int, default=8)
    parser.add_argument("--rfmoe-expert-dim", type=int, default=None)
    parser.add_argument("--rfmoe-rank", type=int, default=None)
    parser.add_argument("--rfmoe-latent-dim", type=int, default=0)
    parser.add_argument("--rfmoe-shared-expert-dim", type=int, default=0)
    parser.add_argument("--rfmoe-theta", type=float, default=0.01)
    parser.add_argument("--rfmoe-backend", choices=("auto", "metal", "hybrid", "host"), default="auto")
    parser.add_argument("--rfmoe-density-target", type=float, default=0.25)
    parser.add_argument("--rfmoe-density-eta", type=float, default=0.01)
    parser.add_argument("--rfmoe-density-lambda-init", type=float, default=1e-3)
    parser.add_argument("--no-rfmoe-bias-controller", action="store_true")
    parser.add_argument("--rfmoe-bias-lr", type=float, default=0.05)
    parser.add_argument("--rfmoe-use-zipf-bias", action="store_true")
    parser.add_argument("--no-rfmoe-norm-scores", action="store_true")
    parser.add_argument("--rfmoe-locality-coef", type=float, default=0.0)
    parser.add_argument("--rfmoe-diversity-coef", type=float, default=0.0)
    parser.add_argument("--rfmoe-zipf-s", type=float, default=1.0)
    parser.add_argument("--rfmoe-uniform-alpha", type=float, default=0.1)
    parser.add_argument("--rfmoe-curriculum-ratio", type=float, default=0.0)
    parser.add_argument("--bitnet-ffn-subln", action="store_true", default=None)
    parser.add_argument("--no-bitnet-ffn-subln", action="store_true")
    parser.add_argument("--per-tensor-weight-scale", action="store_true")
    parser.add_argument("--mud-max-row-rms", type=float, default=None)
    parser.add_argument("--bitnet-checkpoint-recurrent", action="store_true")
    parser.add_argument(
        "--checkpoint-stages",
        type=str,
        choices=["auto", "none", "stage0", "all"],
        default="auto",
        help="Outer H-Net stage checkpointing: auto (memory-budget based, off when RAM fits), none, stage0, or all",
    )
    parser.add_argument(
        "--infini-memory-expand",
        type=int,
        default=0,
        help="Widen Infini-attention key-feature dim Dm (0 = head_dim; e.g. 128 or 256 for 32K-128K+ multi-flush capacity)",
    )
    parser.add_argument("--infini-feature-map", type=str, choices=["elu", "favor"], default="elu", help="Infini-attention memory feature map (elu or favor)")
    parser.add_argument("--infini-decay", action=argparse.BooleanOptionalAction, default=True, help="Enable multi-scale learned per-head Infini memory decay gamma_h across window flushes (default: True)")
    parser.add_argument("--mamba-mimo-rank", type=int, default=None, help="Mamba-3 MIMO rank (1=SISO, 2=rank-2 MIMO default for BitLoom, 4=rank-4 MIMO)")
    parser.add_argument("--lr-schedule", type=str, choices=["wsd", "cosine"], default="wsd", help="Learning rate schedule: wsd (Warmup-Stable-Decay, default) or cosine")
    parser.add_argument("--wsd-decay-ratio", type=float, default=0.15, help="Fraction of post-warmup steps spent in WSD linear cooldown (default: 0.15)")
    parser.add_argument("--doc-sep-null", action="store_true", help="Split corpus on NUL (0x00) so long-context sequences stay single-document")
    parser.add_argument(
        "--bitnet-checkpoint",
        type=str,
        default=None,
        choices=[
            "none",
            "recurrent",
            "all",
            "attn",
            "moe",
            "mlp",
            "every2",
            "recurrent_attn",
            "recurrent_moe",
            "recurrent_every2",
        ],
        help="Selective activation checkpointing scope for the inner BitNet/RFMoE core.",
    )
    parser.add_argument("--bitnet-recurrent-quantized-matmul", action="store_true")
    parser.add_argument("--no-span-conditioning", action="store_true")
    parser.add_argument("--no-adaptive-looping", action="store_true")
    parser.add_argument("--no-identity-path-gate", action="store_true")
    parser.add_argument("--no-hard-concrete-gate", action="store_true")
    parser.add_argument("--gate-temperature", type=float, default=1.0)
    parser.add_argument("--mod-loop-capacity", type=float, default=None, help="MoD-Loop capacity per extra loop (default: 0.5 for bitnet; 1.0 for --reasoning-sft)")
    parser.add_argument("--no-mod-loop", action="store_true", help="Disable MoD-Loop sparse packing (use dense learned gating with --hidden-loop-gate)")
    parser.add_argument("--mod-loop-threshold", type=float, default=0.5)
    parser.add_argument("--loop-skip-threshold", type=float, default=0.0, help="Inference early-exit gate threshold when --no-mod-loop is used")
    parser.add_argument("--hidden-loop-gate", action="store_true", default=None)
    parser.add_argument("--no-hidden-loop-gate", action="store_true", help="Disable loop-0 hidden-state routing gate")
    parser.add_argument("--mod-ratio-loss-weight", type=float, default=None, help="MoD capacity ratio loss weight (default: 0.03; 0.0 for --reasoning-sft)")
    parser.add_argument("--loop-gate-coef", type=float, default=None, help="L1 compute penalty on loop gate (default: 0.0; 1e-3 for --reasoning-sft)")
    parser.add_argument("--reasoning-sft", action="store_true", help="Preset for reasoning SFT: un-capped MoD-Loop (cap=1.0, mod_ratio_loss=0.0, loop_gate_coef=1e-3, h0-gate)")
    parser.add_argument("--init-from", type=str, default=None, help="Optional checkpoint dir to warm-start matching weights (supports R=1->4, cap changes, MTP changes)")
    parser.add_argument("--loop-gate-warmup-steps", type=int, default=0)
    parser.add_argument("--capacity-factor", type=float, default=None)
    parser.add_argument("--stage-capacity-factors", type=float, nargs="+", default=None, help="Optional per-stage capacity multipliers (avoids cubic factor^S padding)")
    parser.add_argument("--seq-len-start", type=int, default=None, help="Optional shorter seq_len for early warmup (e.g. 512 -> 1024)")
    parser.add_argument("--seq-len-warmup-ratio", type=float, default=0.0, help="Fraction of steps to train at --seq-len-start before switching to --seq-len")
    parser.add_argument("--seq-len-schedule", type=int, nargs="+", default=None, help="Multi-stage context curriculum (e.g. 1024 2048 4096) with constant-bytes microbatch scaling")
    parser.add_argument("--long-context", action="store_true", help="Long-context preset: seq_len=16384 (or explicit --seq-len up to 128K+), path_window=128, power-of-2 schedule, outer+inner ckpt")
    parser.add_argument("--router-calibrated", action="store_true", default=None)
    parser.add_argument("--no-router-calibrated", action="store_true")
    parser.add_argument("--dechunk-offset-conditioning", action="store_true", default=None)
    parser.add_argument("--no-dechunk-offset-conditioning", action="store_true")
    parser.add_argument("--mtp-depth", type=int, default=None)
    parser.add_argument("--mtp-mode", type=str, choices=["sequential", "parallel"], default=None)
    parser.add_argument("--mtp-loss-coef", type=float, default=0.3)
    parser.add_argument("--byte-ngram-embeddings", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--byte-ngram-vocab-size", type=int, default=None)
    parser.add_argument("--byte-ngram-dim", type=int, default=None)
    parser.add_argument("--core-engram", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--core-engram-vocab-size", type=int, default=None)
    parser.add_argument("--core-engram-head-dim", type=int, default=None)
    parser.add_argument("--capacity-anneal-factor", type=float, default=None)
    parser.add_argument("--capacity-anneal-after", type=float, default=0.25)
    parser.add_argument("--capacity-buckets", type=float, nargs="+", default=None)
    parser.add_argument("--mixer", choices=("mamba3", "transformer"), default="mamba3")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--mud-eight-bit", action="store_true")
    parser.add_argument("--mud-momentum-start", type=float, default=0.85)
    parser.add_argument("--mud-momentum-warmup", type=int, default=0)
    parser.add_argument("--clion-interval", type=int, default=1)
    parser.add_argument("--mud-master-dtype", choices=("float32", "float16", "bfloat16", "bf16_sr"), default="bf16_sr")
    parser.add_argument("--clion-master-dtype", choices=("float32", "bf16_sr"), default="bf16_sr")
    parser.add_argument("--clion-sparse-embeddings", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument(
        "--distill-shard",
        type=str,
        nargs="+",
        default=None,
        help="Optional Byte-Trie KL .npz shard(s), mmap shard dir(s), or directory of shards",
    )
    parser.add_argument("--distill-alpha", type=float, default=0.8, help="Soft Byte-Trie KL blend weight when --distill-shard is set (default: 0.8)")
    parser.add_argument("--distill-temperature", type=float, default=1.0, help="Distillation temperature (default: 1.0)")
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument("--no-compile", action="store_true")
    return parser


def _resolve_cli_configs(args: argparse.Namespace) -> tuple[TernaryHNetConfig, int, dict]:
    """Resolve H-Net config, seq_len, and BitLoom main-network options from CLI args.

    ``--main-backend bitnet`` defaults to BitLoom's 3-stage hierarchy + 4-loop
    MoD-Loop (``--bitloom-stages 3``, ``target_ratios=(2.5, 2.5, 2.5)``,
    ``capacity_factor=1.2``, ``seq_len=1024``, ``mod_loop_capacity=0.5``,
    ``hidden_loop_gate=True``), while ``--main-backend transformer`` preserves
    the 1-stage H-Net defaults. Any explicitly passed flag overrides the preset.
    """
    if args.main_backend == "bitnet":
        from hnet.mlx_main import bitloom_config

        base_cfg = bitloom_config(num_stages=args.bitloom_stages)
        seq_len = (16384 if args.long_context else 1024) if args.seq_len is None else int(args.seq_len)
        bitnet_loops = 4 if args.bitnet_loops is None else int(args.bitnet_loops)
        if args.no_mod_loop:
            mod_cap = None
        elif args.mod_loop_capacity is not None:
            mod_cap = float(args.mod_loop_capacity)
        else:
            mod_cap = 1.0 if args.reasoning_sft else 0.5
        if args.no_hidden_loop_gate:
            hidden_gate = False
        elif args.hidden_loop_gate is True or args.reasoning_sft:
            hidden_gate = True
        else:
            hidden_gate = mod_cap is not None
        loop_skip_threshold = float(args.loop_skip_threshold)
        if args.reasoning_sft and mod_cap is None and loop_skip_threshold <= 0.0:
            # Hard-concrete gate hits exact 0.0 when closed; skip closed loops with exact parity.
            loop_skip_threshold = 1e-4
        mod_ratio_loss_weight = (
            float(args.mod_ratio_loss_weight)
            if args.mod_ratio_loss_weight is not None
            else (0.0 if args.reasoning_sft else 0.03)
        )
        loop_gate_coef = (
            float(args.loop_gate_coef)
            if args.loop_gate_coef is not None
            else (1e-3 if args.reasoning_sft else 0.0)
        )
        ffn_subln = False if args.no_bitnet_ffn_subln else True
        mud_max_row_rms = 0.5 if args.mud_max_row_rms is None else (None if args.mud_max_row_rms <= 0 else float(args.mud_max_row_rms))
        grad_accum = 4 if args.grad_accumulation_steps is None else int(args.grad_accumulation_steps)
    else:
        if args.bitnet_rfmoe:
            raise ValueError("--bitnet-rfmoe requires --main-backend bitnet")
        base_cfg = TernaryHNetConfig()
        seq_len = 512 if args.seq_len is None else int(args.seq_len)
        bitnet_loops = 1 if args.bitnet_loops is None else int(args.bitnet_loops)
        mod_cap = None if args.no_mod_loop else args.mod_loop_capacity
        hidden_gate = False if args.no_hidden_loop_gate else bool(args.hidden_loop_gate)
        loop_skip_threshold = float(args.loop_skip_threshold)
        mod_ratio_loss_weight = 0.03 if args.mod_ratio_loss_weight is None else float(args.mod_ratio_loss_weight)
        loop_gate_coef = 0.0 if args.loop_gate_coef is None else float(args.loop_gate_coef)
        ffn_subln = bool(args.bitnet_ffn_subln) and not args.no_bitnet_ffn_subln
        mud_max_row_rms = None if args.mud_max_row_rms is None or args.mud_max_row_rms <= 0 else float(args.mud_max_row_rms)
        grad_accum = 1 if args.grad_accumulation_steps is None else int(args.grad_accumulation_steps)
    if grad_accum < 1:
        raise ValueError(f"--grad-accumulation-steps must be >= 1, got {grad_accum}")

    cfg = TernaryHNetConfig(
        stage_dims=tuple(args.stage_dims) if args.stage_dims is not None else base_cfg.stage_dims,
        encoder_layers=tuple(args.encoder_layers) if args.encoder_layers is not None else base_cfg.encoder_layers,
        decoder_layers=tuple(args.decoder_layers) if args.decoder_layers is not None else base_cfg.decoder_layers,
        target_ratios=tuple(args.target_ratios) if args.target_ratios is not None else base_cfg.target_ratios,
        n_layers_main=args.n_layers_main,
        n_heads_main=args.n_heads_main,
        capacity_factor=args.capacity_factor if args.capacity_factor is not None else base_cfg.capacity_factor,
        stage_capacity_factors=(
            tuple(args.stage_capacity_factors)
            if args.stage_capacity_factors is not None
            else (None if args.capacity_factor is not None else base_cfg.stage_capacity_factors)
        ),
        capacity_align=base_cfg.capacity_align,
        mixer=args.mixer,
        mamba_mimo_rank=int(args.mamba_mimo_rank) if args.mamba_mimo_rank is not None else base_cfg.mamba_mimo_rank,
        router_calibrated=(
            False
            if args.no_router_calibrated
            else (True if args.router_calibrated else base_cfg.router_calibrated)
        ),
        dechunk_offset_conditioning=(
            False
            if args.no_dechunk_offset_conditioning
            else (
                True
                if args.dechunk_offset_conditioning
                else base_cfg.dechunk_offset_conditioning
            )
        ),
        mtp_depth=int(args.mtp_depth) if args.mtp_depth is not None else base_cfg.mtp_depth,
        mtp_mode=str(args.mtp_mode) if args.mtp_mode is not None else base_cfg.mtp_mode,
        byte_ngram_embeddings=(
            base_cfg.byte_ngram_embeddings
            if args.byte_ngram_embeddings is None
            else bool(args.byte_ngram_embeddings)
        ),
        byte_ngram_vocab_size=(
            int(args.byte_ngram_vocab_size)
            if args.byte_ngram_vocab_size is not None
            else base_cfg.byte_ngram_vocab_size
        ),
        byte_ngram_dim=(
            int(args.byte_ngram_dim)
            if args.byte_ngram_dim is not None
            else base_cfg.byte_ngram_dim
        ),
        core_engram=(
            base_cfg.core_engram if args.core_engram is None else bool(args.core_engram)
        ),
        core_engram_vocab_size=(
            int(args.core_engram_vocab_size)
            if args.core_engram_vocab_size is not None
            else base_cfg.core_engram_vocab_size
        ),
        core_engram_head_dim=(
            int(args.core_engram_head_dim)
            if args.core_engram_head_dim is not None
            else base_cfg.core_engram_head_dim
        ),
        per_tensor_weight_scale=bool(args.per_tensor_weight_scale) or base_cfg.per_tensor_weight_scale,
    )
    rfmoe_backend = args.rfmoe_backend
    if args.bitnet_rfmoe and not args.no_compile and rfmoe_backend == "auto":
        rfmoe_backend = "metal"
    bitloom_opts = {
        "bitnet_loops": bitnet_loops,
        "mod_loop_capacity": mod_cap,
        "loop_skip_threshold": loop_skip_threshold,
        "hidden_loop_gate": hidden_gate,
        "mod_ratio_loss_weight": mod_ratio_loss_weight,
        "loop_gate_coef": loop_gate_coef,
        "ffn_subln": ffn_subln,
        "mud_max_row_rms": mud_max_row_rms,
        "rfmoe_backend": rfmoe_backend,
        "grad_accumulation_steps": grad_accum,
    }
    return cfg, seq_len, bitloom_opts


def main() -> None:
    args = _build_cli_parser().parse_args()
    cfg, seq_len, bitloom_opts = _resolve_cli_configs(args)
    dtype = {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}[args.dtype]
    main_network = None
    if args.main_backend == "bitnet":
        from hnet.mlx_main import MLXBitNetMainNetwork, main_config_for

        main_cfg = main_config_for(
            cfg,
            num_loops=bitloom_opts["bitnet_loops"],
            block_size=args.bitnet_block_size,
            path_window_size=(128 if (args.long_context and args.bitnet_path_window == 256) else args.bitnet_path_window),
            infini_memory_expand=int(args.infini_memory_expand),
            infini_feature_map=str(args.infini_feature_map),
            infini_decay=bool(args.infini_decay),
            use_rfmoe=args.bitnet_rfmoe,
            rfmoe_num_experts=args.rfmoe_num_experts,
            rfmoe_expert_dim=args.rfmoe_expert_dim,
            rfmoe_rank=args.rfmoe_rank,
            rfmoe_latent_dim=(int(args.rfmoe_latent_dim) or None),
            rfmoe_shared_expert_dim=int(args.rfmoe_shared_expert_dim),
            rfmoe_theta=args.rfmoe_theta,
            rfmoe_backend=bitloom_opts["rfmoe_backend"],
            rfmoe_norm_scores=not args.no_rfmoe_norm_scores,
            ffn_subln=bitloom_opts["ffn_subln"],
            per_tensor_weight_scale=args.per_tensor_weight_scale,
        )
        ckpt_mode: bool | str = (
            False
            if args.bitnet_checkpoint == "none"
            else (
                args.bitnet_checkpoint
                if args.bitnet_checkpoint is not None
                else ("recurrent" if args.bitnet_checkpoint_recurrent else False)
            )
        )
        main_network = MLXBitNetMainNetwork(
            cfg,
            main_cfg,
            checkpoint_activations=ckpt_mode,
            recurrent_quantized_matmul=args.bitnet_recurrent_quantized_matmul,
            span_conditioning=not args.no_span_conditioning,
            adaptive_looping=not args.no_adaptive_looping,
            loop_skip_threshold=bitloom_opts["loop_skip_threshold"],
            identity_path_gate=not args.no_identity_path_gate,
            hard_concrete_gate=not args.no_hard_concrete_gate,
            gate_temperature=args.gate_temperature,
            mod_loop_capacity=bitloom_opts["mod_loop_capacity"],
            mod_loop_threshold=args.mod_loop_threshold,
            hidden_loop_gate=bitloom_opts["hidden_loop_gate"],
        )
    init_stage_ckpt = "none" if args.checkpoint_stages == "auto" else args.checkpoint_stages
    model = MLXTernaryHNetModel(cfg, main_network=main_network, checkpoint_stages=init_stage_ckpt)
    n_params = int(sum(v.size for _, v in tree_flatten(model.trainable_parameters())))
    auto_stage, auto_core, _, _ = auto_checkpoint_policy(
        cfg,
        batch_size=args.batch_size,
        seq_len=seq_len,
        num_params=n_params,
        num_loops=bitloom_opts["bitnet_loops"],
        mod_loop_capacity=bitloom_opts["mod_loop_capacity"],
    )
    if args.checkpoint_stages == "auto":
        model.set_checkpoint_stages(auto_stage)
    if (
        args.main_backend == "bitnet"
        and args.bitnet_checkpoint is None
        and not args.bitnet_checkpoint_recurrent
    ):
        model.inner_main_network.checkpoint_activations = auto_core
    if args.init_from:
        load_hnet_weights_into(model, args.init_from, dtype=dtype)
    else:
        model.set_dtype(dtype)
        mx.eval(model.parameters())

    if args.distill_shard:
        from hnet.distill import DistillByteCorpus

        corpus = DistillByteCorpus(args.distill_shard, seq_len=seq_len, offset=cfg.offset)
        distill_alpha = float(args.distill_alpha)
    elif args.corpus:
        corpus = ByteCorpus(
            args.corpus,
            seq_len=seq_len,
            offset=cfg.offset,
            doc_sep=(b"\x00" if args.doc_sep_null else None),
        )
        distill_alpha = 0.0
    else:
        raise ValueError("Either --corpus or --distill-shard must be specified")
    seq_schedule = (
        build_seq_len_schedule(args.seq_len_schedule)
        if args.seq_len_schedule
        else (default_long_context_schedule(seq_len) if args.long_context and seq_len >= 2048 else None)
    )
    train_cfg = HNetTrainingConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accumulation_steps=bitloom_opts["grad_accumulation_steps"],
        distill_alpha=distill_alpha,
        distill_temperature=float(args.distill_temperature),
        seq_len_start=args.seq_len_start,
        seq_len_warmup_steps=int(round(args.steps * float(args.seq_len_warmup_ratio))),
        seq_len_schedule=seq_schedule,
        learning_rate=args.lr,
        lr_schedule=args.lr_schedule,
        wsd_decay_ratio=float(args.wsd_decay_ratio),
        mud_eight_bit=args.mud_eight_bit,
        mud_momentum_start=args.mud_momentum_start,
        mud_momentum_warmup=args.mud_momentum_warmup,
        mud_max_row_rms=bitloom_opts["mud_max_row_rms"],
        clion_interval=args.clion_interval,
        mud_master_dtype=args.mud_master_dtype,
        clion_master_dtype=args.clion_master_dtype,
        clion_sparse_embeddings=args.clion_sparse_embeddings,
        mtp_loss_coef=args.mtp_loss_coef,
        mod_ratio_loss_weight=bitloom_opts["mod_ratio_loss_weight"],
        loop_gate_coef=bitloom_opts["loop_gate_coef"],
        loop_gate_warmup_steps=args.loop_gate_warmup_steps,
        min_loops=args.bitnet_min_loops,
        loop_curriculum_ratio=args.bitnet_loop_curriculum_ratio,
        capacity_anneal_factor=args.capacity_anneal_factor,
        capacity_anneal_after=args.capacity_anneal_after,
        capacity_buckets=tuple(args.capacity_buckets) if args.capacity_buckets else None,
        rfmoe_density_target=args.rfmoe_density_target,
        rfmoe_density_eta=args.rfmoe_density_eta,
        rfmoe_density_lambda_init=args.rfmoe_density_lambda_init,
        rfmoe_bias_controller=not args.no_rfmoe_bias_controller,
        rfmoe_bias_lr=args.rfmoe_bias_lr,
        rfmoe_use_zipf_bias=args.rfmoe_use_zipf_bias,
        rfmoe_locality_coef=args.rfmoe_locality_coef,
        rfmoe_diversity_coef=args.rfmoe_diversity_coef,
        rfmoe_zipf_s=args.rfmoe_zipf_s,
        rfmoe_uniform_alpha=args.rfmoe_uniform_alpha,
        rfmoe_curriculum_ratio=args.rfmoe_curriculum_ratio,
        compile_step=not args.no_compile,
    )
    trainer = MLXHNetTrainer(model, corpus, train_cfg)
    trainer.train()
    if args.save_dir:
        trainer.save(args.save_dir)


if __name__ == "__main__":
    main()
