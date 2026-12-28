"""MLX end-to-end training for ternary H-Net from raw byte corpora.

Drop-in replacement for :mod:`blt.mlx_train`:
- Consumes :class:`blt.mlx_data.ByteCorpus` directly (no teacher cache or
  separate entropy model required).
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

from blt.mlx_data import ByteCorpus
from blt.mlx_losses import masked_mean
from blt.mlx_train import (
    MUD_BLOCK_SIZE,
    clip_gradients,
    mtp_head_index,
    shifted_labels,
    shifted_mtp_labels,
)
from hnet.config import TernaryHNetConfig
from hnet.mlx_model import MLXTernaryHNetModel
from mlx_optim import CMUD
from training.token_progress import scheduled_int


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
    grad_clip: float = 1.0
    log_every: int = 10
    seed: int = 0
    mud_block_size: int = MUD_BLOCK_SIZE
    mud_eight_bit: bool = False
    mud_master_dtype: str = "float16"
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


def learning_rate_at(step: int, config: HNetTrainingConfig) -> float:
    """Linear warmup into cosine decay."""
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / max(config.warmup_steps, 1)
    span = max(config.steps - config.warmup_steps, 1)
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
                    for exp in blk.moe.experts:
                        if self.config.rfmoe_bias_controller:
                            exp.freeze(keys=["bias"], recurse=False)
                        elif tree_flatten(exp.trainable_parameters()):
                            exp.unfreeze(keys=["bias"], recurse=False)
        self.optimizer = HNetCMUD(
            mud_learning_rate=self.config.learning_rate,
            fallback_learning_rate=self.config.fallback_learning_rate,
            weight_decay=self.config.weight_decay,
            block_size=self.config.mud_block_size,
            mud_eight_bit=self.config.mud_eight_bit,
            mud_master_dtype=self.config.mud_master_dtype,
            mud_momentum_start=self.config.mud_momentum_start,
            mud_max_row_rms=self.config.mud_max_row_rms,
            clion_interval=self.config.clion_interval,
        )
        self.optimizer.init(self.model.trainable_parameters())
        self._rng = np.random.default_rng(self.config.seed)
        self._recent_max_boundaries: deque[int] = deque(maxlen=16)
        self._recent_overflows: deque[float] = deque(maxlen=8)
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
        ):
            output = self.model(
                tokens,
                attention_mask=None,  # ByteCorpus is unpadded
                use_static_capacity=self.config.compile_step,
                num_loops=active_loops,
                capacity_factor_override=cap_factor,
            )
            labels, loss_mask = shifted_labels(tokens, mask, pad_id=0)
            ce_per_token = nn.losses.cross_entropy(
                output.logits.astype(mx.float32), labels, reduction="none"
            )
            ce_loss = masked_mean(ce_per_token, loss_mask)
            ratio_loss = output.total_ratio_loss
            total = ce_loss + self.ratio_weight * ratio_loss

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
            if mtp_index is not None and self.config.mtp_loss_coef > 0.0:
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
        self._compiled_steps: dict[tuple[int | None, int | None, float | None], object] = {}

        if self.config.compile_step:
            state = [self.model.state, self.optimizer.state]

            def apply_fn(gradients, lr_scale, mud_mom):
                self.optimizer.set_lr_multiplier(lr_scale)
                self.optimizer.set_mud_momentum(mud_mom)
                clipped, grad_norm = clip_gradients(gradients, self.config.grad_clip)
                self.optimizer.update(self.model, clipped)
                return grad_norm

            def apply_mud_only_fn(gradients, lr_scale, mud_mom):
                self.optimizer.set_lr_multiplier(lr_scale)
                self.optimizer.set_mud_momentum(mud_mom)
                clipped, grad_norm = clip_gradients(gradients, self.config.grad_clip)
                self.optimizer.update_mud_only(self.model, clipped)
                return grad_norm

            self._apply_step = mx.compile(apply_fn, inputs=state, outputs=state)
            self._apply_mud_only_step = (
                mx.compile(apply_mud_only_fn, inputs=state, outputs=state)
                if self.config.clion_interval > 1
                else None
            )
        else:
            self._apply_step = None
            self._apply_mud_only_step = None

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

    def _get_grad_step(
        self,
        mtp_index: int | None,
        active_loops: int | None,
        cap_factor: float | None,
    ):
        if not self.config.compile_step:
            return lambda tokens, mask, gate_coef, rfmoe_lam, rfmoe_s, rfmoe_alpha: self._raw_loss_and_grad(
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
        key = (mtp_index, active_loops, cap_factor)
        fn = self._compiled_steps.get(key)
        if fn is None:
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

    def sample_batch(self) -> tuple[mx.array, mx.array]:
        indices = self._rng.integers(0, len(self.corpus), size=self.config.batch_size)
        raw = self.corpus.batch(indices)
        return mx.array(raw["tokens"], dtype=mx.int32), mx.array(raw["mask"], dtype=mx.bool_)

    def step(self, step_index: int) -> dict[str, float]:
        accum = self.config.grad_accumulation_steps
        mtp_depth = self.model.config.mtp_depth
        active_loops = self.active_loops_at(step_index)
        cap_factor = self.active_capacity_factor_at(step_index)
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
        try:
            for micro in range(accum):
                tokens, mask = self.sample_batch()
                mtp_idx = (
                    mtp_head_index(step_index, micro, accum, mtp_depth)
                    if mtp_depth > 0 and self.config.mtp_loss_coef > 0.0
                    else None
                )
                (loss, aux), grads = self._get_grad_step(mtp_idx, active_loops, cap_factor)(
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
                else:
                    total_grad = tree_map(lambda a, b: a + b, total_grad, grads)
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
            if defer_tok is not None:
                from mlx_model import _rfmoe_defer_ema

                _rfmoe_defer_ema.reset(defer_tok)

        if accum > 1:
            inv_accum = 1.0 / accum
            total_grad = tree_map(lambda g: g * inv_accum, total_grad)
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
        if self._apply_step is not None:
            lr_arr = mx.array(lr_scale, dtype=mx.float32)
            mom_arr = mx.array(mud_mom, dtype=mx.float32)
            if full_update or self._apply_mud_only_step is None:
                grad_norm = self._apply_step(total_grad, lr_arr, mom_arr)
            else:
                grad_norm = self._apply_mud_only_step(total_grad, lr_arr, mom_arr)
        else:
            self.optimizer.set_lr_multiplier(lr_scale)
            self.optimizer.set_mud_momentum(mud_mom)
            clipped, grad_norm = clip_gradients(total_grad, self.config.grad_clip)
            if full_update:
                self.optimizer.update(self.model, clipped)
            else:
                self.optimizer.update_mud_only(self.model, clipped)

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
            "mud_momentum": float(mud_mom),
            "grad_norm": float(grad_norm.item()),
            "lr": lr,
        }

    def train(self, *, log_fn=print) -> list[dict[str, float]]:
        history: list[dict[str, float]] = []
        bytes_per_step = (
            self.config.batch_size * self.corpus.seq_len * self.config.grad_accumulation_steps
        )
        for step_index in range(self.config.steps):
            t0 = time.perf_counter()
            metrics = self.step(step_index)
            elapsed = time.perf_counter() - t0
            metrics["bytes_per_second"] = bytes_per_step / max(elapsed, 1e-9)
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


def load_hnet_model(directory: str | Path, *, dtype=mx.bfloat16) -> MLXTernaryHNetModel:
    """Load an exported :class:`MLXTernaryHNetModel` from ``directory``."""
    src = Path(directory)
    raw_cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    # Preserve checkpoints saved before Engram defaults or with retired mamba_d_conv.
    raw_cfg.pop("mamba_d_conv", None)
    raw_cfg.setdefault("mixer", "mamba3")
    raw_cfg.setdefault("byte_ngram_embeddings", False)
    raw_cfg.setdefault("core_engram", False)
    for key in (
        "stage_dims",
        "encoder_layers",
        "decoder_layers",
        "target_ratios",
        "stage_heads",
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
            adapter_kwargs.setdefault("identity_path_gate", False)
            adapter_kwargs.setdefault("hard_concrete_gate", False)
            adapter_kwargs.setdefault("mod_loop_capacity", None)
            adapter_kwargs.setdefault("hidden_loop_gate", False)
        else:
            adapter_kwargs = {
                "span_conditioning": False,
                "adaptive_looping": False,
                "identity_path_gate": False,
                "hard_concrete_gate": False,
                "mod_loop_capacity": None,
                "hidden_loop_gate": False,
            }
        main_network = MLXBitNetMainNetwork(cfg, main_cfg, **adapter_kwargs)
    model = MLXTernaryHNetModel(cfg, main_network=main_network)
    loaded = {
        k: v for k, v in mx.load(str(src / "model.safetensors")).items()
        if not _is_transient_memory_state(k)
    }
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
            if (k.endswith(".moe.usage_ema") or (".moe.experts." in k and k.endswith(".bias")))
            else (v.astype(dtype) if mx.issubdtype(v.dtype, mx.floating) else v),
        )
        for k, v in loaded.items()
    ]
    model.load_weights(cast_loaded, strict=False)
    inner_main = model.inner_main_network
    if (
        hasattr(inner_main, "main_config")
        and getattr(inner_main.main_config, "use_rfmoe", False)
    ):
        inner_main.backbone.ensure_rfmoe_fp32_state()
    mx.eval(model.parameters())
    return model


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a ternary H-Net / BitLoom byte-level model on MLX.")
    parser.add_argument("--corpus", type=str, nargs="+", required=True, help="Raw byte file(s)")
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
    parser.add_argument("--bitnet-recurrent-quantized-matmul", action="store_true")
    parser.add_argument("--no-span-conditioning", action="store_true")
    parser.add_argument("--no-adaptive-looping", action="store_true")
    parser.add_argument("--no-identity-path-gate", action="store_true")
    parser.add_argument("--no-hard-concrete-gate", action="store_true")
    parser.add_argument("--gate-temperature", type=float, default=1.0)
    parser.add_argument("--mod-loop-capacity", type=float, default=None, help="MoD-Loop capacity per extra loop (default: 0.5 for bitnet)")
    parser.add_argument("--no-mod-loop", action="store_true", help="Disable MoD-Loop sparse packing for --main-backend bitnet")
    parser.add_argument("--mod-loop-threshold", type=float, default=0.5)
    parser.add_argument("--hidden-loop-gate", action="store_true", default=None)
    parser.add_argument("--no-hidden-loop-gate", action="store_true", help="Disable loop-0 hidden-state routing gate")
    parser.add_argument("--mod-ratio-loss-weight", type=float, default=0.03)
    parser.add_argument("--loop-gate-coef", type=float, default=0.0)
    parser.add_argument("--loop-gate-warmup-steps", type=int, default=0)
    parser.add_argument("--capacity-factor", type=float, default=None)
    parser.add_argument("--router-calibrated", action="store_true", default=None)
    parser.add_argument("--no-router-calibrated", action="store_true")
    parser.add_argument("--dechunk-offset-conditioning", action="store_true", default=None)
    parser.add_argument("--no-dechunk-offset-conditioning", action="store_true")
    parser.add_argument("--mtp-depth", type=int, default=None)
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
    parser.add_argument("--mud-master-dtype", choices=("float32", "float16", "bfloat16"), default="float16")
    parser.add_argument("--lr", type=float, default=2e-3)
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
        seq_len = 1024 if args.seq_len is None else int(args.seq_len)
        bitnet_loops = 4 if args.bitnet_loops is None else int(args.bitnet_loops)
        if args.no_mod_loop:
            mod_cap = None
        else:
            mod_cap = 0.5 if args.mod_loop_capacity is None else float(args.mod_loop_capacity)
        if args.no_hidden_loop_gate:
            hidden_gate = False
        elif args.hidden_loop_gate is True:
            hidden_gate = True
        else:
            hidden_gate = mod_cap is not None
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
        capacity_align=base_cfg.capacity_align,
        mixer=args.mixer,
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
        "hidden_loop_gate": hidden_gate,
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
            path_window_size=args.bitnet_path_window,
            use_rfmoe=args.bitnet_rfmoe,
            rfmoe_num_experts=args.rfmoe_num_experts,
            rfmoe_expert_dim=args.rfmoe_expert_dim,
            rfmoe_rank=args.rfmoe_rank,
            rfmoe_theta=args.rfmoe_theta,
            rfmoe_backend=bitloom_opts["rfmoe_backend"],
            rfmoe_norm_scores=not args.no_rfmoe_norm_scores,
            ffn_subln=bitloom_opts["ffn_subln"],
            per_tensor_weight_scale=args.per_tensor_weight_scale,
        )
        main_network = MLXBitNetMainNetwork(
            cfg,
            main_cfg,
            checkpoint_activations="recurrent" if args.bitnet_checkpoint_recurrent else False,
            recurrent_quantized_matmul=args.bitnet_recurrent_quantized_matmul,
            span_conditioning=not args.no_span_conditioning,
            adaptive_looping=not args.no_adaptive_looping,
            identity_path_gate=not args.no_identity_path_gate,
            hard_concrete_gate=not args.no_hard_concrete_gate,
            gate_temperature=args.gate_temperature,
            mod_loop_capacity=bitloom_opts["mod_loop_capacity"],
            mod_loop_threshold=args.mod_loop_threshold,
            hidden_loop_gate=bitloom_opts["hidden_loop_gate"],
        )
    model = MLXTernaryHNetModel(cfg, main_network=main_network)
    model.set_dtype(dtype)
    mx.eval(model.parameters())

    corpus = ByteCorpus(args.corpus, seq_len=seq_len, offset=cfg.offset)
    train_cfg = HNetTrainingConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accumulation_steps=bitloom_opts["grad_accumulation_steps"],
        learning_rate=args.lr,
        mud_eight_bit=args.mud_eight_bit,
        mud_momentum_start=args.mud_momentum_start,
        mud_momentum_warmup=args.mud_momentum_warmup,
        mud_max_row_rms=bitloom_opts["mud_max_row_rms"],
        clion_interval=args.clion_interval,
        mud_master_dtype=args.mud_master_dtype,
        mtp_loss_coef=args.mtp_loss_coef,
        mod_ratio_loss_weight=args.mod_ratio_loss_weight,
        loop_gate_coef=args.loop_gate_coef,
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
