"""BitLoom adapter: the looped MLXBitNet stack wired as H-Net's main network.

H-Net's innermost main network is a causal sequence model over dynamically
chunked latents, which is exactly what :class:`mlx_model.MLXBitNet` is once
driven via ``inputs_embeds`` instead of token ids. This adapter exposes
:class:`mlx_model.MLXBitNet` under the interface
:class:`hnet.mlx_model.MLXHNetStage` expects:

- ``__call__(chunk_states, attention_mask=..., chunk_probs=..., prev_spans=...)``
  for compiled training
- ``prefill(chunk_states, chunk_probs=..., prev_spans=...) -> (latents, cache)``
  and ``step(chunk_step, cache, chunk_probs=..., prev_spans=...) -> (latents, cache)``
  for O(1) streaming decode

BitLoom synergies (both strictly causal and streaming-exact):
- **Span-aware chunk conditioning** (``span_conditioning=True``): injects a
  zero-initialized residual MLP over ``(log1p(prev_span), surprise)`` where
  ``prev_span`` is the elapsed bytes since the previous boundary and
  ``surprise = clip(2 * (p_t - 0.5), 0, 1)``.
- **Surprise-gated adaptive looping** (``adaptive_looping=True``): uses the
  router's causal surprise + span features to gate each recurrent Hyperloop
  iteration ``r >= 1`` per chunk, letting predictable chunks attenuate extra
  recurrent updates while sharp semantic boundaries open full loop depth.

Key invariants:
- *Engram is off.* Engram hashes discrete token n-grams; chunk latents have no
  token ids.
- *Chunk-level MTP is off.* Configure byte-level ``mtp_depth`` on
  :class:`hnet.config.TernaryHNetConfig` instead.
- *Dead token embeddings / lm_head are frozen* so they never waste optimizer
  state in ``HNetCMUD``.
- *Trailing static-capacity pad chunks are segment-isolated.* Real chunks get
  segment id ``0`` and trailing pad chunks get segment id ``1``, and
  :func:`main_config_for` defaults ``block_size=1`` so PaTH local attention
  boundaries do not shift with static chunk capacity.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from hnet.config import TernaryHNetConfig
from mlx_model import MLXBitNet, MLXBitNetConfig, MLXInferenceCache

_TORCH_FLOAT32_EPS = 1.1920928955078125e-07

def bitloom_stage_dims(
    d_main: int,
    *,
    num_stages: int = 3,
    max_d0: int = 1024,
) -> tuple[int, ...]:
    """Return power-of-2 H-Net ``stage_dims`` for ``d_main`` with ``<= 2:1`` stage jumps.

    Follows H-Net's monotonic width hierarchy (arXiv:2507.07955) combined with
    BitNet's power-of-2 Hadamard preconditioning requirement in
    :class:`hnet.mlx_blocks.MLXHBitLinear` and empirical ``d_0`` scaling
    ablations (50M–155M T/M/C):

    - Every stage width is an exact power of 2 (Hadamard stays active everywhere).
    - ``d_0 = min(max_d0, max(64, d_main // 2))`` (raised if needed so every
      adjacent boundary has ratio ``<= 2:1``; raw ``_unpad_from_inner`` slicing
      never drops >50% of channels).
    - Examples for ``num_stages=3``:
      ``512 -> (256, 256, 512, 512)``, ``1024 -> (512, 512, 1024, 1024)``,
      ``2048 -> (1024, 1024, 2048, 2048)``, ``4096 -> (1024, 2048, 2048, 4096)``.
    """
    d_main = int(d_main)
    num_stages = int(num_stages)
    max_d0 = int(max_d0)
    if num_stages < 1:
        raise ValueError(f"num_stages must be >= 1, got {num_stages}")
    if d_main < 64 or (d_main & (d_main - 1)) != 0:
        raise ValueError(f"d_main must be a power of 2 >= 64, got {d_main}")
    if max_d0 < 64 or (max_d0 & (max_d0 - 1)) != 0:
        raise ValueError(f"max_d0 must be a power of 2 >= 64, got {max_d0}")

    d0 = min(max_d0, max(64, d_main // 2))
    min_d0 = max(64, d_main >> num_stages)
    if d0 < min_d0:
        d0 = min_d0
    steps = (d_main // d0).bit_length() - 1
    dims = [d0]
    for i in range(1, num_stages):
        k = (i * steps + num_stages // 2) // num_stages
        dims.append(d0 << k)
    dims.append(d_main)
    return tuple(dims)


# Canonical BitLoom H-Net hierarchy presets (default: 3-stage, chosen from
# 24.6 MB multi-domain Text/Math/Code long-horizon A/B: -0.006 bpb equal-bytes,
# -0.048 bpb equal-wall-clock, +25% train speed, -7% memory, +44% streaming B/s
# vs parameter-matched 2-stage; all power-of-2 widths keep Hadamard active on
# every ternary stage projection).
_BITLOOM_STAGE_PRESETS: dict[int, dict] = {
    1: dict(
        stage_dims=bitloom_stage_dims(512, num_stages=1),
        encoder_layers=(4,),
        decoder_layers=(4,),
        target_ratios=(4.5,),
        capacity_factor=1.5,
        capacity_align=16,
    ),
    2: dict(
        stage_dims=bitloom_stage_dims(512, num_stages=2),
        encoder_layers=(2, 1),
        decoder_layers=(2, 1),
        target_ratios=(3.0, 3.0),
        capacity_factor=1.25,
        stage_capacity_factors=(1.25, 1.05),
        capacity_align=8,
    ),
    3: dict(
        stage_dims=bitloom_stage_dims(512, num_stages=3),
        encoder_layers=(3, 1, 1),
        decoder_layers=(1, 1, 1),
        target_ratios=(2.5, 2.5, 2.5),
        capacity_factor=1.2,
        stage_capacity_factors=(1.20, 1.02, 1.02),
        capacity_align=8,
    ),
}


def bitloom_engram_config(d_main: int) -> dict[str, int | None]:
    """Return scale-matched prime Engram table sizing (~25-35% sparse share, 70/30 #1/#2 split).

    Guided by the 6-point iso-parameter/iso-FLOPs Engram allocation ablation
    (56M T/M/C: 5%->35% gained -0.064 bpb and +10% speed, flattening 35%->65%).
    Uses exact primes for polynomial hash uniformity while keeping small unit-test
    models (``d_main < 256``) lightweight.
    """
    d_main = int(d_main)
    if d_main < 256:
        return dict(
            byte_ngram_vocab_size=8191,
            byte_ngram_dim=None,
            core_engram_vocab_size=8191,
            core_engram_head_dim=16,
        )
    if d_main < 512:
        return dict(
            byte_ngram_vocab_size=16381,
            byte_ngram_dim=32,
            core_engram_vocab_size=12289,
            core_engram_head_dim=32,
        )
    if d_main < 1024:
        # 56M class (~10.57M Engram table = ~25-30% sparse; ~21 MB BF16 / 10.6 MB INT8)
        return dict(
            byte_ngram_vocab_size=38543,
            byte_ngram_dim=32,
            core_engram_vocab_size=24781,
            core_engram_head_dim=32,
        )
    if d_main < 2048:
        # 500M-1B class (~100.7M Engram table = ~20-25% sparse; ~201 MB BF16 / 101 MB INT8)
        return dict(
            byte_ngram_vocab_size=262139,
            byte_ngram_dim=48,
            core_engram_vocab_size=131071,
            core_engram_head_dim=48,
        )
    if d_main < 4096:
        # 3B-10B class (~536.9M Engram table; ~1.07 GB BF16 / 537 MB INT8)
        return dict(
            byte_ngram_vocab_size=1048573,
            byte_ngram_dim=64,
            core_engram_vocab_size=524287,
            core_engram_head_dim=64,
        )
    # 10B+ M5 Ultra class (~2.42B Engram table; ~4.8 GB BF16 / 2.4 GB INT8)
    return dict(
        byte_ngram_vocab_size=4194301,
        byte_ngram_dim=64,
        core_engram_vocab_size=2097143,
        core_engram_head_dim=96,
    )


def bitloom_rfmoe_config(d_main: int) -> dict[str, int | float | None]:
    """Return scale-matched RFMoE sizing for ``d_main`` (full-width <2048, 4x Latent-RFMoE >=2048).

    Calibrated on **M1 Max (32 GiB)** from the 4-scale crossover benchmark
    (65M / 318M / 600M / 1.08B):
    - ``d_main < 2048`` (65M–600M): full-width 2-mat ``E=12`` RFMoE wins BPB, speed, and RAM.
    - ``d_main >= 2048`` (1B–10B+): 4x Latent-RFMoE (``l = d_main // 4``, ``E = 40``,
      ``E_dim = d_main // 2``, ``shared = l``, ``r = max(32, l // 16)``, ``d = 0.20``)
      beats full-width ``E=12`` by ``-0.0114 bpb`` with fewer params, ``-320 MB`` less RAM,
      equal training speed, ``+8.6%`` sharper Zipf concentration, and ``3.94x`` smaller cold experts.

    Note: this threshold/ratio rule is M1-specific (M1 compute-to-bandwidth ratio and
    32 GiB RAM); re-benchmark and establish a new scaling rule when training on M5 Ultra.
    """
    d_main = int(d_main)
    if d_main >= 2048:
        latent = d_main // 4
        return dict(
            rfmoe_num_experts=40,
            rfmoe_expert_dim=d_main // 2,
            rfmoe_rank=max(32, latent // 16),
            rfmoe_latent_dim=latent,
            rfmoe_shared_expert_dim=latent,
            rfmoe_density_target=0.20,
        )
    return dict(
        rfmoe_num_experts=12,
        rfmoe_expert_dim=d_main,
        rfmoe_rank=max(32, d_main // 16) if d_main >= 256 else max(16, d_main // 8),
        rfmoe_latent_dim=None,
        rfmoe_shared_expert_dim=0,
        rfmoe_density_target=0.25,
    )


def bitloom_config(*, num_stages: int = 3, d_main: int | None = None, **overrides) -> TernaryHNetConfig:
    """Return a :class:`TernaryHNetConfig` configured with BitLoom's default hierarchy.

    Defaults to a **3-stage** rank-2 MIMO Mamba-3 H-Net (``mixer="mamba3"``,
    ``mamba_mimo_rank=2``, ``mamba_d_state=32``, ``target_ratios=(2.5, 2.5, 2.5)``
    → ~15.6× cumulative compression, ``capacity_factor=1.2`` to avoid cubic
    static padding inflation). Pass ``d_main=512|1024|2048|4096`` to automatically size
    power-of-2 ``stage_dims`` (via :func:`bitloom_stage_dims`),
    ``n_heads_main`` (``head_dim=64``), and prime Engram tables (via
    :func:`bitloom_engram_config`), or pass explicit ``TernaryHNetConfig``
    keyword overrides to customize.
    """
    if num_stages not in _BITLOOM_STAGE_PRESETS:
        raise ValueError(f"num_stages must be one of {sorted(_BITLOOM_STAGE_PRESETS)}, got {num_stages}")
    settings = dict(
        _BITLOOM_STAGE_PRESETS[num_stages],
        mixer="mamba3",
        mamba_mimo_rank=2,
        router_calibrated=True,
        dechunk_offset_conditioning=True,
        byte_ngram_embeddings=True,
        core_engram=True,
        mtp_depth=4,
        mtp_mode="sequential",
    )
    if d_main is not None:
        if "stage_dims" not in overrides:
            settings["stage_dims"] = bitloom_stage_dims(d_main, num_stages=num_stages)
        if "n_heads_main" not in overrides:
            settings["n_heads_main"] = max(int(d_main) // 64, 1)
    resolved_main = int(overrides["stage_dims"][-1]) if "stage_dims" in overrides else int(settings["stage_dims"][-1])
    for k, v in bitloom_engram_config(resolved_main).items():
        if k not in overrides:
            settings[k] = v
    settings.update(overrides)
    return TernaryHNetConfig(**settings)


def main_config_for(
    config: TernaryHNetConfig,
    *,
    num_layers: int | None = None,
    num_heads: int | None = None,
    **overrides,
) -> MLXBitNetConfig:
    """Return an :class:`MLXBitNetConfig` sized to slot into ``config`` as the main network.

    ``vocab_size`` is set to ``config.vocab_size`` but unused: the adapter never
    embeds or unembeds, and H-Net's byte embeddings / output head own the
    vocabulary. ``use_engram`` and ``mtp_depth`` default off because chunk
    latents have no discrete token ids.
    """
    total_layers = config.n_layers_main if num_layers is None else int(num_layers)
    if total_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {total_layers}")
    if total_layers == 1:
        prelude, recurrent, coda = 1, 0, 0
    elif total_layers == 2:
        prelude, recurrent, coda = 1, 0, 1
    else:
        prelude, recurrent, coda = 1, total_layers - 2, 1

    default_intermediate = max(int(round(config.main_dim * config.ffn_multiplier_main)), config.main_dim)
    settings = dict(
        hidden_size=config.main_dim,
        num_attention_heads=num_heads if num_heads is not None else config.n_heads_main,
        intermediate_size=default_intermediate,
        vocab_size=config.vocab_size,
        num_prelude_layers=prelude,
        num_recurrent_layers=recurrent,
        num_coda_layers=coda,
        num_loops=1,
        block_size=1,
        infini_decay=True,
        ffn_subln=True,
        use_engram=False,
        mtp_depth=0,
    )
    settings.update(overrides)
    if settings.get("use_rfmoe"):
        if "rfmoe_norm_scores" not in overrides:
            settings["rfmoe_norm_scores"] = True
        if config.main_dim >= 2048:
            for k, v in bitloom_rfmoe_config(config.main_dim).items():
                if k != "rfmoe_density_target" and k not in overrides:
                    settings[k] = v
    return MLXBitNetConfig(**settings)


class MLXBitNetMainNetwork(nn.Module):
    """Drop-in replacement for :class:`hnet.mlx_model.MLXHNetMainTransformer`.

    Wraps :class:`mlx_model.MLXBitNet` so H-Net's dynamic chunking stages can
    drive it during both compiled training and streaming byte generation,
    optionally enriched with BitLoom's span-aware chunk conditioning and
    surprise-gated adaptive looping.
    """

    accepts_chunk_meta = True

    def __init__(
        self,
        config: TernaryHNetConfig,
        main_config: MLXBitNetConfig | None = None,
        *,
        backbone: MLXBitNet | None = None,
        checkpoint_activations: bool | str = False,
        recurrent_quantized_matmul: bool = False,
        span_conditioning: bool = True,
        adaptive_looping: bool = True,
        loop_skip_threshold: float = 0.0,
        identity_path_gate: bool = True,
        hard_concrete_gate: bool = True,
        gate_temperature: float = 1.0,
        mod_loop_capacity: float | None = None,
        mod_loop_threshold: float = 0.5,
        mod_capacity_align: int = 8,
        hidden_loop_gate: bool = False,
    ) -> None:
        super().__init__()
        if backbone is not None:
            resolved_cfg = backbone.config
            if main_config is not None and main_config != resolved_cfg:
                raise ValueError("pass either backbone or main_config, not mismatched values for both")
            self.main_config = resolved_cfg
        else:
            self.main_config = main_config or main_config_for(config)

        if self.main_config.hidden_size != config.main_dim:
            raise ValueError(
                f"main model width {self.main_config.hidden_size} != H-Net main_dim {config.main_dim}"
            )
        if self.main_config.block_size != 1:
            raise ValueError(
                "MLXBitNetMainNetwork requires block_size=1 so Infini/PaTH partitions stay "
                f"strictly causal and invariant to static chunk capacity (got block_size={self.main_config.block_size})"
            )
        if self.main_config.use_engram:
            raise ValueError(
                "Engram needs token ids and H-Net chunks have none; build the main "
                "config with use_engram=False"
            )
        if self.main_config.mtp_depth:
            raise ValueError(
                "chunk latents have no discrete future-token targets; configure "
                "byte-level mtp_depth on TernaryHNetConfig instead"
            )

        self.checkpoint_activations = checkpoint_activations
        self.span_conditioning = bool(span_conditioning)
        self.adaptive_looping = bool(adaptive_looping)
        if not 0.0 <= float(loop_skip_threshold) <= 1.0:
            raise ValueError(f"loop_skip_threshold must be in [0, 1], got {loop_skip_threshold}")
        self.loop_skip_threshold = float(loop_skip_threshold)
        self.identity_path_gate = bool(identity_path_gate)
        self.hard_concrete_gate = bool(hard_concrete_gate)
        if float(gate_temperature) <= 0.0:
            raise ValueError(f"gate_temperature must be > 0, got {gate_temperature}")
        self.gate_temperature = float(gate_temperature)
        if mod_loop_capacity is not None and not (0.0 < float(mod_loop_capacity) <= 1.0):
            raise ValueError(f"mod_loop_capacity must be in (0, 1], got {mod_loop_capacity}")
        self.mod_loop_capacity = None if mod_loop_capacity is None else float(mod_loop_capacity)
        if not (0.0 < float(mod_loop_threshold) <= 1.0):
            raise ValueError(f"mod_loop_threshold must be in (0, 1], got {mod_loop_threshold}")
        self.mod_loop_threshold = float(mod_loop_threshold)
        self.mod_capacity_align = max(1, int(mod_capacity_align))
        self.hidden_loop_gate = bool(hidden_loop_gate)
        self.last_executed_loops = 0
        self.last_skipped_loops = 0
        self.backbone = (
            backbone
            if backbone is not None
            else MLXBitNet(
                self.main_config,
                recurrent_quantized_matmul=recurrent_quantized_matmul,
            )
        )
        # H-Net owns byte embedding/unembedding; freeze unused token tables so
        # HNetCMUD never allocates optimizer state or runs dead updates for them.
        freeze_keys = ["embedding"]
        if getattr(self.backbone, "lm_head", None) is not None:
            freeze_keys.append("lm_head")
        self.backbone.freeze(keys=freeze_keys, recurse=True)

        if self.span_conditioning:
            self.span_cond_in = nn.Linear(2, 32, bias=True)
            self.span_cond_out = nn.Linear(32, config.main_dim, bias=False)
            self.span_cond_out.weight = mx.zeros((config.main_dim, 32), dtype=mx.float32)
        else:
            self.span_cond_in = None
            self.span_cond_out = None

        extra_loops = (
            max(self.main_config.num_loops - 1, 0)
            if self.main_config.num_recurrent_layers > 0
            else 0
        )
        if self.adaptive_looping and extra_loops > 0:
            self.loop_gate_proj = nn.Linear(2, extra_loops, bias=True)
            # Positive initial slope on surprise (col 1). For standard dense training,
            # positive bias starts extra loops open (~0.82-0.96, unclipped); for MoD-Loop
            # sparse packing, center bias so ~50% of chunks route into extra loops from step 0.
            init_slope = 0.8 if self.hard_concrete_gate else 1.0
            if self.mod_loop_capacity is not None and self.mod_loop_capacity < 0.85:
                init_bias = -0.5 * init_slope
            else:
                init_bias = 1.2 if self.hard_concrete_gate else 1.5
            init_w = mx.concatenate(
                [
                    mx.zeros((extra_loops, 1), dtype=mx.float32),
                    mx.full((extra_loops, 1), init_slope, dtype=mx.float32),
                ],
                axis=1,
            )
            self.loop_gate_proj.weight = init_w
            self.loop_gate_proj.bias = mx.full((extra_loops,), init_bias, dtype=mx.float32)
            if self.hidden_loop_gate:
                self.loop_hidden_gate = nn.Linear(config.main_dim, extra_loops, bias=False)
                self.loop_hidden_gate.weight = mx.zeros((extra_loops, config.main_dim), dtype=mx.float32)
            else:
                self.loop_hidden_gate = None
        else:
            self.loop_gate_proj = None
            self.loop_hidden_gate = None

        self.output_norm = nn.RMSNorm(config.main_dim, eps=_TORCH_FLOAT32_EPS)

    def adapter_config(self) -> dict[str, bool | float | int | None]:
        """Serializable BitLoom adapter settings persisted alongside ``main_config.json``."""
        return {
            "span_conditioning": self.span_conditioning,
            "adaptive_looping": self.adaptive_looping,
            "loop_skip_threshold": self.loop_skip_threshold,
            "identity_path_gate": self.identity_path_gate,
            "hard_concrete_gate": self.hard_concrete_gate,
            "gate_temperature": self.gate_temperature,
            "mod_loop_capacity": self.mod_loop_capacity,
            "mod_loop_threshold": self.mod_loop_threshold,
            "mod_capacity_align": self.mod_capacity_align,
            "hidden_loop_gate": self.hidden_loop_gate,
        }

    def _effective_skip_threshold(self) -> float:
        if self.loop_skip_threshold > 0.0:
            return self.loop_skip_threshold
        if self.mod_loop_capacity is not None:
            return self.mod_loop_threshold
        return 0.0

    @staticmethod
    def _chunk_features(
        chunk_states: mx.array,
        chunk_probs: mx.array | None,
        prev_spans: mx.array | None,
    ) -> mx.array:
        batch_size, num_chunks, _ = chunk_states.shape
        if prev_spans is None:
            f_span = mx.zeros((batch_size, num_chunks), dtype=mx.float32)
        else:
            f_span = mx.log1p(mx.maximum(prev_spans.astype(mx.float32), 0.0)) * 0.25
        if chunk_probs is None:
            f_surprise = mx.ones((batch_size, num_chunks), dtype=mx.float32)
        else:
            f_surprise = mx.clip((chunk_probs.astype(mx.float32) - 0.5) * 2.0, 0.0, 1.0)
        return mx.stack([f_span, f_surprise], axis=-1)

    def _compute_loop_gate(
        self,
        feat: mx.array,
        *,
        mask: mx.array | None,
        active_loops: int,
        loop0_hidden: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        assert self.loop_gate_proj is not None
        g_dtype = self.loop_gate_proj.weight.dtype
        logits = self.loop_gate_proj(feat.astype(g_dtype)).astype(mx.float32)
        if self.loop_hidden_gate is not None and loop0_hidden is not None:
            h_dtype = self.loop_hidden_gate.weight.dtype
            logits = logits + self.loop_hidden_gate(loop0_hidden.astype(h_dtype)).astype(mx.float32)
        scaled = logits / self.gate_temperature
        # Smooth unclipped sigmoid surrogate preserves recovery gradients for balancing
        # losses even when hard-concrete execution gates saturate at exact 0.0 or 1.0.
        soft_act = mx.sigmoid(scaled)
        if self.hard_concrete_gate:
            # Stretched hard-sigmoid: hits exact 0.0 (below -2.4) and exact 1.0 (above +2.4)
            # while staying smooth and differentiable in between.
            activated = mx.clip(soft_act * 1.2 - 0.1, 0.0, 1.0)
        else:
            activated = soft_act
        extra_needed = active_loops - 1
        if activated.shape[-1] >= extra_needed:
            raw_rest = activated[..., :extra_needed]
            raw_soft = soft_act[..., :extra_needed]
        else:
            pad_cols = extra_needed - activated.shape[-1]
            ones_pad = mx.ones((*activated.shape[:-1], pad_cols), dtype=mx.float32)
            raw_rest = mx.concatenate([activated, ones_pad], axis=-1)
            raw_soft = mx.concatenate([soft_act, ones_pad], axis=-1)
        # Enforce monotonic survival across extra loops: g_r = g_{r-1} * raw_r
        # so exiting at loop r guarantees exact 0.0 on all deeper loops > r.
        if extra_needed > 1:
            cols = [raw_rest[..., 0:1]]
            soft_cols = [raw_soft[..., 0:1]]
            for idx in range(1, extra_needed):
                cols.append(cols[-1] * raw_rest[..., idx : idx + 1])
                soft_cols.append(soft_cols[-1] * raw_soft[..., idx : idx + 1])
            gate_rest = mx.concatenate(cols, axis=-1)
            soft_rest = mx.concatenate(soft_cols, axis=-1)
        else:
            gate_rest = raw_rest
            soft_rest = raw_soft
        if mask is not None:
            valid = mask.astype(mx.float32)
            denom = mx.maximum(mx.sum(valid) * float(gate_rest.shape[-1]), mx.array(1.0, dtype=mx.float32))
            loop_gate_mean = mx.sum(gate_rest * valid[..., None]) / denom
            gate_rest = mx.where(mask[..., None], gate_rest, 0.0)
            soft_rest = mx.where(mask[..., None], soft_rest, 0.0)
        else:
            loop_gate_mean = mx.mean(gate_rest)
        ones_first = mx.ones((feat.shape[0], feat.shape[1], 1), dtype=mx.float32)
        loop_gate = mx.concatenate([ones_first, gate_rest], axis=-1)
        soft_loop_gate = mx.concatenate([ones_first, soft_rest], axis=-1)
        return loop_gate, loop_gate_mean, soft_loop_gate

    def _apply_synergies(
        self,
        chunk_states: mx.array,
        *,
        chunk_probs: mx.array | None,
        prev_spans: mx.array | None,
        mask: mx.array | None,
        num_loops: int | None,
    ) -> tuple[mx.array, mx.array | None, mx.array | None]:
        active_loops = self.main_config.num_loops if num_loops is None else int(num_loops)
        need_features = (
            self.span_cond_in is not None
            or (self.loop_gate_proj is not None and active_loops > 1)
        )
        if not need_features:
            return chunk_states, None, None

        feat = self._chunk_features(chunk_states, chunk_probs, prev_spans)
        conditioned = chunk_states
        if self.span_cond_in is not None and self.span_cond_out is not None:
            w_dtype = self.span_cond_in.weight.dtype
            cond_delta = self.span_cond_out(nn.silu(self.span_cond_in(feat.astype(w_dtype))))
            cond_delta = cond_delta.astype(chunk_states.dtype)
            if mask is not None:
                cond_delta = mx.where(mask[..., None], cond_delta, 0.0)
            conditioned = chunk_states + cond_delta

        loop_gate = None
        loop_gate_mean = None
        if self.loop_gate_proj is not None and active_loops > 1:
            loop_gate, loop_gate_mean, _ = self._compute_loop_gate(
                feat, mask=mask, active_loops=active_loops, loop0_hidden=None
            )

        return conditioned, loop_gate, loop_gate_mean

    def _prepare_synergies(
        self,
        chunk_states: mx.array,
        *,
        chunk_probs: mx.array | None,
        prev_spans: mx.array | None,
        mask: mx.array | None,
        num_loops: int | None,
    ):
        active_loops = self.main_config.num_loops if num_loops is None else int(num_loops)
        need_features = (
            self.span_cond_in is not None
            or (self.loop_gate_proj is not None and active_loops > 1)
        )
        if not need_features:
            return chunk_states, None, None, None, [None]

        feat = self._chunk_features(chunk_states, chunk_probs, prev_spans)
        conditioned = chunk_states
        if self.span_cond_in is not None and self.span_cond_out is not None:
            w_dtype = self.span_cond_in.weight.dtype
            cond_delta = self.span_cond_out(nn.silu(self.span_cond_in(feat.astype(w_dtype))))
            cond_delta = cond_delta.astype(chunk_states.dtype)
            if mask is not None:
                cond_delta = mx.where(mask[..., None], cond_delta, 0.0)
            conditioned = chunk_states + cond_delta

        captured_mean: list[mx.array | None] = [None]
        if self.loop_gate_proj is not None and active_loops > 1:
            if self.loop_hidden_gate is not None:
                def _gate_fn(h0: mx.array) -> tuple[mx.array, mx.array]:
                    gate, mean_val, soft_gate = self._compute_loop_gate(
                        feat, mask=mask, active_loops=active_loops, loop0_hidden=h0
                    )
                    captured_mean[0] = mean_val
                    return gate, soft_gate

                return conditioned, None, None, _gate_fn, captured_mean
            loop_gate, loop_gate_mean, soft_gate = self._compute_loop_gate(
                feat, mask=mask, active_loops=active_loops, loop0_hidden=None
            )
            captured_mean[0] = loop_gate_mean
            return conditioned, loop_gate, soft_gate, None, captured_mean
        return conditioned, None, None, None, captured_mean

    def __call__(
        self,
        chunk_states: mx.array,
        *,
        attention_mask: mx.array | None = None,
        chunk_probs: mx.array | None = None,
        prev_spans: mx.array | None = None,
        num_loops: int | None = None,
        use_static_capacity: bool = True,
        return_aux: bool = False,
        return_mod_aux: bool = False,
    ):
        segment_ids = None
        mask = None
        if attention_mask is not None:
            mask = attention_mask.astype(mx.bool_)
            # Isolate trailing static-capacity pad chunks in segment 1 so they
            # never leak into real chunks (segment 0) via PaTH conv or attention.
            segment_ids = mx.where(
                mask,
                mx.zeros(mask.shape, dtype=mx.int32),
                mx.ones(mask.shape, dtype=mx.int32),
            )
        conditioned, loop_gate, soft_gate, loop_gate_fn, captured_mean = self._prepare_synergies(
            chunk_states,
            chunk_probs=chunk_probs,
            prev_spans=prev_spans,
            mask=mask,
            num_loops=num_loops,
        )
        mod_aux: dict[str, mx.array] = {}
        hidden = self.backbone.hidden_states(
            inputs_embeds=conditioned,
            segment_ids=segment_ids,
            num_loops=num_loops,
            checkpoint_activations=self.checkpoint_activations,
            loop_gate=loop_gate,
            loop_gate_fn=loop_gate_fn,
            identity_path_gate=self.identity_path_gate,
            mod_loop_capacity=self.mod_loop_capacity,
            mod_loop_threshold=self.mod_loop_threshold,
            mod_static_capacity=use_static_capacity,
            mod_capacity_align=self.mod_capacity_align,
            mod_valid_mask=mask,
            mod_single_doc=True,
            mod_soft_gate=soft_gate,
            mod_aux_out=mod_aux if self.mod_loop_capacity is not None else None,
        )
        out = self.output_norm(hidden)
        if mask is not None:
            out = mx.where(mask[..., None], out, 0.0)
        loop_gate_mean = captured_mean[0]
        if return_mod_aux:
            return (
                out,
                loop_gate_mean,
                mod_aux.get("ratio_loss"),
                mod_aux.get("overflow_fraction"),
            )
        if return_aux:
            return out, loop_gate_mean
        return out

    def prefill(
        self,
        chunk_states: mx.array,
        *,
        chunk_probs: mx.array | None = None,
        prev_spans: mx.array | None = None,
        num_loops: int | None = None,
    ) -> tuple[mx.array, MLXInferenceCache]:
        conditioned, loop_gate, _, loop_gate_fn, _ = self._prepare_synergies(
            chunk_states,
            chunk_probs=chunk_probs,
            prev_spans=prev_spans,
            mask=None,
            num_loops=num_loops,
        )
        thresh = self._effective_skip_threshold()
        active_loops = self.main_config.num_loops if num_loops is None else int(num_loops)
        if (
            thresh > 0.0
            and chunk_states.shape[0] != 1
            and active_loops > 1
            and self.main_config.num_recurrent_layers > 0
            and (loop_gate is not None or loop_gate_fn is not None)
        ):
            raise ValueError(
                f"hard loop skipping (threshold={thresh}) only supports batch_size=1, "
                f"got batch_size={chunk_states.shape[0]}"
            )
        cache = self.backbone.new_inference_cache(batch_size=chunk_states.shape[0], num_loops=num_loops)
        hidden = self.backbone.prefill(
            None,
            cache,
            inputs_embeds=conditioned,
            loop_gate=loop_gate,
            loop_gate_fn=loop_gate_fn,
            loop_skip_threshold=thresh,
            identity_path_gate=self.identity_path_gate,
        )
        return self.output_norm(hidden), cache

    def step(
        self,
        chunk_step: mx.array,
        cache: MLXInferenceCache,
        *,
        chunk_probs: mx.array | None = None,
        prev_spans: mx.array | None = None,
    ) -> tuple[mx.array, MLXInferenceCache]:
        conditioned, loop_gate, _, loop_gate_fn, _ = self._prepare_synergies(
            chunk_step,
            chunk_probs=chunk_probs,
            prev_spans=prev_spans,
            mask=None,
            num_loops=cache.num_loops,
        )
        thresh = self._effective_skip_threshold()
        exec_loops: int | None = None
        total_loops = cache.num_loops if self.main_config.num_recurrent_layers > 0 else 0
        if (
            thresh > 0.0
            and chunk_step.shape[0] != 1
            and total_loops > 1
            and (loop_gate is not None or loop_gate_fn is not None)
        ):
            raise ValueError(
                f"hard loop skipping (threshold={thresh}) only supports batch_size=1, "
                f"got batch_size={chunk_step.shape[0]}"
            )
        if loop_gate_fn is None and thresh > 0.0 and loop_gate is not None and total_loops > 1:
            mx.eval(loop_gate)
            gates = loop_gate[0, 0].tolist()
            run_loops = 1
            while run_loops < total_loops and float(gates[run_loops]) >= thresh:
                run_loops += 1
            exec_loops = run_loops
        hidden = self.backbone.inference_step(
            None,
            cache,
            inputs_embeds=conditioned,
            loop_gate=loop_gate,
            loop_gate_fn=loop_gate_fn,
            exec_loops=exec_loops,
            loop_skip_threshold=thresh if loop_gate_fn is not None else 0.0,
            identity_path_gate=self.identity_path_gate,
        )
        if total_loops > 0:
            exec_n = getattr(self.backbone, "_last_step_executed_loops", total_loops)
            skip_n = getattr(self.backbone, "_last_step_skipped_loops", 0)
            self.last_executed_loops += int(exec_n)
            self.last_skipped_loops += int(skip_n)
        return self.output_norm(hidden), cache

    def pin_inference_weights(self, *, prefer_packed: bool | None = None) -> None:
        if hasattr(self.backbone, "pin_inference_weights"):
            if prefer_packed is None:
                self.backbone.pin_inference_weights()
            else:
                if prefer_packed and hasattr(self.backbone, "recurrent_quantized_matmul"):
                    if not hasattr(self, "_saved_rqm"):
                        self._saved_rqm = self.backbone.recurrent_quantized_matmul
                    self.backbone.recurrent_quantized_matmul = True
                self.backbone.pin_inference_weights(prefer_packed=prefer_packed)

    def clear_pinned_inference_weights(self) -> None:
        if hasattr(self, "_saved_rqm") and hasattr(self.backbone, "recurrent_quantized_matmul"):
            self.backbone.recurrent_quantized_matmul = self._saved_rqm
            delattr(self, "_saved_rqm")
        if hasattr(self.backbone, "clear_pinned_inference_weights"):
            self.backbone.clear_pinned_inference_weights()
        else:
            def _clear(_, module):
                if hasattr(module, "clear_pinned_inference_weight"):
                    module.clear_pinned_inference_weight()

            self.backbone.apply_to_modules(_clear)

    def enable_compiled_decode(self) -> bool:
        if hasattr(self.backbone, "enable_compiled_inference"):
            return bool(self.backbone.enable_compiled_inference())
        return False

    def disable_compiled_decode(self) -> None:
        if hasattr(self.backbone, "disable_compiled_inference"):
            self.backbone.disable_compiled_inference()


_UNSET = object()


def build_bitloom(
    hnet_config: TernaryHNetConfig | None = None,
    main_config: MLXBitNetConfig | None = None,
    *,
    num_stages: int = 3,
    backbone: MLXBitNet | None = None,
    checkpoint_activations: bool | str = False,
    checkpoint_stages: bool | str = False,
    recurrent_quantized_matmul: bool = False,
    span_conditioning: bool = True,
    adaptive_looping: bool = True,
    loop_skip_threshold: float = 0.0,
    identity_path_gate: bool = True,
    hard_concrete_gate: bool = True,
    gate_temperature: float = 1.0,
    mod_loop_capacity: float | None | object = _UNSET,
    mod_loop_threshold: float = 0.5,
    mod_capacity_align: int = 8,
    hidden_loop_gate: bool | object = _UNSET,
):
    """Build a BitLoom model: H-Net dynamic chunking wrapping looped :class:`MLXBitNet`.

    When ``hnet_config`` is omitted, builds BitLoom's default **3-stage** H-Net
    (:func:`bitloom_config`, ``target_ratios=(2.5, 2.5, 2.5)``, ``capacity_factor=1.2``).
    When ``main_config`` and ``backbone`` are also omitted with no explicit
    ``hnet_config``, defaults to a 4-loop MoD-Loop core (``num_loops=4``,
    ``mod_loop_capacity=0.5``, ``hidden_loop_gate=True`` unless explicitly overridden).
    """
    from hnet.mlx_model import MLXTernaryHNetModel

    using_default_hnet = hnet_config is None
    resolved_hnet = bitloom_config(num_stages=num_stages) if using_default_hnet else hnet_config
    resolved_main = main_config
    use_default_mod = using_default_hnet and resolved_main is None and backbone is None
    if use_default_mod:
        resolved_main = main_config_for(resolved_hnet, num_loops=4)

    resolved_mod_cap = (
        (0.5 if use_default_mod else None)
        if mod_loop_capacity is _UNSET
        else mod_loop_capacity
    )
    resolved_hidden_gate = (
        bool(use_default_mod and resolved_mod_cap is not None)
        if hidden_loop_gate is _UNSET
        else bool(hidden_loop_gate)
    )

    main_network = MLXBitNetMainNetwork(
        resolved_hnet,
        resolved_main,
        backbone=backbone,
        checkpoint_activations=checkpoint_activations,
        recurrent_quantized_matmul=recurrent_quantized_matmul,
        span_conditioning=span_conditioning,
        adaptive_looping=adaptive_looping,
        loop_skip_threshold=loop_skip_threshold,
        identity_path_gate=identity_path_gate,
        hard_concrete_gate=hard_concrete_gate,
        gate_temperature=gate_temperature,
        mod_loop_capacity=resolved_mod_cap,
        mod_loop_threshold=mod_loop_threshold,
        mod_capacity_align=mod_capacity_align,
        hidden_loop_gate=resolved_hidden_gate,
    )
    return MLXTernaryHNetModel(
        resolved_hnet,
        main_network=main_network,
        checkpoint_stages=checkpoint_stages,
    )


def append_bitloom_rfmoe_experts(
    model,
    *,
    count: int = 1,
    bias: float = 1e-6,
    freeze_existing: bool = True,
):
    """Append ``count`` self-gating experts per RFMoE layer on a BitLoom model.

    When ``freeze_existing=True``, freezes the entire base model (byte embeddings,
    n-grams, core Engram, H-Net stages, attention, norms, and all existing experts)
    and unfreezes only the newly appended experts so old weights and biases stay
    untouched while new experts train on a new domain.

    Training recipe (verified in Phase 4): train appended experts with **~15%
    negative-domain replay** (85% new domain / 15% base domains, base 100% frozen)
    plus diversity regularization, then raise appended biases into the cold tier
    (``Δb ≈ 6–11``). *Why:* without a central softmax router, each appended expert
    gates itself independently via ``ReLU(||a_gate(x)|| - b_i)``; on 100% new-domain
    batches ``a_gate`` receives zero gradient on old inputs and grows generically
    large (firing on everything and hurting old domains). Replay tokens already fit
    well by the frozen base experts supply contrastive CE gradients that actively
    suppress ``||a_gate(x_old)||`` while new-domain CE boosts ``||a_gate(x_new)||``,
    yielding 15× less raw forgetting and 4.36×–14.9× niche selectivity at zero drift.

    Gate-type guidance (verified in ``benchmarks/ab_rfmoe_engram.py``):
    - **General pretrained RFMoE experts:** unsigned L2-norm ``ReLU(||A·norm(h)|| - b)``
      captures multi-directional subspaces and pairs cleanly with Zipf bias control.
    - **Cold-appended domain experts & private Engram adapters:** prefer a **contextual
      signed hyperplane threshold gate ``ReLU(w·norm(h) - b)``** (with ``b > 0`` during
      15%-replay training, reading multi-byte contextual hidden states such as
      post-Stage-0 decoder or inner core — never uncontextualized ``embed_bytes`` and
      never ``sigmoid``, which never zeroes out and leaks permanent old-domain drift).
      A signed hyperplane pushes old-domain replay strictly negative (exact ``0.0``
      via ReLU during training) rather than forcing ``A`` orthogonal to all old
      domains, achieving ~10× selectivity and exact ``0.0000`` shutoff at higher ``Δb``.
    """
    inner = getattr(model, "inner_main_network", None)
    if inner is None or not hasattr(inner, "backbone"):
        raise ValueError("append_bitloom_rfmoe_experts expects a BitLoom model with MLXBitNetMainNetwork")
    if hasattr(model, "disable_compiled_decode") and getattr(model, "_compiled_decode", False):
        model.disable_compiled_decode()
    if hasattr(model, "clear_pinned_inference_weights"):
        model.clear_pinned_inference_weights()
    if freeze_existing:
        model.freeze(recurse=True)
    added = inner.backbone.add_rfmoe_experts(
        count=count,
        bias=bias,
        freeze_existing=freeze_existing,
    )
    if inner.main_config is not inner.backbone.config:
        object.__setattr__(
            inner.main_config, "rfmoe_num_experts", int(inner.backbone.config.rfmoe_num_experts)
        )
    return added


def append_bitloom_cold_engram(
    model,
    *,
    sizes: tuple[int, ...] = (3, 4, 5, 6),
    vocab_size: int = 4096,
    head_dim: int = 16,
    init_bias: float = 0.25,
    name: str = "",
    freeze_existing: bool = True,
    freeze_bias: bool = True,
):
    """Append a post-Stage-0 decoder cold Engram adapter with a signed hyperplane gate.

    See ``adding_experts.md`` for the verified Phase-4 recipe:
    - Zero-initialized ``val_proj`` guarantees exact ``0.0`` output change at step 0.
    - When ``freeze_existing=True``, freezes the entire base model (including any
      previously attached cold Engrams) and unfreezes only the newly appended
      adapter (keeping ``bias`` frozen when ``freeze_bias=True``).
    - Train on ~85% target domain + ~15% base-domain negative replay, then call
      :func:`shift_bitloom_cold_engram_bias` at deployment to trade target gain
      vs. exact zero-drift shutoff.
    """
    from hnet.mlx_layers import MLXColdByteEngramAdapter

    if not hasattr(model, "attach_cold_engram"):
        raise ValueError("append_bitloom_cold_engram expects an MLXTernaryHNetModel")
    if hasattr(model, "disable_compiled_decode") and getattr(model, "_compiled_decode", False):
        model.disable_compiled_decode()
    if hasattr(model, "clear_pinned_inference_weights"):
        model.clear_pinned_inference_weights()

    target_dtype = model.output_head.weight.dtype
    adapter = MLXColdByteEngramAdapter(
        model.config.byte_dim,
        sizes=sizes,
        vocab_size=vocab_size,
        head_dim=head_dim,
        init_bias=init_bias,
        name=name,
        freeze_bias=freeze_bias,
    )
    adapter.set_dtype(target_dtype)
    adapter.ensure_fp32_state()

    if freeze_existing:
        model.freeze(recurse=True)
    model.attach_cold_engram(adapter)
    if freeze_existing:
        adapter.unfreeze(recurse=True)
    if freeze_bias:
        adapter.freeze(keys=["bias"], recurse=False)
    mx.eval(adapter.parameters())
    return adapter


def shift_bitloom_cold_engram_bias(
    model,
    delta: float,
    *,
    index: int | None = -1,
) -> list[float]:
    """Shift the signed-hyperplane gate threshold ``b <- b + delta`` on cold Engram(s).

    ``index=-1`` (default) shifts the most recently appended adapter; ``index=None``
    shifts all attached cold Engrams. Returns the updated FP32 bias values.
    """
    adapters = getattr(model, "cold_engrams", None)
    if not adapters:
        raise ValueError("Model has no attached cold_engrams")
    targets = list(adapters) if index is None else [adapters[index]]
    updated = [a.shift_bias(delta) for a in targets]
    if hasattr(model, "_invalidate_compiled_decode"):
        model._invalidate_compiled_decode()
    return updated


# Alias kept for backwards compatibility with existing callers/tests.
build_hnet_bitnet = build_bitloom
