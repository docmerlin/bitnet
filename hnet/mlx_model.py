"""MLX recursive multi-stage ternary H-Net model.

Implements the end-to-end hierarchical U-Net architecture from:
  "Dynamic Chunking for End-to-End Hierarchical Sequence Modeling"
  (Hwang, Wang, Gu — arXiv:2507.07955).

Each :class:`MLXHNetStage` runs:
  1. Isotropic causal Encoder (SISO Mamba-3 SSD or local-window Transformer)
  2. Cosine-similarity RoutingModule (predicts boundary prob p_t and mask b_t)
  3. ChunkLayer (downsamples selected boundary tokens; static-capacity for mx.compile)
  4. Dimension padding (``pad_dimension``) + Main Network (recursive inner stage or
     Global Ternary Transformer) + slice back
  5. DeChunkLayer (O(log M) parallel EMA smoother + causal plug-back)
  6. Confidence-weighted STE residual: ``residual_proj(enc) + dechunk * ste(P_t)``
  7. Isotropic causal Decoder
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math

import mlx.core as mx
import mlx.nn as nn

from blt.mlx_layers import MLXHBitLinear, MLXTransformerBlock
from blt.mlx_model import MLXBLTMTPTransform
from hnet.config import TernaryHNetConfig
from hnet.mlx_layers import (
    MLXByteNgramEmbedding,
    MLXChunkLayer,
    MLXColdByteEngramAdapter,
    MLXCoreByteEngram,
    MLXDeChunkLayer,
    MLXMamba3State,
    MLXRoutingModule,
    MLXTernaryMamba3Block,
    _safe_cumsum,
    mlx_ratio_loss,
    mlx_ste_ones,
)

_TORCH_FLOAT32_EPS = 1.1920928955078125e-07


@dataclass
class MLXStageMetrics:
    """Per-stage dynamic chunking diagnostics from a forward pass."""

    stage_idx: int
    ratio_loss: mx.array
    boundary_fraction: mx.array   # F = mean(b_t)
    mean_prob: mx.array           # G = mean(p_t)
    compression_ratio: mx.array   # 1 / max(F, 1e-6)
    boundary_mask: mx.array       # [B, L_s] bool
    boundary_prob: mx.array       # [B, L_s] float32
    overflow_fraction: mx.array   # fraction of boundaries dropped by static cap
    max_boundary_count: mx.array  # peak requested boundaries across batch


@dataclass
class MLXTernaryHNetOutput:
    logits: mx.array
    total_ratio_loss: mx.array
    stage_metrics: list[MLXStageMetrics]
    decoder_hidden: mx.array
    loop_gate_mean: mx.array | None = None
    mod_ratio_loss: mx.array | None = None
    mod_overflow_fraction: mx.array | None = None


@dataclass
class MLXMainCache:
    """KV cache + current sequence offset for :class:`MLXHNetMainTransformer`."""

    kv_caches: list[tuple[mx.array, mx.array]]
    offset: int


@dataclass
class MLXStageCache:
    """Recursive streaming state for one :class:`MLXHNetStage`."""

    enc_states: list[MLXMamba3State | tuple[mx.array, mx.array]]
    dec_states: list[MLXMamba3State | tuple[mx.array, mx.array]]
    prev_q: mx.array | None          # [B, 1, D_s] normalized last router query
    ema_state: mx.array | None       # [B, 1, D_s] last smoothed chunk output
    main_cache: MLXStageCache | MLXMainCache
    offset: int
    last_boundary_offset: int = 0
    byte_history: mx.array | None = None
    core_engram_sum: mx.array | None = None
    core_engram_cnt: int = 0
    core_engram_conv: mx.array | None = None


class _MLXIsotropicStack(nn.Module):
    """Stack of isotropic causal blocks (Mamba-2 SSD or local-window Transformer)."""

    def __init__(
        self,
        dim: int,
        num_layers: int,
        *,
        num_heads: int,
        config: TernaryHNetConfig,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.mixer = config.mixer
        if config.mixer == "mamba3":
            self.blocks = [MLXTernaryMamba3Block(dim, config=config) for _ in range(num_layers)]
        else:
            self.blocks = [
                MLXTransformerBlock(
                    dim,
                    num_heads,
                    config=config,
                    ffn_multiplier=config.ffn_multiplier_stage,
                    local_window=config.local_window,
                    causal=True,
                )
                for _ in range(num_layers)
            ]

    def __call__(self, x: mx.array, *, attention_mask: mx.array | None = None) -> mx.array:
        hidden = x
        for block in self.blocks:
            hidden = block(hidden, attention_mask=attention_mask)
        return hidden

    def prefill(self, x: mx.array) -> tuple[mx.array, list]:
        hidden = x
        states: list = []
        for block in self.blocks:
            hidden, state = block.prefill(hidden)
            states.append(state)
        return hidden, states

    def step(self, x_step: mx.array, states: list, *, offset: int) -> tuple[mx.array, list]:
        hidden = x_step
        next_states: list = []
        for block, state in zip(self.blocks, states):
            if self.mixer == "mamba3":
                hidden, next_state = block.step(hidden, state)
            else:
                hidden, next_state = block.extend(hidden, state, offset=offset)
            next_states.append(next_state)
        return hidden, next_states

    def extend_with_snapshots(
        self,
        x_chunk: mx.array,
        states: list,
        *,
        offset: int,
    ) -> tuple[mx.array, list[list]]:
        """Extend stack by ``S`` steps and return per-position state snapshots."""
        steps = x_chunk.shape[1]
        if self.mixer == "mamba3":
            hidden = x_chunk
            per_layer_snaps: list[list] = []
            for block, state in zip(self.blocks, states):
                hidden, layer_snaps = block.extend_with_snapshots(hidden, state)
                per_layer_snaps.append(layer_snaps)
            snaps = [
                [per_layer_snaps[layer_i][t] for layer_i in range(len(self.blocks))]
                for t in range(steps)
            ]
            return hidden, snaps

        cur_states = states
        outs: list[mx.array] = []
        snaps_xfmr: list[list] = []
        for t in range(steps):
            h_t, cur_states = self.step(x_chunk[:, t : t + 1], cur_states, offset=offset + t)
            outs.append(h_t)
            snaps_xfmr.append(cur_states)
        return mx.concatenate(outs, axis=1), snaps_xfmr


def _clone_main_cache(cache):
    """Clone an inner main_network cache so speculative rollbacks stay exact."""
    if isinstance(cache, MLXStageCache):
        return replace(
            cache,
            enc_states=list(cache.enc_states),
            dec_states=list(cache.dec_states),
            main_cache=_clone_main_cache(cache.main_cache),
        )
    if isinstance(cache, MLXMainCache):
        return MLXMainCache(kv_caches=list(cache.kv_caches), offset=cache.offset)
    if hasattr(cache, "clone"):
        return cache.clone()
    return cache


class MLXHNetMainTransformer(nn.Module):
    """Innermost global ternary transformer operating on compressed chunks."""

    def __init__(self, config: TernaryHNetConfig) -> None:
        super().__init__()
        dim = config.main_dim
        self.blocks = [
            MLXTransformerBlock(
                dim,
                config.n_heads_main,
                config=config,
                ffn_multiplier=config.ffn_multiplier_main,
                local_window=None,
                causal=True,
            )
            for _ in range(config.n_layers_main)
        ]
        self.output_norm = nn.RMSNorm(dim, eps=_TORCH_FLOAT32_EPS)

    def __call__(
        self,
        chunk_states: mx.array,
        *,
        attention_mask: mx.array | None = None,
        use_static_capacity: bool = True,
    ) -> tuple[mx.array, list[MLXStageMetrics]]:
        hidden = chunk_states
        for block in self.blocks:
            hidden = block(hidden, attention_mask=attention_mask)
        hidden = self.output_norm(hidden)
        if attention_mask is not None:
            hidden = mx.where(attention_mask.astype(mx.bool_)[..., None], hidden, 0.0)
        return hidden, []

    def prefill(self, chunk_states: mx.array) -> tuple[mx.array, MLXMainCache]:
        hidden = chunk_states
        caches: list[tuple[mx.array, mx.array]] = []
        for block in self.blocks:
            hidden, cache = block.prefill(hidden)
            caches.append(cache)
        return self.output_norm(hidden), MLXMainCache(kv_caches=caches, offset=chunk_states.shape[1])

    def step(self, chunk_step: mx.array, cache: MLXMainCache) -> tuple[mx.array, MLXMainCache]:
        hidden = chunk_step
        next_caches: list[tuple[mx.array, mx.array]] = []
        for block, kv in zip(self.blocks, cache.kv_caches):
            hidden, next_kv = block.extend(hidden, kv, offset=cache.offset)
            next_caches.append(next_kv)
        return self.output_norm(hidden), MLXMainCache(
            kv_caches=next_caches,
            offset=cache.offset + chunk_step.shape[1],
        )


class MLXHNetStage(nn.Module):
    """One recursive H-Net dynamic chunking stage (arXiv:2507.07955 Fig. 2)."""

    def __init__(
        self,
        config: TernaryHNetConfig,
        *,
        stage_idx: int = 0,
        main_network: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.stage_idx = stage_idx
        self.dim = config.stage_dims[stage_idx]
        self.inner_dim = config.stage_dims[stage_idx + 1]
        self.target_ratio = config.target_ratios[stage_idx]

        num_heads = config.stage_heads[stage_idx]
        self.encoder = _MLXIsotropicStack(
            self.dim,
            config.encoder_layers[stage_idx],
            num_heads=num_heads,
            config=config,
        )
        self.router = MLXRoutingModule(
            self.dim,
            eps=config.router_eps,
            calibrated=config.router_calibrated,
        )
        self.chunker = MLXChunkLayer()
        self.dechunker = MLXDeChunkLayer(
            self.dim,
            offset_conditioning=config.dechunk_offset_conditioning,
            max_offset=config.dechunk_max_offset,
        )

        # Zero-initialized residual projection (matching goombalab/hnet).
        self.residual_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.residual_proj.weight = mx.zeros((self.dim, self.dim), dtype=mx.float32)

        # Learned dimension padding vector when inner_dim > dim (zero matmul overhead).
        if self.inner_dim > self.dim:
            self.pad_dimension = mx.zeros((self.inner_dim - self.dim,), dtype=mx.float32)
        else:
            self.pad_dimension = None

        if stage_idx + 1 < config.num_stages:
            self.main_network = MLXHNetStage(
                config,
                stage_idx=stage_idx + 1,
                main_network=main_network,
            )
        else:
            self.main_network = (
                main_network if main_network is not None else MLXHNetMainTransformer(config)
            )

        self.decoder = _MLXIsotropicStack(
            self.dim,
            config.decoder_layers[stage_idx],
            num_heads=num_heads,
            config=config,
        )
        self._compiled_decode = False
        self._compiled_enc_route = None
        self._compiled_dec = None

    @property
    def _mamba_state_arity(self) -> int:
        return 4

    def _flatten_mamba_states(self, states: list[MLXMamba3State]) -> list[mx.array]:
        flat: list[mx.array] = []
        for st in states:
            flat.extend((st.ssm_state, st.prev_x, st.prev_b, st.phase))
        return flat

    def _unflatten_mamba_states(self, flat: list[mx.array]) -> list[MLXMamba3State]:
        return [
            MLXMamba3State(
                ssm_state=flat[4 * i],
                prev_x=flat[4 * i + 1],
                prev_b=flat[4 * i + 2],
                phase=flat[4 * i + 3],
            )
            for i in range(len(flat) // 4)
        ]

    def enable_compiled_decode(self) -> None:
        self._compiled_decode = self.encoder.mixer == "mamba3"
        self._compiled_enc_route = None
        self._compiled_dec = None
        if isinstance(self.main_network, MLXHNetStage):
            self.main_network.enable_compiled_decode()
        elif hasattr(self.main_network, "enable_compiled_decode"):
            self.main_network.enable_compiled_decode()

    def disable_compiled_decode(self) -> None:
        self._compiled_decode = False
        self._invalidate_compiled_decode()
        if isinstance(self.main_network, MLXHNetStage):
            self.main_network.disable_compiled_decode()
        elif hasattr(self.main_network, "disable_compiled_decode"):
            self.main_network.disable_compiled_decode()

    def _invalidate_compiled_decode(self) -> None:
        self._compiled_enc_route = None
        self._compiled_dec = None
        if isinstance(self.main_network, MLXHNetStage):
            self.main_network._invalidate_compiled_decode()

    def _get_compiled_enc_route(self):
        if self._compiled_enc_route is None:
            def _enc_route(hidden_step: mx.array, prev_q: mx.array, *flat_enc: mx.array):
                enc_states = self._unflatten_mamba_states(list(flat_enc))
                enc, next_enc_states = self.encoder.step(hidden_step, enc_states, offset=0)
                p, b, _, next_q = self.router.step(enc, prev_q)
                return (enc, p, b, next_q, *self._flatten_mamba_states(next_enc_states))

            self._compiled_enc_route = mx.compile(_enc_route)
        return self._compiled_enc_route

    def _get_compiled_dec(self):
        if self._compiled_dec is None:
            def _dec(enc: mx.array, ema_f32: mx.array, rel_offset: mx.array, *flat_dec: mx.array):
                dec_states = self._unflatten_mamba_states(list(flat_dec))
                residual = self.residual_proj(enc.astype(self.residual_proj.weight.dtype)).astype(enc.dtype)
                dechunk_in = self.dechunker.apply_offset(ema_f32.astype(enc.dtype), rel_offset)
                dec_in = residual + dechunk_in
                dec_out, next_dec_states = self.decoder.step(dec_in, dec_states, offset=0)
                return (dec_out, *self._flatten_mamba_states(next_dec_states))

            self._compiled_dec = mx.compile(_dec)
        return self._compiled_dec

    def _pad_to_inner(self, x: mx.array) -> mx.array:
        if self.pad_dimension is None:
            return x
        pad = mx.broadcast_to(
            self.pad_dimension.astype(x.dtype),
            (*x.shape[:-1], self.inner_dim - self.dim),
        )
        return mx.concatenate([x, pad], axis=-1)

    def _unpad_from_inner(self, x: mx.array) -> mx.array:
        if self.inner_dim == self.dim:
            return x
        return x[..., : self.dim]

    def __call__(
        self,
        hidden: mx.array,
        *,
        attention_mask: mx.array | None = None,
        use_static_capacity: bool = True,
        num_loops: int | None = None,
        capacity_factor_override: float | None = None,
        core_engram: MLXCoreByteEngram | None = None,
        core_cum_mem: mx.array | None = None,
        core_cum_cnt: mx.array | None = None,
        byte_indices: mx.array | None = None,
    ) -> tuple[mx.array, list[MLXStageMetrics], mx.array | None, mx.array | None, mx.array | None]:
        enc = self.encoder(hidden, attention_mask=attention_mask)
        routing = self.router(enc, attention_mask=attention_mask)

        if use_static_capacity:
            cap = self.config.chunk_capacity(
                enc.shape[1],
                self.stage_idx,
                capacity_factor_override=capacity_factor_override,
            )
        else:
            cap = None
        chunked = self.chunker(
            enc,
            routing.boundary_mask,
            routing.boundary_prob,
            capacity=cap,
        )

        next_byte_idx = (
            mx.stop_gradient(mx.take_along_axis(byte_indices, chunked.chunk_positions, axis=1))
            if byte_indices is not None
            else None
        )
        inner_in = self._pad_to_inner(chunked.chunk_hidden)
        inner_loop_gate: mx.array | None = None
        inner_mod_ratio: mx.array | None = None
        inner_mod_ovf: mx.array | None = None
        if isinstance(self.main_network, MLXHNetStage):
            stage_res = self.main_network(
                inner_in,
                attention_mask=chunked.chunk_mask,
                use_static_capacity=use_static_capacity,
                num_loops=num_loops,
                capacity_factor_override=capacity_factor_override,
                core_engram=core_engram,
                core_cum_mem=core_cum_mem,
                core_cum_cnt=core_cum_cnt,
                byte_indices=next_byte_idx,
            )
            inner_out, inner_metrics, inner_loop_gate, inner_mod_ratio, inner_mod_ovf = stage_res
        else:
            if core_engram is not None and core_cum_mem is not None and next_byte_idx is not None:
                chunk_mem = core_engram.pool_chunks(
                    core_cum_mem,
                    next_byte_idx,
                    chunk_mask=chunked.chunk_mask,
                    cum_cnt=core_cum_cnt,
                )
                inner_in = core_engram(inner_in, chunk_mem, chunk_mask=chunked.chunk_mask)
            if isinstance(self.main_network, MLXHNetMainTransformer):
                inner_out, inner_metrics = self.main_network(
                    inner_in,
                    attention_mask=chunked.chunk_mask,
                    use_static_capacity=use_static_capacity,
                )
            elif getattr(self.main_network, "accepts_chunk_meta", False):
                main_res = self.main_network(
                    inner_in,
                    attention_mask=chunked.chunk_mask,
                    chunk_probs=chunked.chunk_probs,
                    prev_spans=chunked.prev_spans,
                    num_loops=num_loops,
                    use_static_capacity=use_static_capacity,
                    return_mod_aux=True,
                )
                inner_out, inner_loop_gate, inner_mod_ratio, inner_mod_ovf = main_res
                inner_metrics = []
            else:
                inner_out = self.main_network(inner_in, attention_mask=chunked.chunk_mask)
                inner_metrics = []
        inner_out = self._unpad_from_inner(inner_out)

        dechunked = self.dechunker(
            inner_out,
            chunked.chunk_probs,
            chunked.token_chunk_idx,
            chunk_mask=chunked.chunk_mask,
            attention_mask=attention_mask,
            chunk_positions=chunked.chunk_positions,
        )

        # Confidence-weighted STE residual (arXiv:2507.07955 Eq. 8).
        ste_scale = mlx_ste_ones(routing.selected_prob).astype(dechunked.dtype)[..., None]
        residual = self.residual_proj(enc.astype(self.residual_proj.weight.dtype)).astype(enc.dtype)
        dec_in = residual + dechunked * ste_scale
        if attention_mask is not None:
            dec_in = mx.where(attention_mask.astype(mx.bool_)[..., None], dec_in, 0.0)

        out = self.decoder(dec_in, attention_mask=attention_mask)

        r_loss = mlx_ratio_loss(
            routing.boundary_mask,
            routing.boundary_prob,
            self.target_ratio,
            attention_mask=attention_mask,
        )
        if attention_mask is not None:
            valid = attention_mask.astype(mx.float32)
            denom = mx.maximum(mx.sum(valid), mx.array(1.0, dtype=mx.float32))
            b_frac = mx.sum(routing.boundary_mask.astype(mx.float32) * valid) / denom
            m_prob = mx.sum(routing.boundary_prob.astype(mx.float32) * valid) / denom
        else:
            b_frac = mx.mean(routing.boundary_mask.astype(mx.float32))
            m_prob = mx.mean(routing.boundary_prob.astype(mx.float32))
        comp_ratio = 1.0 / mx.maximum(b_frac, mx.array(1e-6, dtype=mx.float32))

        metric = MLXStageMetrics(
            stage_idx=self.stage_idx,
            ratio_loss=r_loss,
            boundary_fraction=b_frac,
            mean_prob=m_prob,
            compression_ratio=comp_ratio,
            boundary_mask=routing.boundary_mask,
            boundary_prob=routing.boundary_prob,
            overflow_fraction=chunked.overflow_fraction,
            max_boundary_count=chunked.max_boundary_count,
        )
        return out, [metric, *inner_metrics], inner_loop_gate, inner_mod_ratio, inner_mod_ovf

    def prefill(
        self,
        hidden: mx.array,
        *,
        core_engram: MLXCoreByteEngram | None = None,
        core_cum_mem: mx.array | None = None,
        core_cum_cnt: mx.array | None = None,
        byte_indices: mx.array | None = None,
        core_engram_out: dict | None = None,
    ) -> tuple[mx.array, MLXStageCache]:
        """Streaming prefill for batch_size=1 unpadded prompt."""
        enc, enc_states = self.encoder.prefill(hidden)
        routing = self.router(enc, attention_mask=None)
        prev_q = self.router._l2_normalize(self.router.q_proj(enc[:, -1:]), self.router.eps)

        # Exact dynamic chunk selection for prompt prefill (no trailing pad chunks).
        chunked = self.chunker(
            enc,
            routing.boundary_mask,
            routing.boundary_prob,
            capacity=None,
        )
        last_boundary_offset = int(chunked.chunk_positions[0, -1].item())
        next_byte_idx = (
            mx.take_along_axis(byte_indices, chunked.chunk_positions, axis=1)
            if byte_indices is not None
            else None
        )
        inner_in = self._pad_to_inner(chunked.chunk_hidden)
        if isinstance(self.main_network, MLXHNetStage):
            inner_out, main_cache = self.main_network.prefill(
                inner_in,
                core_engram=core_engram,
                core_cum_mem=core_cum_mem,
                byte_indices=next_byte_idx,
                core_engram_out=core_engram_out,
            )
        else:
            if core_engram is not None and core_cum_mem is not None and next_byte_idx is not None:
                chunk_mem = core_engram.pool_chunks(core_cum_mem, next_byte_idx, chunk_mask=None)
                inner_in, conv_hist = core_engram.prefill(inner_in, chunk_mem)
                if core_engram_out is not None:
                    core_engram_out["conv_hist"] = conv_hist
                    core_engram_out["last_byte"] = int(next_byte_idx[0, -1].item())
            if getattr(self.main_network, "accepts_chunk_meta", False):
                inner_out, main_cache = self.main_network.prefill(
                    inner_in,
                    chunk_probs=chunked.chunk_probs,
                    prev_spans=chunked.prev_spans,
                )
            else:
                inner_out, main_cache = self.main_network.prefill(inner_in)
        inner_out = self._unpad_from_inner(inner_out)

        # Compute full smoothed chunk sequence in fp32 so ema_state stays in fp32
        # without per-boundary BF16 rounding drift.
        z = inner_out.astype(mx.float32)
        p = mx.clip(chunked.chunk_probs.astype(mx.float32), 0.0, 1.0)
        p_eff = mx.concatenate([mx.ones((p.shape[0], 1), dtype=mx.float32), p[:, 1:]], axis=1)
        from hnet.mlx_layers import parallel_linear_recurrence

        z_bar_f32 = parallel_linear_recurrence(
            (1.0 - p_eff)[:, :, None],
            p_eff[:, :, None] * z,
            axis=1,
        )
        ema_state = z_bar_f32[:, -1:]  # [1, 1, D] fp32
        z_bar = z_bar_f32.astype(inner_out.dtype)
        dechunked = mx.take_along_axis(z_bar, chunked.token_chunk_idx[:, :, None], axis=1)
        if self.dechunker.offset_conditioning:
            rel_offsets = self.dechunker.compute_rel_offsets(chunked.chunk_positions, chunked.token_chunk_idx)
            dechunked = self.dechunker.apply_offset(dechunked, rel_offsets)

        residual = self.residual_proj(enc.astype(self.residual_proj.weight.dtype)).astype(enc.dtype)
        dec_in = residual + dechunked  # ste_ones == 1.0 in forward
        dec_out, dec_states = self.decoder.prefill(dec_in)

        cache = MLXStageCache(
            enc_states=enc_states,
            dec_states=dec_states,
            prev_q=prev_q,
            ema_state=ema_state,
            main_cache=main_cache,
            offset=hidden.shape[1],
            last_boundary_offset=last_boundary_offset,
        )
        return dec_out, cache

    def step(
        self,
        hidden_step: mx.array,
        cache: MLXStageCache,
        *,
        step_counts: list[int] | None = None,
        core_engram: MLXCoreByteEngram | None = None,
        core_pending_mem: mx.array | None = None,
        core_engram_state: dict | None = None,
    ) -> tuple[mx.array, MLXStageCache]:
        """O(1) causal streaming step for ``hidden_step`` [1, 1, D].

        Skips ``main_network`` completely whenever ``boundary_mask == False``.
        """
        if self._compiled_decode and cache.prev_q is not None:
            enc_res = self._get_compiled_enc_route()(
                hidden_step, cache.prev_q, *self._flatten_mamba_states(cache.enc_states)
            )
            enc, p, b, next_q = enc_res[0], enc_res[1], enc_res[2], enc_res[3]
            next_enc_states = self._unflatten_mamba_states(list(enc_res[4:]))
        else:
            enc, next_enc_states = self.encoder.step(hidden_step, cache.enc_states, offset=cache.offset)
            p, b, _, next_q = self.router.step(enc, cache.prev_q)

        next_main_cache = cache.main_cache
        next_ema = cache.ema_state
        next_last_boundary_offset = cache.last_boundary_offset
        if bool(b[0, 0].item()):
            if step_counts is not None:
                step_counts[self.stage_idx] += 1
            prev_span_val = cache.offset - cache.last_boundary_offset
            next_last_boundary_offset = cache.offset
            inner_in = self._pad_to_inner(enc)
            if isinstance(self.main_network, MLXHNetStage):
                inner_out, next_main_cache = self.main_network.step(
                    inner_in,
                    cache.main_cache,
                    step_counts=step_counts,
                    core_engram=core_engram,
                    core_pending_mem=core_pending_mem,
                    core_engram_state=core_engram_state,
                )
            else:
                if (
                    core_engram is not None
                    and core_pending_mem is not None
                    and core_engram_state is not None
                ):
                    inner_in, next_conv = core_engram.step(
                        inner_in, core_pending_mem, core_engram_state["conv_hist"]
                    )
                    core_engram_state["conv_hist"] = next_conv
                    core_engram_state["fired"] = True
                if getattr(self.main_network, "accepts_chunk_meta", False):
                    prev_spans = mx.array([[prev_span_val]], dtype=mx.int32)
                    inner_out, next_main_cache = self.main_network.step(
                        inner_in,
                        cache.main_cache,
                        chunk_probs=p,
                        prev_spans=prev_spans,
                    )
                    if step_counts is not None:
                        step_counts[-1] += 1
                else:
                    inner_out, next_main_cache = self.main_network.step(inner_in, cache.main_cache)
                    if step_counts is not None:
                        step_counts[-1] += 1
            inner_out = self._unpad_from_inner(inner_out)
            next_ema = self.dechunker.step(inner_out, p, cache.ema_state)

        assert next_ema is not None
        rel_off_arr = mx.array([[cache.offset - next_last_boundary_offset]], dtype=mx.int32)
        if self._compiled_decode:
            dec_res = self._get_compiled_dec()(
                enc, next_ema, rel_off_arr, *self._flatten_mamba_states(cache.dec_states)
            )
            dec_out = dec_res[0]
            next_dec_states = self._unflatten_mamba_states(list(dec_res[1:]))
        else:
            residual = self.residual_proj(enc.astype(self.residual_proj.weight.dtype)).astype(enc.dtype)
            dechunk_in = self.dechunker.apply_offset(next_ema.astype(enc.dtype), rel_off_arr)
            dec_in = residual + dechunk_in
            dec_out, next_dec_states = self.decoder.step(dec_in, cache.dec_states, offset=cache.offset)

        return dec_out, MLXStageCache(
            enc_states=next_enc_states,
            dec_states=next_dec_states,
            prev_q=next_q,
            ema_state=next_ema,
            main_cache=next_main_cache,
            offset=cache.offset + 1,
            last_boundary_offset=next_last_boundary_offset,
        )


class MLXTernaryHNetModel(nn.Module):
    """End-to-end byte-level ternary H-Net language model (arXiv:2507.07955).

    Drop-in replacement for :class:`blt.mlx_model.MLXTernaryBLTModel` with
    learned dynamic chunking, zero external entropy model, and O(1) streaming
    byte generation.
    """

    def __init__(
        self,
        config: TernaryHNetConfig,
        *,
        main_network: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.byte_embeddings = nn.Embedding(config.vocab_size, config.byte_dim)
        self.byte_ngrams = (
            MLXByteNgramEmbedding(
                config.byte_dim,
                sizes=config.byte_ngram_sizes,
                vocab_size=config.byte_ngram_vocab_size,
                ngram_dim=config.byte_ngram_dim,
            )
            if config.byte_ngram_embeddings
            else None
        )
        self.core_engram = (
            MLXCoreByteEngram(
                config.main_dim,
                sizes=config.core_engram_sizes,
                vocab_size=config.core_engram_vocab_size,
                head_dim=config.core_engram_head_dim,
                kernel_size=config.core_engram_kernel_size,
            )
            if config.core_engram
            else None
        )
        self.cold_engrams: list[MLXColdByteEngramAdapter] = []
        self._history_len = 0
        self._update_history_len()
        self.backbone = MLXHNetStage(config, stage_idx=0, main_network=main_network)
        self.output_norm = nn.RMSNorm(config.byte_dim, eps=_TORCH_FLOAT32_EPS)
        self.output_head = nn.Linear(config.byte_dim, config.vocab_size, bias=False)
        self.mtp_transforms = [
            MLXBLTMTPTransform(config.byte_dim) for _ in range(config.mtp_depth)
        ]
        self._compiled_top_enc_route = None
        self._compiled_top_dec_head = None
        self._compiled_ext_enc_route: dict[int, object] = {}
        self._compiled_ext_dec_head: dict[int, object] = {}
        self._compiled_decode = False

    def enable_compiled_decode(self) -> None:
        """Enable compiled streaming decode for outer Mamba-3 stages and main network."""
        if self._compiled_decode:
            return
        self._compiled_decode = self.config.mixer == "mamba3"
        self._compiled_top_enc_route = None
        self._compiled_top_dec_head = None
        self._compiled_ext_enc_route = {}
        self._compiled_ext_dec_head = {}
        self.backbone.enable_compiled_decode()

    def disable_compiled_decode(self) -> None:
        self._compiled_decode = False
        self._invalidate_compiled_decode()
        self.backbone.disable_compiled_decode()

    def _invalidate_compiled_decode(self) -> None:
        self._compiled_top_enc_route = None
        self._compiled_top_dec_head = None
        self._compiled_ext_enc_route = {}
        self._compiled_ext_dec_head = {}
        self.backbone._invalidate_compiled_decode()

    def _update_history_len(self) -> None:
        max_n = 0
        if self.byte_ngrams is not None:
            max_n = max(max_n, self.byte_ngrams.max_size)
        if self.core_engram is not None:
            max_n = max(max_n, self.core_engram.max_size)
        for adapter in self.cold_engrams:
            max_n = max(max_n, adapter.max_size)
        self._history_len = max(max_n - 1, 0)

    def attach_cold_engram(self, adapter: MLXColdByteEngramAdapter) -> MLXColdByteEngramAdapter:
        """Attach a post-Stage-0 decoder cold Engram adapter and refresh history/decode caches."""
        if adapter.dim != self.config.byte_dim:
            raise ValueError(
                f"Cold Engram adapter dim ({adapter.dim}) must match model byte_dim ({self.config.byte_dim})"
            )
        self.cold_engrams.append(adapter)
        self._update_history_len()
        self._invalidate_compiled_decode()
        return adapter

    def apply_cold_engrams(
        self,
        hidden: mx.array,
        input_ids: mx.array,
        *,
        history: mx.array | None = None,
        attention_mask: mx.array | None = None,
        record_stats: bool = True,
    ) -> mx.array:
        if not self.cold_engrams:
            return hidden
        hash_ids = self._hash_ids(input_ids, attention_mask)
        out = hidden
        for adapter in self.cold_engrams:
            out = adapter(
                out,
                hash_ids,
                history=history,
                attention_mask=attention_mask,
                record_stats=record_stats,
            )
        return out

    def set_dtype(self, dtype, predicate=None):
        res = super().set_dtype(dtype, predicate=predicate)
        for adapter in self.cold_engrams:
            adapter.ensure_fp32_state()
        self._invalidate_compiled_decode()
        return res

    def load_weights(self, file_or_weights, strict: bool = True):
        res = super().load_weights(file_or_weights, strict=strict)
        self._invalidate_compiled_decode()
        return res

    def _get_compiled_ext_enc_route(self, steps: int):
        fn = self._compiled_ext_enc_route.get(steps)
        if fn is None:
            stage0 = self.backbone
            router = stage0.router

            def _ext_enc(
                tokens: mx.array,
                byte_hist: mx.array | None,
                prev_q: mx.array,
                *flat_enc: mx.array,
            ):
                embeds = self.embed_bytes(tokens, None, history=byte_hist)
                enc_states = stage0._unflatten_mamba_states(list(flat_enc))
                enc, enc_snaps = stage0.encoder.extend_with_snapshots(embeds, enc_states, offset=0)
                q_all = router._l2_normalize(router.q_proj(enc), router.eps)
                k_all = router._l2_normalize(router.k_proj(enc), router.eps)
                prev_qs = mx.concatenate([prev_q, q_all[:, :-1]], axis=1) if steps > 1 else prev_q
                cos_all = mx.sum(prev_qs * k_all, axis=-1)
                p_all = router.prob_from_cos(cos_all)
                b_all = p_all >= 0.5
                flat_snaps: list[mx.array] = []
                for snap in enc_snaps:
                    flat_snaps.extend(stage0._flatten_mamba_states(snap))
                return (enc, q_all, p_all, b_all, *flat_snaps)

            if self._history_len > 0:
                fn = mx.compile(
                    lambda tokens, bh, prev_q, *flat_enc: _ext_enc(tokens, bh, prev_q, *flat_enc)
                )
            else:
                fn = mx.compile(
                    lambda tokens, prev_q, *flat_enc: _ext_enc(tokens, None, prev_q, *flat_enc)
                )
            self._compiled_ext_enc_route[steps] = fn
        return fn

    def _get_compiled_ext_dec_head(self, steps: int):
        fn = self._compiled_ext_dec_head.get(steps)
        if fn is None:
            stage0 = self.backbone
            has_cold = bool(self.cold_engrams)
            has_hist = self._history_len > 0

            def _ext_dec(
                enc: mx.array,
                ema_all: mx.array,
                rel_offsets: mx.array,
                tokens: mx.array | None,
                byte_hist: mx.array | None,
                *flat_dec: mx.array,
            ):
                dec_states = stage0._unflatten_mamba_states(list(flat_dec))
                residual = stage0.residual_proj(enc.astype(stage0.residual_proj.weight.dtype)).astype(enc.dtype)
                dechunk_in = stage0.dechunker.apply_offset(ema_all.astype(enc.dtype), rel_offsets)
                dec_in = residual + dechunk_in
                dec_out, dec_snaps = stage0.decoder.extend_with_snapshots(dec_in, dec_states, offset=0)
                if has_cold and tokens is not None:
                    dec_out = self.apply_cold_engrams(
                        dec_out, tokens, history=byte_hist, record_stats=False
                    )
                dec_hidden = self.output_norm(dec_out)
                logits = self.output_head(dec_hidden)
                flat_snaps: list[mx.array] = []
                for snap in dec_snaps:
                    flat_snaps.extend(stage0._flatten_mamba_states(snap))
                return (logits, dec_hidden, *flat_snaps)

            if has_cold and has_hist:
                fn = mx.compile(
                    lambda enc, ema, ro, toks, bh, *fd: _ext_dec(enc, ema, ro, toks, bh, *fd)
                )
            elif has_cold:
                fn = mx.compile(
                    lambda enc, ema, ro, toks, *fd: _ext_dec(enc, ema, ro, toks, None, *fd)
                )
            else:
                fn = mx.compile(
                    lambda enc, ema, ro, *fd: _ext_dec(enc, ema, ro, None, None, *fd)
                )
            self._compiled_ext_dec_head[steps] = fn
        return fn

    def _get_compiled_top_enc_route(self):
        if self._compiled_top_enc_route is None:
            stage0 = self.backbone
            has_hist = self._history_len > 0
            has_core = self.core_engram is not None

            def _top_enc(
                token_step: mx.array,
                byte_hist: mx.array | None,
                core_sum: mx.array | None,
                prev_q: mx.array,
                *flat_enc: mx.array,
            ):
                embeds = self.embed_bytes(token_step, None, history=byte_hist)
                enc_states = stage0._unflatten_mamba_states(list(flat_enc))
                enc, next_enc_states = stage0.encoder.step(embeds, enc_states, offset=0)
                p, b, _, next_q = stage0.router.step(enc, prev_q)
                extras: list[mx.array] = []
                if has_hist:
                    extras.append(self._advance_byte_history(byte_hist, token_step))
                if has_core and self.core_engram is not None:
                    byte_mem_t = self.core_engram.byte_memory(
                        self._hash_ids(token_step), history=byte_hist
                    )
                    extras.append(core_sum + byte_mem_t if core_sum is not None else byte_mem_t)
                return (enc, p, b, next_q, *extras, *stage0._flatten_mamba_states(next_enc_states))

            if has_hist and has_core:
                self._compiled_top_enc_route = mx.compile(
                    lambda tok, bh, csum, prev_q, *flat_enc: _top_enc(tok, bh, csum, prev_q, *flat_enc)
                )
            elif has_hist:
                self._compiled_top_enc_route = mx.compile(
                    lambda tok, bh, prev_q, *flat_enc: _top_enc(tok, bh, None, prev_q, *flat_enc)
                )
            elif has_core:
                self._compiled_top_enc_route = mx.compile(
                    lambda tok, csum, prev_q, *flat_enc: _top_enc(tok, None, csum, prev_q, *flat_enc)
                )
            else:
                self._compiled_top_enc_route = mx.compile(
                    lambda tok, prev_q, *flat_enc: _top_enc(tok, None, None, prev_q, *flat_enc)
                )
        return self._compiled_top_enc_route

    def _get_compiled_top_dec_head(self):
        if self._compiled_top_dec_head is None:
            stage0 = self.backbone
            has_cold = bool(self.cold_engrams)
            has_hist = self._history_len > 0

            def _top_dec(
                enc: mx.array,
                ema_f32: mx.array,
                rel_offset: mx.array,
                token_step: mx.array | None,
                byte_hist: mx.array | None,
                *flat_dec: mx.array,
            ):
                dec_states = stage0._unflatten_mamba_states(list(flat_dec))
                residual = stage0.residual_proj(enc.astype(stage0.residual_proj.weight.dtype)).astype(enc.dtype)
                dechunk_in = stage0.dechunker.apply_offset(ema_f32.astype(enc.dtype), rel_offset)
                dec_in = residual + dechunk_in
                dec_out, next_dec_states = stage0.decoder.step(dec_in, dec_states, offset=0)
                if has_cold and token_step is not None:
                    dec_out = self.apply_cold_engrams(
                        dec_out, token_step, history=byte_hist, record_stats=False
                    )
                dec_hidden = self.output_norm(dec_out)
                logits = self.output_head(dec_hidden)
                return (logits, dec_hidden, *stage0._flatten_mamba_states(next_dec_states))

            if has_cold and has_hist:
                self._compiled_top_dec_head = mx.compile(
                    lambda enc, ema, ro, tok, bh, *fd: _top_dec(enc, ema, ro, tok, bh, *fd)
                )
            elif has_cold:
                self._compiled_top_dec_head = mx.compile(
                    lambda enc, ema, ro, tok, *fd: _top_dec(enc, ema, ro, tok, None, *fd)
                )
            else:
                self._compiled_top_dec_head = mx.compile(
                    lambda enc, ema, ro, *fd: _top_dec(enc, ema, ro, None, None, *fd)
                )
        return self._compiled_top_dec_head

    def _safe_ids(self, input_ids: mx.array) -> mx.array:
        if self.config.pad_id >= 0:
            return mx.where(input_ids == self.config.pad_id, 0, input_ids)
        return input_ids

    def _hash_ids(
        self, input_ids: mx.array, attention_mask: mx.array | None = None
    ) -> mx.array:
        """Sanitize padded/masked ids to sentinel ``-1`` so rolling hashes never read fake byte 0."""
        ids = input_ids.astype(mx.int32)
        if self.config.pad_id >= 0:
            ids = mx.where(ids == self.config.pad_id, mx.full(ids.shape, -1, dtype=mx.int32), ids)
        if attention_mask is not None:
            ids = mx.where(attention_mask.astype(mx.bool_), ids, mx.full(ids.shape, -1, dtype=mx.int32))
        return ids

    def _init_byte_history(self, input_ids: mx.array) -> mx.array | None:
        if self._history_len <= 0:
            return None
        hashed = self._hash_ids(input_ids)
        if hashed.shape[1] >= self._history_len:
            return hashed[:, -self._history_len :]
        pad = mx.full((hashed.shape[0], self._history_len - hashed.shape[1]), -1, dtype=mx.int32)
        return mx.concatenate([pad, hashed], axis=1)

    def _advance_byte_history(self, history: mx.array | None, new_tokens: mx.array) -> mx.array | None:
        if self._history_len <= 0:
            return None
        hashed = self._hash_ids(new_tokens)
        if history is None:
            return self._init_byte_history(new_tokens)
        combined = mx.concatenate([history.astype(mx.int32), hashed], axis=1)
        return combined[:, -self._history_len :]

    def embed_bytes(
        self,
        input_ids: mx.array,
        attention_mask: mx.array | None = None,
        *,
        history: mx.array | None = None,
    ) -> mx.array:
        safe_ids = self._safe_ids(input_ids)
        embeds = self.byte_embeddings(safe_ids)
        if self.byte_ngrams is not None:
            hash_ids = self._hash_ids(input_ids, attention_mask)
            embeds = self.byte_ngrams(
                embeds,
                hash_ids,
                history=history,
                attention_mask=attention_mask,
            )
        if attention_mask is not None:
            embeds = mx.where(attention_mask.astype(mx.bool_)[..., None], embeds, 0.0)
        return embeds

    def __call__(
        self,
        input_ids: mx.array,
        *,
        attention_mask: mx.array | None = None,
        use_static_capacity: bool = True,
        num_loops: int | None = None,
        capacity_factor_override: float | None = None,
    ) -> MLXTernaryHNetOutput:
        if attention_mask is None and self.config.pad_id >= 0:
            attention_mask = input_ids != self.config.pad_id

        embeds = self.embed_bytes(input_ids, attention_mask)
        core_cum_mem = None
        core_cum_cnt = None
        byte_indices = None
        if self.core_engram is not None:
            hash_ids = self._hash_ids(input_ids, attention_mask)
            byte_mem = self.core_engram.byte_memory(hash_ids, attention_mask=attention_mask)
            core_cum_mem = _safe_cumsum(byte_mem, axis=1)
            if attention_mask is not None or self.config.pad_id >= 0:
                core_cum_cnt = _safe_cumsum((hash_ids >= 0).astype(mx.float32), axis=1)
            byte_indices = mx.broadcast_to(
                mx.arange(input_ids.shape[1], dtype=mx.int32)[None, :], input_ids.shape
            )
        hidden, stage_metrics, loop_gate_mean, mod_ratio_loss, mod_overflow_fraction = self.backbone(
            embeds,
            attention_mask=attention_mask,
            use_static_capacity=use_static_capacity,
            num_loops=num_loops,
            capacity_factor_override=capacity_factor_override,
            core_engram=self.core_engram,
            core_cum_mem=core_cum_mem,
            core_cum_cnt=core_cum_cnt,
            byte_indices=byte_indices,
        )
        hidden = self.apply_cold_engrams(hidden, input_ids, attention_mask=attention_mask)
        decoder_hidden = self.output_norm(hidden)
        if attention_mask is not None:
            decoder_hidden = mx.where(attention_mask.astype(mx.bool_)[..., None], decoder_hidden, 0.0)
        logits = self.output_head(decoder_hidden)

        total_ratio_loss = sum(
            (m.ratio_loss for m in stage_metrics),
            mx.array(0.0, dtype=mx.float32),
        )
        return MLXTernaryHNetOutput(
            logits=logits,
            total_ratio_loss=total_ratio_loss,
            stage_metrics=stage_metrics,
            decoder_hidden=decoder_hidden,
            loop_gate_mean=loop_gate_mean,
            mod_ratio_loss=mod_ratio_loss,
            mod_overflow_fraction=mod_overflow_fraction,
        )

    def mtp_logits(self, decoder_hidden: mx.array, index: int) -> mx.array:
        if not 0 <= index < len(self.mtp_transforms):
            raise IndexError(f"MTP head index out of range: {index}")
        return self.output_head(self.mtp_transforms[index](decoder_hidden))

    def prefill_with_hidden(self, input_ids: mx.array) -> tuple[mx.array, mx.array, MLXStageCache]:
        embeds = self.embed_bytes(input_ids, None)
        core_cum_mem = None
        byte_indices = None
        core_engram_out: dict | None = None
        if self.core_engram is not None:
            byte_mem = self.core_engram.byte_memory(self._hash_ids(input_ids))
            core_cum_mem = _safe_cumsum(byte_mem, axis=1)
            byte_indices = mx.broadcast_to(
                mx.arange(input_ids.shape[1], dtype=mx.int32)[None, :], input_ids.shape
            )
            core_engram_out = {}
        hidden, cache = self.backbone.prefill(
            embeds,
            core_engram=self.core_engram,
            core_cum_mem=core_cum_mem,
            byte_indices=byte_indices,
            core_engram_out=core_engram_out,
        )
        cache.byte_history = self._init_byte_history(input_ids)
        if self.core_engram is not None and core_cum_mem is not None and core_engram_out is not None:
            seq_len = input_ids.shape[1]
            last_core_byte = int(core_engram_out["last_byte"])
            rem_cnt = (seq_len - 1) - last_core_byte
            if rem_cnt > 0:
                rem_sum = core_cum_mem[:, -1:, :] - core_cum_mem[:, last_core_byte : last_core_byte + 1, :]
            else:
                rem_sum = mx.zeros((input_ids.shape[0], 1, self.core_engram.mem_dim), dtype=mx.float32)
            cache.core_engram_sum = rem_sum
            cache.core_engram_cnt = rem_cnt
            cache.core_engram_conv = core_engram_out["conv_hist"]
        hidden = self.apply_cold_engrams(hidden, input_ids)
        dec_hidden = self.output_norm(hidden)
        logits = self.output_head(dec_hidden)
        return logits, dec_hidden, cache

    def prefill(self, input_ids: mx.array) -> tuple[mx.array, MLXStageCache]:
        logits, _, cache = self.prefill_with_hidden(input_ids)
        return logits, cache

    def step_with_hidden(
        self,
        token_step: mx.array,
        cache: MLXStageCache,
        *,
        step_counts: list[int] | None = None,
    ) -> tuple[mx.array, mx.array, MLXStageCache]:
        stage0 = self.backbone
        has_hist = self._history_len > 0
        has_core = self.core_engram is not None

        if (
            self._compiled_decode
            and stage0._compiled_decode
            and cache.prev_q is not None
            and (not has_core or cache.core_engram_sum is not None)
        ):
            if has_hist and has_core:
                enc_res = self._get_compiled_top_enc_route()(
                    token_step,
                    cache.byte_history,
                    cache.core_engram_sum,
                    cache.prev_q,
                    *stage0._flatten_mamba_states(cache.enc_states),
                )
                enc, p, b, next_q, next_byte_hist, cur_sum = (
                    enc_res[0], enc_res[1], enc_res[2], enc_res[3], enc_res[4], enc_res[5]
                )
                next_enc_states = stage0._unflatten_mamba_states(list(enc_res[6:]))
            elif has_hist:
                enc_res = self._get_compiled_top_enc_route()(
                    token_step,
                    cache.byte_history,
                    cache.prev_q,
                    *stage0._flatten_mamba_states(cache.enc_states),
                )
                enc, p, b, next_q, next_byte_hist = (
                    enc_res[0], enc_res[1], enc_res[2], enc_res[3], enc_res[4]
                )
                cur_sum = None
                next_enc_states = stage0._unflatten_mamba_states(list(enc_res[5:]))
            elif has_core:
                enc_res = self._get_compiled_top_enc_route()(
                    token_step,
                    cache.core_engram_sum,
                    cache.prev_q,
                    *stage0._flatten_mamba_states(cache.enc_states),
                )
                enc, p, b, next_q, cur_sum = (
                    enc_res[0], enc_res[1], enc_res[2], enc_res[3], enc_res[4]
                )
                next_byte_hist = None
                next_enc_states = stage0._unflatten_mamba_states(list(enc_res[5:]))
            else:
                enc_res = self._get_compiled_top_enc_route()(
                    token_step,
                    cache.prev_q,
                    *stage0._flatten_mamba_states(cache.enc_states),
                )
                enc, p, b, next_q = enc_res[0], enc_res[1], enc_res[2], enc_res[3]
                next_byte_hist, cur_sum = None, None
                next_enc_states = stage0._unflatten_mamba_states(list(enc_res[4:]))

            cur_cnt = cache.core_engram_cnt + 1 if has_core else 0
            engram_state = {"conv_hist": cache.core_engram_conv, "fired": False} if has_core else None
            next_main_cache = cache.main_cache
            next_ema = cache.ema_state
            next_last_boundary_offset = cache.last_boundary_offset
            if bool(b[0, 0].item()):
                if step_counts is not None:
                    step_counts[stage0.stage_idx] += 1
                prev_span_val = cache.offset - cache.last_boundary_offset
                next_last_boundary_offset = cache.offset
                pending_mem = (cur_sum / float(cur_cnt)) if (has_core and cur_sum is not None) else None
                inner_in = stage0._pad_to_inner(enc)
                if isinstance(stage0.main_network, MLXHNetStage):
                    inner_out, next_main_cache = stage0.main_network.step(
                        inner_in,
                        cache.main_cache,
                        step_counts=step_counts,
                        core_engram=self.core_engram,
                        core_pending_mem=pending_mem,
                        core_engram_state=engram_state,
                    )
                else:
                    if (
                        self.core_engram is not None
                        and pending_mem is not None
                        and engram_state is not None
                    ):
                        inner_in, next_conv = self.core_engram.step(
                            inner_in, pending_mem, engram_state["conv_hist"]
                        )
                        engram_state["conv_hist"] = next_conv
                        engram_state["fired"] = True
                    if getattr(stage0.main_network, "accepts_chunk_meta", False):
                        prev_spans = mx.array([[prev_span_val]], dtype=mx.int32)
                        inner_out, next_main_cache = stage0.main_network.step(
                            inner_in,
                            cache.main_cache,
                            chunk_probs=p,
                            prev_spans=prev_spans,
                        )
                        if step_counts is not None:
                            step_counts[-1] += 1
                    else:
                        inner_out, next_main_cache = stage0.main_network.step(inner_in, cache.main_cache)
                        if step_counts is not None:
                            step_counts[-1] += 1
                inner_out = stage0._unpad_from_inner(inner_out)
                next_ema = stage0.dechunker.step(inner_out, p, cache.ema_state)

            assert next_ema is not None
            rel_off_arr = mx.array([[cache.offset - next_last_boundary_offset]], dtype=mx.int32)
            if self.cold_engrams and has_hist:
                dec_res = self._get_compiled_top_dec_head()(
                    enc,
                    next_ema,
                    rel_off_arr,
                    token_step,
                    cache.byte_history,
                    *stage0._flatten_mamba_states(cache.dec_states),
                )
            elif self.cold_engrams:
                dec_res = self._get_compiled_top_dec_head()(
                    enc,
                    next_ema,
                    rel_off_arr,
                    token_step,
                    *stage0._flatten_mamba_states(cache.dec_states),
                )
            else:
                dec_res = self._get_compiled_top_dec_head()(
                    enc, next_ema, rel_off_arr, *stage0._flatten_mamba_states(cache.dec_states)
                )
            logits, dec_hidden = dec_res[0], dec_res[1]
            next_dec_states = stage0._unflatten_mamba_states(list(dec_res[2:]))
            if has_core and engram_state is not None:
                if engram_state["fired"]:
                    next_sum = mx.zeros_like(cur_sum)
                    next_cnt = 0
                else:
                    next_sum = cur_sum
                    next_cnt = cur_cnt
                next_conv_out = engram_state["conv_hist"]
            else:
                next_sum, next_cnt, next_conv_out = None, 0, None
            next_cache = MLXStageCache(
                enc_states=next_enc_states,
                dec_states=next_dec_states,
                prev_q=next_q,
                ema_state=next_ema,
                main_cache=next_main_cache,
                offset=cache.offset + 1,
                last_boundary_offset=next_last_boundary_offset,
                byte_history=next_byte_hist,
                core_engram_sum=next_sum,
                core_engram_cnt=next_cnt,
                core_engram_conv=next_conv_out,
            )
            return logits, dec_hidden, next_cache

        next_byte_hist = self._advance_byte_history(cache.byte_history, token_step)
        cur_sum = cache.core_engram_sum
        cur_cnt = cache.core_engram_cnt
        pending_mem = None
        engram_state = None
        if self.core_engram is not None:
            byte_mem_t = self.core_engram.byte_memory(
                self._hash_ids(token_step), history=cache.byte_history
            )
            cur_sum = byte_mem_t if cur_sum is None else (cur_sum + byte_mem_t)
            cur_cnt = cur_cnt + 1
            pending_mem = cur_sum / float(cur_cnt)
            engram_state = {"conv_hist": cache.core_engram_conv, "fired": False}
        embeds = self.embed_bytes(token_step, None, history=cache.byte_history)
        hidden, next_cache = self.backbone.step(
            embeds,
            cache,
            step_counts=step_counts,
            core_engram=self.core_engram,
            core_pending_mem=pending_mem,
            core_engram_state=engram_state,
        )
        next_cache.byte_history = next_byte_hist
        if self.core_engram is not None and engram_state is not None:
            if engram_state["fired"]:
                next_cache.core_engram_sum = mx.zeros_like(cur_sum)
                next_cache.core_engram_cnt = 0
            else:
                next_cache.core_engram_sum = cur_sum
                next_cache.core_engram_cnt = cur_cnt
            next_cache.core_engram_conv = engram_state["conv_hist"]
        hidden = self.apply_cold_engrams(hidden, token_step, history=cache.byte_history)
        dec_hidden = self.output_norm(hidden)
        logits = self.output_head(dec_hidden)
        return logits, dec_hidden, next_cache

    def extend_with_hidden(
        self,
        tokens: mx.array,
        cache: MLXStageCache,
        *,
        step_counts: list[int] | None = None,
    ) -> tuple[mx.array, mx.array, list[MLXStageCache]]:
        """Verify ``S`` candidate bytes in one batched outer pass with per-byte rollback snapshots.

        Runs outer Mamba-2 encoder, router, residual projection, decoder, and
        output head as batched GEMMs over all ``S`` bytes with only ONE host sync
        for boundary decisions, invoking ``main_network`` only on bytes that cross
        a chunk boundary.
        """
        steps = tokens.shape[1]
        stage0 = self.backbone
        use_comp = self._compiled_decode and stage0._compiled_decode and cache.prev_q is not None
        if use_comp:
            n_enc_arr = stage0._mamba_state_arity * len(cache.enc_states)
            if self._history_len > 0:
                res = self._get_compiled_ext_enc_route(steps)(
                    tokens,
                    cache.byte_history,
                    cache.prev_q,
                    *stage0._flatten_mamba_states(cache.enc_states),
                )
            else:
                res = self._get_compiled_ext_enc_route(steps)(
                    tokens,
                    cache.prev_q,
                    *stage0._flatten_mamba_states(cache.enc_states),
                )
            enc, q_all, p_all, b_all = res[0], res[1], res[2], res[3]
            flat_snaps = list(res[4:])
            enc_snaps = [
                stage0._unflatten_mamba_states(flat_snaps[t * n_enc_arr : (t + 1) * n_enc_arr])
                for t in range(steps)
            ]
        else:
            embeds = self.embed_bytes(tokens, None, history=cache.byte_history)
            enc, enc_snaps = stage0.encoder.extend_with_snapshots(embeds, cache.enc_states, offset=cache.offset)

            router = stage0.router
            q_all = router._l2_normalize(router.q_proj(enc), router.eps)
            k_all = router._l2_normalize(router.k_proj(enc), router.eps)
            if cache.prev_q is None:
                if steps > 1:
                    cos_rest = mx.sum(q_all[:, :-1] * k_all[:, 1:], axis=-1)
                    p_rest = router.prob_from_cos(cos_rest)
                    p_all = mx.concatenate([mx.ones((1, 1), dtype=mx.float32), p_rest], axis=1)
                else:
                    p_all = mx.ones((1, 1), dtype=mx.float32)
            else:
                prev_qs = mx.concatenate([cache.prev_q, q_all[:, :-1]], axis=1) if steps > 1 else cache.prev_q
                cos_all = mx.sum(prev_qs * k_all, axis=-1)
                p_all = router.prob_from_cos(cos_all)
            b_all = p_all >= 0.5
        mx.eval(b_all)
        b_list = b_all[0].tolist()

        byte_mem_all = (
            self.core_engram.byte_memory(self._hash_ids(tokens), history=cache.byte_history)
            if self.core_engram is not None
            else None
        )
        cur_main_cache = cache.main_cache
        cur_ema = cache.ema_state
        cur_last_b = cache.last_boundary_offset
        cur_byte_hist = cache.byte_history
        cur_sum = cache.core_engram_sum
        cur_cnt = cache.core_engram_cnt
        cur_conv = cache.core_engram_conv
        ema_list: list[mx.array] = []
        rel_off_list: list[int] = []
        main_cache_snaps: list = []
        ema_snaps: list[mx.array] = []
        last_b_snaps: list[int] = []
        byte_hist_snaps: list[mx.array | None] = []
        engram_snaps: list[tuple[mx.array | None, int, mx.array | None]] = []

        for t in range(steps):
            cur_byte_hist = self._advance_byte_history(cur_byte_hist, tokens[:, t : t + 1])
            pending_mem = None
            engram_state: dict | None = None
            if self.core_engram is not None and byte_mem_all is not None:
                bm_t = byte_mem_all[:, t : t + 1, :]
                cur_sum = bm_t if cur_sum is None else (cur_sum + bm_t)
                cur_cnt = cur_cnt + 1
                pending_mem = cur_sum / float(cur_cnt)
                engram_state = {"conv_hist": cur_conv, "fired": False}

            if b_list[t]:
                if step_counts is not None:
                    step_counts[stage0.stage_idx] += 1
                prev_span_val = (cache.offset + t) - cur_last_b
                cur_last_b = cache.offset + t
                branch_main = _clone_main_cache(cur_main_cache)
                inner_in = stage0._pad_to_inner(enc[:, t : t + 1])
                p_t = p_all[:, t : t + 1]
                if isinstance(stage0.main_network, MLXHNetStage):
                    inner_out, cur_main_cache = stage0.main_network.step(
                        inner_in,
                        branch_main,
                        step_counts=step_counts,
                        core_engram=self.core_engram,
                        core_pending_mem=pending_mem,
                        core_engram_state=engram_state,
                    )
                else:
                    if (
                        self.core_engram is not None
                        and pending_mem is not None
                        and engram_state is not None
                    ):
                        inner_in, next_conv = self.core_engram.step(
                            inner_in, pending_mem, engram_state["conv_hist"]
                        )
                        engram_state["conv_hist"] = next_conv
                        engram_state["fired"] = True
                    if getattr(stage0.main_network, "accepts_chunk_meta", False):
                        prev_spans = mx.array([[prev_span_val]], dtype=mx.int32)
                        inner_out, cur_main_cache = stage0.main_network.step(
                            inner_in,
                            branch_main,
                            chunk_probs=p_t,
                            prev_spans=prev_spans,
                        )
                        if step_counts is not None:
                            step_counts[-1] += 1
                    else:
                        inner_out, cur_main_cache = stage0.main_network.step(inner_in, branch_main)
                        if step_counts is not None:
                            step_counts[-1] += 1
                inner_out = stage0._unpad_from_inner(inner_out)
                cur_ema = stage0.dechunker.step(inner_out, p_t, cur_ema)

            if self.core_engram is not None and engram_state is not None:
                if engram_state["fired"]:
                    cur_sum = mx.zeros_like(cur_sum)
                    cur_cnt = 0
                cur_conv = engram_state["conv_hist"]

            assert cur_ema is not None
            ema_list.append(cur_ema)
            rel_off_list.append((cache.offset + t) - cur_last_b)
            main_cache_snaps.append(cur_main_cache)
            ema_snaps.append(cur_ema)
            last_b_snaps.append(cur_last_b)
            byte_hist_snaps.append(cur_byte_hist)
            engram_snaps.append((cur_sum, cur_cnt, cur_conv))

        ema_all = mx.concatenate(ema_list, axis=1)
        rel_offsets = mx.array([rel_off_list], dtype=mx.int32)
        if use_comp:
            n_dec_arr = stage0._mamba_state_arity * len(cache.dec_states)
            if self.cold_engrams and self._history_len > 0:
                dres = self._get_compiled_ext_dec_head(steps)(
                    enc,
                    ema_all,
                    rel_offsets,
                    tokens,
                    cache.byte_history,
                    *stage0._flatten_mamba_states(cache.dec_states),
                )
            elif self.cold_engrams:
                dres = self._get_compiled_ext_dec_head(steps)(
                    enc,
                    ema_all,
                    rel_offsets,
                    tokens,
                    *stage0._flatten_mamba_states(cache.dec_states),
                )
            else:
                dres = self._get_compiled_ext_dec_head(steps)(
                    enc, ema_all, rel_offsets, *stage0._flatten_mamba_states(cache.dec_states)
                )
            logits, dec_hidden = dres[0], dres[1]
            flat_dec_snaps = list(dres[2:])
            dec_snaps = [
                stage0._unflatten_mamba_states(flat_dec_snaps[t * n_dec_arr : (t + 1) * n_dec_arr])
                for t in range(steps)
            ]
        else:
            residual = stage0.residual_proj(enc.astype(stage0.residual_proj.weight.dtype)).astype(enc.dtype)
            dechunk_in = stage0.dechunker.apply_offset(ema_all.astype(enc.dtype), rel_offsets)
            dec_in = residual + dechunk_in
            dec_out, dec_snaps = stage0.decoder.extend_with_snapshots(dec_in, cache.dec_states, offset=cache.offset)
            dec_out = self.apply_cold_engrams(dec_out, tokens, history=cache.byte_history)
            dec_hidden = self.output_norm(dec_out)
            logits = self.output_head(dec_hidden)

        cache_snaps = [
            MLXStageCache(
                enc_states=enc_snaps[t],
                dec_states=dec_snaps[t],
                prev_q=q_all[:, t : t + 1],
                ema_state=ema_snaps[t],
                main_cache=main_cache_snaps[t],
                offset=cache.offset + t + 1,
                last_boundary_offset=last_b_snaps[t],
                byte_history=byte_hist_snaps[t],
                core_engram_sum=engram_snaps[t][0],
                core_engram_cnt=engram_snaps[t][1],
                core_engram_conv=engram_snaps[t][2],
            )
            for t in range(steps)
        ]
        return logits, dec_hidden, cache_snaps

    def step(
        self,
        token_step: mx.array,
        cache: MLXStageCache,
        *,
        step_counts: list[int] | None = None,
    ) -> tuple[mx.array, MLXStageCache]:
        logits, _, next_cache = self.step_with_hidden(token_step, cache, step_counts=step_counts)
        return logits, next_cache

    @property
    def inner_main_network(self) -> nn.Module:
        """Return the innermost main network beneath all recursive H-Net stages."""
        node: nn.Module = self.backbone
        while isinstance(node, MLXHNetStage):
            node = node.main_network
        return node

    def pin_inference_weights(self, *, prefer_packed: bool = False) -> None:
        """Materialize ternarized weights once for fast autoregressive generation.

        ``prefer_packed=True`` packs outer Mamba-2 projections to 2-bit ternary
        (7.1x smaller footprint via ``ternary_fused_linear_m1`` / ``quantized_matmul``);
        default ``False`` keeps pinned compute-dtype weights which fuse faster
        inside ``mx.compile`` at small outer widths (``dim <= 512``).
        """
        to_eval: list[mx.array] = []
        for _, module in self.named_modules():
            if isinstance(module, MLXHBitLinear):
                module.pin_inference_weight(prefer_packed=prefer_packed)
                if module._pinned_packed is not None:
                    to_eval.extend((module._pinned_packed[0], module._pinned_packed[1]))
                elif module._pinned_weight is not None:
                    to_eval.append(module._pinned_weight)
        if to_eval:
            mx.eval(*to_eval)
        inner = self.inner_main_network
        if hasattr(inner, "pin_inference_weights"):
            try:
                inner.pin_inference_weights(prefer_packed=prefer_packed)
            except TypeError:
                inner.pin_inference_weights()
        self._invalidate_compiled_decode()

    def clear_pinned_inference_weights(self) -> None:
        for _, module in self.named_modules():
            if isinstance(module, MLXHBitLinear):
                module.clear_pinned_inference_weight()
        inner = self.inner_main_network
        if hasattr(inner, "clear_pinned_inference_weights"):
            inner.clear_pinned_inference_weights()
        self._invalidate_compiled_decode()
