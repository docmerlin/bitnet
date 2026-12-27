"""PyTorch recursive multi-stage ternary H-Net model.

Exact structural and numerical mirror of :mod:`hnet.mlx_model` so weights and
outputs match 1:1 between PyTorch and MLX.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from blt.layers.transformer_block import TransformerBlock
from hnet.config import TernaryHNetConfig
from hnet.layers import (
    ChunkLayer,
    DeChunkLayer,
    RoutingModule,
    TernaryMamba2Block,
    ratio_loss,
    ste_ones,
)


@dataclass(slots=True)
class StageMetrics:
    stage_idx: int
    ratio_loss: torch.Tensor
    boundary_fraction: torch.Tensor
    mean_prob: torch.Tensor
    compression_ratio: torch.Tensor
    boundary_mask: torch.Tensor
    boundary_prob: torch.Tensor


@dataclass(slots=True)
class TernaryHNetOutput:
    logits: torch.Tensor
    total_ratio_loss: torch.Tensor
    stage_metrics: list[StageMetrics]
    decoder_hidden: torch.Tensor


class _IsotropicStack(nn.Module):
    def __init__(
        self,
        dim: int,
        num_layers: int,
        *,
        num_heads: int,
        config: TernaryHNetConfig,
    ) -> None:
        super().__init__()
        if config.mixer == "mamba2":
            self.blocks = nn.ModuleList(
                TernaryMamba2Block(dim, config=config) for _ in range(num_layers)
            )
        elif config.mixer == "mamba3":
            raise NotImplementedError(
                "PyTorch hnet.model does not implement mixer='mamba3'; use MLX (hnet.mlx_model) or mixer='mamba2'."
            )
        else:
            self.blocks = nn.ModuleList(
                TransformerBlock(
                    dim,
                    num_heads,
                    config=config,
                    ffn_multiplier=config.ffn_multiplier_stage,
                    local_window=config.local_window,
                    causal=True,
                )
                for _ in range(num_layers)
            )

    def forward(self, x: torch.Tensor, *, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        hidden = x
        for block in self.blocks:
            hidden = block(hidden, attention_mask=attention_mask)
        return hidden


class HNetMainTransformer(nn.Module):
    def __init__(self, config: TernaryHNetConfig) -> None:
        super().__init__()
        dim = config.main_dim
        self.blocks = nn.ModuleList(
            TransformerBlock(
                dim,
                config.n_heads_main,
                config=config,
                ffn_multiplier=config.ffn_multiplier_main,
                local_window=None,
                causal=True,
            )
            for _ in range(config.n_layers_main)
        )
        self.output_norm = nn.RMSNorm(dim)

    def forward(
        self,
        chunk_states: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        use_static_capacity: bool = True,
    ) -> tuple[torch.Tensor, list[StageMetrics]]:
        hidden = chunk_states
        for block in self.blocks:
            hidden = block(hidden, attention_mask=attention_mask)
        hidden = self.output_norm(hidden)
        if attention_mask is not None:
            hidden = hidden.masked_fill(~attention_mask.bool().unsqueeze(-1), 0.0)
        return hidden, []


class HNetStage(nn.Module):
    """PyTorch mirror of :class:`hnet.mlx_model.MLXHNetStage`."""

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
        self.encoder = _IsotropicStack(
            self.dim,
            config.encoder_layers[stage_idx],
            num_heads=num_heads,
            config=config,
        )
        self.router = RoutingModule(self.dim, eps=config.router_eps)
        self.chunker = ChunkLayer()
        self.dechunker = DeChunkLayer()

        self.residual_proj = nn.Linear(self.dim, self.dim, bias=False)
        nn.init.zeros_(self.residual_proj.weight)

        if self.inner_dim > self.dim:
            self.pad_dimension = nn.Parameter(torch.zeros(self.inner_dim - self.dim))
        else:
            self.register_parameter("pad_dimension", None)

        if stage_idx + 1 < config.num_stages:
            self.main_network: nn.Module = HNetStage(
                config,
                stage_idx=stage_idx + 1,
                main_network=main_network,
            )
        else:
            self.main_network = (
                main_network if main_network is not None else HNetMainTransformer(config)
            )

        self.decoder = _IsotropicStack(
            self.dim,
            config.decoder_layers[stage_idx],
            num_heads=num_heads,
            config=config,
        )

    def _pad_to_inner(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_dimension is None:
            return x
        pad = self.pad_dimension.to(dtype=x.dtype).view(1, 1, -1).expand(x.size(0), x.size(1), -1)
        return torch.cat([x, pad], dim=-1)

    def _unpad_from_inner(self, x: torch.Tensor) -> torch.Tensor:
        if self.inner_dim == self.dim:
            return x
        return x[..., : self.dim]

    def forward(
        self,
        hidden: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        use_static_capacity: bool = True,
    ) -> tuple[torch.Tensor, list[StageMetrics]]:
        enc = self.encoder(hidden, attention_mask=attention_mask)
        routing = self.router(enc, attention_mask=attention_mask)

        cap = (
            self.config.chunk_capacity(enc.size(1), self.stage_idx)
            if use_static_capacity
            else None
        )
        chunked = self.chunker(
            enc,
            routing.boundary_mask,
            routing.boundary_prob,
            capacity=cap,
        )

        inner_in = self._pad_to_inner(chunked.chunk_hidden)
        if isinstance(self.main_network, (HNetStage, HNetMainTransformer)):
            inner_out, inner_metrics = self.main_network(
                inner_in,
                attention_mask=chunked.chunk_mask,
                use_static_capacity=use_static_capacity,
            )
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
        )

        ste_scale = ste_ones(routing.selected_prob).to(dtype=dechunked.dtype).unsqueeze(-1)
        residual = self.residual_proj(enc.to(dtype=self.residual_proj.weight.dtype)).to(dtype=enc.dtype)
        dec_in = residual + dechunked * ste_scale
        if attention_mask is not None:
            dec_in = dec_in.masked_fill(~attention_mask.bool().unsqueeze(-1), 0.0)

        out = self.decoder(dec_in, attention_mask=attention_mask)

        r_loss = ratio_loss(
            routing.boundary_mask,
            routing.boundary_prob,
            self.target_ratio,
            attention_mask=attention_mask,
        )
        if attention_mask is not None:
            valid = attention_mask.float()
            denom = valid.sum().clamp_min(1.0)
            b_frac = (routing.boundary_mask.float() * valid).sum() / denom
            m_prob = (routing.boundary_prob.float() * valid).sum() / denom
        else:
            b_frac = routing.boundary_mask.float().mean()
            m_prob = routing.boundary_prob.float().mean()
        comp_ratio = 1.0 / b_frac.clamp_min(1e-6)

        metric = StageMetrics(
            stage_idx=self.stage_idx,
            ratio_loss=r_loss,
            boundary_fraction=b_frac,
            mean_prob=m_prob,
            compression_ratio=comp_ratio,
            boundary_mask=routing.boundary_mask,
            boundary_prob=routing.boundary_prob,
        )
        return out, [metric, *inner_metrics]


class TernaryHNetModel(nn.Module):
    """PyTorch mirror of :class:`hnet.mlx_model.MLXTernaryHNetModel`."""

    def __init__(
        self,
        config: TernaryHNetConfig,
        *,
        main_network: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.byte_embeddings = nn.Embedding(config.vocab_size, config.byte_dim)
        self.backbone = HNetStage(config, stage_idx=0, main_network=main_network)
        self.output_norm = nn.RMSNorm(config.byte_dim)
        self.output_head = nn.Linear(config.byte_dim, config.vocab_size, bias=False)

    def embed_bytes(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        safe_ids = input_ids
        if self.config.pad_id >= 0:
            safe_ids = input_ids.masked_fill(input_ids == self.config.pad_id, 0)
        embeds = self.byte_embeddings(safe_ids)
        if attention_mask is not None:
            embeds = embeds.masked_fill(~attention_mask.bool().unsqueeze(-1), 0.0)
        return embeds

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        use_static_capacity: bool = True,
    ) -> TernaryHNetOutput:
        if attention_mask is None and self.config.pad_id >= 0:
            attention_mask = input_ids != self.config.pad_id

        embeds = self.embed_bytes(input_ids, attention_mask)
        hidden, stage_metrics = self.backbone(
            embeds,
            attention_mask=attention_mask,
            use_static_capacity=use_static_capacity,
        )
        decoder_hidden = self.output_norm(hidden)
        if attention_mask is not None:
            decoder_hidden = decoder_hidden.masked_fill(~attention_mask.bool().unsqueeze(-1), 0.0)
        logits = self.output_head(decoder_hidden)

        total_ratio_loss = sum(
            (m.ratio_loss for m in stage_metrics),
            torch.zeros((), dtype=torch.float32, device=input_ids.device),
        )
        return TernaryHNetOutput(
            logits=logits,
            total_ratio_loss=total_ratio_loss,
            stage_metrics=stage_metrics,
            decoder_hidden=decoder_hidden,
        )
