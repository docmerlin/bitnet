"""Controlled 2-Part A/B: Per-Expert Engram on RFMoE (Pretraining + Phase-4 Cold Append).

Part A — Multi-Domain Pretraining (8.19 MB Text/Math/Code, ~11M BitLoom-3S Mamba-3 + RFMoE-Zipf + #1 Stage-0):
  1. ``baseline_shared``        : Shared #2 Core L0 Engram (vocab=4096, head_dim=16 -> 262K table params)
  2. ``per_expert_private``     : Private Engram table per (layer, expert) (4L x 8E = 32 tables,
                                  param-matched 262K table params), gated by each expert's RFMoE gate_e
  3. ``shared_per_expert_gate`` : Single shared Core Engram table (262K, zero fragmentation) + tiny
                                  per-expert context-gated read projection inside every RFMoE layer

Part B — Phase-4 Frozen-Base Cold-Expert Append (French Wikipedia + mandatory 15% Old replay):
  Starts from trained ``baseline_shared``, freezes 100% of base weights, appends +2 cold experts/layer (E=8->10):
  1. ``cold_rfmoe_only``         : Standard Phase-4 cold RFMoE experts only
  2. ``cold_rfmoe_core_engram``  : +2 cold experts + private Core-level Engram gated strictly by cold gate_stack[8:10]
  3. ``cold_rfmoe_stage0_engram``: +2 cold experts + private Stage-0 byte-rate gated Engram adapter (trained w/ 15% replay)
"""

from __future__ import annotations

import argparse
from contextvars import ContextVar
import gc
import json
import math
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, os.getcwd())

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from blt.mlx_data import ByteCorpus
from blt.ngram_hash import hash_bases
from benchmarks.exp_bitloom_phase4_extensible import _load_french_val_slices
from benchmarks.long_horizon_2v3 import evaluate_domains_detailed
from benchmarks.train_multidomain_curve import _load_val_slices
from hnet.mlx_layers import MLXCoreByteEngram, _rolling_byte_ngram_hashes
from hnet.mlx_main import append_bitloom_rfmoe_experts, bitloom_config, build_bitloom, main_config_for
from hnet.mlx_train import HNetTrainingConfig, MLXHNetTrainer, load_hnet_model

_active_rfmoe_engram_ctx: ContextVar[dict | None] = ContextVar("_active_rfmoe_engram_ctx", default=None)


_TRANSIENT_SUFFIXES = (
    ".last_gate",
    ".last_gate_mask",
    ".last_usage",
    ".last_fire_rate",
    ".last_density",
    ".last_score_mean",
    ".usage_ema",
    ".memory_m",
    ".memory_z",
    ".memory_initialized",
)


def _snapshot_base_params(model) -> dict[str, np.ndarray]:
    return {
        k: np.asarray(v.astype(mx.float32)).copy()
        for k, v in tree_flatten(model.parameters())
        if not k.endswith(_TRANSIENT_SUFFIXES)
    }


def _verify_base_unchanged(model, snap: dict[str, np.ndarray]) -> None:
    cur = dict(tree_flatten(model.parameters()))
    mutated = []
    for k, old in snap.items():
        if k not in cur:
            continue
        if not np.array_equal(np.asarray(cur[k].astype(mx.float32)), old):
            mutated.append(k)
    assert not mutated, f"Frozen base params mutated ({len(mutated)}): {mutated[:5]}"


def _shift_new_expert_biases(model, n_old_exp: int, delta: float) -> None:
    if delta == 0.0:
        return
    for blk in model.inner_main_network.backbone.blocks:
        if blk.moe is not None:
            for exp in blk.moe.experts[n_old_exp:]:
                exp.bias = exp.bias + mx.array(delta, dtype=exp.bias.dtype)
            mx.eval([exp.bias for exp in blk.moe.experts[n_old_exp:]])


class PerExpertPrivateEngram(nn.Module):
    """Private hash table per expert inside one RFMoE layer, gated by RFMoE gate_stack[e]."""

    def __init__(
        self,
        num_experts: int,
        core_dim: int,
        *,
        sizes: tuple[int, ...] = (3, 4, 5, 6),
        vocab_size: int = 256,
        head_dim: int = 8,
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.core_dim = int(core_dim)
        self.sizes = tuple(sorted(int(s) for s in sizes))
        self.max_size = max(self.sizes)
        self.vocab_size = int(vocab_size)
        self.head_dim = int(head_dim)
        self.mem_dim = len(self.sizes) * self.head_dim
        self.total_mem_dim = self.num_experts * self.mem_dim
        self.bases = hash_bases(self.max_size)
        self.embedding = nn.Embedding(self.num_experts * len(self.sizes) * self.vocab_size, self.head_dim)
        # Zero-init val_proj so cold-append starts with exact 0.0 perturbation.
        self.val_proj = mx.zeros((self.num_experts, self.core_dim, self.mem_dim), dtype=mx.float32)

    def byte_memory(self, hash_ids: mx.array, attention_mask: mx.array | None = None) -> mx.array:
        indices, valid = _rolling_byte_ngram_hashes(
            hash_ids, self.sizes, self.vocab_size, self.bases, attention_mask=attention_mask
        )
        s_len = len(self.sizes)
        s_off = (mx.arange(s_len, dtype=indices.dtype) * self.vocab_size)[None, :, None, None]
        e_off = (mx.arange(self.num_experts, dtype=indices.dtype) * (s_len * self.vocab_size))[:, None, None, None]
        full_idx = indices[None, :, :, :] + s_off + e_off  # [E, S, B, L]
        gathered = self.embedding(full_idx)  # [E, S, B, L, head_dim]
        gathered = mx.where(valid[None, :, :, :, None], gathered, 0.0)
        b_sz, l_sz = hash_ids.shape
        return (
            gathered.transpose(2, 3, 0, 1, 4)
            .reshape(b_sz, l_sz, self.total_mem_dim)
            .astype(mx.float32)
        )

    def contribute(self, chunk_mem: mx.array, gate_stack: mx.array) -> mx.array:
        """chunk_mem: [T, E * mem_dim], gate_stack: [E, T] -> [T, core_dim]."""
        t_len = chunk_mem.shape[0]
        cm = chunk_mem.reshape(t_len, self.num_experts, self.mem_dim).astype(self.val_proj.dtype)
        proj = mx.einsum("tem,edm->ted", cm, self.val_proj)
        g = gate_stack.transpose(1, 0)[..., None].astype(proj.dtype)
        return mx.sum(g * proj, axis=1)


class PerExpertSharedGate(nn.Module):
    """Parameter-matched per-expert context-gated reader into a single shared Core Engram.

    Uses one shared key projection per layer plus per-expert query modulation [E, D]
    and low-rank per-expert value bottleneck (mem_dim -> rank -> D), keeping total
    overhead ~200K params across all 4 layers x 8 experts.
    """

    def __init__(self, num_experts: int, mem_dim: int, core_dim: int, rank: int = 16) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.mem_dim = int(mem_dim)
        self.core_dim = int(core_dim)
        self.rank = int(rank)
        self.key_proj = nn.Linear(mem_dim, core_dim, bias=False)
        self.expert_q = mx.ones((num_experts, core_dim), dtype=mx.float32)
        self.val_in = mx.random.normal((num_experts, rank, mem_dim)) * (mem_dim ** -0.5)
        self.val_out = mx.zeros((num_experts, core_dim, rank))

    def contribute(self, flat_x: mx.array, chunk_mem: mx.array, gate_stack: mx.array) -> mx.array:
        cm = chunk_mem.astype(self.key_proj.weight.dtype)
        x = flat_x.astype(self.key_proj.weight.dtype)
        k = self.key_proj(cm).astype(mx.float32)  # [T, D]
        k = k / mx.sqrt(mx.mean(k * k, axis=-1, keepdims=True) + 1e-5)
        q_base = x.astype(mx.float32)
        q_base = q_base / mx.sqrt(mx.mean(q_base * q_base, axis=-1, keepdims=True) + 1e-5)
        # Per-expert modulated query-key score: [T, E]
        q_exp = q_base[:, None, :] * self.expert_q.astype(mx.float32)[None, :, :]
        score = mx.sum(q_exp * k[:, None, :], axis=-1) / math.sqrt(float(self.core_dim))
        score = mx.sign(score) * mx.sqrt(mx.maximum(mx.abs(score), 1e-6))
        ctx_gate = mx.sigmoid(score).astype(x.dtype)[..., None]  # [T, E, 1]
        # Low-rank per-expert value: [T, E, r] -> [T, E, D]
        mid = mx.einsum("tm,erm->ter", cm, self.val_in.astype(x.dtype))
        vals = mx.einsum("ter,edr->ted", mid, self.val_out.astype(x.dtype))
        g = gate_stack.transpose(1, 0)[..., None].astype(x.dtype)
        return mx.sum((g * ctx_gate) * vals, axis=1)


class Stage0GatedEngramAdapter(nn.Module):
    """Private Stage-0 byte-rate gated Engram adapter for Phase-4 domain append (zero-init)."""

    def __init__(
        self,
        byte_dim: int,
        *,
        sizes: tuple[int, ...] = (3, 4, 5, 6),
        vocab_size: int = 4096,
        head_dim: int = 16,
    ) -> None:
        super().__init__()
        self.byte_dim = int(byte_dim)
        self.sizes = tuple(sorted(int(s) for s in sizes))
        self.max_size = max(self.sizes)
        self.vocab_size = int(vocab_size)
        self.head_dim = int(head_dim)
        self.mem_dim = len(self.sizes) * self.head_dim
        self.bases = hash_bases(self.max_size)
        self.embedding = nn.Embedding(len(self.sizes) * self.vocab_size, self.head_dim)
        self.gate_proj = nn.Linear(byte_dim, 1, bias=True)
        self.gate_proj.bias = mx.array([-2.0], dtype=mx.float32)
        self.val_proj = nn.Linear(self.mem_dim, byte_dim, bias=False)
        self.val_proj.weight = mx.zeros_like(self.val_proj.weight)

    def __call__(self, h: mx.array, hash_ids: mx.array, attention_mask: mx.array | None = None) -> mx.array:
        indices, valid = _rolling_byte_ngram_hashes(
            hash_ids, self.sizes, self.vocab_size, self.bases, attention_mask=attention_mask
        )
        offsets = (mx.arange(len(self.sizes), dtype=indices.dtype) * self.vocab_size)[:, None, None]
        gathered = self.embedding(indices + offsets)
        gathered = mx.where(valid[..., None], gathered, 0.0)
        mem = gathered.transpose(1, 2, 0, 3).reshape(h.shape[0], h.shape[1], self.mem_dim).astype(h.dtype)
        g = mx.sigmoid(self.gate_proj(h.astype(self.gate_proj.weight.dtype))).astype(h.dtype)
        return h + g * self.val_proj(mem)


class ThresholdGatedByteEngram(nn.Module):
    """RFMoE-style contextual ReLU(||A·norm(h)|| - bias) threshold-gated byte Engram.

    Fixes both flaws of the naive Stage-0 sigmoid gate:
      1. Exact hard shutoff: ``ReLU(score - bias) == 0.0`` when ``score <= bias`` (zero Old drift).
      2. Contextual gating: reads multi-byte causal hidden state ``h`` (after Stage-0 Mamba-3
         encoder or decoder) so the gate reliably distinguishes French vs. English/Math/Code.
    """

    def __init__(
        self,
        byte_dim: int,
        *,
        rank: int = 16,
        sizes: tuple[int, ...] = (3, 4, 5, 6),
        vocab_size: int = 4096,
        head_dim: int = 16,
        theta: float = 0.01,
    ) -> None:
        super().__init__()
        self.byte_dim = int(byte_dim)
        self.rank = int(rank)
        self.sizes = tuple(sorted(int(s) for s in sizes))
        self.max_size = max(self.sizes)
        self.vocab_size = int(vocab_size)
        self.head_dim = int(head_dim)
        self.mem_dim = len(self.sizes) * self.head_dim
        self.bases = hash_bases(self.max_size)
        self.embedding = nn.Embedding(len(self.sizes) * self.vocab_size, self.head_dim)
        self.a_gate = nn.Linear(byte_dim, rank, bias=False)
        self.bias = mx.array([float(theta)], dtype=mx.float32)
        self.val_proj = nn.Linear(self.mem_dim, byte_dim, bias=False)
        self.val_proj.weight = mx.zeros_like(self.val_proj.weight)
        self.last_fire_rate = mx.array(0.0, dtype=mx.float32)
        self.last_score_mean = mx.array(0.0, dtype=mx.float32)
        self.freeze(keys=["bias", "last_fire_rate", "last_score_mean"])

    def __call__(self, h: mx.array, hash_ids: mx.array, attention_mask: mx.array | None = None) -> mx.array:
        indices, valid = _rolling_byte_ngram_hashes(
            hash_ids, self.sizes, self.vocab_size, self.bases, attention_mask=attention_mask
        )
        offsets = (mx.arange(len(self.sizes), dtype=indices.dtype) * self.vocab_size)[:, None, None]
        gathered = self.embedding(indices + offsets)
        gathered = mx.where(valid[..., None], gathered, 0.0)
        mem = gathered.transpose(1, 2, 0, 3).reshape(h.shape[0], h.shape[1], self.mem_dim).astype(h.dtype)

        hf = h.astype(mx.float32)
        h_norm = (hf / mx.sqrt(mx.mean(hf * hf, axis=-1, keepdims=True) + 1e-6)).astype(self.a_gate.weight.dtype)
        z = self.a_gate(h_norm).astype(mx.float32)
        raw_score = mx.sqrt(mx.sum(z * z, axis=-1) + 1e-12)
        gate = mx.maximum(raw_score - self.bias.astype(mx.float32), 0.0)
        self.last_fire_rate = mx.mean((gate > 0.0).astype(mx.float32))
        self.last_score_mean = mx.mean(raw_score)
        return h + gate[..., None].astype(h.dtype) * self.val_proj(mem)


class SignedThresholdByteEngram(nn.Module):
    """Signed contextual ReLU(w·norm(h) - bias) threshold-gated private byte Engram.

    Unlike an unsigned L2 norm ||A·h|| >= 0 (which forces A to be orthogonal to all old
    domains), a signed linear hyperplane w·norm(h) can push old domains strictly negative
    (exact 0.0 via ReLU even during training with 15% replay) while pushing the new
    domain strongly positive.
    """

    def __init__(
        self,
        byte_dim: int,
        *,
        sizes: tuple[int, ...] = (3, 4, 5, 6),
        vocab_size: int = 4096,
        head_dim: int = 16,
        init_bias: float = 0.5,
    ) -> None:
        super().__init__()
        self.byte_dim = int(byte_dim)
        self.sizes = tuple(sorted(int(s) for s in sizes))
        self.max_size = max(self.sizes)
        self.vocab_size = int(vocab_size)
        self.head_dim = int(head_dim)
        self.mem_dim = len(self.sizes) * self.head_dim
        self.bases = hash_bases(self.max_size)
        self.embedding = nn.Embedding(len(self.sizes) * self.vocab_size, self.head_dim)
        self.gate_w = nn.Linear(byte_dim, 1, bias=False)
        self.bias = mx.array([float(init_bias)], dtype=mx.float32)
        self.val_proj = nn.Linear(self.mem_dim, byte_dim, bias=False)
        self.val_proj.weight = mx.zeros_like(self.val_proj.weight)
        self.last_fire_rate = mx.array(0.0, dtype=mx.float32)
        self.last_score_mean = mx.array(0.0, dtype=mx.float32)
        self.freeze(keys=["bias", "last_fire_rate", "last_score_mean"])

    def __call__(self, h: mx.array, hash_ids: mx.array, attention_mask: mx.array | None = None) -> mx.array:
        indices, valid = _rolling_byte_ngram_hashes(
            hash_ids, self.sizes, self.vocab_size, self.bases, attention_mask=attention_mask
        )
        offsets = (mx.arange(len(self.sizes), dtype=indices.dtype) * self.vocab_size)[:, None, None]
        gathered = self.embedding(indices + offsets)
        gathered = mx.where(valid[..., None], gathered, 0.0)
        mem = gathered.transpose(1, 2, 0, 3).reshape(h.shape[0], h.shape[1], self.mem_dim).astype(h.dtype)

        hf = h.astype(mx.float32)
        h_norm = (hf / mx.sqrt(mx.mean(hf * hf, axis=-1, keepdims=True) + 1e-6)).astype(self.gate_w.weight.dtype)
        # Signed score in (-inf, +inf): old domains get pushed negative -> exact 0.0!
        raw_score = self.gate_w(h_norm).astype(mx.float32)[..., 0]
        gate = mx.maximum(raw_score - self.bias.astype(mx.float32), 0.0)
        self.last_fire_rate = mx.mean((gate > 0.0).astype(mx.float32))
        self.last_score_mean = mx.mean(raw_score)
        return h + gate[..., None].astype(h.dtype) * self.val_proj(mem)


class _PerExpertPrivateCoreHook(nn.Module):
    """Drop-in replacement for model.core_engram that pools private per-expert Engrams for all layers."""

    def __init__(self, layer_engrams: list[PerExpertPrivateEngram]) -> None:
        super().__init__()
        self.layer_engrams = layer_engrams
        self.max_size = max(e.max_size for e in layer_engrams)
        self.mem_dim = sum(e.total_mem_dim for e in layer_engrams)

    def byte_memory(self, input_ids: mx.array, *, history=None, attention_mask=None) -> mx.array:
        parts = [e.byte_memory(input_ids, attention_mask=attention_mask) for e in self.layer_engrams]
        return mx.concatenate(parts, axis=-1)

    @staticmethod
    def pool_chunks(cum_mem, end_byte, chunk_mask=None, cum_cnt=None):
        return MLXCoreByteEngram.pool_chunks(cum_mem, end_byte, chunk_mask=chunk_mask, cum_cnt=cum_cnt)

    def __call__(self, hidden: mx.array, chunk_mem: mx.array, *, chunk_mask=None) -> mx.array:
        # Split chunk_mem per layer and publish to RFMoE layers via ContextVar (no L0 addition).
        mems = []
        off = 0
        for eng in self.layer_engrams:
            mems.append(chunk_mem[..., off : off + eng.total_mem_dim])
            off += eng.total_mem_dim
        _active_rfmoe_engram_ctx.set({"layer_mems": mems})
        return hidden


class _SharedGateCoreHook(nn.Module):
    """Wraps base MLXCoreByteEngram and publishes pooled shared chunk_mem to per-expert gates."""

    def __init__(self, base_engram: MLXCoreByteEngram, layer_gates: list[PerExpertSharedGate]) -> None:
        super().__init__()
        self.base_engram = base_engram
        self.layer_gates = layer_gates
        self.max_size = base_engram.max_size
        self.mem_dim = base_engram.mem_dim

    def byte_memory(self, input_ids: mx.array, *, history=None, attention_mask=None) -> mx.array:
        return self.base_engram.byte_memory(input_ids, history=history, attention_mask=attention_mask)

    @staticmethod
    def pool_chunks(cum_mem, end_byte, chunk_mask=None, cum_cnt=None):
        return MLXCoreByteEngram.pool_chunks(cum_mem, end_byte, chunk_mask=chunk_mask, cum_cnt=cum_cnt)

    def __call__(self, hidden: mx.array, chunk_mem: mx.array, *, chunk_mask=None) -> mx.array:
        _active_rfmoe_engram_ctx.set({"shared_mem": chunk_mem})
        return self.base_engram(hidden, chunk_mem, chunk_mask=chunk_mask)


class _ColdAppendCoreHook(nn.Module):
    """Wraps frozen base MLXCoreByteEngram + trainable private Engrams for appended cold experts."""

    def __init__(self, base_engram: MLXCoreByteEngram, cold_engrams: list[PerExpertPrivateEngram]) -> None:
        super().__init__()
        self.base_engram = base_engram
        self.cold_engrams = cold_engrams
        self.base_mem_dim = base_engram.mem_dim
        self.max_size = max(base_engram.max_size, *(e.max_size for e in cold_engrams))
        self.mem_dim = self.base_mem_dim + sum(e.total_mem_dim for e in cold_engrams)

    def byte_memory(self, input_ids: mx.array, *, history=None, attention_mask=None) -> mx.array:
        base_m = self.base_engram.byte_memory(input_ids, history=history, attention_mask=attention_mask)
        cold_m = [e.byte_memory(input_ids, attention_mask=attention_mask) for e in self.cold_engrams]
        return mx.concatenate([base_m, *cold_m], axis=-1)

    @staticmethod
    def pool_chunks(cum_mem, end_byte, chunk_mask=None, cum_cnt=None):
        return MLXCoreByteEngram.pool_chunks(cum_mem, end_byte, chunk_mask=chunk_mask, cum_cnt=cum_cnt)

    def __call__(self, hidden: mx.array, chunk_mem: mx.array, *, chunk_mask=None) -> mx.array:
        base_cm = chunk_mem[..., : self.base_mem_dim]
        mems = []
        off = self.base_mem_dim
        for eng in self.cold_engrams:
            mems.append(chunk_mem[..., off : off + eng.total_mem_dim])
            off += eng.total_mem_dim
        _active_rfmoe_engram_ctx.set({"layer_mems": mems})
        return self.base_engram(hidden, base_cm, chunk_mask=chunk_mask)


def _install_engram_hooks(model, mode: str, *, cold_slice: slice | None = None) -> None:
    blocks = model.inner_main_network.backbone.blocks
    core_dim = model.config.main_dim
    n_layers = len(blocks)
    n_exp = len(blocks[0].moe.experts)

    if mode == "baseline_shared" or mode == "cold_rfmoe_only":
        return

    if mode == "per_expert_private":
        # Parameter-matched to baseline core_engram (4 * 4096 * 16 = 262,144 table params):
        # 4 layers * 8 experts * 4 sizes * 256 vocab * 8 head_dim = 262,144 table params.
        engrams = [
            PerExpertPrivateEngram(n_exp, core_dim, sizes=(3, 4, 5, 6), vocab_size=256, head_dim=8)
            for _ in range(n_layers)
        ]
        model.core_engram = _PerExpertPrivateCoreHook(engrams)
    elif mode == "shared_per_expert_gate":
        gates = [PerExpertSharedGate(n_exp, model.core_engram.mem_dim, core_dim) for _ in range(n_layers)]
        model.core_engram = _SharedGateCoreHook(model.core_engram, gates)
    elif mode == "cold_rfmoe_core_engram":
        assert cold_slice is not None
        n_cold = cold_slice.stop - cold_slice.start
        # 4 layers * 2 cold experts * 4 sizes * 1024 vocab * 8 head_dim = 262,144 table params.
        engrams = [
            PerExpertPrivateEngram(n_cold, core_dim, sizes=(3, 4, 5, 6), vocab_size=1024, head_dim=8)
            for _ in range(n_layers)
        ]
        model.core_engram = _ColdAppendCoreHook(model.core_engram, engrams)
    elif mode == "cold_rfmoe_stage0_engram":
        # Same 262,144 private table params placed at Stage-0 raw byte rate (naive sigmoid).
        adapter = Stage0GatedEngramAdapter(
            model.config.byte_dim, sizes=(3, 4, 5, 6), vocab_size=4096, head_dim=16
        )
        model.stage0_cold_engram = adapter
        orig_embed_bytes = model.embed_bytes

        def _wrapped_embed_bytes(input_ids: mx.array, attention_mask: mx.array | None = None) -> mx.array:
            h = orig_embed_bytes(input_ids, attention_mask)
            h = model.stage0_cold_engram(h, model._hash_ids(input_ids, attention_mask), attention_mask=attention_mask)
            if attention_mask is not None:
                h = mx.where(attention_mask.astype(mx.bool_)[..., None], h, 0.0)
            return h

        model.embed_bytes = _wrapped_embed_bytes
        return
    elif mode in ("cold_s0_enc_relu_engram", "cold_s0_dec_relu_engram", "cold_s0_dec_signed_engram"):
        # Contextual threshold-gated private byte Engram (L2-norm ReLU vs signed hyperplane ReLU).
        if mode == "cold_s0_dec_signed_engram":
            adapter = SignedThresholdByteEngram(
                model.config.byte_dim, sizes=(3, 4, 5, 6), vocab_size=4096, head_dim=16, init_bias=0.25
            )
        else:
            adapter = ThresholdGatedByteEngram(
                model.config.byte_dim, rank=16, sizes=(3, 4, 5, 6), vocab_size=4096, head_dim=16, theta=0.01
            )
        model.stage0_cold_engram = adapter
        orig_embed_bytes = model.embed_bytes

        def _capture_hash_ids(input_ids: mx.array, attention_mask: mx.array | None = None) -> mx.array:
            _active_rfmoe_engram_ctx.set(
                {"hash_ids": model._hash_ids(input_ids, attention_mask), "mask": attention_mask}
            )
            return orig_embed_bytes(input_ids, attention_mask)

        model.embed_bytes = _capture_hash_ids

        if mode == "cold_s0_enc_relu_engram":
            # Hook right after Stage-0 Mamba-3 encoder (full causal multi-byte context, pre-chunking!)
            orig_enc_blocks = model.backbone.encoder.blocks[-1]
            orig_blk_call = type(orig_enc_blocks).__call__

            class _HookedLastEnc(type(orig_enc_blocks)):
                pass

            # Cleanest: wrap model.backbone.encoder as a tiny nn.Module delegating to original encoder
            class _PostEncWrapper(nn.Module):
                def __init__(self, enc, eng):
                    super().__init__()
                    self.enc = enc
                    self.eng = eng
                    self.mixer = enc.mixer
                    self.dim = enc.dim
                    self.blocks = enc.blocks

                def __call__(self, x, *, attention_mask=None):
                    h = self.enc(x, attention_mask=attention_mask)
                    ctx = _active_rfmoe_engram_ctx.get()
                    if ctx is not None:
                        h = self.eng(h, ctx["hash_ids"], attention_mask=ctx["mask"])
                        if attention_mask is not None:
                            h = mx.where(attention_mask.astype(mx.bool_)[..., None], h, 0.0)
                    return h

            model.backbone.encoder = _PostEncWrapper(model.backbone.encoder, adapter)
        else:
            # Hook right after Stage-0 Mamba-3 decoder (full 3-stage + core + decoder context!)
            class _PostDecWrapper(nn.Module):
                def __init__(self, dec, eng):
                    super().__init__()
                    self.dec = dec
                    self.eng = eng
                    self.mixer = dec.mixer
                    self.dim = dec.dim
                    self.blocks = dec.blocks

                def __call__(self, x, *, attention_mask=None):
                    h = self.dec(x, attention_mask=attention_mask)
                    ctx = _active_rfmoe_engram_ctx.get()
                    if ctx is not None:
                        h = self.eng(h, ctx["hash_ids"], attention_mask=ctx["mask"])
                        if attention_mask is not None:
                            h = mx.where(attention_mask.astype(mx.bool_)[..., None], h, 0.0)
                    return h

            model.backbone.decoder = _PostDecWrapper(model.backbone.decoder, adapter)
        return
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Hook MLXRFMoE._metal_forward on each layer to add the per-expert Engram contribution!
    for l_idx, blk in enumerate(blocks):
        moe = blk.moe
        orig_fwd = moe._metal_forward

        def _make_wrapped(orig, layer_i):
            def _wrapped(x: mx.array):
                out, gate_stack, active_mean, raw_score = orig(x)
                ctx = _active_rfmoe_engram_ctx.get()
                if ctx is not None:
                    if mode == "per_expert_private":
                        cm = ctx["layer_mems"][layer_i]
                        flat_cm = cm.reshape(-1, cm.shape[-1])
                        delta = model.core_engram.layer_engrams[layer_i].contribute(flat_cm, gate_stack)
                        out = out + delta.reshape(out.shape).astype(out.dtype)
                    elif mode == "shared_per_expert_gate":
                        cm = ctx["shared_mem"]
                        flat_cm = cm.reshape(-1, cm.shape[-1])
                        flat_x = x.reshape(-1, x.shape[-1])
                        delta = model.core_engram.layer_gates[layer_i].contribute(flat_x, flat_cm, gate_stack)
                        out = out + delta.reshape(out.shape).astype(out.dtype)
                    elif mode == "cold_rfmoe_core_engram":
                        cm = ctx["layer_mems"][layer_i]
                        flat_cm = cm.reshape(-1, cm.shape[-1])
                        delta = model.core_engram.cold_engrams[layer_i].contribute(flat_cm, gate_stack[cold_slice])
                        out = out + delta.reshape(out.shape).astype(out.dtype)
                return out, gate_stack, active_mean, raw_score

            return _wrapped

        moe._metal_forward = _make_wrapped(orig_fwd, l_idx)


def _count_params(model) -> int:
    return int(sum(v.size for _, v in tree_flatten(model.trainable_parameters())))


def _build_base_model(mode: str, seed: int):
    mx.random.seed(seed)
    cfg = bitloom_config(
        num_stages=3,
        stage_dims=(128, 160, 192, 256),
        encoder_layers=(2, 1, 1),
        decoder_layers=(2, 1, 1),
        target_ratios=(2.5, 2.5, 2.5),
        capacity_factor=1.2,
        capacity_align=8,
        mixer="mamba3",
        mamba_d_state=32,
        mamba_head_dim=32,
        mamba_chunk_size=64,
        n_layers_main=4,
        n_heads_main=4,
        ffn_multiplier_main=2.5,
        mtp_depth=0,
        byte_ngram_embeddings=True,
        byte_ngram_vocab_size=8192,
        byte_ngram_dim=32,
        core_engram=True,
        core_engram_vocab_size=4096,
        core_engram_head_dim=16,
    )
    main_cfg = main_config_for(
        cfg,
        num_loops=1,
        block_size=1,
        path_window_size=128,
        ffn_subln=True,
        use_rfmoe=True,
        rfmoe_num_experts=8,
        rfmoe_expert_dim=256,
        rfmoe_rank=16,
        rfmoe_theta=0.01,
        rfmoe_backend="metal",
        rfmoe_norm_scores=True,
    )
    model = build_bitloom(
        cfg,
        main_cfg,
        span_conditioning=True,
        adaptive_looping=False,
        identity_path_gate=True,
        hard_concrete_gate=True,
        mod_loop_capacity=None,
        hidden_loop_gate=False,
    )
    _install_engram_hooks(model, mode)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    return model


def run_part_a_arm(
    mode: str,
    train_files: list[str],
    val_slices: dict[str, list[mx.array]],
    *,
    steps: int,
    batch_size: int,
    grad_accum: int,
    seq_len: int,
    seed: int,
    save_dir: Path | None = None,
) -> dict:
    mx.clear_cache()
    mx.reset_peak_memory()
    model = _build_base_model(mode, seed)
    n_params = _count_params(model)
    corpus = ByteCorpus(train_files, seq_len=seq_len, offset=model.config.offset)
    trainer = MLXHNetTrainer(
        model,
        corpus,
        HNetTrainingConfig(
            steps=steps,
            batch_size=batch_size,
            grad_accumulation_steps=grad_accum,
            learning_rate=1.2e-3,
            fallback_learning_rate=4e-4,
            weight_decay=0.05,
            warmup_steps=max(20, steps // 10),
            grad_clip=1.0,
            mud_eight_bit=True,
            mud_momentum_start=0.85,
            mud_momentum_warmup=max(20, steps // 10),
            mud_max_row_rms=0.5,
            compile_step=True,
            seed=seed,
            mod_ratio_loss_weight=0.0,
            mtp_loss_coef=0.0,
            rfmoe_density_target=0.25,
            rfmoe_bias_controller=True,
            rfmoe_bias_lr=0.05,
            rfmoe_use_zipf_bias=True,
            rfmoe_zipf_s=1.0,
            rfmoe_uniform_alpha=0.1,
            rfmoe_curriculum_ratio=0.1,
            rfmoe_diversity_coef=0.01,
        ),
    )

    bytes_per_step = batch_size * grad_accum * seq_len
    bps_list: list[float] = []
    wall = 0.0
    print(
        f"\n=== PART A: {mode} (params={n_params/1e6:.2f}M, {steps} steps = {steps*bytes_per_step/1e6:.2f} MB) ===",
        flush=True,
    )
    for s in range(steps):
        t0 = time.perf_counter()
        row = trainer.step(s)
        dt = time.perf_counter() - t0
        wall += dt
        bps = bytes_per_step / max(dt, 1e-9)
        if s >= 5:
            bps_list.append(bps)
        if (s + 1) in (steps // 2, steps):
            v = evaluate_domains_detailed(model, val_slices)
            d = v["domains"]
            print(
                f"  [step {s+1:3d}/{steps}] ({(s+1)*bytes_per_step/1e6:.2f} MB, {wall:.1f}s) | "
                f"VAL={v['overall_bpb']:.3f} (T={d['text']['bpb']:.3f} M={d['math']['bpb']:.3f} C={d['code']['bpb']:.3f}) | "
                f"comp={v['overall_total_comp']:.1f}x rf_d={row['rfmoe_density']:.2f} | {bps/1e3:.1f} KB/s",
                flush=True,
            )

    final_v = evaluate_domains_detailed(model, val_slices)
    d = final_v["domains"]
    peak_gib = mx.get_peak_memory() / (1024 ** 3)
    steady_bps = float(np.median(bps_list)) if bps_list else 0.0
    if save_dir is not None:
        trainer.save(save_dir)
    res = {
        "mode": mode,
        "params": n_params,
        "val_bpb": final_v["overall_bpb"],
        "text_bpb": d["text"]["bpb"],
        "math_bpb": d["math"]["bpb"],
        "code_bpb": d["code"]["bpb"],
        "comp": final_v["overall_total_comp"],
        "steady_bps": steady_bps,
        "wall_s": wall,
        "peak_gib": peak_gib,
    }
    del trainer, model, corpus
    gc.collect()
    mx.clear_cache()
    return res


def _eval_part_b(model, old_val: dict[str, list[mx.array]], fr_val: list[mx.array], n_old_exp: int) -> dict:
    model.eval()
    old_v = evaluate_domains_detailed(model, old_val)
    has_s0_relu = hasattr(model, "stage0_cold_engram") and isinstance(
        model.stage0_cold_engram, (ThresholdGatedByteEngram, SignedThresholdByteEngram)
    )
    fr_losses = []
    fr_fires = []
    fr_s0_fires = []
    for x in fr_val:
        out = model(x[:, :-1], use_static_capacity=False)
        ce = nn.losses.cross_entropy(out.logits.astype(mx.float32), x[:, 1:], reduction="mean")
        fires = [
            mx.mean(blk.moe.last_fire_rate[n_old_exp:].astype(mx.float32))
            for blk in model.inner_main_network.backbone.blocks
            if blk.moe is not None
        ]
        if has_s0_relu:
            s0f = model.stage0_cold_engram.last_fire_rate
            mx.eval(ce, s0f, *fires)
            fr_s0_fires.append(float(s0f.item()))
        else:
            mx.eval(ce, *fires)
        fr_losses.append(float(ce.item()) / math.log(2.0))
        fr_fires.append(float(np.mean([float(f.item()) for f in fires])))

    old_fires = []
    old_s0_fires = []
    for dom in ("text", "math", "code"):
        for x in old_val[dom][:4]:
            _ = model(x[:, :-1], use_static_capacity=False)
            fires = [
                mx.mean(blk.moe.last_fire_rate[n_old_exp:].astype(mx.float32))
                for blk in model.inner_main_network.backbone.blocks
                if blk.moe is not None
            ]
            if has_s0_relu:
                s0f = model.stage0_cold_engram.last_fire_rate
                mx.eval(s0f, *fires)
                old_s0_fires.append(float(s0f.item()))
            else:
                mx.eval(*fires)
            old_fires.append(float(np.mean([float(f.item()) for f in fires])))

    model.train()
    return {
        "old_bpb": old_v["overall_bpb"],
        "french_bpb": float(np.mean(fr_losses)),
        "fr_fire": float(np.mean(fr_fires)),
        "old_fire": float(np.mean(old_fires)),
        "s0_fr_fire": float(np.mean(fr_s0_fires)) if fr_s0_fires else 0.0,
        "s0_old_fire": float(np.mean(old_s0_fires)) if old_s0_fires else 0.0,
    }


def run_part_b_arm(
    mode: str,
    base_ckpt: Path,
    fr_train: Path,
    old_train_files: list[str],
    old_val: dict[str, list[mx.array]],
    fr_val: list[mx.array],
    *,
    steps: int = 200,
    batch_size: int = 8,
    seq_len: int = 1024,
    seed: int = 42,
) -> dict:
    mx.clear_cache()
    mx.random.seed(seed)
    model = load_hnet_model(base_ckpt, dtype=mx.bfloat16)
    n_old_exp = len(model.inner_main_network.backbone.blocks[0].moe.experts)
    base_snap = _snapshot_base_params(model)
    base_ev = _eval_part_b(model, old_val, fr_val, n_old_exp)

    # Append +2 cold experts with 100% frozen base
    append_bitloom_rfmoe_experts(model, count=2, bias=1e-6, freeze_existing=True)
    if mode != "cold_rfmoe_only":
        _install_engram_hooks(model, mode, cold_slice=slice(n_old_exp, n_old_exp + 2))
        # Cast newly attached Engram modules to bfloat16 while keeping base frozen!
        if mode == "cold_rfmoe_core_engram":
            for eng in model.core_engram.cold_engrams:
                eng.set_dtype(mx.bfloat16)
            model.core_engram.base_engram.freeze(recurse=True)
        elif mode in ("cold_rfmoe_stage0_engram", "cold_s0_enc_relu_engram", "cold_s0_dec_relu_engram", "cold_s0_dec_signed_engram"):
            model.stage0_cold_engram.set_dtype(mx.bfloat16)
            if isinstance(model.stage0_cold_engram, (ThresholdGatedByteEngram, SignedThresholdByteEngram)):
                model.stage0_cold_engram.bias = model.stage0_cold_engram.bias.astype(mx.float32)
                # Ensure wrapper's underlying encoder/decoder stays 100% frozen!
                if mode == "cold_s0_enc_relu_engram":
                    model.backbone.encoder.enc.freeze(recurse=True)
                else:
                    model.backbone.decoder.dec.freeze(recurse=True)
        mx.eval(model.parameters())

    ev0 = _eval_part_b(model, old_val, fr_val, n_old_exp)
    assert abs(ev0["old_bpb"] - base_ev["old_bpb"]) < 1e-3, f"Cold append perturbed base: {ev0} vs {base_ev}"

    # 85% French + 15% Old replay (mandatory negative-domain replay!)
    fr_corpus = ByteCorpus([str(fr_train)], seq_len=seq_len, offset=model.config.offset)
    old_corpus = ByteCorpus(old_train_files, seq_len=seq_len, offset=model.config.offset)

    class _MixedReplayCorpus:
        def __init__(self):
            self.seq_len = seq_len

        def __len__(self):
            return len(fr_corpus)

        def batch(self, indices):
            n = len(indices)
            n_old = max(1, int(round(n * 0.15)))
            n_fr = n - n_old
            b_fr = fr_corpus.batch(indices[:n_fr])
            old_idx = np.abs(indices[n_fr:] * 7919 + 13) % len(old_corpus)
            b_old = old_corpus.batch(old_idx)
            return {
                "tokens": np.concatenate([b_fr["tokens"], b_old["tokens"]], axis=0),
                "mask": np.concatenate([b_fr["mask"], b_old["mask"]], axis=0),
            }

    n_trainable = _count_params(model)
    trainer = MLXHNetTrainer(
        model,
        _MixedReplayCorpus(),
        HNetTrainingConfig(
            steps=steps,
            batch_size=batch_size,
            grad_accumulation_steps=2,
            learning_rate=1.5e-3,
            fallback_learning_rate=6e-4,
            weight_decay=0.02,
            warmup_steps=20,
            grad_clip=1.0,
            mud_eight_bit=True,
            mud_momentum_start=0.85,
            mud_momentum_warmup=20,
            mud_max_row_rms=0.5,
            compile_step=True,
            seed=seed,
            mod_ratio_loss_weight=0.0,
            mtp_loss_coef=0.0,
            rfmoe_bias_controller=False,
            rfmoe_density_eta=0.0,
            rfmoe_density_lambda_init=0.0,
            rfmoe_locality_coef=0.0,
            rfmoe_diversity_coef=0.0,
        ),
    )

    print(
        f"\n=== PART B: {mode} (trainable={n_trainable/1e6:.2f}M, base French={base_ev['french_bpb']:.3f}, Old={base_ev['old_bpb']:.3f}) ===",
        flush=True,
    )
    t0 = time.perf_counter()
    for s in range(steps):
        trainer.step(s)
    wall = time.perf_counter() - t0
    _verify_base_unchanged(model, base_snap)

    sweep = []
    is_relu_s0 = hasattr(model, "stage0_cold_engram") and isinstance(
        model.stage0_cold_engram, (ThresholdGatedByteEngram, SignedThresholdByteEngram)
    )
    db_grid = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0) if is_relu_s0 else (0.0, 2.0, 4.0, 6.0, 9.0)
    for db in db_grid:
        _shift_new_expert_biases(model, n_old_exp, db)
        if is_relu_s0:
            model.stage0_cold_engram.bias = model.stage0_cold_engram.bias + mx.array(db, dtype=mx.float32)
            mx.eval(model.stage0_cold_engram.bias)
        ev = _eval_part_b(model, old_val, fr_val, n_old_exp)
        eng_fr_fire = float(model.stage0_cold_engram.last_fire_rate.item()) if is_relu_s0 else 0.0
        _shift_new_expert_biases(model, n_old_exp, -db)
        if is_relu_s0:
            model.stage0_cold_engram.bias = model.stage0_cold_engram.bias - mx.array(db, dtype=mx.float32)
            mx.eval(model.stage0_cold_engram.bias)
        row = {
            "db": db,
            "french_bpb": ev["french_bpb"],
            "french_gain": base_ev["french_bpb"] - ev["french_bpb"],
            "old_bpb": ev["old_bpb"],
            "old_drift": ev["old_bpb"] - base_ev["old_bpb"],
            "fr_fire": ev["fr_fire"],
            "old_fire": ev["old_fire"],
            "s0_fr_fire": ev["s0_fr_fire"],
            "s0_old_fire": ev["s0_old_fire"],
        }
        sweep.append(row)
        s0_s = f" | s0_fire={row['s0_fr_fire']:.2f}/{row['s0_old_fire']:.2f}" if is_relu_s0 else ""
        print(
            f"  [{mode:24s} db={db:3.1f}] French={row['french_bpb']:.3f} (gain {row['french_gain']:+.3f}) | "
            f"Old={row['old_bpb']:.3f} (drift {row['old_drift']:+.4f}) | fire={row['fr_fire']:.2f}/{row['old_fire']:.2f}{s0_s}",
            flush=True,
        )

    del trainer, model
    gc.collect()
    mx.clear_cache()
    return {
        "mode": mode,
        "trainable_params": n_trainable,
        "wall_s": wall,
        "base_french_bpb": base_ev["french_bpb"],
        "base_old_bpb": base_ev["old_bpb"],
        "sweep": sweep,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="A/B: Per-expert Engram on RFMoE (Pretraining + Phase-4).")
    parser.add_argument("--out-dir", type=str, default="runs/bitloom_rfmoe_engram_exp")
    parser.add_argument("--steps-a", type=int, default=500, help="Part A optimizer steps (x B=8x2x1024 = 8.19 MB)")
    parser.add_argument("--steps-b", type=int, default=200, help="Part B cold-append steps (x B=8x2x1024 = 3.28 MB)")
    parser.add_argument("--part-b-relu-only", action="store_true", help="Reuse saved base_shared_ckpt and test contextual ReLU Stage-0 Engram gates")
    parser.add_argument("--part-b-signed-only", action="store_true", help="Reuse saved base_shared_ckpt and test signed ReLU(w·norm(h)-b) Stage-0 decoder Engram")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path("runs/corpora/bitloom_mix_v1/manifest.json").read_text(encoding="utf-8"))
    val_slices = _load_val_slices(manifest, seq_len=1024, seqs_per_domain=24)
    train_files = manifest["train_files"]

    base_ckpt = out_dir / "base_shared_ckpt"
    out_path = out_dir / "results.json"
    if args.part_b_signed_only and base_ckpt.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"part_a": [], "part_b": []}
        part_a = prev.get("part_a", [])
        part_b = [r for r in prev.get("part_b", []) if r["mode"] != "cold_s0_dec_signed_engram"]
        b_modes = ("cold_s0_dec_signed_engram",)
    elif args.part_b_relu_only and base_ckpt.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"part_a": [], "part_b": []}
        part_a = prev.get("part_a", [])
        part_b = [r for r in prev.get("part_b", []) if r["mode"] not in ("cold_s0_enc_relu_engram", "cold_s0_dec_relu_engram")]
        b_modes = ("cold_s0_enc_relu_engram", "cold_s0_dec_relu_engram")
    else:
        part_a = []
        for mode in ("baseline_shared", "per_expert_private", "shared_per_expert_gate"):
            part_a.append(
                run_part_a_arm(
                    mode,
                    train_files,
                    val_slices,
                    steps=args.steps_a,
                    batch_size=8,
                    grad_accum=2,
                    seq_len=1024,
                    seed=args.seed,
                    save_dir=base_ckpt if mode == "baseline_shared" else None,
                )
            )
        print("\n=== PART A SUMMARY ===", flush=True)
        b_val = part_a[0]["val_bpb"]
        for r in part_a:
            print(
                f"  {r['mode']:24s} ({r['params']/1e6:5.2f}M) | VAL={r['val_bpb']:.3f} ({r['val_bpb']-b_val:+.3f}) "
                f"(T={r['text_bpb']:.3f} M={r['math_bpb']:.3f} C={r['code_bpb']:.3f}) | "
                f"{r['steady_bps']/1e3:.1f} KB/s | {r['peak_gib']:.2f} GiB",
                flush=True,
            )
        part_b = []
        b_modes = (
            "cold_rfmoe_only",
            "cold_rfmoe_core_engram",
            "cold_rfmoe_stage0_engram",
            "cold_s0_enc_relu_engram",
            "cold_s0_dec_relu_engram",
        )

    fr_train = Path("runs/corpora/bitloom_ext_french/train_wikipedia_fr.txt")
    fr_val_path = Path("runs/corpora/bitloom_ext_french/val_wikipedia_fr.txt")
    fr_val = _load_french_val_slices(fr_val_path, seq_len=1024, seqs=24, offset=4)

    for mode in b_modes:
        part_b.append(
            run_part_b_arm(
                mode,
                base_ckpt,
                fr_train,
                train_files,
                val_slices,
                fr_val,
                steps=args.steps_b,
                batch_size=8,
                seq_len=1024,
                seed=args.seed,
            )
        )

    out_path.write_text(json.dumps({"part_a": part_a, "part_b": part_b}, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
