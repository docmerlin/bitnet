"""Experimental MLX port of the dense BitNet PaTH-FoX model path."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.utils import checkpoint as activation_checkpoint

from mlx_decode_kernels import (
    PATH_DECODE_MAX_WIDTH,
    depth_attn_mix_m1,
    pack_path_head_weights,
    path_decode_step_m1,
)
from mlx_path_kernel import (
    path_causal_softmax,
    path_triangular_solve,
    path_triangular_solve_unit_diag,
    reference_triangular_solve,
)
from mlx_rfmoe_kernel import (
    compact_routes,
    compacted_grouped_linear,
    rfmoe_m1_forward,
    rfmoe_packed_forward,
    routed_grouped_linear,
)
from mlx_ternary_kernel import (
    M1_PREP_MAX_DIM,
    pack_ternary_weight,
    ternary_fused_linear_m1,
    ternary_quantized_linear,
)

from dblocks.condition import MLXAdaRMS, MLXSigmaEmbed, apply_ada
from dblocks.schedule import NoiseSchedule, layer_ranges


_effective_weight_cache: ContextVar[dict[tuple[object, str], object] | None] = ContextVar(
    "effective_weight_cache",
    default=None,
)
_step_ste_weight_cache: ContextVar[dict[tuple[int, str], mx.array] | None] = ContextVar(
    "step_ste_weight_cache",
    default=None,
)
_recurrent_quantized_matmul: ContextVar[bool] = ContextVar("recurrent_quantized_matmul", default=False)
# "last" = last-query PaTH decode (default); "recompute" = full open-chunk path_chunk baseline.
_path_decode_mode: ContextVar[str] = ContextVar("path_decode_mode", default="last")
_path_pointwise_mode: ContextVar[bool] = ContextVar("path_pointwise_mode", default=False)
_path_token_gate: ContextVar[mx.array | None] = ContextVar("path_token_gate", default=None)
_path_disable_topk: ContextVar[bool] = ContextVar("path_disable_topk", default=False)
_rfmoe_valid_mask: ContextVar[mx.array | None] = ContextVar("rfmoe_valid_mask", default=None)
_rfmoe_loop_stats: ContextVar[dict[int, list] | None] = ContextVar("rfmoe_loop_stats", default=None)
_rfmoe_defer_ema: ContextVar[bool] = ContextVar("rfmoe_defer_ema", default=False)
_in_compiled_decode: ContextVar[bool] = ContextVar("in_compiled_decode", default=False)


def _key_gate_logit_bias(key_gate: mx.array) -> mx.array:
    """Off-diagonal log-visibility bias for PaTH keys: 0 at g=1, -1e4 at g=0."""
    g = key_gate.astype(mx.float32)
    return mx.where(g > 0.0, mx.log(mx.maximum(g, 1e-6)), mx.array(-1e4, dtype=mx.float32))


@mx.custom_function
def _grad_fusion_barrier(x: mx.array) -> mx.array:
    """Bit-exact identity that prevents mx.compile from fusing >31 backward fan-in buffers.

    When a deep recurrent stack (>=8 layers) shares ``token_gate`` across
    checkpointed PaTH layers, MLX's elementwise fusion pass can fold all layer
    gradient contributions into a single Metal kernel exceeding the 31-buffer
    hardware argument-table limit. A unit-axis ``mx.sum`` in the VJP inserts a
    non-fusible reduction boundary with negligible cost (~1K floats).
    """
    return x


@_grad_fusion_barrier.vjp
def _grad_fusion_barrier_vjp(primals, cotangents, outputs):
    return mx.sum(cotangents[..., None], axis=-1)


def _quantize_ternary_detached(
    weight: mx.array,
    per_tensor_weight_scale: bool,
    dtype,
) -> mx.array:
    """Detached BitNet 1.58-bit ternary quantization (exact forward of STE)."""
    if per_tensor_weight_scale:
        axis = (-2, -1) if weight.ndim >= 3 else None
        weight_scale = mx.maximum(mx.mean(mx.abs(weight), axis=axis, keepdims=True), 1e-5)
    else:
        weight_scale = mx.maximum(mx.mean(mx.abs(weight), axis=-1, keepdims=True), 1e-5)
    normalized = weight / weight_scale
    ternary = mx.where(normalized > 0.5, 1.0, mx.where(normalized < -0.5, -1.0, 0.0))
    return mx.stop_gradient(ternary * weight_scale).astype(dtype)


@mx.custom_function
def _ste_cached_weight(weight: mx.array, cached_quantized: mx.array) -> mx.array:
    """Return step-cached quantized weight with identity STE gradient to ``weight``.

    Zero forward arithmetic (avoids ``q + (w - sg(w))`` cancellation and DRAM reads)
    and zero-copy identity VJP when ``weight.dtype == cached_quantized.dtype``.
    """
    return cached_quantized


@_ste_cached_weight.vjp
def _ste_cached_weight_vjp(primals, cotangent, output):
    weight, cached_quantized = primals
    return cotangent.astype(weight.dtype), mx.zeros_like(cached_quantized)


def collect_step_ste_targets(model: nn.Module) -> list[tuple[nn.Module, str, bool]]:
    """Collect ``(module, attr_name, per_tensor_scale)`` entries eligible for step-scoped STE caching."""
    try:
        from hnet.mlx_blocks import MLXHBitLinear as _HNetHBitLinear
    except Exception:
        _HNetHBitLinear = None
    targets: list[tuple[nn.Module, str, bool]] = []
    seen: set[tuple[int, str]] = set()
    for _, mod in model.named_modules():
        if isinstance(mod, MLXRFMoE) and not mod.cold_experts:
            bank = mod.bank
            per_tensor = bool(bank._config.per_tensor_weight_scale)
            for attr in ("a_gate", "b_gate", "w_up", "w_down"):
                key = (id(bank), attr)
                if key not in seen:
                    seen.add(key)
                    targets.append((bank, attr, per_tensor))
        elif isinstance(mod, MLXHBitLinear):
            key = (id(mod), "weight")
            if key not in seen:
                seen.add(key)
                targets.append((mod, "weight", bool(mod.config.per_tensor_weight_scale)))
        elif _HNetHBitLinear is not None and isinstance(mod, _HNetHBitLinear) and mod.fixed_scale is None:
            key = (id(mod), "weight")
            if key not in seen:
                seen.add(key)
                targets.append((mod, "weight", bool(mod.per_tensor_weight_scale)))
    return targets


_MEMORY_EPS = 1e-6


def _safe_norm(x: mx.array, axis: int, keepdims: bool = False) -> mx.array:
    """L2 norm whose gradient is finite at zero (computed in float32 to avoid fp16 underflow/overflow)."""
    xf = x.astype(mx.float32)
    return mx.sqrt(mx.sum(xf * xf, axis=axis, keepdims=keepdims) + 1e-12).astype(x.dtype)


def _safe_normalize(x: mx.array, axis: int = -1, floor: float = 1e-6) -> mx.array:
    """``x`` scaled to unit norm, finite gradient at zero. See :func:`_safe_norm`."""
    return x / mx.maximum(_safe_norm(x, axis=axis, keepdims=True), floor)


def _infini_sigma(x: mx.array) -> mx.array:
    """ELU+1 feature map (Linear Transformer / Infini-attention paper)."""
    return mx.where(x > 0, x + 1.0, mx.exp(x))


@dataclass(frozen=True)
class MLXBitNetConfig:
    vocab_size: int = 32768
    hidden_size: int = 512
    num_attention_heads: int = 16
    intermediate_size: int = 1024
    num_prelude_layers: int = 2
    num_recurrent_layers: int = 4
    num_coda_layers: int = 2
    num_loops: int = 4
    block_size: int = 8
    path_window_size: int = 1024
    # Legacy unused slot count (paper Infini uses head_dim×head_dim associative M).
    infini_memory_dim: int = 64
    infini_memory_expand: int = 0  # Infini key-feature width; 0 = head_dim. See config.py.
    infini_feature_map: str = "elu"  # "elu" (paper) or "favor" (exp kernel). See config.py.
    infini_delta_rule: bool = True
    infini_decay: bool = False  # Multi-scale per-head decay gamma_h across Infini window flushes.
    infini_decay_freeze: bool = False  # Pin multi-scale memory_decay at init (ALiBi/RetNet style).
    # Optional block-granular top-k retrieval branch (training only). See config.py.
    use_topk_blocks: bool = False
    topk_blocks: int = 4
    topk_block_size: int = 64
    use_hadamard: bool = True
    use_path_kernel: bool = True
    # SubLN (RMSNorm) between SwiGLU (silu(gate)*value) and FFN mid projection;
    # prevents bilinear SwiGLU runaway into FP8 E4M3's 448.0 ceiling.
    ffn_subln: bool = False
    # BitNet b1.58 paper-exact per-tensor abs-mean ternary weight scale (instead
    # of per-output-channel row scale) to prevent single-neuron scale runaway.
    per_tensor_weight_scale: bool = False
    rms_norm_eps: float = 1e-5
    # Residual-stream norm: "rms" (default) or "dyt" (Dynamic Tanh, arXiv:2503.10622).
    # QK-norm stays RMSNorm either way.
    norm_type: str = "rms"
    dyt_alpha_init: float = 0.5
    use_engram: bool = True
    engram_layer_ids: tuple[int, ...] = (1, 15)
    engram_vocab_size: int | None = None  # None → ~engram_param_fraction of body
    engram_param_fraction: float = 0.05
    engram_max_ngram_size: int = 3
    engram_num_heads: int = 4
    engram_head_dim: int = 16
    engram_kernel_size: int = 4
    engram_pad_id: int = 257
    engram_seed: int = 0
    use_rfmoe: bool = False
    rfmoe_num_experts: int = 8
    rfmoe_expert_dim: int | None = None
    rfmoe_rank: int | None = None
    rfmoe_theta: float = 0.01
    rfmoe_backend: str = "auto"
    rfmoe_norm_scores: bool = False
    # Latent-RFMoE (NVIDIA LatentMoE arXiv:2601.18089 + RFMoE):
    # Project hidden -> rfmoe_latent_dim before routed experts, then project back.
    # None or 0 disables latent projection (full-width experts).
    rfmoe_latent_dim: int | None = None
    # Optional full-width ternary SwiGLU shared expert in parallel with routed experts (0 disables).
    rfmoe_shared_expert_dim: int = 0
    mtp_depth: int = 0
    # Residual path: "kimi" = Block AttnRes (arXiv:2603.15031); "sandwich" = legacy scale residual.
    attn_res_mode: str = "kimi"
    # Transformer layers per AttnRes depth-block (None → max(1, unique_layers // 8)).
    attn_res_group_size: int | None = None
    # Share the output projection with the input embedding. False (untied) is the
    # modded-nanogpt configuration: an untied head plus a much higher embedding
    # learning rate was their largest win after Muon. Costs vocab*hidden extra
    # parameters (16.7M at vocab 32768 / hidden 512).
    tie_word_embeddings: bool = False
    # NanoGPT-speedrun R30: drop the MLP half of the first prelude layer (layer 0).
    # Saves FFN FLOPs + params on that block; attention still runs.
    skip_first_prelude_mlp: bool = False
    # NanoGPT-speedrun R35: drop the attention half of the first prelude layer.
    skip_first_prelude_attn: bool = False
    # DiffusionBlocks (arXiv:2506.14202). "ar" is the existing next-token path.
    train_mode: str = "ar"
    dblock_blocks: int = 1
    dblock_sigma_data: float = 0.5
    dblock_sigma_min: float = 0.002
    dblock_sigma_max: float = 80.0
    dblock_p_mean: float = -1.2
    dblock_p_std: float = 1.2
    dblock_overlap: float = 0.1
    dblock_fourier_dim: int = 64
    dblock_cond_dim: int = 128
    dblock_infer: str = "euler"
    # B=1 Euler evaluations of the unique stack. Independent of num_loops (R).
    # Paper default is 50; B>1 infer still uses one step per block (T=B).
    dblock_euler_steps: int = 50

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.path_window_size < 1:
            raise ValueError("path_window_size must be positive")
        if min(self.num_prelude_layers, self.num_recurrent_layers, self.num_coda_layers) < 0:
            raise ValueError("layer counts must be non-negative")
        if self.num_loops < 1:
            raise ValueError("num_loops must be positive")
        if self.block_size < 1:
            raise ValueError("block_size must be positive")
        if self.engram_max_ngram_size < 2:
            raise ValueError("invalid Engram table or N-gram size")
        if self.rfmoe_num_experts < 1:
            raise ValueError("rfmoe_num_experts must be positive")
        if self.rfmoe_latent_dim is not None:
            ld = int(self.rfmoe_latent_dim)
            if ld < 0:
                raise ValueError("rfmoe_latent_dim must be non-negative or None")
            object.__setattr__(self, "rfmoe_latent_dim", None if ld == 0 else ld)
        if int(self.rfmoe_shared_expert_dim) < 0:
            raise ValueError("rfmoe_shared_expert_dim must be non-negative")
        object.__setattr__(self, "rfmoe_shared_expert_dim", int(self.rfmoe_shared_expert_dim))
        if self.rfmoe_backend not in {"auto", "metal", "hybrid", "host"}:
            raise ValueError("rfmoe_backend must be auto, metal, hybrid, or host")
        if not 0.0 <= float(self.engram_param_fraction) <= 1.0:
            raise ValueError("engram_param_fraction must be in [0, 1]")
        mode = str(self.attn_res_mode).lower()
        if mode not in {"kimi", "sandwich"}:
            raise ValueError("attn_res_mode must be 'kimi' or 'sandwich'")
        object.__setattr__(self, "attn_res_mode", mode)
        norm = str(self.norm_type).lower()
        if norm not in {"rms", "rmsnorm", "rms_norm", "dyt", "dynamic_tanh", "dynamictanh"}:
            raise ValueError("norm_type must be 'rms' or 'dyt'")
        object.__setattr__(
            self,
            "norm_type",
            "dyt" if norm.startswith("dy") or "tanh" in norm else "rms",
        )
        if float(self.dyt_alpha_init) <= 0:
            raise ValueError("dyt_alpha_init must be positive")
        train_mode = str(self.train_mode).lower()
        if train_mode not in {"ar", "dblock"}:
            raise ValueError("train_mode must be 'ar' or 'dblock'")
        object.__setattr__(self, "train_mode", train_mode)
        infer = str(self.dblock_infer).lower()
        if infer not in {"euler", "loops"}:
            raise ValueError("dblock_infer must be 'euler' or 'loops'")
        object.__setattr__(self, "dblock_infer", infer)
        if int(self.dblock_blocks) < 1:
            raise ValueError("dblock_blocks must be positive")
        object.__setattr__(self, "dblock_blocks", int(self.dblock_blocks))
        if int(self.dblock_euler_steps) < 1:
            raise ValueError("dblock_euler_steps must be positive")
        object.__setattr__(self, "dblock_euler_steps", int(self.dblock_euler_steps))
        if int(self.dblock_fourier_dim) < 2 or int(self.dblock_fourier_dim) % 2:
            raise ValueError("dblock_fourier_dim must be a positive even integer")
        if int(self.dblock_cond_dim) < 1:
            raise ValueError("dblock_cond_dim must be positive")
        if self.dblock_sigma_min <= 0 or self.dblock_sigma_max <= self.dblock_sigma_min:
            raise ValueError("need 0 < dblock_sigma_min < dblock_sigma_max")
        if self.dblock_sigma_data <= 0 or self.dblock_p_std <= 0:
            raise ValueError("dblock_sigma_data and dblock_p_std must be positive")
        if self.dblock_overlap < 0:
            raise ValueError("dblock_overlap must be non-negative")
        if train_mode == "dblock":
            # Clean token ids would leak the diffusion target into Engram.
            object.__setattr__(self, "use_engram", False)
            object.__setattr__(self, "engram_layer_ids", ())
            if int(self.mtp_depth) > 0:
                raise ValueError("MTP is AR-only; set mtp_depth=0 for dblock")
            if self.dblock_blocks > self.num_hidden_layers:
                raise ValueError("dblock_blocks cannot exceed unique layer count")
        if self.attn_res_group_size is None:
            if train_mode == "dblock" and self.dblock_blocks > 1:
                slice_width = self.num_hidden_layers // self.dblock_blocks
                object.__setattr__(self, "attn_res_group_size", max(1, slice_width))
            else:
                object.__setattr__(
                    self, "attn_res_group_size", max(1, self.num_hidden_layers // 8)
                )
        elif int(self.attn_res_group_size) < 1:
            raise ValueError("attn_res_group_size must be >= 1")
        else:
            object.__setattr__(self, "attn_res_group_size", int(self.attn_res_group_size))

        if self.infini_feature_map not in ("elu", "favor"):
            raise ValueError("infini_feature_map must be 'elu' or 'favor'")
        # Filter Engram injects to unique stack; auto table size ~fraction of body.
        L = self.num_hidden_layers
        ids = tuple(int(i) for i in self.engram_layer_ids if 0 <= int(i) < L)
        if self.use_engram and not ids:
            ids = (0,) if L == 1 else tuple(dict.fromkeys((min(1, L - 1), L // 2)))
        object.__setattr__(self, "engram_layer_ids", ids)
        if self.engram_vocab_size is not None:
            if int(self.engram_vocab_size) < 1:
                raise ValueError("engram_vocab_size must be positive")
            object.__setattr__(self, "engram_vocab_size", int(self.engram_vocab_size))
        elif self.use_engram and ids:
            from config import _nearest_odd_table_size

            H = self.hidden_size
            I = self.intermediate_size
            emb = self.vocab_size * H
            ffn = H * (2 * I) + I * I + I * H
            per_layer = 6 * H * H + ffn + 10 * H + (4 * H if mode == "kimi" else 2 * H)
            body = emb + L * per_layer + 4 * 4 * H
            target = float(self.engram_param_fraction) * max(1, body)
            num_tables = max(1, (self.engram_max_ngram_size - 1) * self.engram_num_heads)
            hd = self.engram_head_dim
            fixed = 2 * num_tables * hd * H + H * self.engram_kernel_size + 3 * H
            budget = max(0.0, target / len(ids) - fixed)
            raw_v = int(budget / (num_tables * hd)) if num_tables * hd else 17
            object.__setattr__(self, "engram_vocab_size", _nearest_odd_table_size(raw_v))
        else:
            object.__setattr__(self, "engram_vocab_size", 4093)

    @property
    def num_hidden_layers(self) -> int:
        return self.num_prelude_layers + self.num_recurrent_layers + self.num_coda_layers

    @property
    def effective_depth(self) -> int:
        return self.num_prelude_layers + self.num_recurrent_layers * self.num_loops + self.num_coda_layers

    def noise_schedule(self) -> NoiseSchedule:
        return NoiseSchedule(
            sigma_min=self.dblock_sigma_min,
            sigma_max=self.dblock_sigma_max,
            sigma_data=self.dblock_sigma_data,
            p_mean=self.dblock_p_mean,
            p_std=self.dblock_p_std,
            overlap=self.dblock_overlap,
            num_blocks=self.dblock_blocks,
        )

    def dblock_layer_ranges(self) -> list[tuple[int, int]]:
        return layer_ranges(self.num_hidden_layers, self.dblock_blocks)

    def dblock_sample_steps(self, euler_steps: int | None = None) -> int:
        """Euler evaluations at infer. Not recurrent depth.

        B=1: K steps of the unique stack (``dblock_euler_steps``, paper default
        50). B>1: one step per block. ``num_loops`` is Huginn R, unused here.
        """
        if self.dblock_blocks == 1:
            steps = self.dblock_euler_steps if euler_steps is None else int(euler_steps)
            if steps < 1:
                raise ValueError("dblock_euler_steps must be positive")
            return steps
        return int(self.dblock_blocks)


class MLXDynamicTanh(nn.Module):
    """DyT: γ ⊙ tanh(α x) + β (Zhu et al., arXiv:2503.10622)."""

    def __init__(self, dims: int, alpha_init: float = 0.5):
        super().__init__()
        if dims < 1:
            raise ValueError("dims must be positive")
        self.alpha = mx.array(float(alpha_init))
        self.weight = mx.ones((int(dims),))
        self.bias = mx.zeros((int(dims),))

    def __call__(self, x: mx.array) -> mx.array:
        return mx.tanh(self.alpha * x) * self.weight + self.bias


def mlx_make_norm(
    dim: int,
    config: MLXBitNetConfig | None = None,
    *,
    norm_type: str | None = None,
    eps: float | None = None,
    alpha_init: float | None = None,
) -> nn.Module:
    """RMSNorm or DyT for residual-stream sites (not QK-norm)."""
    kind = (norm_type if norm_type is not None else getattr(config, "norm_type", "rms")).lower()
    if kind in {"dyt", "dynamic_tanh", "dynamictanh"} or kind.startswith("dy"):
        init = (
            float(alpha_init)
            if alpha_init is not None
            else float(getattr(config, "dyt_alpha_init", 0.5))
        )
        return MLXDynamicTanh(dim, alpha_init=init)
    return nn.RMSNorm(
        dim,
        eps=float(eps if eps is not None else getattr(config, "rms_norm_eps", 1e-5)),
    )


class MLXDepthAttnMix(nn.Module):
    """Kimi AttnRes depth mix: h = softmax(wᵀ Norm(V)) · V over depth axis."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-5,
        *,
        norm_type: str = "rms",
        dyt_alpha_init: float = 0.5,
        config: MLXBitNetConfig | None = None,
    ):
        super().__init__()
        self.proj = nn.Linear(hidden_size, 1, bias=False)
        if config is not None:
            self.norm = mlx_make_norm(hidden_size, config)
        else:
            self.norm = mlx_make_norm(
                hidden_size,
                norm_type=norm_type,
                eps=eps,
                alpha_init=dyt_alpha_init,
            )
        self.proj.weight = mx.zeros_like(self.proj.weight)

    def __call__(
        self,
        completed: list[mx.array],
        partial: mx.array,
        stacked: mx.array | None = None,
    ) -> mx.array:
        if not completed:
            return partial
        if stacked is not None and isinstance(self.norm, nn.RMSNorm):
            # Decode (one token): one kernel instead of stack/norm/softmax/sum.
            return depth_attn_mix_m1(stacked, partial, self.norm.weight, self.proj.weight, self.norm.eps)
        v = mx.stack([*completed, partial], axis=0)  # [N+1, B, T, D]
        k = self.norm(v)
        w = mx.reshape(self.proj.weight, (-1,))  # [D]
        logits = mx.sum(k * w, axis=-1)  # [N+1, B, T]
        weights = mx.softmax(logits, axis=0)
        return mx.sum(weights[..., None] * v, axis=0)


@dataclass
class MLXAttnResStream:
    """Mutable Block AttnRes state for one depth segment (train or decode pass)."""

    completed: list[mx.array]
    partial: mx.array | None
    layers_in_block: int
    group_size: int
    last_hidden: mx.array
    attn_mix: MLXDepthAttnMix
    mlp_mix: MLXDepthAttnMix
    # Single-token decode: completed blocks as one (N, D) array, rebuilt only when a
    # block closes instead of re-stacked by every mix.
    stacked: mx.array | None = None
    stacked_len: int = 0
    use_fused_decode: bool = False

    @classmethod
    def start(
        cls,
        seed: mx.array,
        *,
        group_size: int,
        attn_mix: MLXDepthAttnMix,
        mlp_mix: MLXDepthAttnMix,
        use_fused_decode: bool = False,
    ) -> "MLXAttnResStream":
        if group_size < 1:
            raise ValueError("attn_res_group_size must be >= 1")
        return cls(
            completed=[seed],
            partial=seed,
            layers_in_block=0,
            group_size=int(group_size),
            last_hidden=seed,
            attn_mix=attn_mix,
            mlp_mix=mlp_mix,
            use_fused_decode=use_fused_decode,
        )

    def _stacked_completed(self, completed: list[mx.array], partial: mx.array) -> mx.array | None:
        if not self.use_fused_decode or partial.size != partial.shape[-1]:
            return None
        if len(completed) == len(self.completed):
            if self.stacked_len != len(self.completed):
                self.stacked = mx.concatenate([c.reshape(1, -1) for c in self.completed], axis=0)
                self.stacked_len = len(self.completed)
            return self.stacked
        return mx.concatenate([c.reshape(1, -1) for c in completed], axis=0)

    def _mix(self, mixer: MLXDepthAttnMix) -> mx.array:
        if self.partial is not None:
            completed, partial = self.completed, self.partial
        elif len(self.completed) > 1:
            completed, partial = self.completed[:-1], self.completed[-1]
        else:
            completed, partial = self.completed, self.completed[-1]
        return mixer(completed, partial, self._stacked_completed(completed, partial))

    def mix_attn(self) -> mx.array:
        h = self._mix(self.attn_mix)
        self.last_hidden = h
        return h

    def mix_mlp(self) -> mx.array:
        h = self._mix(self.mlp_mix)
        self.last_hidden = h
        return h

    def add_sublayer(self, delta: mx.array) -> None:
        self.partial = delta if self.partial is None else self.partial + delta

    def close_layer(self) -> None:
        self.layers_in_block += 1
        if self.layers_in_block < self.group_size:
            return
        if self.partial is None:
            raise RuntimeError("MLXAttnResStream.close_layer with empty partial")
        self.completed.append(self.partial)
        self.partial = None
        self.layers_in_block = 0

    def hidden(self) -> mx.array:
        if self.partial is not None:
            return self.mlp_mix(self.completed, self.partial, self._stacked_completed(self.completed, self.partial))
        if len(self.completed) > 1:
            completed, partial = self.completed[:-1], self.completed[-1]
            return self.mlp_mix(completed, partial, self._stacked_completed(completed, partial))
        return self.completed[-1]


class MLXHBitLinear(nn.Module):
    def __init__(self, input_dims: int, output_dims: int, config: MLXBitNetConfig):
        super().__init__()
        self.input_dims = input_dims
        self.config = config
        self.weight = mx.random.uniform(
            low=-input_dims**-0.5,
            high=input_dims**-0.5,
            shape=(output_dims, input_dims),
        )
        self._pinned_dense: mx.array | None = None
        self._pinned_packed: tuple | None = None

    @property
    def uses_hadamard(self) -> bool:
        return self.config.use_hadamard and self.input_dims & (self.input_dims - 1) == 0

    def prepare_input(self, x: mx.array) -> mx.array:
        if self.uses_hadamard:
            x = mx.hadamard_transform(x)
        # Native fp8 e4m3. from_fp8 has no VJP, so STE keeps an identity gradient.
        quantized = mx.from_fp8(mx.to_fp8(x), x.dtype)
        return x + mx.stop_gradient(quantized - x)

    def effective_weight(
        self,
        dtype,
        weight: mx.array | None = None,
        cache_key: object | None = None,
    ) -> mx.array:
        if self._pinned_dense is not None and weight is None:
            return self._pinned_dense
        if weight is None:
            step_cache = _step_ste_weight_cache.get()
            if step_cache is not None:
                cached_q = step_cache.get((id(self), "weight"))
                if (
                    cached_q is not None
                    and cached_q.dtype == dtype
                    and cached_q.shape == self.weight.shape
                ):
                    return _ste_cached_weight(self.weight, cached_q)
        cache = _effective_weight_cache.get()
        key = None
        if cache is not None:
            key = (id(self) if weight is None else cache_key, str(dtype))
            if key[0] is not None and key in cache:
                return cache[key]
        weight = self.weight if weight is None else weight
        if self.config.per_tensor_weight_scale:
            weight_scale = mx.maximum(mx.mean(mx.abs(weight)), 1e-5)
        else:
            weight_scale = mx.maximum(mx.mean(mx.abs(weight), axis=-1, keepdims=True), 1e-5)
        normalized = weight / weight_scale
        ternary = mx.where(normalized > 0.5, 1.0, mx.where(normalized < -0.5, -1.0, 0.0))
        quantized_weight = ternary * weight_scale
        # BitNet STE, mix=1: sg(q) + (w - sg(w)). Not w + sg(q - w) — that
        # subtracts q-w and loses digits on the identity FFN mid (w ~ N, q ~ 1).
        effective = (mx.stop_gradient(quantized_weight) + (weight - mx.stop_gradient(weight))).astype(dtype)
        if cache is not None and key is not None and key[0] is not None:
            cache[key] = effective
        return effective

    def pin_inference_weight(self, dtype, *, prefer_packed: bool = True) -> None:
        """Materialize one effective/packed weight for the whole generation lifetime."""
        self._pinned_dense = None
        self._pinned_packed = None
        can_pack = (
            prefer_packed
            and not self.config.per_tensor_weight_scale
            and _recurrent_quantized_matmul.get()
            and self.weight.shape[-1] % 32 == 0
            # Prefer packed ternary GEMV whenever packing is valid (decode M=1 path uses fused kernel).
            and min(self.weight.shape) >= 32
        )
        if can_pack:
            try:
                self._pinned_packed = pack_ternary_weight(self.weight)
                return
            except ValueError:
                self._pinned_packed = None
        self._pinned_dense = self.effective_weight(dtype)

    def clear_pinned_inference_weight(self) -> None:
        self._pinned_dense = None
        self._pinned_packed = None

    def _packed_weight(self, x: mx.array):
        """Return (packed, scales, group_size) from pin or generation weight cache."""
        if self._pinned_dense is not None:
            return None
        if self._pinned_packed is not None:
            return self._pinned_packed
        if self.config.per_tensor_weight_scale:
            return None
        if not (_recurrent_quantized_matmul.get() and self.weight.shape[-1] % 32 == 0):
            return None
        cache = _effective_weight_cache.get()
        key = (id(self), f"packed-{x.dtype}")
        packed_weight = cache.get(key) if cache is not None else None
        if packed_weight is None:
            try:
                packed, scales, group_size = pack_ternary_weight(self.weight)
                packed_weight = (packed, scales.astype(x.dtype), group_size)
            except ValueError:
                return None
            if cache is not None:
                cache[key] = packed_weight
        return packed_weight

    def can_fuse_decode(self, x: mx.array) -> bool:
        """Whether a single-token activation shaped like ``x`` (any width) can run fused."""
        return (
            (not self.training or self._pinned_packed is not None)
            and x.size == x.shape[-1]
            and self.input_dims <= M1_PREP_MAX_DIM
            and self._packed_weight(x) is not None
        )

    def fused_decode(
        self,
        x: mx.array,
        *,
        norm_weight: mx.array | None = None,
        norm_eps: float = 0.0,
        norm_bias: mx.array | None = None,
        epilogue: str | None = None,
    ) -> mx.array | None:
        """Single-token projection as one kernel: [RMSNorm] + Hadamard + fp8 + GEMV
        [+ silu / swiglu]. None when it does not apply (see can_fuse_decode).

        The kernel has no VJP, so the STE in prepare_input has nothing to do here.
        """
        if not self.can_fuse_decode(x):
            return None
        packed, scales, group_size = self._packed_weight(x)
        return ternary_fused_linear_m1(
            x,
            packed,
            scales,
            in_dim=self.input_dims,
            out_dim=int(self.weight.shape[0]),
            group_size=int(group_size),
            prepare=True,
            hadamard=self.uses_hadamard,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            norm_bias=norm_bias,
            epilogue=epilogue,
        )

    def __call__(self, x: mx.array) -> mx.array:
        y = self.fused_decode(x)
        return y if y is not None else self.forward_prepared(self.prepare_input(x))

    def forward_prepared(self, x: mx.array) -> mx.array:
        """Project input already Hadamard-transformed by an equivalent layer."""
        if self._pinned_dense is not None:
            return x @ self._pinned_dense.T
        packed_weight = self._packed_weight(x)  # pinned packed first, then the cache
        if packed_weight is not None:
            packed, scales, group_size = packed_weight
            if (not self.training or self._pinned_packed is not None) and x.size == self.input_dims:
                # M=1 GEMV; also keeps custom-VJP ternary_quantized_linear, which
                # mx.compile rejects, out of compiled decode.
                return ternary_fused_linear_m1(
                    x,
                    packed,
                    scales,
                    in_dim=self.input_dims,
                    out_dim=int(self.weight.shape[0]),
                    group_size=int(group_size),
                )
            return ternary_quantized_linear(x, self.weight, packed, scales)
        return x @ self.effective_weight(x.dtype).T


class MLXEngram(nn.Module):
    def __init__(self, config: MLXBitNetConfig, layer_id: int):
        super().__init__()
        self.config = config
        self.num_tables = (config.engram_max_ngram_size - 1) * config.engram_num_heads
        self.embedding = nn.Embedding(
            self.num_tables * config.engram_vocab_size,
            config.engram_head_dim,
        )
        self.offsets = mx.arange(self.num_tables, dtype=mx.int64) * config.engram_vocab_size
        rng = np.random.default_rng(config.engram_seed + 10_007 * layer_id)
        multipliers = rng.integers(
            1,
            2**31,
            size=(config.engram_max_ngram_size, config.engram_num_heads),
            dtype=np.int64,
        )
        self.multipliers = mx.array(multipliers | 1)
        memory_size = self.num_tables * config.engram_head_dim
        self.key_proj = nn.Linear(memory_size, config.hidden_size, bias=False)
        self.value_proj = nn.Linear(memory_size, config.hidden_size, bias=False)
        self.key_norm = mlx_make_norm(config.hidden_size, config)
        self.query_norm = mlx_make_norm(config.hidden_size, config)
        self.conv_norm = mlx_make_norm(config.hidden_size, config)
        self.short_conv_weight = mx.random.uniform(
            low=-config.engram_kernel_size**-0.5,
            high=config.engram_kernel_size**-0.5,
            shape=(config.hidden_size, config.engram_kernel_size),
        )
        self.freeze(keys=["offsets", "multipliers"], recurse=False)

    def hash_ids(self, input_ids: mx.array, segment_ids: mx.array | None = None) -> mx.array:
        hashes = []
        for ngram_size in range(2, self.config.engram_max_ngram_size + 1):
            mixed = input_ids[..., None] * self.multipliers[0]
            for lag in range(1, ngram_size):
                if lag >= input_ids.shape[1]:
                    shifted = mx.full(input_ids.shape, self.config.engram_pad_id, dtype=input_ids.dtype)
                    keep = mx.zeros(input_ids.shape, dtype=mx.bool_)
                else:
                    shifted = mx.concatenate(
                        (
                            mx.full((input_ids.shape[0], lag), self.config.engram_pad_id, dtype=input_ids.dtype),
                            input_ids[:, :-lag],
                        ),
                        axis=1,
                    )
                    keep = mx.concatenate(
                        (
                            mx.zeros((input_ids.shape[0], lag), dtype=mx.bool_),
                            mx.ones((input_ids.shape[0], input_ids.shape[1] - lag), dtype=mx.bool_),
                        ),
                        axis=1,
                    )
                if segment_ids is not None:
                    if lag >= segment_ids.shape[1]:
                        same = mx.zeros(segment_ids.shape, dtype=mx.bool_)
                    else:
                        same = segment_ids[:, lag:] == segment_ids[:, :-lag]
                        same = mx.concatenate((mx.zeros((input_ids.shape[0], lag), dtype=mx.bool_), same), axis=1)
                    keep = keep & same
                shifted = mx.where(keep, shifted, self.config.engram_pad_id)
                mixed = mx.bitwise_xor(mixed, shifted[..., None] * self.multipliers[lag])
            hashes.append(mx.remainder(mixed, self.config.engram_vocab_size))
        return mx.concatenate(hashes, axis=-1)

    def _values(
        self,
        hidden_states: mx.array,
        input_ids: mx.array,
        segment_ids: mx.array | None,
        tail_length: int | None = None,
    ):
        hashes = self.hash_ids(input_ids, segment_ids)
        hashes = hashes[:, -tail_length:] if tail_length is not None else hashes
        memory = self.embedding(hashes + self.offsets)
        memory = memory.reshape(*memory.shape[:-2], -1)
        key = self.key_norm(self.key_proj(memory))
        query = self.query_norm(hidden_states)
        score = mx.sum(key * query, axis=-1) / math.sqrt(hidden_states.shape[-1])
        score = mx.sign(score) * mx.sqrt(mx.maximum(mx.abs(score), 1e-6))
        value = mx.sigmoid(score)[..., None] * self.value_proj(memory)
        normalized = self.conv_norm(value)
        return value, normalized

    def _convolve(self, normalized: mx.array, segment_ids: mx.array | None = None) -> mx.array:
        convolved = mx.zeros_like(normalized)
        for lag in range(self.config.engram_kernel_size):
            if lag == 0:
                shifted = normalized
            elif lag >= normalized.shape[1]:
                shifted = mx.zeros_like(normalized)
            else:
                shifted = mx.concatenate((mx.zeros_like(normalized[:, :lag]), normalized[:, :-lag]), axis=1)
            if segment_ids is not None and 0 < lag < segment_ids.shape[1]:
                same = segment_ids[:, lag:] == segment_ids[:, :-lag]
                same = mx.concatenate((mx.zeros((segment_ids.shape[0], lag), dtype=mx.bool_), same), axis=1)
                shifted = shifted * same[..., None]
            weight = self.short_conv_weight[:, self.config.engram_kernel_size - 1 - lag]
            convolved = convolved + shifted * weight
        return convolved

    def __call__(self, hidden_states: mx.array, input_ids: mx.array, segment_ids: mx.array | None) -> mx.array:
        # Ids index the hash tables. Activation checkpointing differentiates every
        # argument, and MLX >= 0.32 raises on a gather VJP w.r.t. indices.
        input_ids = mx.stop_gradient(input_ids)
        if segment_ids is not None:
            segment_ids = mx.stop_gradient(segment_ids)
        value, normalized = self._values(hidden_states, input_ids, segment_ids)
        return value + nn.silu(self._convolve(normalized, segment_ids))

    def prefill(
        self,
        hidden_states: mx.array,
        input_ids: mx.array,
        cache: "MLXEngramInferenceCache",
    ) -> mx.array:
        value, normalized = self._values(hidden_states, input_ids, None)
        keep = self.config.engram_kernel_size - 1
        cache.normalized = normalized[:, -keep:] if keep > 0 else None
        return value + nn.silu(self._convolve(normalized))

    def extend(
        self,
        hidden_states: mx.array,
        input_ids: mx.array,
        token_history: mx.array,
        cache: "MLXEngramInferenceCache",
    ) -> mx.array:
        ids = mx.concatenate((token_history, input_ids), axis=1)
        value, normalized = self._values(hidden_states, ids, None, input_ids.shape[1])
        combined = normalized if cache.normalized is None else mx.concatenate((cache.normalized, normalized), axis=1)
        convolved = self._convolve(combined)[:, -input_ids.shape[1] :]
        keep = self.config.engram_kernel_size - 1
        cache.normalized = combined[:, -keep:] if keep > 0 else None
        return value + nn.silu(convolved)

    def incremental(
        self,
        hidden_states: mx.array,
        input_ids: mx.array,
        token_history: mx.array,
        cache: "MLXEngramInferenceCache",
    ) -> mx.array:
        ids = mx.concatenate((token_history, input_ids), axis=1)
        if ids.shape[1] < self.config.engram_max_ngram_size:
            padding = mx.full(
                (ids.shape[0], self.config.engram_max_ngram_size - ids.shape[1]),
                self.config.engram_pad_id,
                dtype=ids.dtype,
            )
            ids = mx.concatenate((padding, ids), axis=1)
        value, normalized = self._values(hidden_states, ids, None, 1)
        history = cache.normalized
        kernel = self.config.engram_kernel_size
        convolved = normalized * self.short_conv_weight[:, kernel - 1]
        for lag in range(1, kernel):
            if history is not None and history.shape[1] >= lag:
                index = history.shape[1] - lag
                convolved = convolved + history[:, index : index + 1] * self.short_conv_weight[:, kernel - 1 - lag]
        if history is None:
            cache.normalized = normalized
        else:
            cache.normalized = mx.concatenate((history, normalized), axis=1)
        keep = self.config.engram_kernel_size - 1
        if cache.normalized.shape[1] > keep:
            start = cache.normalized.shape[1] - keep
            cache.normalized = cache.normalized[:, start : start + keep]
        return value + nn.silu(convolved)


@dataclass
class MLXEngramInferenceCache:
    normalized: mx.array | None = None

    def clone(self) -> "MLXEngramInferenceCache":
        return MLXEngramInferenceCache(self.normalized)


def _identity_mid_weight(layer: MLXHBitLinear) -> mx.array:
    """Square master weight whose forward pass is an exact identity pass-through.

    With Hadamard preconditioning on ``x``, ``weight = H`` (entries ``±1/sqrt(N)``)
    quantises with zero error to ``H``, giving ``(x @ H) @ H.T == x`` and normal
    ``1/sqrt(N)`` master weights. Without Hadamard, ``eye(N) * N`` quantises to ``I``.
    """
    size = int(layer.weight.shape[0])
    dtype = layer.weight.dtype
    if layer.uses_hadamard:
        return mx.hadamard_transform(mx.eye(size, dtype=mx.float32)).astype(dtype)
    return mx.eye(size, dtype=dtype) * size


class MLXRFMoEExpert(nn.Module):
    def __init__(
        self,
        config: MLXBitNetConfig,
        expert_dim: int,
        rank: int,
        *,
        hidden_size: int | None = None,
        down_scale: float = 0.01,
    ):
        super().__init__()
        hidden = int(config.hidden_size if hidden_size is None else hidden_size)
        self.a_gate = MLXHBitLinear(hidden, rank, config)
        self.b_gate = MLXHBitLinear(rank, expert_dim, config)
        self.w_up = MLXHBitLinear(hidden, expert_dim, config)
        self.w_down = MLXHBitLinear(expert_dim, hidden, config)
        self.w_down.weight = self.w_down.weight * float(down_scale)
        self.bias = mx.array([1e-6])

    def __call__(self, x: mx.array):
        z = self.a_gate(x)
        gate = mx.maximum(_safe_norm(z, axis=-1) - self.bias, 0.0)
        hidden = mx.sigmoid(self.b_gate(z)) * self.w_up(x)
        contribution = self.w_down(hidden)
        return gate, contribution


class MLXRFMoEBank(nn.Module):
    """Stacked 3D ``[E, out, in]`` 2-mat RFMoE expert bank for batched Metal routing and 3D MUD.

    Replaces ``E`` separate :class:`MLXRFMoEExpert` modules with 4 contiguous 3D weight
    tensors (``a_gate``, ``b_gate``, ``w_up``, ``w_down``) and one 1D FP32 ``bias`` vector,
    computing paper-faithful ``W_down(sigmoid(z B_gate) * (x W_up))``.
    """

    def __init__(
        self,
        config: MLXBitNetConfig,
        num_experts: int,
        expert_dim: int,
        rank: int,
        *,
        hidden_size: int | None = None,
        down_scale: float = 0.01,
    ):
        super().__init__()
        self._config = config
        self.num_experts = int(num_experts)
        self.hidden_size = int(config.hidden_size if hidden_size is None else hidden_size)
        self.expert_dim = int(expert_dim)
        self.rank = int(rank)

        def _u(out_d: int, in_d: int, scale: float = 1.0) -> mx.array:
            bound = in_d**-0.5
            w = mx.random.uniform(
                low=-bound,
                high=bound,
                shape=(self.num_experts, out_d, in_d),
            )
            return w * scale if scale != 1.0 else w

        self.a_gate = _u(self.rank, self.hidden_size)
        self.b_gate = _u(self.expert_dim, self.rank)
        self.w_up = _u(self.expert_dim, self.hidden_size)
        self.w_down = _u(self.hidden_size, self.expert_dim, scale=float(down_scale))
        self.bias = mx.full((self.num_experts,), 1e-6, dtype=mx.float32)

    def uses_hadamard(self, in_dim: int) -> bool:
        return bool(self._config.use_hadamard and (in_dim & (in_dim - 1) == 0))

    def prepare_input(self, x: mx.array, in_dim: int) -> mx.array:
        if self.uses_hadamard(in_dim):
            x = mx.hadamard_transform(x)
        quantized = mx.from_fp8(mx.to_fp8(x), x.dtype)
        return x + mx.stop_gradient(quantized - x)

    def effective_weight(
        self,
        weight: mx.array,
        dtype,
        cache_key: object | None = None,
    ) -> mx.array:
        step_cache = _step_ste_weight_cache.get()
        if step_cache is not None and isinstance(cache_key, tuple) and len(cache_key) >= 2:
            cached_q = step_cache.get((id(self), cache_key[1]))
            if (
                cached_q is not None
                and cached_q.dtype == dtype
                and cached_q.shape == weight.shape
            ):
                return _ste_cached_weight(weight, cached_q)
        cache = _effective_weight_cache.get()
        key = None
        if cache is not None and cache_key is not None:
            key = (cache_key, str(dtype))
            if key in cache:
                return cache[key]
        if self._config.per_tensor_weight_scale:
            axis = (-2, -1) if weight.ndim >= 3 else None
            weight_scale = mx.maximum(mx.mean(mx.abs(weight), axis=axis, keepdims=True), 1e-5)
        else:
            weight_scale = mx.maximum(mx.mean(mx.abs(weight), axis=-1, keepdims=True), 1e-5)
        normalized = weight / weight_scale
        ternary = mx.where(normalized > 0.5, 1.0, mx.where(normalized < -0.5, -1.0, 0.0))
        quantized_weight = ternary * weight_scale
        effective = (mx.stop_gradient(quantized_weight) + (weight - mx.stop_gradient(weight))).astype(dtype)
        if cache is not None and key is not None:
            cache[key] = effective
        return effective


class MLXRFMoE(nn.Module):
    def __init__(self, config: MLXBitNetConfig):
        super().__init__()
        expert_dim = config.rfmoe_expert_dim or config.intermediate_size // 4
        rank = config.rfmoe_rank or max(1, config.hidden_size // 16)
        self._config = config
        self._expert_dim = expert_dim
        self._rank = rank
        self.theta = config.rfmoe_theta
        self.norm_scores = bool(config.rfmoe_norm_scores)
        self.backend = (
            "hybrid"
            if config.rfmoe_backend == "auto" and mx.metal.is_available()
            else "host"
            if config.rfmoe_backend == "auto"
            else config.rfmoe_backend
        )
        latent_dim = int(config.rfmoe_latent_dim) if config.rfmoe_latent_dim else 0
        if latent_dim > 0 and latent_dim != config.hidden_size:
            self._latent_dim = latent_dim
            self.latent_down = MLXHBitLinear(config.hidden_size, latent_dim, config)
            self.latent_up = MLXHBitLinear(latent_dim, config.hidden_size, config)
            self.latent_up.weight = self.latent_up.weight * 0.1
            self._bank_down_scale = 0.1
        else:
            self._latent_dim = None
            self.latent_down = None
            self.latent_up = None
            self._bank_down_scale = 0.01
        shared_dim = int(config.rfmoe_shared_expert_dim)
        if shared_dim > 0:
            self.shared_up = MLXHBitLinear(config.hidden_size, shared_dim * 2, config)
            self.shared_down = MLXHBitLinear(shared_dim, config.hidden_size, config)
            self.shared_down.weight = self.shared_down.weight * 0.01
        else:
            self.shared_up = None
            self.shared_down = None
        expert_hidden = self._latent_dim or config.hidden_size
        self.bank = MLXRFMoEBank(
            config,
            config.rfmoe_num_experts,
            expert_dim,
            rank,
            hidden_size=expert_hidden,
            down_scale=self._bank_down_scale,
        )
        self.cold_experts: list[MLXRFMoEExpert] = []
        self.usage_ema = mx.full((config.rfmoe_num_experts,), 1.0 / config.rfmoe_num_experts)
        self.last_usage = mx.zeros((config.rfmoe_num_experts,))
        self.last_fire_rate = mx.zeros((config.rfmoe_num_experts,))
        self.last_gate = mx.zeros((config.rfmoe_num_experts, 1))
        self.last_gate_mask = mx.ones((1,))
        self.last_density = mx.array(0.0)
        self.last_score_mean = mx.array(1.0)
        self._pin_generation = 0
        self._pinned_rfmoe_packed = None
        self._pinned_rfmoe_dense = None
        self._pinned_rfmoe_dtype = None
        self.packed_cap_factor: float | None = None
        self.freeze(
            keys=[
                "usage_ema",
                "last_usage",
                "last_fire_rate",
                "last_gate",
                "last_gate_mask",
                "last_density",
                "last_score_mean",
            ],
            recurse=False,
        )

    @property
    def num_experts(self) -> int:
        return self.bank.num_experts + len(self.cold_experts)

    def all_biases_f32(self) -> mx.array:
        """Return contiguous 1D float32 threshold biases ``[E_total]``."""
        base = self.bank.bias.astype(mx.float32).reshape(-1)
        if not self.cold_experts:
            return base
        cold = mx.concatenate([exp.bias.astype(mx.float32).reshape(-1) for exp in self.cold_experts], axis=0)
        return mx.concatenate([base, cold], axis=0)

    def get_expert_bias(self, index: int) -> float:
        idx = index if index >= 0 else self.num_experts + index
        if idx < self.bank.num_experts:
            return float(self.bank.bias[idx].astype(mx.float32).item())
        return float(self.cold_experts[idx - self.bank.num_experts].bias.astype(mx.float32).item())

    def set_expert_bias(self, index: int, value: float) -> None:
        idx = index if index >= 0 else self.num_experts + index
        if idx < self.bank.num_experts:
            arr = np.asarray(self.bank.bias.astype(mx.float32)).copy()
            arr[idx] = float(value)
            self.bank.bias = mx.array(arr, dtype=mx.float32)
        else:
            self.cold_experts[idx - self.bank.num_experts].bias = mx.array([float(value)], dtype=mx.float32)

    def set_all_biases(self, values) -> None:
        vals = np.asarray(values, dtype=np.float32).reshape(-1)
        if vals.shape[0] != self.num_experts:
            raise ValueError(f"Expected {self.num_experts} biases, got {vals.shape[0]}")
        n_base = self.bank.num_experts
        self.bank.bias = mx.array(vals[:n_base], dtype=mx.float32)
        for i, exp in enumerate(self.cold_experts):
            exp.bias = mx.array([float(vals[n_base + i])], dtype=mx.float32)

    def _stacked_weights(self) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        if not self.cold_experts:
            return (
                self.bank.a_gate,
                self.bank.b_gate,
                self.bank.w_up,
                self.bank.w_down,
            )
        w_dtype = self.bank.w_up.dtype
        return (
            mx.concatenate([self.bank.a_gate, mx.stack([e.a_gate.weight.astype(w_dtype) for e in self.cold_experts])], axis=0),
            mx.concatenate([self.bank.b_gate, mx.stack([e.b_gate.weight.astype(w_dtype) for e in self.cold_experts])], axis=0),
            mx.concatenate([self.bank.w_up, mx.stack([e.w_up.weight.astype(w_dtype) for e in self.cold_experts])], axis=0),
            mx.concatenate([self.bank.w_down, mx.stack([e.w_down.weight.astype(w_dtype) for e in self.cold_experts])], axis=0),
        )

    def add_expert(self, bias: float = 10.0) -> MLXRFMoEExpert:
        """Append a cold expert while keeping the stacked base bank natively freezable."""
        ref_dtype = self.bank.w_up.dtype
        expert = MLXRFMoEExpert(
            self._config,
            self._expert_dim,
            self._rank,
            hidden_size=self.bank.hidden_size,
            down_scale=self._bank_down_scale,
        )
        if ref_dtype != expert.w_up.weight.dtype:
            expert.set_dtype(ref_dtype)
        expert.bias = mx.array([float(bias)], dtype=mx.float32)
        expert.train(self.training)
        self.cold_experts.append(expert)
        self.usage_ema = mx.concatenate([self.usage_ema.astype(mx.float32), mx.zeros((1,), dtype=mx.float32)], axis=0)
        self.last_usage = mx.concatenate([self.last_usage.astype(mx.float32), mx.zeros((1,), dtype=mx.float32)], axis=0)
        self.last_fire_rate = mx.concatenate([self.last_fire_rate.astype(mx.float32), mx.zeros((1,), dtype=mx.float32)], axis=0)
        self.last_gate = mx.concatenate(
            [self.last_gate, mx.zeros((1, int(self.last_gate.shape[1])), dtype=self.last_gate.dtype)], axis=0
        )
        self.clear_pinned_stacked_weights()
        self.freeze(
            keys=[
                "usage_ema",
                "last_usage",
                "last_fire_rate",
                "last_gate",
                "last_gate_mask",
                "last_density",
                "last_score_mean",
            ],
            recurse=False,
        )
        return expert

    def _grouped_linear(self, x: mx.array, weight: mx.array, in_dim: int, expert_indices: mx.array, cache_tag: str) -> mx.array:
        prepared = self.bank.prepare_input(x, in_dim)
        eff = self.bank.effective_weight(
            weight,
            prepared.dtype,
            (id(self), cache_tag, id(weight), self._pin_generation),
        ).swapaxes(-1, -2)
        return mx.squeeze(
            mx.gather_mm(
                prepared[:, None, :],
                eff,
                rhs_indices=expert_indices,
            ),
            axis=1,
        )

    def _metal_grouped_linear(
        self, x: mx.array, weight: mx.array, in_dim: int, active: mx.array, routes, cache_tag: str
    ) -> mx.array:
        shape = x.shape
        prepared = self.bank.prepare_input(x.reshape(-1, shape[-1]), in_dim).reshape(shape)
        eff = self.bank.effective_weight(
            weight,
            prepared.dtype,
            (id(self), cache_tag, id(weight), self._pin_generation),
        )
        return routed_grouped_linear(prepared, eff, active, routes)

    def _hybrid_grouped_linear(
        self,
        x: mx.array,
        weight: mx.array,
        in_dim: int,
        active: mx.array,
        expert_indices: mx.array,
        token_indices: mx.array,
        expert_offsets: mx.array,
        cache_tag: str,
    ) -> mx.array:
        shape = x.shape
        prepared = self.bank.prepare_input(x.reshape(-1, shape[-1]), in_dim).reshape(shape)
        eff = self.bank.effective_weight(
            weight,
            prepared.dtype,
            (id(self), cache_tag, id(weight), self._pin_generation),
        )
        return compacted_grouped_linear(
            prepared,
            eff,
            active,
            expert_indices,
            token_indices,
            expert_offsets,
        )

    def _scores_with_raw(self, flat: mx.array, a_gate_w: mx.array | None = None):
        if a_gate_w is None:
            a_gate_w = self._stacked_weights()[0]
        score_src = flat
        if self.norm_scores:
            xf = flat.astype(mx.float32)
            rms = mx.sqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + 1e-6)
            score_src = (xf / rms).astype(flat.dtype)
        score_input = self.bank.prepare_input(score_src, self.bank.hidden_size)
        a_gate = self.bank.effective_weight(
            a_gate_w,
            score_input.dtype,
            (id(self), "a_gate", id(a_gate_w), self._pin_generation),
        )
        # Single dense GEMM beats einsum("td,erd->etr") in both fwd and bwd on Metal.
        z = (
            score_input @ a_gate.reshape(-1, score_input.shape[-1]).T
        ).reshape(score_input.shape[0], a_gate.shape[0], self._rank).transpose(1, 0, 2)
        # Keep score norm and threshold subtraction in float32 so BF16 ULP
        # rounding cannot stall small bias-controller adjustments.
        z_f32 = z.astype(mx.float32)
        raw_score_f32 = mx.sqrt(mx.sum(z_f32 * z_f32, axis=-1) + 1e-12)
        biases_f32 = self.all_biases_f32()[:, None]
        gate_stack = mx.maximum(raw_score_f32 - biases_f32, 0.0).astype(z.dtype)
        return z, gate_stack, raw_score_f32.astype(z.dtype)

    def _scores(self, flat: mx.array):
        z, gate_stack, _ = self._scores_with_raw(flat)
        return z, gate_stack

    def _bias_sig(self):
        return (id(self.bank.bias), *(id(exp.bias) for exp in self.cold_experts))

    def _metal_forward_arrays(self, x: mx.array):
        # Adaptive looping can bypass whole-step compilation. Trace the expert
        # block once per pinned inference cache even in that case, keying on
        # pin generation, theta, and bias array identities to avoid stale traces.
        cache = _effective_weight_cache.get()
        pinned = self._pinned_rfmoe_dense is not None or self._pinned_rfmoe_packed is not None
        if (
            not self.training
            and not _in_compiled_decode.get()
            and x.size == x.shape[-1]
            and cache is not None
            and pinned
        ):
            key = (("rfmoe_decode", id(self), self._pin_generation, float(self.theta), self._bias_sig()), str(x.dtype))
            if key not in cache:
                cache[key] = mx.compile(self._metal_forward)
            return cache[key](x)
        return self._metal_forward(x)

    def _metal_forward(self, x: mx.array):
        flat = x.reshape(-1, x.shape[-1])
        a_gate_w, b_gate_w, w_up_w, w_down_w = self._stacked_weights()
        z, gate_stack, raw_score = self._scores_with_raw(flat, a_gate_w)
        active = gate_stack >= self.theta
        routes = compact_routes(active)
        tokens = int(flat.shape[0])
        hidden_dim = int(self.bank.hidden_size)
        if (
            tokens > 128
            and hidden_dim % 32 == 0
            and self._expert_dim % 32 == 0
            and self._rank % 32 == 0
            and max(self._rank, self._expert_dim) <= M1_PREP_MAX_DIM
            and mx.metal.is_available()
            and mx.default_device() == mx.gpu
        ):
            x_prep = self.bank.prepare_input(flat, hidden_dim)
            dt = x_prep.dtype
            bw = self.bank.effective_weight(b_gate_w, dt, (id(self), "b_gate", id(b_gate_w), self._pin_generation))
            uw = self.bank.effective_weight(w_up_w, dt, (id(self), "w_up", id(w_up_w), self._pin_generation))
            dw = self.bank.effective_weight(w_down_w, dt, (id(self), "w_down", id(w_down_w), self._pin_generation))
            packed_cap = None
            if self.packed_cap_factor is not None and 0.0 < float(self.packed_cap_factor) < 1.0:
                raw_cap = int(math.ceil(float(self.packed_cap_factor) * self.num_experts * tokens))
                packed_cap = min(self.num_experts * tokens, max(64, ((raw_cap + 63) // 64) * 64))
            output = rfmoe_packed_forward(
                x_prep,
                z,
                gate_stack,
                active,
                bw,
                uw,
                dw,
                hadamard_z=self.bank.uses_hadamard(self._rank),
                hadamard_exp=self.bank.uses_hadamard(self._expert_dim),
                routes=routes,
                packed_cap=packed_cap,
            )
            return output.reshape(x.shape), gate_stack, mx.mean(active), raw_score
        gate = mx.sigmoid(self._metal_grouped_linear(z, b_gate_w, self._rank, active, routes, "b_gate"))
        hidden = gate * self._metal_grouped_linear(flat[None, :, :], w_up_w, self.bank.hidden_size, active, routes, "w_up")
        contribution = self._metal_grouped_linear(hidden, w_down_w, self._expert_dim, active, routes, "w_down")
        output = mx.sum(gate_stack[..., None] * contribution, axis=0)
        return output.reshape(x.shape), gate_stack, mx.mean(active), raw_score

    def _host_forward_arrays(self, x: mx.array):
        flat = x.reshape(-1, x.shape[-1])
        a_gate_w, b_gate_w, w_up_w, w_down_w = self._stacked_weights()
        z, gate_stack, raw_score = self._scores_with_raw(flat, a_gate_w)

        active = np.argwhere(np.array(gate_stack >= self.theta))
        output = mx.zeros_like(flat)
        if active.size:
            expert_indices = mx.array(active[:, 0], dtype=mx.uint32)
            token_indices = mx.array(active[:, 1], dtype=mx.uint32)
            selected_z = z[expert_indices, token_indices]
            selected_gates = gate_stack[expert_indices, token_indices]
            gate = mx.sigmoid(self._grouped_linear(selected_z, b_gate_w, self._rank, expert_indices, "b_gate"))
            hidden = gate * self._grouped_linear(flat[token_indices], w_up_w, self.bank.hidden_size, expert_indices, "w_up")
            contribution = self._grouped_linear(hidden, w_down_w, self._expert_dim, expert_indices, "w_down")
            output = output.at[token_indices].add(selected_gates[:, None] * contribution)
        hard_density = mx.array(active.shape[0] / max(gate_stack.size, 1))
        return output.reshape(x.shape), gate_stack, hard_density, raw_score

    def _hybrid_forward_arrays(self, x: mx.array):
        flat = x.reshape(-1, x.shape[-1])
        a_gate_w, b_gate_w, w_up_w, w_down_w = self._stacked_weights()
        z, gate_stack, raw_score = self._scores_with_raw(flat, a_gate_w)
        active = gate_stack >= self.theta
        active_pairs = np.argwhere(np.array(active))
        expert_indices = mx.array(active_pairs[:, 0], dtype=mx.uint32)
        token_indices = mx.array(active_pairs[:, 1], dtype=mx.uint32)
        expert_offsets = mx.array(
            np.searchsorted(active_pairs[:, 0], np.arange(self.num_experts + 1)),
            dtype=mx.uint32,
        )
        gate = mx.sigmoid(
            self._hybrid_grouped_linear(
                z, b_gate_w, self._rank, active, expert_indices, token_indices, expert_offsets, "b_gate"
            )
        )
        hidden = gate * self._hybrid_grouped_linear(
            flat[None, :, :], w_up_w, self.bank.hidden_size, active, expert_indices, token_indices, expert_offsets, "w_up"
        )
        contribution = self._hybrid_grouped_linear(
            hidden, w_down_w, self._expert_dim, active, expert_indices, token_indices, expert_offsets, "w_down"
        )
        output = mx.sum(gate_stack[..., None] * contribution, axis=0)
        return output.reshape(x.shape), gate_stack, mx.mean(active), raw_score

    def pin_stacked_weights(self, dtype, *, prefer_packed: bool = True) -> list[mx.array]:
        """Pre-stack / pack per-expert weights for M=1 sparse early-exit decode."""
        self.clear_pinned_stacked_weights()
        if not mx.metal.is_available():
            return []
        hidden = self.bank.hidden_size
        if max(hidden, self._expert_dim, self._rank) > M1_PREP_MAX_DIM:
            return []
        weights = self._stacked_weights()
        can_pack = (
            prefer_packed
            and not self._config.per_tensor_weight_scale
            and _recurrent_quantized_matmul.get()
            and all(w.shape[-1] % 32 == 0 and min(w.shape[-2], w.shape[-1]) >= 32 for w in weights)
        )
        if can_pack:
            try:
                packed_list = []
                scales_list = []
                group_sizes = []
                for w in weights:
                    slices = [pack_ternary_weight(w[e]) for e in range(self.num_experts)]
                    packed_list.append(mx.stack([s[0] for s in slices]))
                    scales_list.append(mx.stack([s[1].astype(dtype) for s in slices]))
                    group_sizes.append(int(slices[0][2]))
                self._pinned_rfmoe_packed = (
                    tuple(packed_list),
                    tuple(scales_list),
                    (group_sizes[0], group_sizes[1], group_sizes[3]),
                )
                self._pinned_rfmoe_dtype = dtype
                self._pin_generation += 1
                return [*packed_list, *scales_list]
            except ValueError:
                pass

        dense_list = [self.bank.effective_weight(w, dtype) for w in weights]
        dummy_scale = mx.zeros((1,), dtype=dtype)
        self._pinned_rfmoe_dense = (tuple(dense_list), dummy_scale)
        self._pinned_rfmoe_dtype = dtype
        self._pin_generation += 1
        return [*dense_list, dummy_scale]

    def clear_pinned_stacked_weights(self) -> None:
        self._pinned_rfmoe_packed = None
        self._pinned_rfmoe_dense = None
        self._pinned_rfmoe_dtype = None
        self._pin_generation += 1

    def _can_fused_m1(self, x: mx.array) -> bool:
        return (
            not self.training
            and self.backend in ("metal", "hybrid")
            and x.size == x.shape[-1]
            and self._pinned_rfmoe_dtype is not None
            and x.dtype == self._pinned_rfmoe_dtype
            and (self._pinned_rfmoe_packed is not None or self._pinned_rfmoe_dense is not None)
        )

    def _fused_m1_forward(self, x: mx.array):
        flat = x.reshape(1, x.shape[-1])
        biases = self.all_biases_f32()
        if self._pinned_rfmoe_packed is not None:
            ws, ss, (gd, gr, gh) = self._pinned_rfmoe_packed
            packed = True
        else:
            ws, dummy_s = self._pinned_rfmoe_dense
            ss = (dummy_s, dummy_s, dummy_s, dummy_s)
            gd = gr = gh = 1
            packed = False
        out, gate_stack, hard_density, raw_score = rfmoe_m1_forward(
            flat,
            ws[0], ss[0],
            ws[1], ss[1],
            ws[2], ss[2],
            ws[3], ss[3],
            biases,
            float(self.theta),
            num_experts=self.num_experts,
            hidden_dim=self.bank.hidden_size,
            expert_dim=self._expert_dim,
            rank=self._rank,
            packed=packed,
            group_d=gd,
            group_r=gr,
            group_h=gh,
            norm_scores=self.norm_scores,
            hadamard_x=self.bank.uses_hadamard(self.bank.hidden_size),
            hadamard_z=self.bank.uses_hadamard(self._rank),
            hadamard_h=self.bank.uses_hadamard(self._expert_dim),
        )
        return out.reshape(x.shape), gate_stack, hard_density, raw_score

    def _shared_expert_forward(self, x: mx.array) -> mx.array:
        if self.shared_up.can_fuse_decode(x) and self.shared_down.can_fuse_decode(x):
            h = self.shared_up.fused_decode(x, epilogue="swiglu")
            return self.shared_down.fused_decode(h)
        gate, val = mx.split(self.shared_up(x), 2, axis=-1)
        return self.shared_down(nn.silu(gate) * val)

    def forward_arrays(self, x: mx.array):
        u = self.latent_down(x) if self.latent_down is not None else x
        if self._can_fused_m1(u):
            cache = _effective_weight_cache.get()
            if not _in_compiled_decode.get() and cache is not None:
                key = (("rfmoe_m1_fused", id(self), self._pin_generation, float(self.theta), self._bias_sig()), str(u.dtype))
                if key not in cache:
                    cache[key] = mx.compile(self._fused_m1_forward)
                out_lat, gate_stack, hard_density, raw_score = cache[key](u)
            else:
                out_lat, gate_stack, hard_density, raw_score = self._fused_m1_forward(u)
        elif self.backend == "metal":
            out_lat, gate_stack, hard_density, raw_score = self._metal_forward_arrays(u)
        elif self.backend == "hybrid":
            out_lat, gate_stack, hard_density, raw_score = self._hybrid_forward_arrays(u)
        else:
            out_lat, gate_stack, hard_density, raw_score = self._host_forward_arrays(u)
        out = self.latent_up(out_lat) if self.latent_up is not None else out_lat
        if self.shared_up is not None:
            out = out + self._shared_expert_forward(x)
        return out, gate_stack, hard_density, raw_score

    def _finalize_loop_stats(self, entries: list) -> None:
        total_toks = mx.maximum(sum(e[3] for e in entries), mx.array(1.0, dtype=mx.float32))
        fire_rate = sum(e[0] for e in entries) / total_toks
        usage = sum(e[1] for e in entries) / total_toks
        score_mean = sum(e[2] for e in entries) / (total_toks * float(self.num_experts))
        first_gate, first_mask = entries[0][4], entries[0][5]
        self.last_gate = first_gate
        self.last_gate_mask = (
            first_mask.reshape(-1).astype(mx.float32)
            if first_mask is not None
            else mx.ones((first_gate.shape[1],), dtype=mx.float32)
        )
        self.last_fire_rate = mx.stop_gradient(fire_rate)
        self.last_usage = usage
        self.last_density = mx.stop_gradient(mx.mean(fire_rate))
        self.last_score_mean = mx.stop_gradient(score_mean)
        if not _rfmoe_defer_ema.get():
            self.usage_ema = (
                0.99 * self.usage_ema.astype(mx.float32) + 0.01 * mx.stop_gradient(fire_rate)
            )

    def update_stats(
        self,
        gate_stack: mx.array,
        hard_density: mx.array,
        raw_score: mx.array | None = None,
    ) -> None:
        if not self.training or _in_compiled_decode.get():
            return
        v_mask = _rfmoe_valid_mask.get()
        active_f = (gate_stack >= self.theta).astype(mx.float32)
        gate_f = gate_stack.astype(mx.float32)
        score_f = raw_score.astype(mx.float32) if raw_score is not None else gate_f
        if v_mask is not None:
            m = v_mask.reshape(-1).astype(mx.float32)
            tok_count = mx.sum(m)
            act_sum = mx.sum(active_f * m[None, :], axis=1)
            gate_sum = mx.sum(gate_f * m[None, :], axis=1)
            score_sum = mx.sum(score_f * m[None, :])
        else:
            tok_count = mx.array(float(gate_stack.shape[1]), dtype=mx.float32)
            act_sum = mx.sum(active_f, axis=1)
            gate_sum = mx.sum(gate_f, axis=1)
            score_sum = mx.sum(score_f)
        entry = (act_sum, gate_sum, score_sum, tok_count, gate_stack, v_mask)
        acc = _rfmoe_loop_stats.get()
        if acc is not None:
            acc.setdefault(id(self), []).append(entry)
        else:
            self._finalize_loop_stats([entry])

    def __call__(self, x: mx.array) -> mx.array:
        output, gate_stack, hard_density, raw_score = self.forward_arrays(x)
        self.update_stats(gate_stack, hard_density, raw_score)
        return output

    def aux_losses(self, s: float, alpha: float):
        last_usage = self.last_usage.astype(mx.float32)
        last_gate = self.last_gate.astype(mx.float32)
        density = mx.mean(last_usage)
        usage = last_usage / mx.maximum(mx.sum(last_usage), 1e-8)
        order = mx.argsort(self.usage_ema.astype(mx.float32))[::-1]
        ranked = usage[order]
        n_exp = self.num_experts
        ranks = mx.arange(1, n_exp + 1, dtype=mx.float32)
        target = ranks ** (-s)
        target = (1.0 - alpha) * target / mx.sum(target) + alpha / n_exp
        locality = mx.sum(target * (mx.log(mx.maximum(target, 1e-8)) - mx.log(mx.maximum(ranked, 1e-8))))
        if self.last_gate_mask is not None and self.last_gate_mask.shape[0] == last_gate.shape[1]:
            m = self.last_gate_mask.astype(mx.float32)[None, :]
            denom = mx.maximum(mx.sum(m), 1.0)
            mean_g = mx.sum(last_gate * m, axis=1, keepdims=True) / denom
            centered = (last_gate - mean_g) * m
        else:
            centered = last_gate - mx.mean(last_gate, axis=1, keepdims=True)
        normalized = _safe_normalize(centered, axis=1, floor=1e-8)
        correlation = normalized @ normalized.T
        off_diagonal = correlation - mx.diag(mx.diag(correlation))
        diversity = mx.sum(mx.square(mx.maximum(off_diagonal, 0.0))) / max(
            n_exp * (n_exp - 1), 1
        )
        return density, locality, diversity


class MLXLoopHyperConnection(nn.Module):
    def __init__(self, config: MLXBitNetConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        flat = 4 * config.hidden_size
        self.norm = mlx_make_norm(flat, config)
        self.w_pre = nn.Linear(flat, 4)
        self.w_post = nn.Linear(flat, 4)
        self.w_res = nn.Linear(flat, 4)
        self.alpha_pre = mx.array([1.0])
        self.alpha_post = mx.array([1.0])
        self.alpha_res = mx.array([1.0])
        self.loop_embed = nn.Embedding(64, config.hidden_size)
        symmetry_break = mx.array([-0.015, -0.005, 0.005, 0.015], dtype=mx.float32)
        self.w_pre.weight = mx.zeros_like(self.w_pre.weight)
        self.w_pre.bias = mx.full(self.w_pre.bias.shape, -math.log(3.0)) + symmetry_break
        self.w_post.weight = mx.zeros_like(self.w_post.weight)
        self.w_post.bias = mx.full(self.w_post.bias.shape, -3.0) + symmetry_break
        self.w_res.weight = mx.zeros_like(self.w_res.weight)
        self.w_res.bias = mx.full(self.w_res.bias.shape, 3.0) + symmetry_break
        self.loop_embed.weight = mx.zeros_like(self.loop_embed.weight)

    @staticmethod
    def expand(x: mx.array) -> mx.array:
        return mx.broadcast_to(x[:, :, None, :], (*x.shape[:2], 4, x.shape[-1]))

    @staticmethod
    def fold(y: mx.array) -> mx.array:
        return mx.mean(y, axis=2)

    def project_in(self, y: mx.array):
        z = self.norm(y.reshape(*y.shape[:2], -1))
        pre = mx.sigmoid(self.alpha_pre * (z @ self.w_pre.weight.T) + self.w_pre.bias)
        post = 2.0 * mx.sigmoid(self.alpha_post * (z @ self.w_post.weight.T) + self.w_post.bias)
        residual = mx.sigmoid(self.alpha_res * (z @ self.w_res.weight.T) + self.w_res.bias)
        return mx.sum(pre[..., None] * y, axis=2), post, residual

    @staticmethod
    def write_back(y: mx.array, output: mx.array, post: mx.array, residual: mx.array) -> mx.array:
        return residual[..., None] * y + post[..., None] * output[:, :, None, :]


class MLXPaTHAttention(nn.Module):
    def __init__(self, config: MLXBitNetConfig):
        super().__init__()
        self.config = config
        self.num_blocks = config.block_size
        self.fixed_block_width = None
        # Experimental: 594M A/B found no decode win for another quadratic
        # cache. Keep it available for profiling, disabled in normal inference.
        self.cache_path_products = False
        hidden = config.hidden_size
        self.head_dim = hidden // config.num_attention_heads
        self.qkv = MLXHBitLinear(hidden, hidden * 3, config)
        self.out = MLXHBitLinear(hidden, hidden, config)
        path_rank = min(32, hidden)
        self.path_down = MLXHBitLinear(hidden, path_rank, config)
        self.path_up = MLXHBitLinear(path_rank, hidden, config)
        self.path_conv_weight = mx.random.normal((hidden, 3)) * 0.02
        self.path_beta = nn.Linear(hidden, config.num_attention_heads)
        self.path_forget = nn.Linear(hidden, config.num_attention_heads)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        # -2.0 (sigmoid ~0.12) so Infini memory starts as a small residual nudge
        # rather than a 50/50 blend with untrained memory on context-ramp transitions.
        self.memory_gate = mx.full((config.num_attention_heads,), -2.0)
        if config.infini_decay:
            # Multi-scale log-spaced head init: logit in [0.85, 7.0] -> gamma in [0.70, 0.9991].
            # Fast-forgetting heads avoid 1/N z-dilution on topic shifts; slow heads preserve
            # 100+ flush long-horizon recall (and resist short-context drift via small sigmoid').
            if config.num_attention_heads == 1:
                self.memory_decay = mx.array([3.0], dtype=mx.float32)
            else:
                self.memory_decay = mx.linspace(0.85, 7.0, config.num_attention_heads).astype(mx.float32)
            if config.infini_decay_freeze:
                self.freeze(keys=["memory_decay"], recurse=False)
        if config.use_topk_blocks:
            # -2.0 (sigmoid ~0.12) so retrieval starts as a nudge the model can grow
            # into. The memory gate's 0.0 init puts half the output into an untrained
            # branch, which measurably costs perplexity before it learns its way out.
            # Only registered when enabled, so existing checkpoints still resume.
            self.topk_gate = mx.full((config.num_attention_heads,), -2.0)
        self.out.weight = self.out.weight * 0.01
        # Paper Infini: M (B,H,Dm,Dv), z (B,H,Dm). Dm is the key-feature dim and is
        # what bounds capacity — M holds Dm*Dv numbers per head, so it stores the
        # window losslessly once Dm >= tokens-per-reset. Dv stays head_dim.
        self.memory_dim = int(config.infini_memory_expand) or self.head_dim
        if self.memory_dim != self.head_dim:
            # Shared across heads on purpose: capacity belongs in the per-head M,
            # not in the projection, so widening Dm costs ~no extra parameters.
            self.memory_proj = nn.Linear(self.head_dim, self.memory_dim, bias=False)
            if config.infini_feature_map == "favor":
                # Performer FAVOR+ requires unit-variance random feature weights.
                self.memory_proj.weight = mx.random.normal((self.memory_dim, self.head_dim))
        d = self.head_dim
        h = config.num_attention_heads
        self.memory_m = mx.zeros((0, h, self.memory_dim, d), dtype=mx.float32)
        self.memory_z = mx.zeros((0, h, self.memory_dim), dtype=mx.float32)
        self.memory_initialized = mx.zeros((0,), dtype=mx.bool_)
        self._empty_memory_ids: tuple[int, int, int] | None = (
            id(self.memory_m),
            id(self.memory_z),
            id(self.memory_initialized),
        )
        self.freeze(keys=["memory_m", "memory_z", "memory_initialized"], recurse=False)

    def reset_memory(self, batch_size: int | None = None) -> None:
        batch_size = self.memory_m.shape[0] if batch_size is None else batch_size
        d = self.head_dim
        h = self.config.num_attention_heads
        self.memory_m = mx.zeros((batch_size, h, self.memory_dim, d), dtype=mx.float32)
        self.memory_z = mx.zeros((batch_size, h, self.memory_dim), dtype=mx.float32)
        self.memory_initialized = mx.zeros((batch_size,), dtype=mx.bool_)
        self._empty_memory_ids = (
            id(self.memory_m),
            id(self.memory_z),
            id(self.memory_initialized),
        )

    def new_inference_cache(self, batch_size: int) -> "MLXPaTHInferenceCache":
        if self.config.use_topk_blocks:
            raise NotImplementedError(
                "use_topk_blocks is a training-only A/B branch: the decode cache keeps "
                "only the open chunk and the Infini banks, so past blocks are not "
                "retrievable. Train with it to compare perplexity, then disable it to "
                "generate."
            )
        d = self.head_dim
        h = self.config.num_attention_heads
        return MLXPaTHInferenceCache(
            memory_m=mx.zeros((batch_size, h, self.memory_dim, d), dtype=mx.float32),
            memory_z=mx.zeros((batch_size, h, self.memory_dim), dtype=mx.float32),
            memory_initialized=mx.zeros((batch_size,), dtype=mx.bool_),
        )

    def _memory_features(self, x: mx.array) -> mx.array:
        """phi() of the key/query features, widened to ``memory_dim`` when asked."""
        if self.config.infini_feature_map == "favor":
            # Performer FAVOR+ positive random features approximating exp(q·k / sqrt(d)):
            # scale x by d^{-1/4} so ||x_scaled||^2 / 2 = ||x||^2 / (2*sqrt(d)) stays O(sqrt(d)/2)
            # instead of underflowing below _MEMORY_EPS, and avoid per-key max shifts
            # that would distort relative weights across keys summed into M and z.
            x_scaled = x * (self.head_dim ** -0.25)
            projected = self.memory_proj(x_scaled) if self.memory_dim != self.head_dim else x_scaled
            norm = mx.sum(x_scaled * x_scaled, axis=-1, keepdims=True) * 0.5
            return mx.exp(mx.minimum(projected - norm, 20.0)) * (self.memory_dim ** -0.5)
        projected = self.memory_proj(x) if self.memory_dim != self.head_dim else x
        return _infini_sigma(projected)

    def _retrieve_memory(
        self,
        q: mx.array,
        memory_m: mx.array,
        memory_z: mx.array,
    ) -> mx.array:
        """A_mem = σ(Q) M / (σ(Q) z).

        M and z stay in the graph so gradient reaches whatever wrote them. Detaching
        here leaves only σ(Q) trainable, which turns the memory into a fixed
        content-free blur worth ~0 perplexity. ``_next_memory`` bounds how far back
        that gradient runs.
        """
        sq = self._memory_features(q.astype(mx.float32))
        numerator = sq @ memory_m
        denominator = mx.sum(sq * memory_z[:, :, None, :], axis=-1, keepdims=True)
        denominator = mx.maximum(denominator, _MEMORY_EPS)
        return numerator / denominator

    def _next_memory(
        self,
        keys: mx.array,
        values: mx.array,
        rows: mx.array,
        memory_m: mx.array,
        memory_z: mx.array,
        memory_initialized: mx.array,
        *,
        reset_rows: mx.array | None = None,
        key_mask: mx.array | None = None,
        key_weights: mx.array | None = None,
    ):
        """Paper Linear or Linear+Delta update; rows masks batch items that may write.

        When ``reset_rows`` is provided, rows marked True clear their prior memory
        bank before writing (used on packed document boundaries so doc B never
        mixes with doc A). ``key_mask`` (B, W) restricts writes to keys belonging
        to the chunk's trailing document.
        """
        memory_m = mx.stop_gradient(memory_m)
        memory_z = mx.stop_gradient(memory_z)
        if reset_rows is not None:
            keep_prior = (~reset_rows)[:, None, None, None]
            base_m = mx.where(keep_prior, memory_m, 0.0)
            base_z = mx.where((~reset_rows)[:, None, None], memory_z, 0.0)
            init_base = mx.where(reset_rows, False, memory_initialized)
        else:
            base_m = memory_m
            base_z = memory_z
            init_base = memory_initialized
        if self.config.infini_decay:
            decay = mx.sigmoid(self.memory_decay.astype(mx.float32))
            base_m = base_m * decay[None, :, None, None]
            base_z = base_z * decay[None, :, None]
        sk_raw = self._memory_features(keys.astype(mx.float32))
        sk = sk_raw
        if key_mask is not None:
            sk = mx.where(key_mask[:, None, :, None], sk, 0.0)
        if key_weights is not None:
            sk = sk * key_weights.astype(mx.float32)[:, None, :, None]
        vf = values.astype(mx.float32)
        if self.config.infini_delta_rule:
            den = mx.sum(sk_raw * base_z[:, :, None, :], axis=-1, keepdims=True)
            den = mx.maximum(den, _MEMORY_EPS)
            retrieved = (sk_raw @ base_m) / den
            delta_v = vf - retrieved
            m_update = sk.swapaxes(-1, -2) @ delta_v
        else:
            m_update = sk.swapaxes(-1, -2) @ vf
        z_update = mx.sum(sk, axis=2)
        write_rows = rows
        if key_weights is not None:
            kw = key_weights.astype(mx.float32)
            if key_mask is not None:
                kw = mx.where(key_mask, kw, 0.0)
            write_rows = write_rows & (mx.sum(kw, axis=1) > 0.0)
        elif key_mask is not None:
            write_rows = write_rows & mx.any(key_mask, axis=1)
        apply_m = mx.where(write_rows[:, None, None, None], base_m + m_update, base_m)
        apply_z = mx.where(write_rows[:, None, None], base_z + z_update, base_z)
        next_m = mx.where(rows[:, None, None, None], apply_m, memory_m)
        next_z = mx.where(rows[:, None, None], apply_z, memory_z)
        next_init = mx.where(rows, init_base | write_rows, memory_initialized)
        return next_m, next_z, next_init

    def _topk_context(
        self, q_chunk: mx.array, keys: mx.array, values: mx.array, start: int
    ) -> mx.array | None:
        """Softmax attention over the top-k most similar whole blocks before ``start``.

        Past tokens are split into ``topk_block_size`` blocks scored by mean-key
        against the chunk's first query; the best ``topk_blocks`` are attended in
        full. The shared selection cannot depend on later queries. Every selected
        token precedes the chunk, so causality needs no mask.
        Returns None when no whole block has accumulated yet.
        """
        block = self.config.topk_block_size
        num_blocks = start // block
        if num_blocks == 0:
            return None
        take = min(self.config.topk_blocks, num_blocks)
        batch, heads, _, dim = keys.shape
        shape = (batch, heads, num_blocks, block, dim)
        key_blocks = keys[:, :, : num_blocks * block].reshape(shape)
        value_blocks = values[:, :, : num_blocks * block].reshape(shape)

        summary = mx.mean(key_blocks.astype(mx.float32), axis=3)
        probe = q_chunk[:, :, :1].astype(mx.float32)
        scores = mx.sum(summary * probe, axis=-1)
        # Indices carry no gradient; MLX >= 0.32 raises unless that is explicit.
        chosen = mx.stop_gradient(mx.argpartition(-scores, kth=take - 1, axis=-1)[..., :take])
        chosen = chosen[:, :, :, None, None]
        selected_k = mx.take_along_axis(key_blocks, chosen, axis=2).reshape(
            batch, heads, take * block, dim
        )
        selected_v = mx.take_along_axis(value_blocks, chosen, axis=2).reshape(
            batch, heads, take * block, dim
        )
        logits = (q_chunk @ selected_k.swapaxes(-1, -2)) * self.head_dim**-0.5
        weights = mx.softmax(logits.astype(mx.float32), axis=-1).astype(values.dtype)
        return weights @ selected_v

    @staticmethod
    def _shift(projected: mx.array, segment_ids: mx.array | None, offset: int) -> mx.array:
        padding = mx.zeros_like(projected[:, :offset])
        shifted = mx.concatenate((padding, projected[:, :-offset]), axis=1)
        if segment_ids is not None:
            same = segment_ids[:, offset:] == segment_ids[:, :-offset]
            leading = mx.zeros(segment_ids[:, :offset].shape, dtype=mx.bool_)
            same = mx.concatenate((leading, same), axis=1)
            shifted = shifted * same[..., None]
        return shifted

    def path_vectors(self, x: mx.array, segment_ids: mx.array | None) -> mx.array:
        vectors, _ = self._path_vectors(x, segment_ids)
        return vectors

    def _path_vectors(
        self,
        x: mx.array,
        segment_ids: mx.array | None,
        prepared_x: mx.array | None = None,
        *,
        pointwise_path: bool = False,
    ):
        path_input = (
            self.path_down(x)
            if prepared_x is None
            else self.path_down.forward_prepared(prepared_x)
        )
        projected = self.path_up(path_input)
        if pointwise_path or _path_pointwise_mode.get():
            convolved = projected * self.path_conv_weight[:, 2]
        else:
            convolved = (
                projected * self.path_conv_weight[:, 2]
                + self._shift(projected, segment_ids, 1) * self.path_conv_weight[:, 1]
                + self._shift(projected, segment_ids, 2) * self.path_conv_weight[:, 0]
            )
        convolved = nn.silu(convolved.astype(mx.float32)).reshape(
            x.shape[0], x.shape[1], self.config.num_attention_heads, self.head_dim
        )
        vectors = _safe_normalize(convolved)
        return vectors, projected

    def _project(
        self,
        x: mx.array,
        segment_ids: mx.array | None,
        *,
        pointwise_path: bool = False,
    ):
        batch, length, _ = x.shape
        # Keep single-token fused projections; share preprocessing on training/prefill batches.
        prepared_x = self.qkv.prepare_input(x) if batch * length > 1 else None
        projected_qkv = self.qkv(x) if prepared_x is None else self.qkv.forward_prepared(prepared_x)
        qkv = projected_qkv.reshape(
            batch,
            length,
            3,
            self.config.num_attention_heads,
            self.head_dim,
        )
        q = self.q_norm(qkv[:, :, 0].transpose(0, 2, 1, 3))
        k = self.k_norm(qkv[:, :, 1].transpose(0, 2, 1, 3))
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)
        w, projected = self._path_vectors(x, segment_ids, prepared_x, pointwise_path=pointwise_path)
        beta = 2.0 * mx.sigmoid(self.path_beta(x).astype(mx.float32))
        forget_logits = self.path_forget(x).astype(mx.float32)
        log_forget = -mx.logaddexp(mx.zeros_like(forget_logits), -forget_logits)
        return q, k, v, w, beta, log_forget, projected

    def _project_extension(self, x: mx.array, cache: "MLXPaTHInferenceCache"):
        batch, length, _ = x.shape
        qkv = self.qkv(x).reshape(
            batch,
            length,
            3,
            self.config.num_attention_heads,
            self.head_dim,
        )
        q = self.q_norm(qkv[:, :, 0].transpose(0, 2, 1, 3))
        k = self.k_norm(qkv[:, :, 1].transpose(0, 2, 1, 3))
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)
        projected = self.path_up(self.path_down(x))
        combined = projected if cache.path_projected is None else mx.concatenate((cache.path_projected, projected), axis=1)
        convolved = combined * self.path_conv_weight[:, 2]
        for lag, weight_index in ((1, 1), (2, 0)):
            if lag < combined.shape[1]:
                shifted = mx.concatenate((mx.zeros_like(combined[:, :lag]), combined[:, :-lag]), axis=1)
                convolved = convolved + shifted * self.path_conv_weight[:, weight_index]
        convolved = nn.silu(convolved[:, -length:].astype(mx.float32)).reshape(
            batch, length, self.config.num_attention_heads, self.head_dim
        )
        w = _safe_normalize(convolved)
        beta = 2.0 * mx.sigmoid(self.path_beta(x).astype(mx.float32))
        forget_logits = self.path_forget(x).astype(mx.float32)
        log_forget = -mx.logaddexp(mx.zeros_like(forget_logits), -forget_logits)
        cache.path_projected = combined[:, -2:]
        return q, k, v, w, beta, log_forget

    # Class switch so tests can run the op-by-op reference path side by side.
    fused_decode = True

    def pin_merged_projection(self) -> None:
        """Stack pinned packed qkv and path_down rows: both read x, so a decode token
        projects with one kernel (one prep, one dispatch). Built here, outside any
        mx.compile trace, so compiled steps never re-run the concatenation."""
        self._merged_projection = None
        a, b = self.qkv._pinned_packed, self.path_down._pinned_packed
        if a is None or b is None or a[2] != b[2]:
            return
        merged = (mx.concatenate([a[0], b[0]]), mx.concatenate([a[1], b[1]]), a[2])
        mx.eval(merged[0], merged[1])
        # Keep the source pins to detect a later re-pin of either layer.
        self._merged_projection = (a, b, merged)

    def _head_weight_sources(self) -> tuple[mx.array, ...]:
        return (
            self.path_beta.weight,
            self.path_beta.bias,
            self.path_forget.weight,
            self.path_forget.bias,
            self.memory_gate,
            self.q_norm.weight,
            self.k_norm.weight,
        )

    def pin_decode_head_weights(self) -> None:
        """Pack the small per-head decode weights once, outside any compile trace."""
        sources = self._head_weight_sources()
        packed = pack_path_head_weights(*sources)
        mx.eval(*packed)
        self._decode_head_pack = (sources, packed)

    def _decode_head_weights(self) -> tuple[mx.array, mx.array]:
        pinned = getattr(self, "_decode_head_pack", None)
        sources = self._head_weight_sources()
        if pinned is not None and all(a is b for a, b in zip(pinned[0], sources)):
            return pinned[1]
        return pack_path_head_weights(*sources)  # unpinned (or weights changed since)

    def _qkv_and_path_down(self, x: mx.array) -> tuple[mx.array, mx.array]:
        merged = getattr(self, "_merged_projection", None)
        if (
            merged is not None
            and merged[0] is self.qkv._pinned_packed
            and merged[1] is self.path_down._pinned_packed
            and self.qkv.can_fuse_decode(x)
        ):
            packed, scales, group_size = merged[2]
            n_qkv = int(self.qkv.weight.shape[0])
            y = ternary_fused_linear_m1(
                x,
                packed,
                scales,
                in_dim=self.qkv.input_dims,
                out_dim=int(packed.shape[0]),
                group_size=int(group_size),
                prepare=True,
                hadamard=self.qkv.uses_hadamard,
            )
            return y[..., :n_qkv], y[..., n_qkv:]
        return self.qkv(x), self.path_down(x)

    def _can_fuse_decode(self, cache: "MLXPaTHInferenceCache", chunk_width: int) -> bool:
        """Whether path_decode_step_m1 covers this step; otherwise the op-by-op path runs."""
        return (
            self.fused_decode
            and _path_decode_mode.get() != "recompute"
            and not self.cache_path_products
            and self.memory_dim == self.head_dim
            and self.head_dim in (32, 64, 128, 256)
            and chunk_width <= PATH_DECODE_MAX_WIDTH
            # Continuing a chunk needs its running T (absent only after a mode switch).
            and (cache.q is None or cache.open_len == 0 or cache.t_inverse is not None)
        )

    def incremental(
        self,
        x: mx.array,
        cache: "MLXPaTHInferenceCache",
        update_memory: bool,
    ) -> mx.array:
        batch, _, hidden = x.shape
        qkv, path_low = self._qkv_and_path_down(x)
        projected = self.path_up(path_low)
        chunk_width = min(self.fixed_block_width or self.config.path_window_size, self.config.path_window_size)
        starting = cache.q is None or cache.open_len == 0
        if self._can_fuse_decode(cache, chunk_width):
            # One kernel builds the token's q/k/v/w/beta/forget from the raw
            # projections, appends them to the open chunk and attends with it.
            pointwise = _path_pointwise_mode.get()
            step_gate = _path_token_gate.get()
            if step_gate is not None:
                if starting:
                    key_gate_all = step_gate.astype(mx.float32)
                else:
                    prev_g = (
                        cache.key_gate
                        if cache.key_gate is not None
                        else mx.ones((batch, cache.open_len), dtype=mx.float32)
                    )
                    key_gate_all = mx.concatenate((prev_g, step_gate.astype(mx.float32)), axis=1)
            elif not starting and cache.key_gate is not None:
                key_gate_all = mx.concatenate(
                    (cache.key_gate, mx.ones((batch, 1), dtype=mx.float32)), axis=1
                )
            else:
                key_gate_all = None

            history = cache.path_projected
            (
                local,
                cache.t_inverse,
                cache.q,
                cache.k,
                cache.v,
                cache.w,
                cache.beta,
                cache.log_forget,
                cache.path_projected,
            ) = path_decode_step_m1(
                qkv,
                projected,
                None if (pointwise or history is None or history.shape[1] == 0) else history,
                x,
                None if starting else (cache.q, cache.k, cache.v, cache.w, cache.beta, cache.log_forget),
                None if starting else cache.t_inverse,
                (cache.memory_m, cache.memory_z, cache.memory_initialized),
                (self.path_conv_weight, *self._decode_head_weights()),
                heads=self.config.num_attention_heads,
                norm_eps=self.q_norm.eps,
                chunk_width=chunk_width,
                favor=self.config.infini_feature_map == "favor",
                pointwise=pointwise,
                key_gate=key_gate_all,
            )
            cache.key_gate = key_gate_all
            cache.open_len = 1 if starting else cache.open_len + 1
            cache.wk = None
        else:
            qkv = qkv.reshape(batch, 1, 3, self.config.num_attention_heads, self.head_dim)
            q = self.q_norm(qkv[:, :, 0].transpose(0, 2, 1, 3))
            k = self.k_norm(qkv[:, :, 1].transpose(0, 2, 1, 3))
            v = qkv[:, :, 2].transpose(0, 2, 1, 3)

            convolved = projected * self.path_conv_weight[:, 2]
            if not _path_pointwise_mode.get() and cache.path_projected is not None and cache.path_projected.shape[1] > 0:
                history = cache.path_projected
                hist_len = history.shape[1]
                if hist_len >= 1:
                    convolved = convolved + history[:, hist_len - 1 : hist_len] * self.path_conv_weight[:, 1]
                if hist_len >= 2:
                    convolved = convolved + history[:, hist_len - 2 : hist_len - 1] * self.path_conv_weight[:, 0]
                combined = mx.concatenate((history, projected), axis=1)
                clen = combined.shape[1]
                cache.path_projected = combined if clen <= 2 else combined[:, clen - 2 : clen]
            else:
                cache.path_projected = projected
            w = nn.silu(convolved.astype(mx.float32)).reshape(
                batch, 1, self.config.num_attention_heads, self.head_dim
            )
            w = _safe_normalize(w)
            beta = 2.0 * mx.sigmoid(self.path_beta(x).astype(mx.float32))
            forget_logits = self.path_forget(x).astype(mx.float32)
            log_forget = -mx.logaddexp(mx.zeros_like(forget_logits), -forget_logits)
            step_gate = _path_token_gate.get()
            if step_gate is not None:
                g_f = step_gate.astype(mx.float32)
                beta = beta * g_f[:, :, None]
                log_forget = log_forget * g_f[:, :, None]
            if starting:
                cache.q, cache.k, cache.v = q, k, v
                cache.w, cache.beta, cache.log_forget = w, beta, log_forget
                cache.key_gate = step_gate.astype(mx.float32) if step_gate is not None else None
                cache.open_len = 1
                cache.t_inverse = None
                cache.wk = None
            else:
                cache.q = mx.concatenate((cache.q, q), axis=2)
                cache.k = mx.concatenate((cache.k, k), axis=2)
                cache.v = mx.concatenate((cache.v, v), axis=2)
                cache.w = mx.concatenate((cache.w, w), axis=1)
                cache.beta = mx.concatenate((cache.beta, beta), axis=1)
                cache.log_forget = mx.concatenate((cache.log_forget, log_forget), axis=1)
                if step_gate is not None:
                    prev_g = (
                        cache.key_gate
                        if cache.key_gate is not None
                        else mx.ones((batch, cache.open_len), dtype=mx.float32)
                    )
                    cache.key_gate = mx.concatenate((prev_g, step_gate.astype(mx.float32)), axis=1)
                elif cache.key_gate is not None:
                    cache.key_gate = mx.concatenate(
                        (cache.key_gate, mx.ones((batch, 1), dtype=mx.float32)), axis=1
                    )
                cache.open_len = cache.open_len + 1
            if _path_decode_mode.get() == "recompute":
                full, t_inverse, wk = self.path_chunk_with_state(
                    cache.q,
                    cache.k,
                    cache.v,
                    cache.w,
                    cache.beta,
                    cache.log_forget,
                    None,
                    key_gate=cache.key_gate,
                )
                last = cache.open_len - 1
                local = full[:, :, last : last + 1]
                # Keep running T / WK in sync for mixed-mode / branch clones.
                cache.t_inverse = t_inverse
                cache.wk = wk if self.cache_path_products else None
            else:
                cache.t_inverse = self.path_border_update_t(cache.t_inverse, cache.w, cache.beta)
                cache.wk = self.path_wk_extend(cache.wk, cache.w, cache.k) if self.cache_path_products else None
                local = self.path_chunk_last_with_t(
                    cache.q,
                    cache.k,
                    cache.v,
                    cache.w,
                    cache.beta,
                    cache.log_forget,
                    cache.t_inverse,
                    None,
                    wk=cache.wk,
                    key_gate=cache.key_gate,
                )
            memory_context = self._retrieve_memory(q, cache.memory_m, cache.memory_z).astype(v.dtype)
            gate = mx.sigmoid(self.memory_gate)[None, :, None, None]
            mixed = (1.0 - gate) * local + gate * memory_context
            local = mx.where(cache.memory_initialized[:, None, None, None], mixed, local)
        context = local.transpose(0, 2, 1, 3).reshape(batch, 1, hidden)

        if cache.open_len == chunk_width:
            if update_memory:
                cache.memory_m, cache.memory_z, cache.memory_initialized = self._next_memory(
                    cache.k,
                    cache.v,
                    mx.ones((batch,), dtype=mx.bool_),
                    cache.memory_m,
                    cache.memory_z,
                    cache.memory_initialized,
                    key_weights=cache.key_gate,
                )
            cache.clear_open_chunk()
        return self.out(context)

    def extend(
        self,
        x: mx.array,
        cache: "MLXPaTHInferenceCache",
        update_memory: bool,
    ) -> mx.array:
        batch, length, hidden = x.shape
        q, k, v, w, beta, log_forget = self._project_extension(x, cache)
        chunk_width = min(self.fixed_block_width or self.config.path_window_size, self.config.path_window_size)
        outputs = []
        offset = 0
        while offset < length:
            open_length = 0 if cache.q is None else cache.q.shape[2]
            take = min(chunk_width - open_length, length - offset)
            q_new = q[:, :, offset : offset + take]
            k_new = k[:, :, offset : offset + take]
            v_new = v[:, :, offset : offset + take]
            w_new = w[:, offset : offset + take]
            beta_new = beta[:, offset : offset + take]
            forget_new = log_forget[:, offset : offset + take]
            if open_length:
                chunk_q = mx.concatenate((cache.q, q_new), axis=2)
                chunk_k = mx.concatenate((cache.k, k_new), axis=2)
                chunk_v = mx.concatenate((cache.v, v_new), axis=2)
                chunk_w = mx.concatenate((cache.w, w_new), axis=1)
                chunk_beta = mx.concatenate((cache.beta, beta_new), axis=1)
                chunk_forget = mx.concatenate((cache.log_forget, forget_new), axis=1)
            else:
                chunk_q, chunk_k, chunk_v = q_new, k_new, v_new
                chunk_w, chunk_beta, chunk_forget = w_new, beta_new, forget_new
            local, t_inverse, wk = self.path_chunk_with_state(
                chunk_q,
                chunk_k,
                chunk_v,
                chunk_w,
                chunk_beta,
                chunk_forget,
                None,
                query_start=open_length,
            )
            memory_context = self._retrieve_memory(q_new, cache.memory_m, cache.memory_z).astype(v.dtype)
            gate = mx.sigmoid(self.memory_gate)[None, :, None, None]
            mixed = (1.0 - gate) * local + gate * memory_context
            outputs.append(mx.where(cache.memory_initialized[:, None, None, None], mixed, local))
            if chunk_q.shape[2] == chunk_width:
                if update_memory:
                    cache.memory_m, cache.memory_z, cache.memory_initialized = self._next_memory(
                        chunk_k,
                        chunk_v,
                        mx.ones((batch,), dtype=mx.bool_),
                        cache.memory_m,
                        cache.memory_z,
                        cache.memory_initialized,
                    )
                cache.clear_open_chunk()
            else:
                cache.q, cache.k, cache.v = chunk_q, chunk_k, chunk_v
                cache.w, cache.beta, cache.log_forget = chunk_w, chunk_beta, chunk_forget
                cache.open_len = chunk_q.shape[2]
                cache.t_inverse = t_inverse
                cache.wk = wk if self.cache_path_products else None
            offset += take
        context = mx.concatenate(outputs, axis=2).transpose(0, 2, 1, 3).reshape(batch, length, hidden)
        return self.out(context)

    def prefill(
        self,
        x: mx.array,
        cache: "MLXPaTHInferenceCache",
        update_memory: bool,
    ) -> mx.array:
        batch, length, hidden = x.shape
        q, k, v, w, beta, log_forget, projected = self._project(x, None)
        token_gate = _path_token_gate.get()
        if token_gate is not None:
            g_f = token_gate.astype(mx.float32)
            beta = beta * g_f[:, :, None]
            log_forget = log_forget * g_f[:, :, None]
        chunks = []
        chunk_width = min(self.fixed_block_width or self.config.path_window_size, self.config.path_window_size)
        n_complete = length // chunk_width
        remainder_start = n_complete * chunk_width
        stacked = (
            self._batched_path_chunks(
                q[:, :, :remainder_start],
                k[:, :, :remainder_start],
                v[:, :, :remainder_start],
                w[:, :remainder_start],
                beta[:, :remainder_start],
                log_forget[:, :remainder_start],
                None,
                n_complete,
            )
            if n_complete > 1 and token_gate is None
            else None
        )
        for index in range(n_complete):
            start = index * chunk_width
            end = start + chunk_width
            chunk_gate = token_gate[:, start:end] if token_gate is not None else None
            if stacked is not None:
                local = stacked[:, index]
            else:
                local = self.path_chunk(
                    q[:, :, start:end],
                    k[:, :, start:end],
                    v[:, :, start:end],
                    w[:, start:end],
                    beta[:, start:end],
                    log_forget[:, start:end],
                    None,
                    key_gate=chunk_gate,
                )
            memory_context = self._retrieve_memory(
                q[:, :, start:end], cache.memory_m, cache.memory_z
            ).astype(v.dtype)
            gate = mx.sigmoid(self.memory_gate)[None, :, None, None]
            mixed = (1.0 - gate) * local + gate * memory_context
            local = mx.where(cache.memory_initialized[:, None, None, None], mixed, local)
            if update_memory:
                cache.memory_m, cache.memory_z, cache.memory_initialized = self._next_memory(
                    k[:, :, start:end],
                    v[:, :, start:end],
                    mx.ones((batch,), dtype=mx.bool_),
                    cache.memory_m,
                    cache.memory_z,
                    cache.memory_initialized,
                    key_weights=chunk_gate,
                )
            chunks.append(local)
        if remainder_start < length:
            rem_gate = token_gate[:, remainder_start:] if token_gate is not None else None
            local, t_inverse, wk = self.path_chunk_with_state(
                q[:, :, remainder_start:],
                k[:, :, remainder_start:],
                v[:, :, remainder_start:],
                w[:, remainder_start:],
                beta[:, remainder_start:],
                log_forget[:, remainder_start:],
                None,
                key_gate=rem_gate,
            )
            memory_context = self._retrieve_memory(
                q[:, :, remainder_start:], cache.memory_m, cache.memory_z
            ).astype(v.dtype)
            gate = mx.sigmoid(self.memory_gate)[None, :, None, None]
            mixed = (1.0 - gate) * local + gate * memory_context
            local = mx.where(cache.memory_initialized[:, None, None, None], mixed, local)
            cache.q = q[:, :, remainder_start:]
            cache.k = k[:, :, remainder_start:]
            cache.v = v[:, :, remainder_start:]
            cache.w = w[:, remainder_start:]
            cache.beta = beta[:, remainder_start:]
            cache.log_forget = log_forget[:, remainder_start:]
            cache.key_gate = rem_gate.astype(mx.float32) if rem_gate is not None else None
            cache.open_len = length - remainder_start
            cache.t_inverse = t_inverse
            cache.wk = wk if self.cache_path_products else None
            chunks.append(local)
        plen = projected.shape[1]
        cache.path_projected = projected if plen <= 2 else projected[:, plen - 2 : plen]
        context = mx.concatenate(chunks, axis=2).transpose(0, 2, 1, 3).reshape(batch, length, hidden)
        return self.out(context)

    def _path_solve(self, system: mx.array, diagonal: mx.array, *, compile_friendly: bool = False) -> mx.array:
        """Solve ``S T = diag(beta)`` by forward substitution.

        Do not "optimize" this into a Neumann series (T = prod_i (I + (-L)^(2^i))).
        It is algebraically exact for nilpotent L and benchmarks ~2.7x faster, but
        it is not backward stable: once the learned path vectors align, entries of
        L approach beta ~ 2 and the intermediate powers M^16 / M^32 overflow into
        the cancellation that produces the small true inverse. Training NaNs on
        step 1 (grad norm 3456 vs 70). Random-unit-vector tests do not catch it.
        """
        if self.config.use_path_kernel:
            if compile_friendly:
                from mlx_path_kernel import _run_kernel, _LOWER_SOLVE
                return _run_kernel(_LOWER_SOLVE, system, diagonal)
            return path_triangular_solve(system, diagonal)
        return reference_triangular_solve(system, diagonal)

    def path_chunk(
        self,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        w: mx.array,
        beta: mx.array,
        log_forget: mx.array,
        segment_ids: mx.array | None,
        *,
        key_gate: mx.array | None = None,
    ) -> mx.array:
        output, _, _ = self.path_chunk_with_state(
            q, k, v, w, beta, log_forget, segment_ids, key_gate=key_gate
        )
        return output

    def path_chunk_with_state(
        self,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        w: mx.array,
        beta: mx.array,
        log_forget: mx.array,
        segment_ids: mx.array | None,
        query_start: int = 0,
        *,
        key_gate: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """PaTH chunk; returns ``(output, T, WK)`` so callers can reuse the solve.

        ``query_start`` scores only query rows ``[query_start:]`` against the full
        key set. The triangular solve still uses every token — T depends on all
        path vectors — but old query outputs are not formed and thrown away.
        """
        length = q.shape[2]
        use_fast_bf16 = (
            self.config.use_path_kernel
            and q.dtype in (mx.bfloat16, mx.float16)
            and k.dtype == q.dtype
            and mx.metal.is_available()
            and mx.default_device() == mx.gpu
        )
        beta_h = beta.transpose(0, 2, 1)
        if use_fast_bf16:
            wt = w.transpose(0, 2, 1, 3).astype(q.dtype)
            gram = (wt @ wt.transpose(0, 1, 3, 2)).astype(mx.float32)
            t_inverse = path_triangular_solve_unit_diag(beta_h[..., None] * gram, beta_h)
            wk = mx.tril(wt @ k.transpose(0, 1, 3, 2), k=-1)
            q_used = q if query_start <= 0 else q[:, :, query_start:]
            qk = q_used @ k.transpose(0, 1, 3, 2)
            qw = q_used @ wt.transpose(0, 1, 3, 2)
        else:
            qf, kf = q.astype(mx.float32), k.astype(mx.float32)
            wf = w.transpose(0, 2, 1, 3)
            gram = wf @ wf.transpose(0, 1, 3, 2)
            if self.config.use_path_kernel:
                t_inverse = path_triangular_solve_unit_diag(beta_h[..., None] * gram, beta_h)
            else:
                eye = mx.eye(length, dtype=mx.float32)
                system = eye + mx.tril(beta_h[..., None] * gram, k=-1)
                t_inverse = self._path_solve(system, eye * beta_h[..., :, None], compile_friendly=False)
            wk = mx.tril(wf @ kf.transpose(0, 1, 3, 2), k=-1)
            q_used = qf if query_start <= 0 else qf[:, :, query_start:]
            qk = q_used @ kf.transpose(0, 1, 3, 2)
            qw = q_used @ wf.transpose(0, 1, 3, 2)
        lf_t = mx.contiguous(log_forget.transpose(0, 2, 1))
        prefix = lf_t if length <= 1 else mx.cumsum(lf_t, axis=-1)
        if query_start <= 0:
            qw = mx.tril(qw)
            t_for_corr = t_inverse.astype(qw.dtype) if use_fast_bf16 else t_inverse
            corr = (qw @ t_for_corr) @ wk
            if (
                self.config.use_path_kernel
                and key_gate is None
                and mx.metal.is_available()
                and mx.default_device() == mx.gpu
            ):
                probs = path_causal_softmax(
                    qk, corr, prefix, self.head_dim**-0.5, v.dtype, segment_ids=segment_ids
                )
                return probs @ v, t_inverse, wk
            keep = mx.tril(mx.ones((length, length), dtype=mx.bool_))
            logits = (qk.astype(mx.float32) - corr.astype(mx.float32)) * self.head_dim**-0.5
            logits = logits + prefix[..., :, None] - prefix[..., None, :]
            if segment_ids is not None:
                keep = keep & (segment_ids[:, None, :, None] == segment_ids[:, None, None, :])
            if key_gate is not None:
                off_diag = mx.tril(mx.ones((length, length), dtype=mx.bool_), k=-1)
                bias = _key_gate_logit_bias(key_gate)[:, None, None, :]
                logits = logits + mx.where(off_diag, bias, mx.array(0.0, dtype=mx.float32))
            logits = mx.where(keep, logits, -1e9)
            return mx.softmax(logits, axis=-1).astype(v.dtype) @ v, t_inverse, wk
        else:
            q_pos = mx.arange(query_start, length)[:, None]
            k_pos = mx.arange(length)[None, :]
            keep = q_pos >= k_pos
            qw = mx.where(keep, qw, mx.array(0.0, dtype=qw.dtype))
            t_for_corr = t_inverse.astype(qw.dtype) if use_fast_bf16 else t_inverse
            corr = (qw @ t_for_corr) @ wk
            logits = (qk.astype(mx.float32) - corr.astype(mx.float32)) * self.head_dim**-0.5
            logits = logits + prefix[:, :, query_start:, None] - prefix[:, :, None, :]
            if segment_ids is not None:
                keep = keep & (
                    segment_ids[:, None, query_start:, None] == segment_ids[:, None, None, :]
                )
            if key_gate is not None:
                off_diag = q_pos > k_pos
                bias = _key_gate_logit_bias(key_gate)[:, None, None, :]
                logits = logits + mx.where(off_diag, bias, mx.array(0.0, dtype=mx.float32))
            logits = mx.where(keep, logits, -1e9)
            return mx.softmax(logits, axis=-1).astype(v.dtype) @ v, t_inverse, wk

    def path_system_t_inverse(self, w: mx.array, beta: mx.array) -> mx.array:
        """Full open-chunk T = S^{-1} D (used to seed running state after prefill/extend)."""
        length = w.shape[1]
        wf = w.transpose(0, 2, 1, 3).astype(mx.float32)
        beta_h = beta.transpose(0, 2, 1).astype(mx.float32)
        gram = wf @ wf.transpose(0, 1, 3, 2)
        if self.config.use_path_kernel:
            return path_triangular_solve_unit_diag(beta_h[..., None] * gram, beta_h)
        eye = mx.eye(length, dtype=mx.float32)
        system = eye + mx.tril(beta_h[..., None] * gram, k=-1)
        return self._path_solve(system, eye * beta_h[..., :, None], compile_friendly=True)

    def path_border_update_t(
        self,
        t_prev: mx.array | None,
        w: mx.array,
        beta: mx.array,
    ) -> mx.array:
        """Grow T by one token via lower-triangular border update (O(L^2), not O(L^3)).

        For S = [[S_prev, 0], [s^T, 1]] and D = diag(beta):
        T = [[T_prev, 0], [-s^T T_prev, beta_new]] with s_j = beta_new (w_new · w_j).
        """
        length = w.shape[1]
        batch = w.shape[0]
        heads = self.config.num_attention_heads
        beta_h = beta.transpose(0, 2, 1).astype(mx.float32)  # B,H,L
        beta_new = beta_h[:, :, length - 1]  # B,H
        if length == 1:
            return beta_new[:, :, None, None]
        if t_prev is None:
            return self.path_system_t_inverse(w, beta)
        wf = w.transpose(0, 2, 1, 3).astype(mx.float32)  # B,H,L,D
        w_new = wf[:, :, length - 1 : length, :]  # B,H,1,D
        w_prev = wf[:, :, : length - 1, :]  # B,H,L-1,D
        # s_j = beta_new * (w_new · w_j); matmul instead of broadcast-mul + reduce.
        dots = (w_new @ w_prev.transpose(0, 1, 3, 2)).squeeze(axis=2)  # B,H,L-1
        s = beta_new[:, :, None] * dots  # B,H,L-1
        t_row = -(s[:, :, None, :] @ t_prev).squeeze(axis=2)  # B,H,L-1
        zeros_col = mx.zeros((batch, heads, length - 1, 1), dtype=mx.float32)
        top = mx.concatenate((t_prev, zeros_col), axis=-1)
        bottom = mx.concatenate((t_row[:, :, None, :], beta_new[:, :, None, None]), axis=-1)
        return mx.concatenate((top, bottom), axis=2)

    def path_wk_extend(self, wk_prev: mx.array | None, w: mx.array, k: mx.array) -> mx.array:
        """Grow ``tril(W @ K.T, k=-1)`` by one token without rebuilding old-old products."""
        length = w.shape[1]
        batch = w.shape[0]
        heads = self.config.num_attention_heads
        if length == 1:
            return mx.zeros((batch, heads, 1, 1), dtype=mx.float32)
        wf = w.transpose(0, 2, 1, 3).astype(mx.float32)
        kf = k.astype(mx.float32)
        if wk_prev is None:
            return mx.tril(wf @ kf.transpose(0, 1, 3, 2), k=-1)
        w_new = wf[:, :, length - 1 : length, :]
        row = w_new @ kf.transpose(0, 1, 3, 2)  # B,H,1,L
        zeros_last = mx.zeros((batch, heads, 1, 1), dtype=mx.float32)
        row = mx.concatenate((row[:, :, :, : length - 1], zeros_last), axis=-1)
        zeros_col = mx.zeros((batch, heads, length - 1, 1), dtype=mx.float32)
        top = mx.concatenate((wk_prev, zeros_col), axis=-1)
        return mx.concatenate((top, row), axis=2)

    def path_chunk_last_with_t(
        self,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        w: mx.array,
        beta: mx.array,
        log_forget: mx.array,
        t_inverse: mx.array,
        segment_ids: mx.array | None = None,
        *,
        wk: mx.array | None = None,
        key_gate: mx.array | None = None,
    ) -> mx.array:
        """Last-query PaTH using a provided running T (no system rebuild or re-solve)."""
        length = q.shape[2]
        qf, kf = q.astype(mx.float32), k.astype(mx.float32)
        wf = w.transpose(0, 2, 1, 3).astype(mx.float32)
        q_last = qf[:, :, length - 1 : length]
        qk = q_last @ kf.transpose(0, 1, 3, 2)
        qw_last = q_last @ wf.transpose(0, 1, 3, 2)
        if wk is None:
            wk = mx.tril(wf @ kf.transpose(0, 1, 3, 2), k=-1)
        corrected = (qw_last @ t_inverse) @ wk.astype(mx.float32)
        logits = (qk - corrected) * self.head_dim**-0.5
        lf_t = mx.contiguous(log_forget.transpose(0, 2, 1).astype(mx.float32))
        prefix = lf_t if length <= 1 else mx.cumsum(lf_t, axis=-1)
        logits = logits + prefix[:, :, length - 1 : length, None] - prefix[:, :, None, :]
        if key_gate is not None and length > 1:
            bias = _key_gate_logit_bias(key_gate[:, : length - 1])[:, None, None, :]
            zero_self = mx.zeros((bias.shape[0], 1, 1, 1), dtype=mx.float32)
            logits = logits + mx.concatenate((bias, zero_self), axis=-1)
        if segment_ids is not None:
            keep = segment_ids[:, None, length - 1 : length, None] == segment_ids[:, None, None, :]
            logits = mx.where(keep, logits, -1e9)
        return mx.softmax(logits, axis=-1).astype(v.dtype) @ v

    def path_chunk_last(
        self,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        w: mx.array,
        beta: mx.array,
        log_forget: mx.array,
        segment_ids: mx.array | None,
        t_inverse: mx.array | None = None,
    ) -> mx.array:
        """Last-query PaTH; uses running T when provided, else seeds T then attends."""
        if t_inverse is None:
            t_inverse = self.path_system_t_inverse(w, beta)
        return self.path_chunk_last_with_t(q, k, v, w, beta, log_forget, t_inverse, segment_ids)

    def _chunk_bounds(self, length: int) -> list[tuple[int, int]]:
        """Half-open [start, end) spans of each local-attention chunk."""
        block_width = self.fixed_block_width or (length + self.num_blocks - 1) // self.num_blocks
        bounds = []
        for block_start in range(0, length, block_width):
            block_end = min(block_start + block_width, length)
            for start in range(block_start, block_end, self.config.path_window_size):
                bounds.append((start, min(start + self.config.path_window_size, block_end)))
        return bounds

    def _batched_path_chunks(self, q, k, v, w, beta, log_forget, segment_ids, count):
        """Run all equal-width chunks through ``path_chunk`` as one batched call.

        A single 64x64 chunk nowhere near saturates the GPU — the triangular solve
        gets one thread per column — so the loop was launch-bound rather than
        FLOP-bound. Stacking chunks onto the batch axis is the same arithmetic with
        ``count`` times the parallelism. Returns (batch, count, heads, width, dim).
        """
        batch, heads, length, dim = q.shape
        width = length // count
        merged = batch * count

        def fold(t):  # (B, H, count*width, D) -> (B*count, H, width, D)
            return (
                t.reshape(batch, heads, count, width, dim)
                .transpose(0, 2, 1, 3, 4)
                .reshape(merged, heads, width, dim)
            )

        stacked = self.path_chunk(
            fold(q),
            fold(k),
            fold(v),
            w.reshape(merged, width, heads, dim),
            beta.reshape(merged, width, heads),
            log_forget.reshape(merged, width, heads),
            None if segment_ids is None else segment_ids.reshape(merged, width),
        )
        return stacked.reshape(batch, count, heads, width, dim)

    def forward_arrays(
        self,
        x: mx.array,
        segment_ids: mx.array | None,
        memory_m: mx.array,
        memory_z: mx.array,
        memory_initialized: mx.array,
        update_memory: bool,
        token_gate: mx.array | None = None,
        pointwise_path: bool = False,
        allow_topk: bool = True,
        skip_empty_first: bool = False,
        skip_final_update: bool = False,
    ):
        batch, length, hidden = x.shape
        q, k, v, w, beta, log_forget, _ = self._project(x, segment_ids, pointwise_path=pointwise_path)
        if token_gate is not None:
            token_gate = _grad_fusion_barrier(token_gate)
            g_f = token_gate.astype(mx.float32)
            beta = beta * g_f[:, :, None]
            log_forget = log_forget * g_f[:, :, None]
        chunks = []
        bounds = self._chunk_bounds(length)
        last_index = len(bounds) - 1
        need_memory_update = update_memory and (not skip_final_update or len(bounds) > 1)
        all_rows = (
            mx.ones((batch,), dtype=mx.bool_)
            if (need_memory_update or (self.config.use_topk_blocks and allow_topk))
            else None
        )
        row_single_doc = (
            (
                all_rows
                if segment_ids is None
                else mx.all(segment_ids == segment_ids[:, :1], axis=1)
            )
            if (self.config.use_topk_blocks and allow_topk)
            else None
        )
        memory_seg = None if segment_ids is None else segment_ids[:, 0]
        # Local attention is chunk-independent, so batch all leading equal-width
        # full chunks in one call (matching prefill()); only a shorter tail chunk
        # and the sequential Infini carry run outside the batched call.
        first_w = bounds[0][1] - bounds[0][0] if bounds else 0
        n_full = 0
        while n_full < len(bounds) and (bounds[n_full][1] - bounds[n_full][0]) == first_w:
            n_full += 1
        stacked = None
        if n_full > 1 and token_gate is None:
            full_end = bounds[n_full - 1][1]
            stacked = self._batched_path_chunks(
                q[:, :, :full_end],
                k[:, :, :full_end],
                v[:, :, :full_end],
                w[:, :full_end],
                beta[:, :full_end],
                log_forget[:, :full_end],
                None if segment_ids is None else segment_ids[:, :full_end],
                n_full,
            )
        for index, (start, end) in enumerate(bounds):
            chunk_segments = segment_ids[:, start:end] if segment_ids is not None else None
            chunk_gate = token_gate[:, start:end] if token_gate is not None else None
            if stacked is not None and index < n_full:
                local = stacked[:, index]
            else:
                local = self.path_chunk(
                    q[:, :, start:end],
                    k[:, :, start:end],
                    v[:, :, start:end],
                    w[:, start:end],
                    beta[:, start:end],
                    log_forget[:, start:end],
                    chunk_segments,
                    key_gate=chunk_gate,
                )
            if not (skip_empty_first and index == 0):
                memory_context = self._retrieve_memory(
                    q[:, :, start:end], memory_m, memory_z
                ).astype(v.dtype)
                gate = mx.sigmoid(self.memory_gate)[None, :, None, None]
                mixed = (1.0 - gate) * local + gate * memory_context
                if chunk_segments is not None and memory_seg is not None:
                    read_mask = memory_initialized[:, None] & (chunk_segments == memory_seg[:, None])
                    local = mx.where(read_mask[:, None, :, None], mixed, local)
                else:
                    local = mx.where(memory_initialized[:, None, None, None], mixed, local)
            if self.config.use_topk_blocks and allow_topk:
                retrieved = self._topk_context(q[:, :, start:end], k, v, start)
                if retrieved is not None:
                    topk_gate = mx.sigmoid(self.topk_gate)[None, :, None, None]
                    blended = (1.0 - topk_gate) * local + topk_gate * retrieved
                    # Cross-block retrieval would leak across packed documents.
                    local = mx.where(row_single_doc[:, None, None, None], blended, local)
            if update_memory and not (skip_final_update and index == last_index):
                if chunk_segments is not None and memory_seg is not None:
                    end_seg = chunk_segments[:, -1]
                    reset_rows = (~memory_initialized) | (end_seg != memory_seg)
                    key_mask = chunk_segments == end_seg[:, None]
                    memory_m, memory_z, memory_initialized = self._next_memory(
                        k[:, :, start:end],
                        v[:, :, start:end],
                        all_rows,
                        memory_m,
                        memory_z,
                        memory_initialized,
                        reset_rows=reset_rows,
                        key_mask=key_mask,
                        key_weights=chunk_gate,
                    )
                    memory_seg = end_seg
                else:
                    memory_m, memory_z, memory_initialized = self._next_memory(
                        k[:, :, start:end],
                        v[:, :, start:end],
                        all_rows,
                        memory_m,
                        memory_z,
                        memory_initialized,
                        key_weights=chunk_gate,
                    )
            chunks.append(local)
        merged = chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=2)
        context = merged.transpose(0, 2, 1, 3).reshape(batch, length, hidden)
        return self.out(context), memory_m, memory_z, memory_initialized

    def __call__(
        self,
        x: mx.array,
        segment_ids: mx.array | None = None,
        update_memory: bool = True,
        checkpoint_activations: bool = False,
        *,
        persist_memory: bool = False,
    ) -> mx.array:
        """PaTH+Infini forward.

        Within-sequence memory carries through local tensors in ``forward_arrays``.
        Persisting updated banks onto ``self.memory_*`` is opt-in
        (``persist_memory=True``) for eager inspection; default is off because
        writing multi-block carries into ``model.state`` under ``mx.compile``
        fails for ``block_size >= 7``. Training resets memory each forward;
        decode uses ``MLXPaTHInferenceCache``.
        """
        if self.memory_m.shape[0] != x.shape[0]:
            self.reset_memory(x.shape[0])
        # Detach only where memory enters from module state. These banks are frozen
        # buffers inside mx.compile's `inputs=model.state`; leaving them in the graph
        # makes autodiff look for a gradient slot they do not have ("key not found").
        # The chunk-to-chunk carry built in forward_arrays stays differentiable, which
        # is what lets gradient reach the K/V that wrote the memory.
        memory = (
            mx.stop_gradient(self.memory_m),
            mx.stop_gradient(self.memory_z),
            self.memory_initialized,
        )
        token_gate = _path_token_gate.get()
        pointwise_path = _path_pointwise_mode.get()
        allow_topk = not _path_disable_topk.get()
        skip_empty_first = self._empty_memory_ids == (
            id(self.memory_m),
            id(self.memory_z),
            id(self.memory_initialized),
        )
        skip_final_update = not persist_memory
        if checkpoint_activations:
            run = activation_checkpoint(self, self.forward_arrays)
        else:
            run = self.forward_arrays
        output, memory_m, memory_z, memory_initialized = run(
            x,
            segment_ids,
            *memory,
            update_memory,
            token_gate,
            pointwise_path,
            allow_topk,
            skip_empty_first,
            skip_final_update,
        )
        # Default: do not write new memory tensors into Module state. Callers that
        # need inspectable buffers (unit tests, eager single-layer use) pass
        # persist_memory=True. Inference decode uses MLXPaTHInferenceCache.
        if update_memory and persist_memory:
            self.memory_m = mx.stop_gradient(memory_m)
            self.memory_z = mx.stop_gradient(memory_z)
            self.memory_initialized = memory_initialized
            self._empty_memory_ids = None
        return output


@dataclass
class MLXPaTHInferenceCache:
    memory_m: mx.array
    memory_z: mx.array
    memory_initialized: mx.array
    path_projected: mx.array | None = None
    q: mx.array | None = None
    k: mx.array | None = None
    v: mx.array | None = None
    w: mx.array | None = None
    beta: mx.array | None = None
    log_forget: mx.array | None = None
    # Running S^{-1} D for the open chunk; border-updated O(L^2) per decode token.
    t_inverse: mx.array | None = None
    open_len: int = 0
    # Running tril(W @ K.T, k=-1); border-appended with T so last-query decode
    # does not rebuild old-old products.
    wk: mx.array | None = None
    # Optional per-key gate values [B, open_len] for algebraic identity-transition PaTH.
    key_gate: mx.array | None = None

    def clear_open_chunk(self) -> None:
        self.q = self.k = self.v = self.w = self.beta = self.log_forget = None
        self.t_inverse = None
        self.wk = None
        self.key_gate = None
        self.open_len = 0

    _BATCHED = (
        "memory_m", "memory_z", "memory_initialized", "path_projected",
        "q", "k", "v", "w", "beta", "log_forget", "t_inverse", "wk", "key_gate",
    )

    @classmethod
    def stack(cls, caches: list["MLXPaTHInferenceCache"]) -> "MLXPaTHInferenceCache":
        """Batch-stack caches that have seen the same positions."""
        fields = {}
        for name in cls._BATCHED:
            values = [getattr(cache, name) for cache in caches]
            fields[name] = None if values[0] is None else mx.concatenate(values)
        return cls(**fields, open_len=caches[0].open_len)

    def row(self, index: int) -> "MLXPaTHInferenceCache":
        """Batch row ``index`` as its own cache. Steps rebind fields, so it never writes back."""
        fields = {}
        for name in self._BATCHED:
            value = getattr(self, name)
            fields[name] = None if value is None else value[index : index + 1]
        return MLXPaTHInferenceCache(**fields, open_len=self.open_len)

    def clone(self) -> "MLXPaTHInferenceCache":
        return MLXPaTHInferenceCache(
            self.memory_m,
            self.memory_z,
            self.memory_initialized,
            self.path_projected,
            self.q,
            self.k,
            self.v,
            self.w,
            self.beta,
            self.log_forget,
            self.t_inverse,
            self.open_len,
            self.wk,
            self.key_gate,
        )

    def arrays(self) -> list[mx.array]:
        return [
            value
            for value in (
                self.memory_m,
                self.memory_z,
                self.memory_initialized,
                self.path_projected,
                self.q,
                self.k,
                self.v,
                self.w,
                self.beta,
                self.log_forget,
                self.t_inverse,
                self.wk,
                self.key_gate,
            )
            if value is not None
        ]


def _resolve_block_checkpoint(checkpoint_activations: bool | str) -> tuple[bool, bool]:
    """Map block checkpoint mode to ``(checkpoint_attn_and_engram, checkpoint_mlp)``."""
    if checkpoint_activations is False or checkpoint_activations == "none":
        return False, False
    if checkpoint_activations is True or checkpoint_activations == "all":
        return True, True
    if checkpoint_activations == "attn":
        return True, False
    if checkpoint_activations in ("moe", "mlp"):
        return False, True
    raise ValueError(f"unsupported block checkpoint mode: {checkpoint_activations!r}")


class MLXHybridBlock(nn.Module):
    def __init__(self, config: MLXBitNetConfig, layer_id: int):
        super().__init__()
        hidden, intermediate = config.hidden_size, config.intermediate_size
        self.config = config
        self.layer_id = layer_id
        self.attn_res_mode = config.attn_res_mode
        # R30 / R35: first prelude layer only (unique layer_id 0).
        self.skip_mlp = bool(config.skip_first_prelude_mlp and layer_id == 0)
        self.skip_attn = bool(config.skip_first_prelude_attn and layer_id == 0)
        self.engram = MLXEngram(config, layer_id) if config.use_engram and layer_id in config.engram_layer_ids else None
        if self.skip_attn:
            self.attn_norm = None
            self.attn = None
            self.attn_gate = None
        else:
            self.attn_norm = mlx_make_norm(hidden, config)
            self.attn = MLXPaTHAttention(config)
            self.attn_gate = mx.array([0.0])
        self.moe = None
        if self.skip_mlp:
            # No FFN params or compute on this block (speedrun R30).
            self.mlp_norm = None
        else:
            self.mlp_norm = mlx_make_norm(hidden, config)
            self.moe = MLXRFMoE(config) if config.use_rfmoe else None
            if self.moe is None:
                self.up = MLXHBitLinear(hidden, intermediate * 2, config)
                self.ffn_subln = nn.RMSNorm(intermediate, eps=config.rms_norm_eps) if config.ffn_subln else None
                self.mid = MLXHBitLinear(intermediate, intermediate, config)
                self.mid.weight = _identity_mid_weight(self.mid)
                self.down = MLXHBitLinear(intermediate, hidden, config)
                self.down.weight = self.down.weight * 0.01
            else:
                self.ffn_subln = None
        if self.skip_mlp:
            self.ffn_subln = None
        if self.attn_res_mode == "kimi":
            # Allocate both mixers so AttnResStream.start can seed them; skipped
            # half never calls its mix_* path. Sandwich attrs stay None to match
            # PyTorch HybridTransformerBlock and avoid unused trainable params.
            self.attn_res_mix = MLXDepthAttnMix(hidden, config=config)
            self.mlp_res_mix = MLXDepthAttnMix(hidden, config=config)
            self.attn_post = None
            self.attn_scale = None
            self.mlp_post = None
            self.mlp_scale = None
        else:
            self.attn_res_mix = None
            self.mlp_res_mix = None
            self.attn_post = mlx_make_norm(hidden, config) if not self.skip_attn else None
            self.attn_scale = mx.array([0.1]) if not self.skip_attn else None
            self.mlp_post = mlx_make_norm(hidden, config) if not self.skip_mlp else None
            self.mlp_scale = mx.array([0.1]) if not self.skip_mlp else None
        dblock = config.train_mode == "dblock"
        self.ada_attn = (
            MLXAdaRMS(hidden, config.dblock_cond_dim)
            if dblock and not self.skip_attn
            else None
        )
        self.ada_mlp = (
            MLXAdaRMS(hidden, config.dblock_cond_dim)
            if dblock and not self.skip_mlp
            else None
        )

    def _attn_norm(self, x: mx.array, cond: "mx.array | FoldedAda | None") -> mx.array:
        if isinstance(cond, FoldedAda):
            return mx.fast.rms_norm(x, cond.attn_weight, self.attn_norm.eps) + cond.attn_shift
        return apply_ada(self.attn_norm(x), self.ada_attn, cond)

    def _mlp_norm(self, x: mx.array, cond: "mx.array | FoldedAda | None") -> mx.array:
        if isinstance(cond, FoldedAda):
            return mx.fast.rms_norm(x, cond.mlp_weight, self.mlp_norm.eps) + cond.mlp_shift
        return apply_ada(self.mlp_norm(x), self.ada_mlp, cond)

    def fold_ada(self, cond: mx.array) -> "mx.array | FoldedAda":
        """Decode at one fixed σ: AdaRMS ``norm(x)·(1+s)+t`` becomes an RMSNorm with
        weight ``g·(1+s)`` plus shift ``t``, computed once instead of per call.
        Returns ``cond`` unchanged unless both norms are AdaRMS-conditioned RMSNorms."""
        norms = (self.attn_norm, self.mlp_norm)
        if self.ada_attn is None or self.ada_mlp is None or not all(isinstance(n, nn.RMSNorm) for n in norms):
            return cond
        if cond.size != cond.shape[-1]:
            raise ValueError("fold_ada takes one σ's cond")

        def fold(norm: nn.RMSNorm, ada: MLXAdaRMS) -> tuple[mx.array, mx.array]:
            dtype = norm.weight.dtype
            scale, shift = mx.split(ada.proj(cond.astype(dtype)).reshape(-1).astype(mx.float32), 2)
            return (norm.weight.astype(mx.float32) * (1.0 + scale)).astype(dtype), shift.astype(dtype)

        return FoldedAda(*fold(self.attn_norm, self.ada_attn), *fold(self.mlp_norm, self.ada_mlp))

    def _dense_mlp(self, x: mx.array) -> mx.array:
        # Keep per-linear FP8 preparation; the fused FFN kernel omits it.
        gate, value = mx.split(self.up(x), 2, axis=-1)
        swiglu = nn.silu(gate) * value
        if self.ffn_subln is not None:
            swiglu = self.ffn_subln(swiglu)
        hidden_act = nn.silu(self.mid(swiglu))
        return self.down(hidden_act)

    def _norm_mlp(self, x: mx.array, cond: mx.array | None = None, checkpoint_activations: bool = False) -> mx.array:
        """mlp(mlp_norm(x)). A decode token runs three kernels: RMSNorm + up + swiglu,
        [ffn_subln] + mid + silu, down."""
        folded = isinstance(cond, FoldedAda)
        if (
            (folded or (cond is None and self.ada_mlp is None))
            and self.moe is None
            and isinstance(self.mlp_norm, nn.RMSNorm)
            and all(layer.can_fuse_decode(x) for layer in (self.up, self.mid, self.down))
        ):
            hidden_act = self.up.fused_decode(
                x,
                norm_weight=cond.mlp_weight if folded else self.mlp_norm.weight,
                norm_eps=self.mlp_norm.eps,
                norm_bias=cond.mlp_shift if folded else None,
                epilogue="swiglu",
            )
            hidden_act = self.mid.fused_decode(
                hidden_act,
                norm_weight=self.ffn_subln.weight if self.ffn_subln is not None else None,
                norm_eps=self.ffn_subln.eps if self.ffn_subln is not None else 0.0,
                epilogue="silu",
            )
            return self.down.fused_decode(hidden_act)
        return self._mlp(self._mlp_norm(x, cond), checkpoint_activations)

    def _mlp(self, x: mx.array, checkpoint_activations: bool = False) -> mx.array:
        if self.skip_mlp:
            raise RuntimeError("MLP skipped on this block (skip_first_prelude_mlp)")
        if self.moe is not None:
            if checkpoint_activations and self.moe.backend != "hybrid":
                output, gate_stack, hard_density, raw_score = activation_checkpoint(
                    self.moe,
                    self.moe.forward_arrays,
                )(x)
                self.moe.update_stats(gate_stack, hard_density, raw_score)
                return output
            return self.moe(x)
        run_mlp = activation_checkpoint(self, self._dense_mlp) if checkpoint_activations else self._dense_mlp
        return run_mlp(x)

    def new_inference_cache(self, batch_size: int) -> "MLXBlockInferenceCache":
        if self.skip_attn:
            # Placeholder so decode cache length matches the block stack; never read.
            attention = MLXPaTHInferenceCache(
                memory_m=mx.zeros((batch_size, 1, 1, 1), dtype=mx.float32),
                memory_z=mx.zeros((batch_size, 1, 1), dtype=mx.float32),
                memory_initialized=mx.zeros((batch_size,), dtype=mx.bool_),
            )
        else:
            attention = self.attn.new_inference_cache(batch_size)
        return MLXBlockInferenceCache(
            attention=attention,
            engram=MLXEngramInferenceCache() if self.engram is not None else None,
        )

    def _mixer(
        self,
        x_norm: mx.array,
        segment_ids: mx.array | None,
        update_memory: bool,
        checkpoint_activations: bool,
        *,
        persist_memory: bool = False,
    ) -> mx.array:
        if self.skip_attn:
            raise RuntimeError("attention skipped on this block (skip_first_prelude_attn)")
        return self.attn(
            x_norm,
            segment_ids,
            update_memory,
            checkpoint_activations,
            persist_memory=persist_memory,
        )

    def forward_sandwich(
        self,
        x: mx.array,
        input_ids: mx.array,
        segment_ids: mx.array | None = None,
        update_memory: bool = True,
        checkpoint_activations: bool | str = False,
        cond: mx.array | None = None,
        *,
        persist_memory: bool = False,
    ) -> mx.array:
        ckpt_attn, ckpt_mlp = _resolve_block_checkpoint(checkpoint_activations)
        if self.engram is not None:
            run_engram = activation_checkpoint(self.engram) if ckpt_attn else self.engram
            x = x + run_engram(x, input_ids, segment_ids)
        if not self.skip_attn:
            attention = self._mixer(
                self._attn_norm(x, cond),
                segment_ids,
                update_memory,
                ckpt_attn,
                persist_memory=persist_memory,
            )
            x = self.attn_post(x + self.attn_scale * mx.sigmoid(self.attn_gate) * attention)
        if self.skip_mlp:
            return x
        output = self._norm_mlp(x, cond, ckpt_mlp)
        return self.mlp_post(x + self.mlp_scale * output)

    def forward_kimi(
        self,
        stream: MLXAttnResStream,
        input_ids: mx.array,
        segment_ids: mx.array | None = None,
        update_memory: bool = True,
        checkpoint_activations: bool | str = False,
        *,
        attn_runner=None,
        engram_runner=None,
        cond: mx.array | None = None,
        persist_memory: bool = False,
    ) -> MLXAttnResStream:
        """Kimi Block AttnRes step. ``attn_runner`` overrides train attn for decode paths."""
        ckpt_attn, ckpt_mlp = _resolve_block_checkpoint(checkpoint_activations)
        stream.attn_mix = self.attn_res_mix
        stream.mlp_mix = self.mlp_res_mix

        if not self.skip_attn:
            h = stream.mix_attn()
            if self.engram is not None:
                if engram_runner is not None:
                    engram_delta = engram_runner(h)
                else:
                    run_engram = activation_checkpoint(self.engram) if ckpt_attn else self.engram
                    engram_delta = run_engram(h, input_ids, segment_ids)
                stream.add_sublayer(engram_delta)
                h = h + engram_delta

            if attn_runner is not None:
                attention = attn_runner(self._attn_norm(h, cond))
            else:
                attention = self._mixer(
                    self._attn_norm(h, cond),
                    segment_ids,
                    update_memory,
                    ckpt_attn,
                    persist_memory=persist_memory,
                )
            stream.add_sublayer(mx.sigmoid(self.attn_gate) * attention)
        elif self.engram is not None:
            # Engram still injects into the residual stream without attention.
            h = stream.hidden()
            if engram_runner is not None:
                delta = engram_runner(h)
            else:
                run_engram = activation_checkpoint(self.engram) if ckpt_attn else self.engram
                delta = run_engram(h, input_ids, segment_ids)
            stream.add_sublayer(delta)

        if not self.skip_mlp:
            h = stream.mix_mlp()
            stream.add_sublayer(self._norm_mlp(h, cond, ckpt_mlp))
        stream.close_layer()
        return stream

    def step_kimi_stream(
        self,
        stream: MLXAttnResStream,
        input_ids: mx.array,
        token_history: mx.array | None,
        cache: "MLXBlockInferenceCache",
        update_memory: bool,
        mode: str,
        cond: mx.array | None = None,
    ) -> MLXAttnResStream:
        """Apply one block through AttnRes stream for prefill/extend/incremental."""

        def engram_runner(h: mx.array) -> mx.array:
            if self.engram is None:
                return mx.zeros_like(h)
            if mode == "incremental":
                return self.engram.incremental(h, input_ids, token_history, cache.engram)
            if mode == "extend":
                return self.engram.extend(h, input_ids, token_history, cache.engram)
            return self.engram.prefill(h, input_ids, cache.engram)

        def attn_runner(h_norm: mx.array) -> mx.array:
            if mode == "incremental":
                return self.attn.incremental(h_norm, cache.attention, update_memory)
            if mode == "extend":
                return self.attn.extend(h_norm, cache.attention, update_memory)
            return self.attn.prefill(h_norm, cache.attention, update_memory)

        return self.forward_kimi(
            stream,
            input_ids,
            None,
            update_memory,
            False,
            attn_runner=None if self.skip_attn else attn_runner,
            engram_runner=engram_runner if self.engram is not None else None,
            cond=cond,
        )

    def incremental(
        self,
        x: mx.array,
        input_ids: mx.array,
        token_history: mx.array,
        cache: "MLXBlockInferenceCache",
        update_memory: bool,
        cond: mx.array | None = None,
    ) -> mx.array:
        if self.attn_res_mode == "kimi":
            raise RuntimeError("use MLXBitNet stream decode for kimi AttnRes")
        if self.engram is not None:
            x = x + self.engram.incremental(x, input_ids, token_history, cache.engram)
        if not self.skip_attn:
            attention = self.attn.incremental(self._attn_norm(x, cond), cache.attention, update_memory)
            x = self.attn_post(x + self.attn_scale * mx.sigmoid(self.attn_gate) * attention)
        if self.skip_mlp:
            return x
        return self.mlp_post(x + self.mlp_scale * self._norm_mlp(x, cond))

    def extend(
        self,
        x: mx.array,
        input_ids: mx.array,
        token_history: mx.array,
        cache: "MLXBlockInferenceCache",
        update_memory: bool,
        cond: mx.array | None = None,
    ) -> mx.array:
        if self.attn_res_mode == "kimi":
            raise RuntimeError("use MLXBitNet stream decode for kimi AttnRes")
        if self.engram is not None:
            x = x + self.engram.extend(x, input_ids, token_history, cache.engram)
        if not self.skip_attn:
            attention = self.attn.extend(self._attn_norm(x, cond), cache.attention, update_memory)
            x = self.attn_post(x + self.attn_scale * mx.sigmoid(self.attn_gate) * attention)
        if self.skip_mlp:
            return x
        return self.mlp_post(x + self.mlp_scale * self._norm_mlp(x, cond))

    def prefill(
        self,
        x: mx.array,
        input_ids: mx.array,
        cache: "MLXBlockInferenceCache",
        update_memory: bool,
        cond: mx.array | None = None,
    ) -> mx.array:
        if self.attn_res_mode == "kimi":
            raise RuntimeError("use MLXBitNet stream decode for kimi AttnRes")
        if self.engram is not None:
            x = x + self.engram.prefill(x, input_ids, cache.engram)
        if not self.skip_attn:
            attention = self.attn.prefill(self._attn_norm(x, cond), cache.attention, update_memory)
            x = self.attn_post(x + self.attn_scale * mx.sigmoid(self.attn_gate) * attention)
        if self.skip_mlp:
            return x
        return self.mlp_post(x + self.mlp_scale * self._norm_mlp(x, cond))

    def __call__(
        self,
        x: mx.array | MLXAttnResStream,
        input_ids: mx.array,
        segment_ids: mx.array | None = None,
        update_memory: bool = True,
        checkpoint_activations: bool = False,
        cond: mx.array | None = None,
        *,
        persist_memory: bool = False,
    ) -> mx.array | MLXAttnResStream:
        if self.attn_res_mode == "kimi":
            if not isinstance(x, MLXAttnResStream):
                raise TypeError("kimi AttnRes mode requires MLXAttnResStream input")
            return self.forward_kimi(
                x,
                input_ids,
                segment_ids,
                update_memory,
                checkpoint_activations,
                cond=cond,
                persist_memory=persist_memory,
            )
        if isinstance(x, MLXAttnResStream):
            raise TypeError("sandwich mode expects a hidden array, not MLXAttnResStream")
        return self.forward_sandwich(
            x,
            input_ids,
            segment_ids,
            update_memory,
            checkpoint_activations,
            cond=cond,
            persist_memory=persist_memory,
        )


@dataclass
class FoldedAda:
    """One block's AdaRMS at a fixed σ, folded into its two RMSNorms (``fold_ada``)."""

    attn_weight: mx.array
    attn_shift: mx.array
    mlp_weight: mx.array
    mlp_shift: mx.array


@dataclass
class MLXBlockInferenceCache:
    attention: MLXPaTHInferenceCache
    engram: MLXEngramInferenceCache | None

    def clone(self) -> "MLXBlockInferenceCache":
        return MLXBlockInferenceCache(
            self.attention.clone(),
            self.engram.clone() if self.engram is not None else None,
        )

    def arrays(self) -> list[mx.array]:
        values = self.attention.arrays()
        if self.engram is not None and self.engram.normalized is not None:
            values.append(self.engram.normalized)
        return values


@dataclass
class MLXInferenceCache:
    layers: list[MLXBlockInferenceCache]
    token_history: mx.array
    num_loops: int
    weight_cache: dict[tuple[object, str], object]
    position: int = 0

    def clone(self) -> "MLXInferenceCache":
        return MLXInferenceCache(
            layers=[layer.clone() for layer in self.layers],
            token_history=self.token_history,
            num_loops=self.num_loops,
            weight_cache=self.weight_cache,
            position=self.position,
        )

    def arrays(self) -> list[mx.array]:
        return [self.token_history, *(value for layer in self.layers for value in layer.arrays())]


class MLXBitNet(nn.Module):
    """MLX BitNet with PaTH/Infini, Engram, RFMoE, Hyperloop, and MTP."""

    def __init__(
        self,
        config: MLXBitNetConfig,
        *,
        reuse_recurrent_weights: bool = True,
        recurrent_quantized_matmul: bool = False,
    ):
        super().__init__()
        self.config = config
        self.reuse_recurrent_weights = reuse_recurrent_weights
        self.recurrent_quantized_matmul = recurrent_quantized_matmul
        self.path_decode_mode = "last"
        self._compiled_inference_step = None
        self._compiled_embed_inference_step = None
        self.embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        # Untied: a separate output projection, initialised small so the head
        # starts near-uniform instead of inheriting the embedding's scale.
        self.lm_head = (
            None
            if config.tie_word_embeddings
            else nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        )
        if self.lm_head is not None:
            self.lm_head.weight = self.lm_head.weight * 0.01
        self.subln = mlx_make_norm(config.hidden_size, config)
        self.blocks = [MLXHybridBlock(config, layer_id) for layer_id in range(config.num_hidden_layers)]
        self.loop_hc = MLXLoopHyperConnection(config)
        self.norm = mlx_make_norm(config.hidden_size, config)
        self.sigma_embed = (
            MLXSigmaEmbed(config.dblock_fourier_dim, config.dblock_cond_dim)
            if config.train_mode == "dblock"
            else None
        )
        # Noisy next-token embedding enters through its own projection so it is
        # not confused with the clean context embedding it is added to.
        self.dblock_noise_in = (
            nn.Linear(config.hidden_size, config.hidden_size, bias=False)
            if config.train_mode == "dblock"
            else None
        )
        self.mtp_transforms = [
            nn.Sequential(
                mlx_make_norm(config.hidden_size, config),
                nn.Linear(config.hidden_size, config.hidden_size, bias=False),
            )
            for _ in range(config.mtp_depth)
        ]

    def reset_memory(self, batch_size: int) -> None:
        for block in self.blocks:
            if block.attn is not None:
                block.attn.reset_memory(batch_size)

    @property
    def uses_engram(self) -> bool:
        """Whether any block hashes token n-grams, the one thing needing ids."""
        return any(block.engram is not None for block in self.blocks)

    def set_active_blocks(self, blocks: int) -> None:
        for block in self.blocks:
            if block.attn is not None:
                block.attn.num_blocks = max(1, blocks)

    def set_inference_block_width(self, width: int | None) -> None:
        for block in self.blocks:
            if block.attn is not None:
                block.attn.fixed_block_width = width

    def pin_inference_weights(self, dtype=None, *, prefer_packed: bool = True) -> None:
        """Pin one effective/packed weight per HBitLinear for the generation lifetime."""
        if dtype is None:
            dtype = self.norm.weight.dtype
        token = _recurrent_quantized_matmul.set(self.recurrent_quantized_matmul)
        try:
            def pin(_, module):
                if isinstance(module, MLXHBitLinear):
                    module.pin_inference_weight(dtype, prefer_packed=prefer_packed)

            self.apply_to_modules(pin)
            pinned = [
                module._pinned_dense
                for _, module in self.named_modules()
                if isinstance(module, MLXHBitLinear) and module._pinned_dense is not None
            ]
            packed = [
                module._pinned_packed[0]
                for _, module in self.named_modules()
                if isinstance(module, MLXHBitLinear) and module._pinned_packed is not None
            ]
            if pinned or packed:
                mx.eval(*(pinned + packed))
            stacked_rfmoe: list[mx.array] = []
            for _, module in self.named_modules():
                if isinstance(module, MLXPaTHAttention):
                    module.pin_merged_projection()
                    module.pin_decode_head_weights()
                elif isinstance(module, MLXRFMoE):
                    stacked_rfmoe.extend(module.pin_stacked_weights(dtype, prefer_packed=prefer_packed))
            if stacked_rfmoe:
                mx.eval(*stacked_rfmoe)
        finally:
            _recurrent_quantized_matmul.reset(token)

    def clear_pinned_inference_weights(self) -> None:
        """Clear any pinned dense/packed weights and cached decode packs."""
        def clear(_, module):
            if isinstance(module, MLXHBitLinear):
                module.clear_pinned_inference_weight()
            elif isinstance(module, MLXPaTHAttention):
                module._merged_projection = None
                module._decode_head_pack = None
            elif isinstance(module, MLXRFMoE):
                module.clear_pinned_stacked_weights()

        self.apply_to_modules(clear)

    def set_path_decode_mode(self, mode: str) -> None:
        if mode not in {"last", "recompute"}:
            raise ValueError("path decode mode must be 'last' or 'recompute'")
        self.path_decode_mode = mode

    def new_inference_cache(self, batch_size: int = 1, num_loops: int | None = None) -> MLXInferenceCache:
        loops = self.config.num_loops if num_loops is None else num_loops
        prelude_end = self.config.num_prelude_layers
        recurrent_end = prelude_end + self.config.num_recurrent_layers
        execution = [
            *self.blocks[:prelude_end],
            *(block for _ in range(loops) for block in self.blocks[prelude_end:recurrent_end]),
            *self.blocks[recurrent_end:],
        ]
        return MLXInferenceCache(
            layers=[block.new_inference_cache(batch_size) for block in execution],
            token_history=mx.zeros((batch_size, 0), dtype=mx.int32),
            num_loops=loops,
            weight_cache={},
        )

    @contextmanager
    def _inference_weight_context(self, cache: MLXInferenceCache):
        weight_token = _effective_weight_cache.set(cache.weight_cache if self.reuse_recurrent_weights else None)
        quantized_token = _recurrent_quantized_matmul.set(self.recurrent_quantized_matmul)
        mode = getattr(self, "path_decode_mode", "last")
        path_token = _path_decode_mode.set(mode)
        try:
            yield
        finally:
            _effective_weight_cache.reset(weight_token)
            _recurrent_quantized_matmul.reset(quantized_token)
            _path_decode_mode.reset(path_token)

    def inference_step(
        self,
        tokens: mx.array | None = None,
        cache: MLXInferenceCache | None = None,
        *,
        inputs_embeds: mx.array | None = None,
        loop_gate: mx.array | None = None,
        loop_gate_fn=None,
        exec_loops: int | None = None,
        loop_skip_threshold: float = 0.0,
        identity_path_gate: bool = False,
    ) -> mx.array:
        if cache is None:
            raise ValueError("inference_step requires an inference cache")
        with self._inference_weight_context(cache):
            effective_id_gate = bool(
                identity_path_gate
                and cache.num_loops > 1
                and self.config.num_recurrent_layers > 0
                and (loop_gate is not None or loop_gate_fn is not None)
            )
            effective_skip = (
                loop_skip_threshold
                if (
                    cache.num_loops > 1
                    and self.config.num_recurrent_layers > 0
                    and (loop_gate is not None or loop_gate_fn is not None)
                )
                else 0.0
            )
            has_key_gate = any(
                layer.attention is not None and layer.attention.key_gate is not None
                for layer in cache.layers
            )
            if inputs_embeds is not None:
                embed_step = getattr(self, "_compiled_embed_inference_step", None)
                if (
                    embed_step is not None
                    and exec_loops is None
                    and loop_gate_fn is None
                    and effective_skip <= 0.0
                    and not effective_id_gate
                    and not has_key_gate
                ):
                    return embed_step(inputs_embeds, cache, loop_gate=loop_gate)
                return self._inference_step(
                    None,
                    cache,
                    inputs_embeds=inputs_embeds,
                    loop_gate=loop_gate,
                    loop_gate_fn=loop_gate_fn,
                    exec_loops=exec_loops,
                    loop_skip_threshold=effective_skip,
                    identity_path_gate=effective_id_gate,
                )
            step = getattr(self, "_compiled_inference_step", None)
            no_opts = (
                loop_gate is None
                and loop_gate_fn is None
                and exec_loops is None
                and effective_skip <= 0.0
                and not effective_id_gate
            )
            if step is not None and no_opts and not has_key_gate:
                return step(tokens, cache)
            if no_opts:
                return self._inference_step(tokens, cache)
            return self._inference_step(
                tokens,
                cache,
                inputs_embeds=None,
                loop_gate=loop_gate,
                loop_gate_fn=loop_gate_fn,
                exec_loops=exec_loops,
                loop_skip_threshold=effective_skip,
                identity_path_gate=effective_id_gate,
            )

    def _cache_layout(self, cache: MLXInferenceCache) -> list[bool]:
        """Whether each expanded layer has an Engram cache."""
        return [layer.engram is not None for layer in cache.layers]

    def _flatten_inference_cache(self, cache: MLXInferenceCache) -> list[mx.array]:
        batch = cache.token_history.shape[0]
        hidden = self.config.hidden_size
        heads = self.config.num_attention_heads
        head_dim = hidden // heads
        dtype = self.embedding.weight.dtype
        arrays: list[mx.array] = [cache.token_history]
        for layer in cache.layers:
            att = layer.attention
            arrays.extend([att.memory_m, att.memory_z, att.memory_initialized])
            arrays.append(
                att.path_projected
                if att.path_projected is not None
                else mx.zeros((batch, 0, hidden), dtype=dtype)
            )
            arrays.append(att.q if att.q is not None else mx.zeros((batch, heads, 0, head_dim), dtype=dtype))
            arrays.append(att.k if att.k is not None else mx.zeros((batch, heads, 0, head_dim), dtype=dtype))
            arrays.append(att.v if att.v is not None else mx.zeros((batch, heads, 0, head_dim), dtype=dtype))
            arrays.append(att.w if att.w is not None else mx.zeros((batch, 0, heads, head_dim), dtype=mx.float32))
            arrays.append(att.beta if att.beta is not None else mx.zeros((batch, 0, heads), dtype=mx.float32))
            arrays.append(
                att.log_forget if att.log_forget is not None else mx.zeros((batch, 0, heads), dtype=mx.float32)
            )
            open_len = 0 if att.q is None else att.q.shape[2]
            if att.t_inverse is not None:
                arrays.append(att.t_inverse)
            else:
                arrays.append(mx.zeros((batch, heads, open_len, open_len), dtype=mx.float32))
            if att.wk is not None:
                arrays.append(att.wk)
            else:
                arrays.append(mx.zeros((batch, heads, 0, 0), dtype=mx.float32))
            if layer.engram is not None:
                eng = layer.engram.normalized
                if eng is None:
                    eng = mx.zeros((batch, 0, hidden), dtype=dtype)
                arrays.append(eng)
        return arrays

    def _unflatten_inference_cache(
        self,
        arrays: list[mx.array],
        layout: list[bool],
        num_loops: int,
        weight_cache: dict,
        position: int,
    ) -> MLXInferenceCache:
        idx = 0
        token_history = arrays[idx]
        idx += 1
        layers: list[MLXBlockInferenceCache] = []

        def nonempty(array: mx.array, axis: int):
            return None if array.shape[axis] == 0 else array

        for has_engram in layout:
            memory_m, memory_z, memory_initialized = arrays[idx], arrays[idx + 1], arrays[idx + 2]
            idx += 3
            path_projected = arrays[idx]
            idx += 1
            q, k, v, w, beta, log_forget = arrays[idx : idx + 6]
            idx += 6
            q_arr = nonempty(q, 2)
            t_inv = arrays[idx]
            idx += 1
            wk = arrays[idx]
            idx += 1
            open_len = 0 if q_arr is None else int(q_arr.shape[2])
            attention = MLXPaTHInferenceCache(
                memory_m,
                memory_z,
                memory_initialized,
                nonempty(path_projected, 1),
                q_arr,
                nonempty(k, 2),
                nonempty(v, 2),
                nonempty(w, 1),
                nonempty(beta, 1),
                nonempty(log_forget, 1),
                t_inverse=None if open_len == 0 else t_inv,
                open_len=open_len,
                wk=None if wk.shape[-1] == 0 else wk,
            )
            engram = None
            if has_engram:
                eng = arrays[idx]
                idx += 1
                engram = MLXEngramInferenceCache(nonempty(eng, 1))
            layers.append(MLXBlockInferenceCache(attention, engram))
        return MLXInferenceCache(layers, token_history, num_loops, weight_cache, position)

    def _apply_flat_to_inference_cache(self, cache: MLXInferenceCache, arrays: list[mx.array]) -> None:
        """Write functionalized step outputs back into an existing cache (no realloc of layer list)."""
        idx = 0
        cache.token_history = arrays[idx]
        idx += 1
        for layer in cache.layers:
            att = layer.attention
            att.memory_m = arrays[idx]
            att.memory_z = arrays[idx + 1]
            att.memory_initialized = arrays[idx + 2]
            idx += 3
            pp = arrays[idx]
            idx += 1
            q, k, v, w, beta, log_forget = arrays[idx : idx + 6]
            idx += 6
            t_inv = arrays[idx]
            idx += 1
            wk = arrays[idx]
            idx += 1
            att.path_projected = None if pp.shape[1] == 0 else pp
            att.q = None if q.shape[2] == 0 else q
            att.k = None if k.shape[2] == 0 else k
            att.v = None if v.shape[2] == 0 else v
            att.w = None if w.shape[1] == 0 else w
            att.beta = None if beta.shape[1] == 0 else beta
            att.log_forget = None if log_forget.shape[1] == 0 else log_forget
            att.open_len = 0 if att.q is None else att.q.shape[2]
            att.t_inverse = None if att.open_len == 0 else t_inv
            att.wk = None if wk.shape[-1] == 0 else wk
            if layer.engram is not None:
                eng = arrays[idx]
                idx += 1
                layer.engram.normalized = None if eng.shape[1] == 0 else eng

    def disable_compiled_inference(self) -> None:
        self._compiled_inference_step = None
        self._compiled_embed_inference_step = None
        self._compiled_by_open_len = None
        if getattr(self, "_compiled_owned_pins", False):
            self.clear_pinned_inference_weights()
            self._compiled_owned_pins = False

    def enable_compiled_inference(self) -> bool:

        """Enable compiled steps specialized lazily by open-chunk length.

        The first real decode for each open length traces and is consumed; no
        dummy prefill or discarded dummy token. Compile errors fall back to eager.
        """
        self.disable_compiled_inference()
        try:
            # Packed pins: every M=1 packed linear runs the custom GEMV kernel, which
            # compiles (ternary_quantized_linear's custom VJP would not).
            hbit_modules = [
                module for _, module in self.named_modules() if isinstance(module, MLXHBitLinear)
            ]
            already_pinned = bool(hbit_modules) and all(
                module._pinned_dense is not None or module._pinned_packed is not None
                for module in hbit_modules
            )
            if not already_pinned:
                self._compiled_owned_pins = True
                self.pin_inference_weights(self.norm.weight.dtype)
            else:
                self._compiled_owned_pins = False
            loops = getattr(self, "inference_num_loops", self.config.num_loops)
            path_attn = next((b.attn for b in self.blocks if b.attn is not None), None)
            default_w = self.config.path_window_size
            width = max(
                1,
                int(
                    (path_attn.fixed_block_width if path_attn is not None else None) or default_w
                ),
            )
            width = min(width, self.config.path_window_size)
            probe = self.new_inference_cache(num_loops=loops)
            layout = self._cache_layout(probe)
            weight_cache = probe.weight_cache
            compiled: dict[int, object] = {}
            compiled_embed: dict[tuple[int, bool], object] = {}

            def make_pure_step():
                # One closure per open-chunk length so mx.compile specialises on
                # that cache layout. The first real step traces and is consumed.
                def pure_step(step_tokens: mx.array, *flat: mx.array):
                    cache = self._unflatten_inference_cache(
                        list(flat), layout, loops, weight_cache, position=1
                    )
                    for layer in cache.layers:
                        layer.attention.open_len = (
                            0 if layer.attention.q is None else layer.attention.q.shape[2]
                        )
                    with self._inference_weight_context(cache):
                        cd_tok = _in_compiled_decode.set(True)
                        try:
                            hidden = self._inference_step(step_tokens, cache)
                        finally:
                            _in_compiled_decode.reset(cd_tok)
                    return (hidden, *self._flatten_inference_cache(cache))

                return pure_step

            def make_pure_embed_step(has_gate: bool):
                if has_gate:
                    def pure_embed_step(embeds: mx.array, gate: mx.array, *flat: mx.array):
                        cache = self._unflatten_inference_cache(
                            list(flat), layout, loops, weight_cache, position=1
                        )
                        for layer in cache.layers:
                            layer.attention.open_len = (
                                0 if layer.attention.q is None else layer.attention.q.shape[2]
                            )
                        with self._inference_weight_context(cache):
                            cd_tok = _in_compiled_decode.set(True)
                            try:
                                hidden = self._inference_step(None, cache, inputs_embeds=embeds, loop_gate=gate)
                            finally:
                                _in_compiled_decode.reset(cd_tok)
                        return (hidden, *self._flatten_inference_cache(cache))
                else:
                    def pure_embed_step(embeds: mx.array, *flat: mx.array):
                        cache = self._unflatten_inference_cache(
                            list(flat), layout, loops, weight_cache, position=1
                        )
                        for layer in cache.layers:
                            layer.attention.open_len = (
                                0 if layer.attention.q is None else layer.attention.q.shape[2]
                            )
                        with self._inference_weight_context(cache):
                            cd_tok = _in_compiled_decode.set(True)
                            try:
                                hidden = self._inference_step(None, cache, inputs_embeds=embeds, loop_gate=None)
                            finally:
                                _in_compiled_decode.reset(cd_tok)
                        return (hidden, *self._flatten_inference_cache(cache))

                return pure_embed_step

            def _first_path_open_len(cache: MLXInferenceCache) -> int:
                for block, layer in zip(self.blocks, cache.layers):
                    if block.skip_attn or layer.attention is None:
                        continue
                    return 0 if layer.attention.q is None else int(layer.attention.q.shape[2])
                return 0

            def step(tokens: mx.array, cache: MLXInferenceCache) -> mx.array:
                open_before = int(_first_path_open_len(cache))
                if open_before < 0 or open_before >= width:
                    return self._inference_step(tokens, cache)
                try:
                    fn = compiled.get(open_before)
                    if fn is None:
                        fn = mx.compile(make_pure_step())
                        compiled[open_before] = fn
                    result = fn(tokens, *self._flatten_inference_cache(cache))
                    mx.eval(result)
                except Exception:
                    self.disable_compiled_inference()
                    if already_pinned:
                        self.pin_inference_weights(prefer_packed=True)
                    return self._inference_step(tokens, cache)
                hidden = result[0]
                self._apply_flat_to_inference_cache(cache, list(result[1:]))
                cache.position += 1
                return hidden

            def _uniform_path_open_len(cache: MLXInferenceCache) -> int | None:
                first: int | None = None
                for layer in cache.layers:
                    if layer.attention is None:
                        continue
                    cur = 0 if layer.attention.q is None else int(layer.attention.q.shape[2])
                    if first is None:
                        first = cur
                    elif cur != first:
                        return None
                return 0 if first is None else first

            def embed_step(
                inputs_embeds: mx.array,
                cache: MLXInferenceCache,
                *,
                loop_gate: mx.array | None = None,
            ) -> mx.array:
                open_before = _uniform_path_open_len(cache)
                if open_before is None or open_before < 0 or open_before >= width or cache.num_loops != loops:
                    return self._inference_step(None, cache, inputs_embeds=inputs_embeds, loop_gate=loop_gate)
                has_gate = loop_gate is not None
                key = (open_before, has_gate)
                try:
                    fn = compiled_embed.get(key)
                    if fn is None:
                        fn = mx.compile(make_pure_embed_step(has_gate))
                        compiled_embed[key] = fn
                    flat = self._flatten_inference_cache(cache)
                    result = fn(inputs_embeds, loop_gate, *flat) if has_gate else fn(inputs_embeds, *flat)
                    mx.eval(result)
                except Exception:
                    self._compiled_embed_inference_step = None
                    if already_pinned:
                        self.pin_inference_weights(prefer_packed=True)
                    return self._inference_step(None, cache, inputs_embeds=inputs_embeds, loop_gate=loop_gate)
                hidden = result[0]
                self._apply_flat_to_inference_cache(cache, list(result[1:]))
                cache.position += 1
                return hidden

            self._compiled_inference_step = step
            self._compiled_embed_inference_step = embed_step
            self._compiled_by_open_len = compiled
            return True
        except Exception:
            self.disable_compiled_inference()
            return False


    def _inference_step(
        self,
        tokens: mx.array | None,
        cache: MLXInferenceCache,
        *,
        inputs_embeds: mx.array | None = None,
        loop_gate: mx.array | None = None,
        loop_gate_fn=None,
        exec_loops: int | None = None,
        loop_skip_threshold: float = 0.0,
        identity_path_gate: bool = False,
    ) -> mx.array:
        if (tokens is None) == (inputs_embeds is None):
            raise ValueError("pass exactly one of tokens or inputs_embeds")
        if inputs_embeds is not None:
            if self.uses_engram:
                raise ValueError(
                    "Engram hashes token n-grams; disable it (use_engram=False) to drive this stack from inputs_embeds"
                )
            if inputs_embeds.ndim != 3 or inputs_embeds.shape[1] != 1:
                raise ValueError("inference_step requires one embedding step per batch row")
            batch_size = inputs_embeds.shape[0]
        else:
            if tokens.ndim != 2 or tokens.shape[1] != 1:
                raise ValueError("inference_step requires one token per batch row")
            batch_size = tokens.shape[0]
        if (
            self.config.num_recurrent_layers
            and loop_skip_threshold > 0.0
            and cache.num_loops > 1
            and batch_size != 1
            and (loop_gate is not None or loop_gate_fn is not None)
        ):
            raise ValueError(
                f"hard loop skipping (loop_skip_threshold={loop_skip_threshold}) only supports batch_size=1, "
                f"got batch_size={batch_size}"
            )
        if inputs_embeds is not None:
            x = self.subln(inputs_embeds)
            tokens = mx.zeros((batch_size, 1), dtype=mx.int32)
        else:
            x = self.subln(self.embedding(tokens))
        prelude_end = self.config.num_prelude_layers
        recurrent_end = prelude_end + self.config.num_recurrent_layers
        cache_index = 0
        n_pre = prelude_end
        x = self._run_decode_stack(
            self.blocks[:prelude_end],
            x,
            tokens,
            cache.token_history,
            cache.layers[cache_index : cache_index + n_pre],
            [True] * n_pre,
            "incremental",
        )
        cache_index += n_pre
        if self.config.num_recurrent_layers:
            streams = self.loop_hc.expand(x)
            n_rec = recurrent_end - prelude_end
            run_loops = cache.num_loops if exec_loops is None else max(1, min(int(exec_loops), cache.num_loops))
            executed_loops = 0
            for loop_index in range(cache.num_loops):
                if loop_index >= run_loops:
                    cache_index += (cache.num_loops - loop_index) * n_rec
                    break
                x, post, residual = self.loop_hc.project_in(streams)
                # Fresh AttnRes history each loop (matches train).
                use_id_gate = identity_path_gate and loop_index > 0 and loop_gate is not None
                pw_tok = _path_pointwise_mode.set(True) if use_id_gate else None
                tg_tok = _path_token_gate.set(loop_gate[:, :, loop_index]) if use_id_gate else None
                try:
                    x = self._run_decode_stack(
                        self.blocks[prelude_end:recurrent_end],
                        x,
                        tokens,
                        cache.token_history,
                        cache.layers[cache_index : cache_index + n_rec],
                        [loop_index == cache.num_loops - 1] * n_rec,
                        "incremental",
                    )
                finally:
                    if pw_tok is not None:
                        _path_pointwise_mode.reset(pw_tok)
                    if tg_tok is not None:
                        _path_token_gate.reset(tg_tok)
                cache_index += n_rec
                embedding_index = min(loop_index, 63)
                output = x + self.loop_hc.loop_embed.weight[embedding_index].astype(x.dtype)
                next_streams = self.loop_hc.write_back(streams, output, post, residual)
                if loop_gate is not None and loop_index > 0:
                    g = loop_gate[:, :, loop_index : loop_index + 1, None].astype(streams.dtype)
                    streams = streams + g * (next_streams - streams)
                elif loop_gate is not None and loop_gate_fn is None:
                    g = loop_gate[:, :, loop_index : loop_index + 1, None].astype(streams.dtype)
                    streams = streams + g * (next_streams - streams)
                else:
                    streams = next_streams
                executed_loops += 1
                if loop_index == 0:
                    if loop_gate_fn is not None:
                        gate_res = loop_gate_fn(self.loop_hc.fold(streams))
                        loop_gate = gate_res[0] if isinstance(gate_res, tuple) else gate_res
                    if (
                        exec_loops is None
                        and loop_skip_threshold > 0.0
                        and loop_gate is not None
                        and cache.num_loops > 1
                    ):
                        mx.eval(loop_gate)
                        gates = loop_gate[0, 0].tolist()
                        rl = 1
                        while rl < cache.num_loops and float(gates[rl]) >= loop_skip_threshold:
                            rl += 1
                        run_loops = rl
            self._last_step_executed_loops = executed_loops
            self._last_step_skipped_loops = cache.num_loops - executed_loops
            x = self.loop_hc.fold(streams)
        n_coda = len(self.blocks) - recurrent_end
        x = self._run_decode_stack(
            self.blocks[recurrent_end:],
            x,
            tokens,
            cache.token_history,
            cache.layers[cache_index : cache_index + n_coda],
            [True] * n_coda,
            "incremental",
        )
        history_keep = self.config.engram_max_ngram_size - 1
        combined_history = mx.concatenate((cache.token_history, tokens), axis=1)
        if combined_history.shape[1] > history_keep:
            start = combined_history.shape[1] - history_keep
            cache.token_history = combined_history[:, start : start + history_keep]
        else:
            cache.token_history = combined_history
        cache.position += 1
        return self.norm(x)

    def inference_extend(self, tokens: mx.array, cache: MLXInferenceCache) -> mx.array:
        with self._inference_weight_context(cache):
            return self._inference_extend(tokens, cache)

    def _inference_extend(self, tokens: mx.array, cache: MLXInferenceCache) -> mx.array:
        if tokens.ndim != 2 or tokens.shape[1] < 1:
            raise ValueError("inference_extend requires a non-empty rank-2 token array")
        x = self.subln(self.embedding(tokens))
        prelude_end = self.config.num_prelude_layers
        recurrent_end = prelude_end + self.config.num_recurrent_layers
        cache_index = 0
        n_pre = prelude_end
        x = self._run_decode_stack(
            self.blocks[:prelude_end],
            x,
            tokens,
            cache.token_history,
            cache.layers[cache_index : cache_index + n_pre],
            [True] * n_pre,
            "extend",
        )
        cache_index += n_pre
        if self.config.num_recurrent_layers:
            streams = self.loop_hc.expand(x)
            n_rec = recurrent_end - prelude_end
            for loop_index in range(cache.num_loops):
                x, post, residual = self.loop_hc.project_in(streams)
                x = self._run_decode_stack(
                    self.blocks[prelude_end:recurrent_end],
                    x,
                    tokens,
                    cache.token_history,
                    cache.layers[cache_index : cache_index + n_rec],
                    [loop_index == cache.num_loops - 1] * n_rec,
                    "extend",
                )
                cache_index += n_rec
                embedding_index = min(loop_index, 63)
                output = x + self.loop_hc.loop_embed.weight[embedding_index].astype(x.dtype)
                streams = self.loop_hc.write_back(streams, output, post, residual)
            x = self.loop_hc.fold(streams)
        n_coda = len(self.blocks) - recurrent_end
        x = self._run_decode_stack(
            self.blocks[recurrent_end:],
            x,
            tokens,
            cache.token_history,
            cache.layers[cache_index : cache_index + n_coda],
            [True] * n_coda,
            "extend",
        )
        cache.token_history = mx.concatenate((cache.token_history, tokens), axis=1)[
            :, -(self.config.engram_max_ngram_size - 1) :
        ]
        cache.position += tokens.shape[1]
        return self.norm(x)

    def prefill(
        self,
        tokens: mx.array | None = None,
        cache: MLXInferenceCache | None = None,
        *,
        inputs_embeds: mx.array | None = None,
        loop_gate: mx.array | None = None,
        loop_gate_fn=None,
        loop_skip_threshold: float = 0.0,
        identity_path_gate: bool = False,
    ) -> mx.array:
        if cache is None:
            raise ValueError("prefill requires an inference cache")
        with self._inference_weight_context(cache):
            if (
                inputs_embeds is None
                and loop_gate is None
                and loop_gate_fn is None
                and loop_skip_threshold <= 0.0
                and not identity_path_gate
            ):
                return self._prefill(tokens, cache)
            return self._prefill(
                tokens,
                cache,
                inputs_embeds=inputs_embeds,
                loop_gate=loop_gate,
                loop_gate_fn=loop_gate_fn,
                loop_skip_threshold=loop_skip_threshold,
                identity_path_gate=identity_path_gate,
            )

    def _prefill(
        self,
        tokens: mx.array | None,
        cache: MLXInferenceCache,
        *,
        inputs_embeds: mx.array | None = None,
        loop_gate: mx.array | None = None,
        loop_gate_fn=None,
        loop_skip_threshold: float = 0.0,
        identity_path_gate: bool = False,
    ) -> mx.array:
        if (tokens is None) == (inputs_embeds is None):
            raise ValueError("pass exactly one of tokens or inputs_embeds")
        if cache.position:
            raise ValueError("prefill requires an empty inference cache")
        if inputs_embeds is not None:
            if self.uses_engram:
                raise ValueError(
                    "Engram hashes token n-grams; disable it (use_engram=False) to drive this stack from inputs_embeds"
                )
            if inputs_embeds.ndim != 3 or inputs_embeds.shape[1] < 1:
                raise ValueError("prefill requires a non-empty rank-3 embedding array")
            batch_size = inputs_embeds.shape[0]
        else:
            if tokens.ndim != 2 or tokens.shape[1] < 1:
                raise ValueError("prefill requires a non-empty rank-2 token array")
            batch_size = tokens.shape[0]
        if (
            self.config.num_recurrent_layers
            and loop_skip_threshold > 0.0
            and cache.num_loops > 1
            and batch_size != 1
            and (loop_gate is not None or loop_gate_fn is not None)
        ):
            raise ValueError(
                f"hard loop skipping (loop_skip_threshold={loop_skip_threshold}) only supports batch_size=1, "
                f"got batch_size={batch_size}"
            )
        if inputs_embeds is not None:
            x = self.subln(inputs_embeds)
            tokens = mx.zeros((batch_size, inputs_embeds.shape[1]), dtype=mx.int32)
        else:
            x = self.subln(self.embedding(tokens))
        prelude_end = self.config.num_prelude_layers
        recurrent_end = prelude_end + self.config.num_recurrent_layers
        cache_index = 0
        n_pre = prelude_end
        empty_hist = mx.zeros((tokens.shape[0], 0), dtype=mx.int32)
        x = self._run_decode_stack(
            self.blocks[:prelude_end],
            x,
            tokens,
            empty_hist,
            cache.layers[cache_index : cache_index + n_pre],
            [True] * n_pre,
            "prefill",
        )
        cache_index += n_pre
        if self.config.num_recurrent_layers:
            streams = self.loop_hc.expand(x)
            n_rec = recurrent_end - prelude_end
            use_hard_skip = False
            active_indices: list[int] | None = None
            gate_table = None
            for loop_index in range(cache.num_loops):
                if loop_index == 1:
                    use_hard_skip = (
                        loop_skip_threshold > 0.0
                        and loop_gate is not None
                        and cache.num_loops > 1
                        and streams.shape[0] == 1
                    )
                    if use_hard_skip:
                        active_indices = list(range(streams.shape[1]))
                        mx.eval(loop_gate)
                        gate_table = loop_gate[0].tolist()
                if use_hard_skip and loop_index > 0:
                    assert active_indices is not None and gate_table is not None
                    active_indices = [
                        i for i in active_indices if float(gate_table[i][loop_index]) >= loop_skip_threshold
                    ]
                    if not active_indices:
                        # No prompt chunks entered this loop: skip FLOPs and leave its cache cleanly empty.
                        cache_index += n_rec
                        continue
                    if len(active_indices) < streams.shape[1]:
                        idx_arr = mx.array(active_indices, dtype=mx.int32)
                        sub_streams = mx.take(streams, idx_arr, axis=1)
                        sub_tokens = mx.zeros((1, len(active_indices)), dtype=mx.int32)
                        sub_x, post, residual = self.loop_hc.project_in(sub_streams)
                        pw_tok = _path_pointwise_mode.set(True) if identity_path_gate else None
                        tg_tok = (
                            _path_token_gate.set(mx.take(loop_gate[:, :, loop_index], idx_arr, axis=1))
                            if identity_path_gate
                            else None
                        )
                        try:
                            sub_x = self._run_decode_stack(
                                self.blocks[prelude_end:recurrent_end],
                                sub_x,
                                sub_tokens,
                                empty_hist,
                                cache.layers[cache_index : cache_index + n_rec],
                                [loop_index == cache.num_loops - 1] * n_rec,
                                "prefill",
                            )
                        finally:
                            if pw_tok is not None:
                                _path_pointwise_mode.reset(pw_tok)
                            if tg_tok is not None:
                                _path_token_gate.reset(tg_tok)
                        cache_index += n_rec
                        embedding_index = min(loop_index, 63)
                        sub_out = sub_x + self.loop_hc.loop_embed.weight[embedding_index].astype(sub_x.dtype)
                        sub_next = self.loop_hc.write_back(sub_streams, sub_out, post, residual)
                        sub_g = mx.take(
                            loop_gate[:, :, loop_index : loop_index + 1, None], idx_arr, axis=1
                        ).astype(sub_streams.dtype)
                        sub_updated = sub_streams + sub_g * (sub_next - sub_streams)
                        streams = streams.at[:, idx_arr, :, :].add(sub_updated - sub_streams)
                        continue

                x, post, residual = self.loop_hc.project_in(streams)
                use_id_gate = identity_path_gate and loop_index > 0 and loop_gate is not None
                pw_tok = _path_pointwise_mode.set(True) if use_id_gate else None
                tg_tok = _path_token_gate.set(loop_gate[:, :, loop_index]) if use_id_gate else None
                try:
                    x = self._run_decode_stack(
                        self.blocks[prelude_end:recurrent_end],
                        x,
                        tokens,
                        empty_hist,
                        cache.layers[cache_index : cache_index + n_rec],
                        [loop_index == cache.num_loops - 1] * n_rec,
                        "prefill",
                    )
                finally:
                    if pw_tok is not None:
                        _path_pointwise_mode.reset(pw_tok)
                    if tg_tok is not None:
                        _path_token_gate.reset(tg_tok)
                cache_index += n_rec
                embedding_index = min(loop_index, 63)
                output = x + self.loop_hc.loop_embed.weight[embedding_index].astype(x.dtype)
                next_streams = self.loop_hc.write_back(streams, output, post, residual)
                if loop_gate is not None and (loop_index > 0 or loop_gate_fn is None):
                    g = loop_gate[:, :, loop_index : loop_index + 1, None].astype(streams.dtype)
                    streams = streams + g * (next_streams - streams)
                else:
                    streams = next_streams
                if loop_index == 0 and loop_gate_fn is not None:
                    gate_res = loop_gate_fn(self.loop_hc.fold(streams))
                    loop_gate = gate_res[0] if isinstance(gate_res, tuple) else gate_res
            x = self.loop_hc.fold(streams)
        n_coda = len(self.blocks) - recurrent_end
        x = self._run_decode_stack(
            self.blocks[recurrent_end:],
            x,
            tokens,
            empty_hist,
            cache.layers[cache_index : cache_index + n_coda],
            [True] * n_coda,
            "prefill",
        )
        cache.token_history = tokens[:, -(self.config.engram_max_ngram_size - 1) :]
        cache.position = tokens.shape[1]
        return self.norm(x)

    def rfmoe_aux_losses(
        self,
        s: float,
        alpha: float,
        *,
        layer_range: tuple[int, int] | None = None,
        average: bool = False,
    ):
        density = mx.array(0.0)
        locality = mx.array(0.0)
        diversity = mx.array(0.0)
        hard_densities = []
        blocks = self.blocks[layer_range[0] : layer_range[1]] if layer_range is not None else self.blocks
        for block in blocks:
            if block.moe is not None:
                layer_density, layer_locality, layer_diversity = block.moe.aux_losses(s, alpha)
                density = density + layer_density
                locality = locality + layer_locality
                diversity = diversity + layer_diversity
                hard_densities.append(block.moe.last_density)
        if average and hard_densities:
            inv_n = 1.0 / float(len(hard_densities))
            density = density * inv_n
            locality = locality * inv_n
            diversity = diversity * inv_n
        hard = mx.mean(mx.stack(hard_densities)) if hard_densities else mx.array(0.0)
        return density, locality, diversity, hard

    def ensure_rfmoe_fp32_state(self) -> None:
        """Keep RFMoE expert threshold biases and usage EMAs in float32."""
        updated: list[mx.array] = []
        for block in self.blocks:
            moe = block.moe
            if moe is None:
                continue
            if moe.usage_ema.dtype != mx.float32:
                moe.usage_ema = moe.usage_ema.astype(mx.float32)
                updated.append(moe.usage_ema)
            if moe.bank.bias.dtype != mx.float32:
                moe.bank.bias = moe.bank.bias.astype(mx.float32)
                updated.append(moe.bank.bias)
            for expert in moe.cold_experts:
                if expert.bias.dtype != mx.float32:
                    expert.bias = expert.bias.astype(mx.float32)
                    updated.append(expert.bias)
        if updated:
            mx.eval(*updated)

    def commit_rfmoe_ema(self, fire_rates: list[mx.array]) -> None:
        """Apply one EMA update per optimizer step using microbatch-averaged firing rates."""
        moes = [blk.moe for blk in self.blocks if blk.moe is not None]
        if len(fire_rates) != len(moes):
            raise ValueError(f"expected {len(moes)} RFMoE fire_rates, got {len(fire_rates)}")
        updated: list[mx.array] = []
        for moe, rate in zip(moes, fire_rates):
            moe.usage_ema = 0.99 * moe.usage_ema.astype(mx.float32) + 0.01 * mx.stop_gradient(
                rate.astype(mx.float32)
            )
            updated.append(moe.usage_ema)
        if updated:
            mx.eval(*updated)

    @staticmethod
    def _rfmoe_staircase_target_rates(
        num_experts: int,
        density_target: float,
        *,
        use_zipf: bool,
        s: float,
        alpha: float,
        max_rate: float = 0.95,
    ) -> np.ndarray:
        """Sorted descending per-rank target firing rates averaging ``density_target``."""
        if not (0.0 < float(max_rate) <= 1.0):
            raise ValueError(f"max_rate must be in (0, 1], got {max_rate}")
        if not math.isfinite(float(s)) or float(s) < 0.0:
            raise ValueError(f"Zipf exponent s must be finite and >= 0, got {s}")
        if not math.isfinite(float(alpha)) or not (0.0 <= float(alpha) <= 1.0):
            raise ValueError(f"uniform floor alpha must be in [0, 1], got {alpha}")
        d = float(np.clip(density_target, 1e-4, max_rate))
        if not use_zipf or s <= 0.0:
            return np.full((num_experts,), d, dtype=np.float32)
        ranks = np.arange(1, num_experts + 1, dtype=np.float64)
        weights = ranks ** (-float(s))
        pi = (1.0 - float(alpha)) * weights / np.sum(weights) + float(alpha) / num_experts
        budget = d * num_experts
        rates = np.zeros(num_experts, dtype=np.float64)
        free = np.ones(num_experts, dtype=bool)
        for _ in range(num_experts):
            rem_pi = pi[free]
            rem_sum = float(np.sum(rem_pi))
            if rem_sum <= 1e-12:
                n_free = int(np.sum(free))
                if n_free > 0 and budget > 0.0:
                    rates[free] = min(budget / n_free, float(max_rate))
                break
            alloc = budget * (rem_pi / rem_sum)
            over = alloc > max_rate
            if not np.any(over):
                rates[free] = alloc
                break
            free_idx = np.flatnonzero(free)
            capped = free_idx[over]
            rates[capped] = max_rate
            budget -= max_rate * len(capped)
            free[capped] = False
        return rates.astype(np.float32)

    def update_rfmoe_biases(
        self,
        *,
        density_target: float = 0.25,
        bias_lr: float = 0.05,
        use_zipf: bool = False,
        s: float = 1.0,
        alpha: float = 0.1,
        fire_rates: list[mx.array] | None = None,
        usages: list[mx.array] | None = None,
        score_means: list[mx.array] | None = None,
    ) -> None:
        """Aux-loss-free symmetric per-expert bias controller (DeepSeek-V3 style).

        Nudges each expert's float32 threshold ``bias`` proportionally to
        ``(fire_rate - target_rate) * score_mean``, automatically lowering bias
        on dead experts (``fire_rate == 0``) so permanent ReLU collapse cannot occur.
        """
        updated: list[mx.array] = []
        moes = [block.moe for block in self.blocks if block.moe is not None]
        for moe_idx, moe in enumerate(moes):
            n_exp = moe.num_experts
            rates_by_rank = self._rfmoe_staircase_target_rates(
                n_exp, density_target, use_zipf=use_zipf, s=s, alpha=alpha
            )
            fire_arr = moe.last_fire_rate if fire_rates is None else fire_rates[moe_idx]
            usage_arr = moe.last_usage if usages is None else usages[moe_idx]
            score_arr = moe.last_score_mean if score_means is None else score_means[moe_idx]
            fire = np.asarray(fire_arr.astype(mx.float32))
            ema = np.asarray(moe.usage_ema.astype(mx.float32))
            usage = np.asarray(usage_arr.astype(mx.float32))
            score_scale = max(float(score_arr.astype(mx.float32).item()), 0.1)
            order = np.argsort(-(ema + 1e-4 * usage))
            target_per_expert = np.empty(n_exp, dtype=np.float32)
            target_per_expert[order] = rates_by_rank
            step_deltas = float(bias_lr) * score_scale * (fire - target_per_expert)
            b_cur = np.asarray(moe.all_biases_f32())
            b_new = np.clip(b_cur + step_deltas, -2.0, 20.0).astype(np.float32)
            moe.set_all_biases(b_new)
            updated.append(moe.bank.bias)
            for expert in moe.cold_experts:
                updated.append(expert.bias)
        if updated:
            mx.eval(*updated)

    def add_rfmoe_experts(
        self,
        *,
        count: int = 1,
        bias: float = 1e-6,
        freeze_existing: bool = True,
    ) -> list[MLXRFMoEExpert]:
        """Append ``count`` experts to every RFMoE layer on this backbone."""
        if count < 1:
            raise ValueError(f"count must be >= 1, got {count}")
        moes = [block.moe for block in self.blocks if block.moe is not None]
        if not moes:
            return []
        if freeze_existing:
            self.freeze(recurse=True)
        added: list[MLXRFMoEExpert] = []
        for moe in moes:
            for _ in range(count):
                exp = moe.add_expert(bias=bias)
                if freeze_existing:
                    exp.unfreeze(recurse=True)
                added.append(exp)
        object.__setattr__(self.config, "rfmoe_num_experts", moes[0].num_experts)
        from mlx.utils import tree_flatten

        mx.eval(*[p for exp in added for _, p in tree_flatten(exp.parameters())])
        return added

    def logits_from(self, hidden: mx.array) -> mx.array:
        """Unembed. The one place that knows whether the head is tied."""
        if self.lm_head is None:
            return hidden @ self.embedding.weight.T
        return self.lm_head(hidden)

    def mtp_logits(self, hidden: mx.array) -> list[mx.array]:
        return [self.logits_from(transform(hidden)) for transform in self.mtp_transforms]

    def selected_mtp_logits(self, hidden: mx.array, index: mx.array) -> mx.array:
        norm_weight = self.mtp_transforms[0].layers[0].weight
        linear_weight = self.mtp_transforms[0].layers[1].weight
        if self.config.norm_type == "dyt":
            norm_alpha = self.mtp_transforms[0].layers[0].alpha
            norm_bias = self.mtp_transforms[0].layers[0].bias
        for head_index, transform in enumerate(self.mtp_transforms[1:], start=1):
            selected = index == head_index
            norm_weight = mx.where(selected, transform.layers[0].weight, norm_weight)
            linear_weight = mx.where(selected, transform.layers[1].weight, linear_weight)
            if self.config.norm_type == "dyt":
                norm_alpha = mx.where(selected, transform.layers[0].alpha, norm_alpha)
                norm_bias = mx.where(selected, transform.layers[0].bias, norm_bias)
        if self.config.norm_type == "dyt":
            transformed = mx.tanh(norm_alpha * hidden) * norm_weight + norm_bias
        else:
            transformed = mx.fast.rms_norm(hidden, norm_weight, self.config.rms_norm_eps)
        return self.logits_from(transformed @ linear_weight.T)

    def draft_logits(self, hidden: mx.array) -> mx.array:
        last = hidden[:, -1:]
        transformed = mx.concatenate([transform(last) for transform in self.mtp_transforms], axis=1)
        return self.logits_from(transformed)

    @property
    def _kimi_mode(self) -> bool:
        return self.config.attn_res_mode == "kimi"

    def _new_attn_stream(self, seed: mx.array, *, use_fused_decode: bool | None = None) -> MLXAttnResStream:
        fused = (not self.training) if use_fused_decode is None else use_fused_decode
        for block in self.blocks:
            if block.attn_res_mix is not None and block.mlp_res_mix is not None:
                return MLXAttnResStream.start(
                    seed,
                    group_size=int(self.config.attn_res_group_size),
                    attn_mix=block.attn_res_mix,
                    mlp_mix=block.mlp_res_mix,
                    use_fused_decode=fused,
                )
        raise RuntimeError("kimi AttnRes requires hybrid blocks with depth mixes")

    def _run_block_stack(
        self,
        blocks: list[MLXHybridBlock],
        seed: mx.array,
        tokens: mx.array,
        segment_ids: mx.array | None,
        update_memory: bool,
        checkpoint: bool | str,
        cond: mx.array | None = None,
        *,
        persist_memory: bool = False,
    ) -> mx.array:
        """Run a stack of blocks; Kimi mode uses a fresh AttnRes stream from seed."""
        if not blocks:
            return seed
        if not self._kimi_mode:
            x = seed
            for idx, block in enumerate(blocks):
                blk_ckpt = (idx % 2 == 0) if checkpoint == "every2" else checkpoint
                x = block(x, tokens, segment_ids, update_memory, blk_ckpt, cond, persist_memory=persist_memory)
            return x
        stream = self._new_attn_stream(seed)
        for idx, block in enumerate(blocks):
            blk_ckpt = (idx % 2 == 0) if checkpoint == "every2" else checkpoint
            stream = block(stream, tokens, segment_ids, update_memory, blk_ckpt, cond, persist_memory=persist_memory)
        return stream.hidden()

    def _run_decode_stack(
        self,
        blocks: list[MLXHybridBlock],
        seed: mx.array,
        tokens: mx.array,
        token_history: mx.array,
        caches: list,
        update_flags: list[bool],
        mode: str,
        cond: mx.array | None = None,
    ) -> mx.array:
        if not blocks:
            return seed
        # ``cond`` is one array for every block, or one entry per block (fold_ada).
        conds = cond if isinstance(cond, list) else [cond] * len(blocks)
        if not self._kimi_mode:
            x = seed
            for block, cache, upd, cond in zip(blocks, caches, update_flags, conds):
                if mode == "incremental":
                    x = block.incremental(x, tokens, token_history, cache, upd, cond)
                elif mode == "extend":
                    x = block.extend(x, tokens, token_history, cache, upd, cond)
                else:
                    x = block.prefill(x, tokens, cache, upd, cond)
            return x
        stream = self._new_attn_stream(seed)
        for block, cache, upd, cond in zip(blocks, caches, update_flags, conds):
            stream = block.step_kimi_stream(stream, tokens, token_history, cache, upd, mode, cond)
        return stream.hidden()

    def hidden_states(
        self,
        tokens: mx.array | None = None,
        segment_ids: mx.array | None = None,
        num_loops: int | None = None,
        reset_memory: bool = True,
        checkpoint_activations: bool | str = False,
        *,
        inputs_embeds: mx.array | None = None,
        apply_input_norm: bool = True,
        cond: mx.array | None = None,
        loop_gate: mx.array | None = None,
        loop_gate_fn=None,
        identity_path_gate: bool = False,
        mod_loop_capacity: float | None = None,
        mod_loop_threshold: float = 0.5,
        mod_static_capacity: bool = True,
        mod_capacity_align: int = 8,
        mod_valid_mask: mx.array | None = None,
        mod_single_doc: bool = False,
        mod_soft_gate: mx.array | None = None,
        mod_aux_out: dict[str, mx.array] | None = None,
        flatten_loops: bool = False,
        layer_start: int | None = None,
        layer_end: int | None = None,
    ) -> mx.array:
        """Run the block stack, from token ids or from embeddings already computed.

        ``inputs_embeds`` lets this stack serve as H-Net / BitLoom's inner main
        transformer, which operates on dynamically chunked latents rather than
        a token sequence.
        Nothing in the stack needs discrete ids except Engram, whose n-gram
        hashing is defined over a vocabulary -- everything else (PaTH, Infini,
        RFMoE) reads hidden states only. So ``tokens`` stays required
        exactly when Engram is active and is otherwise optional.

        Noisy dblock embeds skip SubLN (``apply_input_norm=False``): it would rescale σ.
        """
        if (tokens is None) == (inputs_embeds is None):
            raise ValueError("pass exactly one of tokens or inputs_embeds")
        if inputs_embeds is not None and self.uses_engram:
            raise ValueError(
                "Engram hashes token n-grams and cannot run on embeddings alone; "
                "disable it (use_engram=False) to drive this stack from inputs_embeds"
            )
        loops = 1 if flatten_loops else (self.config.num_loops if num_loops is None else num_loops)
        if loops < 1:
            raise ValueError("num_loops must be positive")
        checkpoint_scope = "all" if checkpoint_activations is True else checkpoint_activations or "none"
        _valid_ckpt_scopes = (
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
        )
        if checkpoint_scope not in _valid_ckpt_scopes:
            raise ValueError(
                f"checkpoint_activations must be one of {_valid_ckpt_scopes}, got {checkpoint_scope!r}"
            )
        outer_ckpt: bool | str = (
            False
            if checkpoint_scope in ("none", "recurrent", "recurrent_attn", "recurrent_moe", "recurrent_every2")
            else (True if checkpoint_scope == "all" else checkpoint_scope)
        )
        rec_ckpt: bool | str = {
            "none": False,
            "all": True,
            "recurrent": True,
            "attn": "attn",
            "moe": "moe",
            "mlp": "mlp",
            "every2": "every2",
            "recurrent_attn": "attn",
            "recurrent_moe": "moe",
            "recurrent_every2": "every2",
        }[checkpoint_scope]

        if (
            mod_loop_capacity is not None
            and segment_ids is not None
            and not mod_single_doc
        ):
            raise ValueError(
                "mod_loop_capacity does not yet support multi-document packed segment_ids; "
                "use single-document rows (pass mod_valid_mask for trailing padding) or mod_loop_capacity=None"
            )
        batch_size = tokens.shape[0] if tokens is not None else inputs_embeds.shape[0]
        persist_memory = not reset_memory
        if reset_memory:
            self.reset_memory(batch_size)
        if inputs_embeds is not None:
            x = self.subln(inputs_embeds) if apply_input_norm else inputs_embeds
        else:
            x = self.subln(self.embedding(tokens))
        if flatten_loops or layer_start is not None or layer_end is not None:
            start = 0 if layer_start is None else int(layer_start)
            end = len(self.blocks) if layer_end is None else int(layer_end)
            if start < 0 or end > len(self.blocks) or start >= end:
                raise ValueError("layer_start:layer_end must be a non-empty unique-layer slice")
            x = self._run_block_stack(
                self.blocks[start:end],
                x,
                tokens,
                segment_ids,
                True,
                rec_ckpt,
                cond,
                persist_memory=persist_memory,
            )
            return self.norm(x)
        prelude_end = self.config.num_prelude_layers
        recurrent_end = prelude_end + self.config.num_recurrent_layers
        # Trailing static-capacity pad segments make full-row `row_single_doc`
        # top-k eligibility depend on future chunk counts, so disable top-k across
        # the whole padded/MoD forward (prelude, all loops, and coda).
        disable_topk_all = mod_loop_capacity is not None or (mod_single_doc and segment_ids is not None)
        outer_tk_tok = _path_disable_topk.set(True) if disable_topk_all else None
        accum_rfmoe = bool(self.training and self.config.use_rfmoe)
        rfmoe_stats: dict[int, list] | None = {} if accum_rfmoe else None
        rfmoe_acc_tok = _rfmoe_loop_stats.set(rfmoe_stats) if accum_rfmoe else None
        rfmoe_mask_tok = _rfmoe_valid_mask.set(mod_valid_mask) if accum_rfmoe else None
        try:
            # Prelude: one AttnRes segment (or sandwich stack).
            x = self._run_block_stack(
                self.blocks[:prelude_end],
                x,
                tokens,
                segment_ids,
                True,
                outer_ckpt,
                cond,
                persist_memory=persist_memory,
            )
            if self.config.num_recurrent_layers:
                streams = self.loop_hc.expand(x)
                cache_token = _effective_weight_cache.set({}) if self.reuse_recurrent_weights and loops > 1 else None
                quantized_token = _recurrent_quantized_matmul.set(self.recurrent_quantized_matmul)
                prev_active: mx.array | None = None
                prev_requested: mx.array | None = None
                soft_gate: mx.array | None = mod_soft_gate
                mod_ratio_terms: list[mx.array] = []
                mod_overflow_terms: list[mx.array] = []
                mod_active_terms: list[mx.array] = []
                mod_effective_masks: list[mx.array] = []
                try:
                    for loop_index in range(loops):
                        if (
                            loop_index > 0
                            and mod_loop_capacity is not None
                            and loop_gate is not None
                        ):
                            batch_n, seq_m = streams.shape[0], streams.shape[1]
                            valid_mask = (
                                mod_valid_mask.astype(mx.bool_)
                                if mod_valid_mask is not None
                                else mx.ones((batch_n, seq_m), dtype=mx.bool_)
                            )
                            g_r = loop_gate[:, :, loop_index].astype(mx.float32)
                            s_r = (
                                soft_gate[:, :, loop_index].astype(mx.float32)
                                if soft_gate is not None
                                else g_r
                            )
                            if prev_active is None:
                                prev_active = valid_mask
                            if prev_requested is None:
                                prev_requested = valid_mask
                            # Execution nesting: only chunks that actually executed loop r-1
                            # remain eligible for loop r (overflowed chunks cannot re-enter).
                            eligible_r = mx.stop_gradient(prev_active & (g_r >= mod_loop_threshold))
                            # Demand for load-balancing ratio loss tracks unconstrained routing demand.
                            demand_r = mx.stop_gradient(prev_requested & (g_r >= mod_loop_threshold))
                            prev_requested = demand_r

                            raw_target = float(mod_loop_capacity) ** loop_index
                            valid_f = valid_mask.astype(mx.float32)
                            denom = mx.maximum(mx.sum(valid_f), mx.array(1.0, dtype=mx.float32))
                            f_r = mx.stop_gradient(mx.sum(demand_r.astype(mx.float32) * valid_f) / denom)
                            mod_active_terms.append(f_r)
                            if raw_target >= 1.0:
                                # Endpoint capacity=1.0: never truncate chunks and skip singular ratio loss.
                                mod_ratio_terms.append(mx.array(0.0, dtype=mx.float32))
                            else:
                                target_c = min(max(raw_target, 1e-3), 1.0 - 1e-3)
                                g_mean_r = mx.sum(s_r * valid_f) / denom
                                inv_c = 1.0 / target_c
                                ratio_r = (inv_c / max(inv_c - 1.0, 1e-6)) * (
                                    (inv_c - 1.0) * f_r * g_mean_r + (1.0 - f_r) * (1.0 - g_mean_r)
                                )
                                mod_ratio_terms.append(ratio_r)

                            if mod_static_capacity:
                                if raw_target >= 1.0:
                                    cap = seq_m
                                else:
                                    raw_cap = max(1, math.ceil(seq_m * raw_target))
                                    align = max(1, int(mod_capacity_align))
                                    cap = min(seq_m, ((raw_cap + align - 1) // align) * align)
                            else:
                                max_c = int(mx.max(mx.sum(eligible_r.astype(mx.int32), axis=1)).item())
                                if max_c == 0:
                                    prev_active = eligible_r
                                    mod_overflow_terms.append(mx.array(0.0, dtype=mx.float32))
                                    mod_effective_masks.append(eligible_r)
                                    continue
                                if batch_n > 1:
                                    align = max(1, int(mod_capacity_align))
                                    cap = min(seq_m, ((max_c + align - 1) // align) * align)
                                else:
                                    cap = max_c

                            elig_i32 = eligible_r.astype(mx.int32)
                            raw_pos = (elig_i32 if seq_m <= 1 else mx.cumsum(elig_i32, axis=1)) - 1
                            effective_a = mx.stop_gradient(eligible_r & (raw_pos < cap))
                            prev_active = effective_a
                            mod_effective_masks.append(effective_a)

                            req_counts = mx.sum(eligible_r.astype(mx.int32), axis=1)
                            eff_counts = mx.sum(effective_a.astype(mx.int32), axis=1)
                            dropped = mx.sum((req_counts - eff_counts).astype(mx.float32))
                            req_tot = mx.maximum(
                                mx.sum(req_counts.astype(mx.float32)), mx.array(1.0, dtype=mx.float32)
                            )
                            mod_overflow_terms.append(mx.stop_gradient(dropped / req_tot))

                            positions = mx.arange(seq_m, dtype=mx.int32)[None, :]
                            slots = mx.where(effective_a, raw_pos, cap)
                            row_idx = mx.arange(batch_n, dtype=mx.int32)[:, None]
                            table = mx.zeros((batch_n, cap + 1), dtype=mx.int32)
                            order = mx.stop_gradient(
                                table.at[row_idx, slots].add(mx.where(effective_a, positions, 0))[:, :cap]
                            )
                            sub_mask = mx.arange(cap, dtype=mx.int32)[None, :] < eff_counts[:, None]
                            sub_streams = mx.take_along_axis(streams, order[:, :, None, None], axis=1)
                            sub_streams = mx.where(sub_mask[:, :, None, None], sub_streams, 0.0)
                            sub_g = mx.take_along_axis(g_r, order, axis=1)
                            sub_g = mx.where(sub_mask, sub_g, 0.0)
                            if segment_ids is not None:
                                g_seg = mx.take_along_axis(segment_ids, order, axis=1)
                                sub_seg = mx.where(sub_mask, g_seg, mx.array(-1, dtype=segment_ids.dtype))
                            else:
                                sub_seg = mx.where(
                                    sub_mask,
                                    mx.zeros((batch_n, cap), dtype=mx.int32),
                                    mx.full((batch_n, cap), -1, dtype=mx.int32),
                                )
                            sub_tokens = None if tokens is None else mx.take_along_axis(tokens, order, axis=1)

                            sub_x, post, residual = self.loop_hc.project_in(sub_streams)
                            pw_tok = _path_pointwise_mode.set(True) if identity_path_gate else None
                            tg_tok = _path_token_gate.set(sub_g) if identity_path_gate else None
                            sub_rf_tok = _rfmoe_valid_mask.set(sub_mask) if accum_rfmoe else None
                            try:
                                sub_x = self._run_block_stack(
                                    self.blocks[prelude_end:recurrent_end],
                                    sub_x,
                                    sub_tokens,
                                    sub_seg,
                                    loop_index == loops - 1,
                                    rec_ckpt,
                                    cond,
                                    persist_memory=persist_memory,
                                )
                            finally:
                                if sub_rf_tok is not None:
                                    _rfmoe_valid_mask.reset(sub_rf_tok)
                                if pw_tok is not None:
                                    _path_pointwise_mode.reset(pw_tok)
                                if tg_tok is not None:
                                    _path_token_gate.reset(tg_tok)
                            embedding_index = min(loop_index, 63)
                            sub_out = sub_x + self.loop_hc.loop_embed.weight[embedding_index].astype(sub_x.dtype)
                            sub_next = self.loop_hc.write_back(sub_streams, sub_out, post, residual)
                            sub_delta = sub_g[:, :, None, None].astype(sub_streams.dtype) * (sub_next - sub_streams)
                            sub_delta = mx.where(sub_mask[:, :, None, None], sub_delta, 0.0)
                            safe_pos = mx.stop_gradient(mx.clip(raw_pos, 0, cap - 1))
                            unpacked_delta = mx.take_along_axis(sub_delta, safe_pos[:, :, None, None], axis=1)
                            streams = mx.where(effective_a[:, :, None, None], streams + unpacked_delta, streams)
                            continue

                        # Reset AttnRes history each Hyperloop iteration (HC owns cross-loop mix).
                        x, post, residual = self.loop_hc.project_in(streams)
                        use_id_gate = identity_path_gate and loop_index > 0 and loop_gate is not None
                        pw_tok = _path_pointwise_mode.set(True) if use_id_gate else None
                        tg_tok = _path_token_gate.set(loop_gate[:, :, loop_index]) if use_id_gate else None
                        try:
                            x = self._run_block_stack(
                                self.blocks[prelude_end:recurrent_end],
                                x,
                                tokens,
                                segment_ids,
                                loop_index == loops - 1,
                                rec_ckpt,
                                cond,
                                persist_memory=persist_memory,
                            )
                        finally:
                            if pw_tok is not None:
                                _path_pointwise_mode.reset(pw_tok)
                            if tg_tok is not None:
                                _path_token_gate.reset(tg_tok)
                        embedding_index = min(loop_index, 63)
                        output = x + self.loop_hc.loop_embed.weight[embedding_index].astype(x.dtype)
                        next_streams = self.loop_hc.write_back(streams, output, post, residual)
                        if loop_gate is not None and (loop_index > 0 or loop_gate_fn is None):
                            g = loop_gate[:, :, loop_index : loop_index + 1, None].astype(streams.dtype)
                            streams = streams + g * (next_streams - streams)
                        else:
                            streams = next_streams
                        if loop_index == 0 and loop_gate_fn is not None:
                            gate_res = loop_gate_fn(self.loop_hc.fold(streams))
                            if isinstance(gate_res, tuple):
                                loop_gate, soft_gate = gate_res
                            else:
                                loop_gate = gate_res
                finally:
                    if cache_token is not None:
                        _effective_weight_cache.reset(cache_token)
                    _recurrent_quantized_matmul.reset(quantized_token)
                if mod_aux_out is not None and mod_ratio_terms:
                    mod_aux_out["ratio_loss"] = sum(mod_ratio_terms) / float(len(mod_ratio_terms))
                    mod_aux_out["overflow_fraction"] = sum(mod_overflow_terms) / float(len(mod_overflow_terms))
                    mod_aux_out["active_fraction"] = sum(mod_active_terms) / float(len(mod_active_terms))
                    mod_aux_out["effective_masks"] = mod_effective_masks
                x = self.loop_hc.fold(streams)
            # Coda: fresh AttnRes segment after HC fold.
            x = self._run_block_stack(
                self.blocks[recurrent_end:],
                x,
                tokens,
                segment_ids,
                True,
                outer_ckpt,
                cond,
                persist_memory=persist_memory,
            )
            out = self.norm(x)
            if rfmoe_stats is not None:
                for blk in self.blocks:
                    if blk.moe is not None:
                        entries = rfmoe_stats.get(id(blk.moe))
                        if entries:
                            blk.moe._finalize_loop_stats(entries)
            return out
        finally:
            if rfmoe_mask_tok is not None:
                _rfmoe_valid_mask.reset(rfmoe_mask_tok)
            if rfmoe_acc_tok is not None:
                _rfmoe_loop_stats.reset(rfmoe_acc_tok)
            if outer_tk_tok is not None:
                _path_disable_topk.reset(outer_tk_tok)

    def _broadcast_sigma(self, sigma: mx.array, like: mx.array) -> mx.array:
        value = sigma.astype(like.dtype)
        while value.ndim < like.ndim:
            value = value[..., None]
        return value

    def dblock_c_in(self, sigma: mx.array) -> mx.array:
        data = mx.array(self.config.dblock_sigma_data, dtype=mx.float32)
        sigma_f = sigma.astype(mx.float32)
        return 1.0 / mx.sqrt(sigma_f * sigma_f + data * data)

    def _dblock_embed_scale(self) -> float:
        # Scale unit-L2 embeddings to per-coordinate RMS == sigma_data so EDM's
        # c_in(σ) = 1/sqrt(σ² + σ_data²) equalizes input variance across all σ and H.
        return float(self.config.dblock_sigma_data) * math.sqrt(self.config.hidden_size)

    def dblock_clean_embeddings(self, tokens: mx.array) -> mx.array:
        return _safe_normalize(self.embedding(tokens), axis=-1) * self._dblock_embed_scale()

    def _dblock_x(self, z: mx.array, sigma: mx.array, tokens: mx.array) -> mx.array:
        """Stack input: clean ``tokens`` plus ``noise_in(c_in · z)``, in the model dtype
        (training's z is the embedding dtype; a sampler may keep fp32 Euler state)."""
        if self.config.train_mode != "dblock" or self.sigma_embed is None:
            raise RuntimeError("dblock decode requires train_mode='dblock'")
        z = z.astype(self.embedding.weight.dtype)
        scale = self._broadcast_sigma(self.dblock_c_in(sigma), z)
        noisy = self.dblock_noise_in(scale.astype(z.dtype) * z)
        return self.subln(self.embedding(tokens)) + noisy.astype(z.dtype)

    def _dblock_inputs(self, z: mx.array, sigma: mx.array, tokens: mx.array) -> tuple[mx.array, mx.array]:
        inputs = self._dblock_x(z, sigma, tokens)
        return inputs, self.sigma_embed(sigma).astype(inputs.dtype)

    def new_dblock_cache(self, block_id: int, batch_size: int = 1) -> MLXInferenceCache:
        """Decode cache for one B>1 block slice (B=1 runs Hyperloop, not a flat slice)."""
        if self.config.dblock_blocks == 1:
            raise ValueError("cached dblock decode requires dblock_blocks > 1")
        start, end = self.config.dblock_layer_ranges()[block_id]
        return MLXInferenceCache(
            layers=[block.new_inference_cache(batch_size) for block in self.blocks[start:end]],
            token_history=mx.zeros((batch_size, 0), dtype=mx.int32),
            num_loops=1,
            weight_cache={},
        )

    def dblock_decode_cond(self, sigma: mx.array, block_id: int) -> list:
        """Per-layer AdaRMS of one block slice at a fixed σ, folded for decode."""
        start, end = self.config.dblock_layer_ranges()[block_id]
        cond = self.sigma_embed(sigma)
        return [block.fold_ada(cond) for block in self.blocks[start:end]]

    def dblock_decode(
        self,
        z: mx.array,
        sigma: mx.array,
        tokens: mx.array,
        cache: MLXInferenceCache,
        *,
        block_id: int,
        cond: list | None = None,
    ) -> mx.array:
        """``dblock_forward_from_z`` for new positions only, advancing ``cache``.

        Equals the full-prefix forward over every position the cache has seen
        (same z per position) for this block slice; ``cache`` from ``new_dblock_cache``.
        ``cond``: ``dblock_decode_cond(sigma, block_id)``, reused across calls at this σ.
        """
        start, end = self.config.dblock_layer_ranges()[block_id]
        inputs, raw_cond = self._dblock_inputs(z, sigma, tokens)
        cond = raw_cond if cond is None else cond
        length = tokens.shape[1]
        mode = "prefill" if cache.position == 0 else "incremental" if length == 1 else "extend"
        with self._inference_weight_context(cache):
            x = self._run_decode_stack(
                self.blocks[start:end],
                inputs,
                tokens,
                cache.token_history,
                cache.layers,
                [True] * (end - start),
                mode,
                cond,
            )
        cache.position += length
        return self.norm(x)

    def dblock_commit_group(self, block_ids: list[int], conds: list[list]) -> list[dict] | None:
        """Stacked weights to commit one position to G block slices together: layer j
        of every slice shares one dispatch per kernel (``dblock_grouped_commit``).

        None unless every layer runs the fused single-token kernels: Kimi AttnRes,
        pinned packed weights, folded AdaRMS (``conds`` from ``dblock_decode_cond``).
        ponytail: stacks a second copy of the packed weights (~236 MB at 1B); slice
        the stack for the per-block queries too if memory matters.
        """
        ranges = [self.config.dblock_layer_ranges()[block_id] for block_id in block_ids]
        widths = {end - start for start, end in ranges}
        if not self._kimi_mode or len(set(block_ids)) != len(block_ids) or len(widths) != 1:
            return None
        first_attn = next((b.attn for b in self.blocks if b.attn is not None), None)
        if first_attn is None:
            return None
        chunk_width = min(first_attn.fixed_block_width or self.config.path_window_size,
                          self.config.path_window_size)

        def packed(layers: list[MLXHBitLinear]):
            pins = [layer._pinned_packed for layer in layers]
            if any(pin is None for pin in pins) or layers[0].input_dims > M1_PREP_MAX_DIM:
                return None
            return mx.stack([pin[0] for pin in pins]), mx.stack([pin[1] for pin in pins]), int(pins[0][2])

        group = []
        for j in range(widths.pop()):
            blocks = [self.blocks[start + j] for start, _ in ranges]
            folded = [cond[j] for cond in conds]
            attns = [block.attn for block in blocks]
            if not all(
                isinstance(f, FoldedAda)
                and b.engram is None
                and b.moe is None
                and not b.skip_attn
                and not b.skip_mlp
                and isinstance(b.attn_res_mix.norm, nn.RMSNorm)
                and isinstance(b.mlp_res_mix.norm, nn.RMSNorm)
                and getattr(b.attn, "_merged_projection", None) is not None
                and b.attn._can_fuse_decode(MLXPaTHInferenceCache(None, None, None), chunk_width)
                for b, f in zip(blocks, folded)
            ):
                return None
            linears = {
                "qkv_down": [a._merged_projection[2] for a in attns],
                **{name: packed([getattr(a, name) for a in attns]) for name in ("path_up", "out")},
                **{name: packed([getattr(b, name) for b in blocks]) for name in ("up", "mid", "down")},
            }
            linears["qkv_down"] = (
                mx.stack([m[0] for m in linears["qkv_down"]]),
                mx.stack([m[1] for m in linears["qkv_down"]]),
                int(linears["qkv_down"][0][2]),
            )
            if any(value is None for value in linears.values()):
                return None
            heads = [a._decode_head_weights() for a in attns]
            group.append(
                {
                    "attn": attns[0],  # config/helpers only; weights come from the stacks
                    "block": blocks[0],
                    "attn_mix": (
                        mx.stack([b.attn_res_mix.norm.weight for b in blocks]),
                        mx.stack([b.attn_res_mix.proj.weight.reshape(-1) for b in blocks]),
                    ),
                    "mlp_mix": (
                        mx.stack([b.mlp_res_mix.norm.weight for b in blocks]),
                        mx.stack([b.mlp_res_mix.proj.weight.reshape(-1) for b in blocks]),
                    ),
                    "attn_norm": (mx.stack([f.attn_weight for f in folded]), mx.stack([f.attn_shift for f in folded])),
                    "mlp_norm": (mx.stack([f.mlp_weight for f in folded]), mx.stack([f.mlp_shift for f in folded])),
                    "gate": mx.sigmoid(mx.stack([b.attn_gate for b in blocks])).reshape(-1, 1, 1),
                    "path": (
                        mx.stack([a.path_conv_weight for a in attns]),
                        mx.stack([h[0] for h in heads]),
                        mx.stack([h[1] for h in heads]),
                    ),
                    **linears,
                }
            )
        mx.eval(group)
        return group

    @staticmethod
    def dblock_stack_caches(caches: list[MLXInferenceCache]) -> list[MLXPaTHInferenceCache]:
        """Per-block dblock caches (same positions) → per-layer batch-stacked caches."""
        return [
            MLXPaTHInferenceCache.stack([cache.layers[j].attention for cache in caches])
            for j in range(len(caches[0].layers))
        ]

    @staticmethod
    def dblock_row_cache(caches: list[MLXPaTHInferenceCache], index: int, position: int) -> MLXInferenceCache:
        """Block ``index``'s decode cache as views of stacked caches (for queries)."""
        return MLXInferenceCache(
            layers=[MLXBlockInferenceCache(cache.row(index), None) for cache in caches],
            token_history=mx.zeros((1, 0), dtype=mx.int32),
            num_loops=1,
            weight_cache={},
            position=position,
        )

    def dblock_grouped_commit(
        self,
        z: mx.array,
        sigma: mx.array,
        tokens: mx.array,
        group: list[dict],
        caches: list[MLXPaTHInferenceCache],
    ) -> None:
        """Commit one position to G block slices at once, advancing ``caches``.

        ``z`` ``(G, 1, D)`` and ``sigma`` ``(G,)``: row g is block g's noisy target;
        ``tokens`` ``(1, 1)`` the shared clean context token; ``caches[j]`` holds layer
        j of every slice stacked on the batch axis (``MLXPaTHInferenceCache.stack``).
        Matches G ``dblock_decode`` calls; only the caches are produced.
        """
        groups, _, hidden = z.shape
        x = self._dblock_x(z, sigma, tokens)
        group_size = int(self.config.attn_res_group_size)
        completed, partial, in_block, stacked = [x], x, 0, None

        def mix(weights: tuple[mx.array, mx.array], eps: float) -> mx.array:
            nonlocal stacked
            if partial is not None:
                if stacked is None or stacked.shape[1] != len(completed):
                    stacked = mx.concatenate([c.reshape(groups, 1, hidden) for c in completed], axis=1)
                return depth_attn_mix_m1(stacked, partial, weights[0], weights[1], eps)
            if len(completed) > 1:
                prefix = mx.concatenate([c.reshape(groups, 1, hidden) for c in completed[:-1]], axis=1)
                return depth_attn_mix_m1(prefix, completed[-1], weights[0], weights[1], eps)
            if stacked is None or stacked.shape[1] != len(completed):
                stacked = mx.concatenate([c.reshape(groups, 1, hidden) for c in completed], axis=1)
            return depth_attn_mix_m1(stacked, completed[-1], weights[0], weights[1], eps)

        def norm(h: mx.array, weights: tuple[mx.array, mx.array], eps: float) -> mx.array:
            # Folded AdaRMS per group: rms_norm(h) * g(1+s) + t, fp32 then rounded once.
            y = mx.fast.rms_norm(h.astype(mx.float32), None, eps) * weights[0][:, None, :] + weights[1][:, None, :]
            return y.astype(h.dtype)

        def linear(h: mx.array, weights: tuple, layer: MLXHBitLinear, out_dim: int, **kwargs) -> mx.array:
            packed, scales, group_size_ = weights
            return ternary_fused_linear_m1(
                h, packed, scales, in_dim=layer.input_dims, out_dim=out_dim, group_size=group_size_,
                prepare=True, hadamard=layer.uses_hadamard, **kwargs,
            )

        for layer, cache in zip(group, caches):
            attn, block = layer["attn"], layer["block"]
            chunk_width = min(attn.fixed_block_width or self.config.path_window_size, self.config.path_window_size)
            h = mix(layer["attn_mix"], block.attn_res_mix.norm.eps)
            h = norm(h, layer["attn_norm"], block.attn_norm.eps)
            n_qkv = int(attn.qkv.weight.shape[0])
            y = linear(h, layer["qkv_down"], attn.qkv, int(layer["qkv_down"][0].shape[1]))
            qkv, path_low = y[..., :n_qkv], y[..., n_qkv:]
            projected = linear(path_low, layer["path_up"], attn.path_up, hidden)
            starting = cache.q is None or cache.open_len == 0
            history = cache.path_projected
            (
                local, cache.t_inverse, cache.q, cache.k, cache.v, cache.w, cache.beta, cache.log_forget,
                cache.path_projected,
            ) = path_decode_step_m1(
                qkv,
                projected,
                None if history is None or history.shape[1] == 0 else history,
                h,
                None if starting else (cache.q, cache.k, cache.v, cache.w, cache.beta, cache.log_forget),
                None if starting else cache.t_inverse,
                (cache.memory_m, cache.memory_z, cache.memory_initialized),
                layer["path"],
                heads=self.config.num_attention_heads,
                norm_eps=attn.q_norm.eps,
                chunk_width=chunk_width,
                favor=self.config.infini_feature_map == "favor",
            )
            cache.open_len = 1 if starting else cache.open_len + 1
            if cache.open_len == chunk_width:
                cache.memory_m, cache.memory_z, cache.memory_initialized = attn._next_memory(
                    cache.k, cache.v, mx.ones((groups,), dtype=mx.bool_),
                    cache.memory_m, cache.memory_z, cache.memory_initialized,
                )
                cache.clear_open_chunk()
            context = local.transpose(0, 2, 1, 3).reshape(groups, 1, hidden)
            delta = layer["gate"].astype(x.dtype) * linear(context, layer["out"], attn.out, hidden)
            partial = delta if partial is None else partial + delta
            h = mix(layer["mlp_mix"], block.mlp_res_mix.norm.eps)
            mlp_weight, mlp_shift = layer["mlp_norm"]
            a = linear(h, layer["up"], block.up, int(layer["up"][0].shape[1]), norm_weight=mlp_weight,
                       norm_eps=block.mlp_norm.eps, norm_bias=mlp_shift, epilogue="swiglu")
            a = linear(a, layer["mid"], block.mid, int(layer["mid"][0].shape[1]), epilogue="silu")
            delta = linear(a, layer["down"], block.down, hidden)
            partial = partial + delta
            in_block += 1
            if in_block == group_size:
                completed.append(partial)
                partial, in_block = None, 0

    def dblock_forward_from_z(
        self,
        z: mx.array,
        sigma: mx.array,
        tokens: mx.array,
        segment_ids: mx.array | None = None,
        *,
        block_id: int | None = None,
        checkpoint_activations: bool | str = False,
        reset_memory: bool = True,
        num_loops: int | None = None,
    ) -> mx.array:
        """Denoiser body ``D(z_i, σ | clean x_≤i)`` through one block (paper App. B/E.4).

        Position ``i`` carries clean context token ``tokens[i]`` plus noisy
        ``z[i]`` of the *next* token. Causal attention then sees clean tokens
        ``≤ i`` and never the clean target, which only appears at ``i + 1``.
        ponytail: additive single stream instead of the paper's 2T clean|noisy
        concat mask (PaTH/Infini have no such mask); past positions also carry
        their own noisy targets, so sampling re-noises the past at the same σ.
        """
        inputs, cond = self._dblock_inputs(z, sigma, tokens)
        loops = 1 if num_loops is None else int(num_loops)
        if loops < 1:
            raise ValueError("num_loops must be positive")
        # Engram is off in dblock; drive the stack from embeddings only.
        if self.config.dblock_blocks == 1 and block_id in (None, 0):
            return self.hidden_states(
                None,
                segment_ids,
                num_loops=loops,
                reset_memory=reset_memory,
                checkpoint_activations=checkpoint_activations,
                inputs_embeds=inputs,
                apply_input_norm=False,
                cond=cond,
            )
        if loops != 1:
            raise ValueError("looped dblock infer requires dblock_blocks=1")
        ranges = self.config.dblock_layer_ranges()
        index = 0 if block_id is None else int(block_id)
        start, end = ranges[index]
        return self.hidden_states(
            None,
            segment_ids,
            num_loops=1,
            reset_memory=reset_memory,
            checkpoint_activations=checkpoint_activations,
            inputs_embeds=inputs,
            apply_input_norm=False,
            cond=cond,
            flatten_loops=True,
            layer_start=start,
            layer_end=end,
        )

    def dblock_logits(
        self,
        tokens: mx.array,
        targets: mx.array,
        segment_ids: mx.array | None,
        sigma: mx.array,
        eps: mx.array,
        *,
        block_id: int | None = None,
        checkpoint_activations: bool | str = False,
    ) -> mx.array:
        """Logits for clean ``targets`` from ``targets + σ·eps``, given clean ``tokens``."""
        y = self.dblock_clean_embeddings(targets)
        z = y + self._broadcast_sigma(sigma, y) * eps.astype(y.dtype)
        hidden = self.dblock_forward_from_z(
            z,
            sigma,
            tokens,
            segment_ids,
            block_id=block_id,
            checkpoint_activations=checkpoint_activations,
        )
        return self.logits_from(hidden)

    def dblock_denoise_table(self) -> mx.array:
        """``Êᵀ`` (D, V): RMS-calibrated (σ_data) fp32 embedding rows, stored transposed (the
        1×V @ V×D GEMV runs ~1.6× faster on contiguous V rows). Build once per generation."""
        scaled = _safe_normalize(self.embedding.weight.astype(mx.float32), axis=-1) * self._dblock_embed_scale()
        return mx.contiguous(scaled.T)

    def dblock_denoised(self, logits: mx.array, table: mx.array | None = None) -> mx.array:
        """Euler ``D``: expected clean embedding ``softmax(logits) @ Ê`` (official sampler)."""
        probs = mx.softmax(logits.astype(mx.float32), axis=-1)
        return probs @ (self.dblock_denoise_table() if table is None else table).T

    def __call__(
        self,
        tokens: mx.array,
        segment_ids: mx.array | None = None,
        num_loops: int | None = None,
        return_mtp: bool = False,
        reset_memory: bool = True,
        checkpoint_activations: bool | str = False,
    ):
        hidden = self.hidden_states(
            tokens,
            segment_ids,
            num_loops,
            reset_memory,
            checkpoint_activations,
        )
        logits = self.logits_from(hidden)
        if return_mtp:
            return logits, self.mtp_logits(hidden)
        return logits
