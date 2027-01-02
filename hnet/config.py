"""Configuration for the ternary H-Net (Dynamic Chunking) stack.

Implements the multi-stage recursive H-Net architecture from:
  "Dynamic Chunking for End-to-End Hierarchical Sequence Modeling"
  (Hwang, Wang, Gu — arXiv:2507.07955, July 2025; ICLR 2026).

Vocabulary layout uses ``offset=4`` (256 raw bytes + BOE/BOS/EOS/BPE) matching
:class:`hnet.data.ByteCorpus` and raw byte pipelines.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class TernaryHNetConfig:
    """Configuration for a 1-stage or multi-stage ternary H-Net model.

    For an ``S``-stage H-Net (``S = len(target_ratios) >= 1``):
    - ``stage_dims`` has length ``S + 1``: ``(d_0, d_1, ..., d_S)`` where
      ``d_0`` is the byte-level width and ``d_S`` is the innermost main
      network width (with ``d_0 <= d_1 <= ... <= d_S``).
    - ``encoder_layers`` and ``decoder_layers`` each have length ``S``, giving
      the isotropic layer depth of stage ``s``'s encoder and decoder.
    - ``target_ratios`` has length ``S``, giving each stage's target
      downsampling factor ``N_s > 1`` for the auxiliary ratio loss.
    """

    # Byte vocabulary layout (offset=4 + 256 raw bytes, matching ByteCorpus).
    byte_vocab_size: int = 256
    offset: int = 4
    boe_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    bpe_id: int = 3
    pad_id: int = -1

    # Hierarchical stage dimensions: (d_stage_0, ..., d_main).
    stage_dims: tuple[int, ...] = (256, 512)
    encoder_layers: tuple[int, ...] = (4,)
    decoder_layers: tuple[int, ...] = (4,)
    target_ratios: tuple[float, ...] = (4.5,)

    # Isotropic encoder/decoder mixer type:
    # - "mamba3": SISO Mamba-3 (exponential-trapezoidal discretization + complex
    #   data-dependent RoPE on B/C + BC RMSNorm; fused Metal SSD & decode).
    # - "transformer": local-window ternary RoPE + SwiGLU transformer blocks.
    mixer: str = "mamba3"
    mamba_d_state: int = 32
    mamba_expand: int = 2
    mamba_head_dim: int = 64
    mamba_chunk_size: int = 64
    mamba_mimo_rank: int = 1

    # Stage attention settings (used when mixer == "transformer").
    stage_heads: tuple[int, ...] | None = None
    local_window: int | None = 128

    # Innermost main network (Global Transformer over compressed chunks).
    n_layers_main: int = 8
    n_heads_main: int = 8
    ffn_multiplier_main: float = 4.0
    ffn_multiplier_stage: float = 2.0

    dropout: float = 0.0
    rope_theta: float = 10000.0

    # Dynamic Chunking (DC) hyperparameters.
    ratio_loss_weight: float = 0.03
    # Static chunk capacity multiplier for mx.compile-friendly fixed-shape
    # chunking: M_max = min(L, align(ceil(L * capacity_factor / N), align_to)).
    # Set to None to use exact dynamic chunk counts (eager mode).
    # Optional ``stage_capacity_factors`` overrides per-stage multipliers so
    # multi-stage hierarchies avoid cubic ``factor^S`` padding blowup.
    capacity_factor: float | None = 1.5
    stage_capacity_factors: tuple[float, ...] | None = None
    capacity_align: int = 16
    router_eps: float = 1e-6
    # Optional learned router calibration (scale + bias on cosine similarity)
    # and causal intra-chunk offset FiLM conditioning in DeChunkLayer.
    router_calibrated: bool = False
    dechunk_offset_conditioning: bool = False
    dechunk_max_offset: int = 32

    # Ternary quantization (matches BLT/BitNet conventions).
    use_hadamard: bool = True
    per_tensor_weight_scale: bool = False
    mid_fixed_scale: float | None = None

    # Optional byte-level Multi-Token Prediction / EAGLE-3 sequential drafter.
    # - "sequential" (default): 1-layer recurrent hidden-state drafter (`mtp_drafter`)
    #   conditioning step k+1 on [h_k, byte_embed(draft_k)] (DeepSeek-V3 / EAGLE-3).
    # - "parallel" (legacy): independent Medusa-style linear heads (`mtp_transforms`).
    mtp_depth: int = 0
    mtp_mode: str = "sequential"
    mtp_drafter_ffn_mult: float = 2.0

    # Optional #1: Stage-0 byte-level hash n-gram embeddings (BLT Eq. 3).
    byte_ngram_embeddings: bool = False
    byte_ngram_sizes: tuple[int, ...] = (3, 4, 5, 6, 7, 8)
    byte_ngram_vocab_size: int = 8192
    byte_ngram_dim: int | None = None

    # Optional #2: Boundary-invariant pooled byte-n-gram context-gated Engram
    # injected at the innermost core entry (prelude L0, outside MoD-Loop).
    core_engram: bool = False
    core_engram_sizes: tuple[int, ...] = (3, 4, 5, 6)
    core_engram_vocab_size: int = 8192
    core_engram_head_dim: int = 16
    core_engram_kernel_size: int = 4

    def __post_init__(self) -> None:
        if self.byte_vocab_size <= 0:
            raise ValueError("byte_vocab_size must be positive")
        if self.offset <= 0:
            raise ValueError("offset must be positive")
        if self.pad_id < -1:
            raise ValueError("pad_id must be -1 or a non-negative token id")
        if 0 <= self.pad_id < self.offset + self.byte_vocab_size:
            raise ValueError("pad_id must be -1 or outside the base byte vocabulary")

        stage_dims = tuple(int(d) for d in self.stage_dims)
        encoder_layers = tuple(int(n) for n in self.encoder_layers)
        decoder_layers = tuple(int(n) for n in self.decoder_layers)
        target_ratios = tuple(float(r) for r in self.target_ratios)
        object.__setattr__(self, "stage_dims", stage_dims)
        object.__setattr__(self, "encoder_layers", encoder_layers)
        object.__setattr__(self, "decoder_layers", decoder_layers)
        object.__setattr__(self, "target_ratios", target_ratios)
        byte_ngram_sizes_raw = tuple(int(s) for s in self.byte_ngram_sizes)
        core_engram_sizes_raw = tuple(int(s) for s in self.core_engram_sizes)
        byte_ngram_sizes = tuple(sorted(byte_ngram_sizes_raw))
        core_engram_sizes = tuple(sorted(core_engram_sizes_raw))
        object.__setattr__(self, "byte_ngram_sizes", byte_ngram_sizes)
        object.__setattr__(self, "core_engram_sizes", core_engram_sizes)
        if self.byte_ngram_embeddings:
            if not byte_ngram_sizes or any(s < 2 for s in byte_ngram_sizes):
                raise ValueError("byte_ngram_sizes must be non-empty with sizes >= 2")
            if len(set(byte_ngram_sizes_raw)) != len(byte_ngram_sizes_raw):
                raise ValueError(f"byte_ngram_sizes must not contain duplicates: {byte_ngram_sizes_raw}")
            if self.byte_ngram_vocab_size < 1:
                raise ValueError("byte_ngram_vocab_size must be positive")
            if self.byte_ngram_dim is not None and int(self.byte_ngram_dim) < 1:
                raise ValueError(f"byte_ngram_dim must be positive, got {self.byte_ngram_dim}")
        if self.core_engram:
            if not core_engram_sizes or any(s < 2 for s in core_engram_sizes):
                raise ValueError("core_engram_sizes must be non-empty with sizes >= 2")
            if len(set(core_engram_sizes_raw)) != len(core_engram_sizes_raw):
                raise ValueError(f"core_engram_sizes must not contain duplicates: {core_engram_sizes_raw}")
            if self.core_engram_vocab_size < 1 or self.core_engram_head_dim < 1:
                raise ValueError("core_engram_vocab_size and core_engram_head_dim must be positive")
            if self.core_engram_kernel_size < 1:
                raise ValueError("core_engram_kernel_size must be positive")

        num_stages = len(target_ratios)
        if num_stages < 1:
            raise ValueError("H-Net requires at least one dynamic chunking stage")
        if len(stage_dims) != num_stages + 1:
            raise ValueError(
                f"stage_dims length ({len(stage_dims)}) must equal len(target_ratios) + 1 ({num_stages + 1})"
            )
        if len(encoder_layers) != num_stages or len(decoder_layers) != num_stages:
            raise ValueError("encoder_layers and decoder_layers must match len(target_ratios)")
        for idx, dim in enumerate(stage_dims):
            if dim <= 0:
                raise ValueError(f"stage_dims[{idx}] must be positive")
            if idx > 0 and dim < stage_dims[idx - 1]:
                raise ValueError(
                    f"stage_dims must be non-decreasing for pad_dimension expansion: {stage_dims}"
                )
        for idx, ratio in enumerate(target_ratios):
            if ratio <= 1.0:
                raise ValueError(f"target_ratios[{idx}] must be > 1.0, got {ratio}")
        for idx, (enc, dec) in enumerate(zip(encoder_layers, decoder_layers)):
            if enc < 0 or dec < 0:
                raise ValueError(f"stage {idx} encoder/decoder layer counts must be non-negative")

        if self.mixer not in ("mamba3", "transformer"):
            raise ValueError(
                f"unsupported mixer: {self.mixer!r} (expected 'mamba3' or 'transformer')"
            )
        if self.mamba_d_state <= 0 or self.mamba_expand < 1:
            raise ValueError("mamba_d_state and mamba_expand must be positive")
        if self.mamba_head_dim <= 0 or self.mamba_chunk_size <= 0:
            raise ValueError("mamba_head_dim and mamba_chunk_size must be positive")
        if int(self.mamba_mimo_rank) < 1 or (int(self.mamba_mimo_rank) & (int(self.mamba_mimo_rank) - 1)) != 0:
            raise ValueError(f"mamba_mimo_rank must be a positive power of 2, got {self.mamba_mimo_rank}")
        object.__setattr__(self, "mamba_mimo_rank", int(self.mamba_mimo_rank))
        if self.mamba_chunk_size % self.mamba_mimo_rank != 0:
            raise ValueError(
                f"mamba_chunk_size ({self.mamba_chunk_size}) must be divisible by mamba_mimo_rank ({self.mamba_mimo_rank})"
            )
        if self.mixer == "mamba3":
            if self.mamba_d_state % 2 != 0:
                raise ValueError(
                    f"mamba3 requires even mamba_d_state for complex RoPE pairs, got {self.mamba_d_state}"
                )
            for idx, dim in enumerate(stage_dims[:-1]):
                d_inner = dim * self.mamba_expand
                if d_inner % self.mamba_head_dim != 0:
                    raise ValueError(
                        f"stage {idx} d_inner ({d_inner}) must be divisible by mamba_head_dim ({self.mamba_head_dim})"
                    )
        if self.stage_heads is None:
            resolved_heads = tuple(max(d // 64, 1) for d in stage_dims[:-1])
            object.__setattr__(self, "stage_heads", resolved_heads)
        else:
            resolved_heads = tuple(int(h) for h in self.stage_heads)
            if len(resolved_heads) != num_stages:
                raise ValueError("stage_heads length must match len(target_ratios)")
            object.__setattr__(self, "stage_heads", resolved_heads)
        if self.mixer == "transformer":
            for idx, (dim, heads) in enumerate(zip(stage_dims[:-1], self.stage_heads)):
                self._validate_attn_dim(dim, heads, f"stage_{idx}")
        if self.local_window is not None and self.local_window <= 0:
            raise ValueError("local_window must be positive or None")

        if self.n_layers_main < 0:
            raise ValueError("n_layers_main must be non-negative")
        self._validate_attn_dim(stage_dims[-1], self.n_heads_main, "main")

        if self.ratio_loss_weight < 0.0:
            raise ValueError("ratio_loss_weight must be non-negative")
        if self.capacity_factor is not None and self.capacity_factor < 1.0:
            raise ValueError("capacity_factor must be >= 1.0 or None")
        if self.stage_capacity_factors is not None:
            scf = tuple(float(f) for f in self.stage_capacity_factors)
            if len(scf) != num_stages:
                raise ValueError(
                    f"stage_capacity_factors length ({len(scf)}) must match num_stages ({num_stages})"
                )
            if any(f <= 0.0 for f in scf):
                raise ValueError(f"stage_capacity_factors must be positive, got {scf}")
            object.__setattr__(self, "stage_capacity_factors", scf)
        if self.capacity_align <= 0:
            raise ValueError("capacity_align must be positive")
        if self.dechunk_max_offset <= 0:
            raise ValueError("dechunk_max_offset must be positive")
        if self.mid_fixed_scale is not None and self.mid_fixed_scale <= 0:
            raise ValueError("mid_fixed_scale must be positive")
        if self.mtp_depth < 0:
            raise ValueError("mtp_depth must be non-negative")
        if self.mtp_mode not in ("parallel", "sequential"):
            raise ValueError(
                f"unsupported mtp_mode: {self.mtp_mode!r} (expected 'parallel' or 'sequential')"
            )
        if self.mtp_drafter_ffn_mult <= 0.0:
            raise ValueError("mtp_drafter_ffn_mult must be positive")

    @staticmethod
    def _validate_attn_dim(dim: int, num_heads: int, name: str) -> None:
        if num_heads <= 0 or dim % num_heads != 0:
            raise ValueError(f"{name} dim ({dim}) must be divisible by num_heads ({num_heads})")
        if (dim // num_heads) % 2 != 0:
            raise ValueError(f"{name} head_dim ({dim // num_heads}) must be even for RoPE")

    @property
    def num_stages(self) -> int:
        return len(self.target_ratios)

    @property
    def byte_dim(self) -> int:
        return self.stage_dims[0]

    @property
    def main_dim(self) -> int:
        return self.stage_dims[-1]

    @property
    def vocab_size(self) -> int:
        base_vocab_size = self.offset + self.byte_vocab_size
        if self.pad_id >= 0:
            return max(base_vocab_size, self.pad_id + 1)
        return base_vocab_size

    def chunk_capacity(
        self,
        seq_len: int,
        stage_idx: int,
        *,
        capacity_factor_override: float | None = None,
    ) -> int | None:
        """Static chunk capacity for ``mx.compile`` at ``stage_idx``, or None for dynamic."""
        if capacity_factor_override is not None:
            if self.stage_capacity_factors is not None:
                base0 = max(self.stage_capacity_factors[0], 1e-6)
                factor = self.stage_capacity_factors[stage_idx] * (
                    float(capacity_factor_override) / base0
                )
            else:
                factor = float(capacity_factor_override)
        elif self.stage_capacity_factors is not None:
            factor = self.stage_capacity_factors[stage_idx]
        elif self.capacity_factor is not None:
            factor = self.capacity_factor
        else:
            return None
        ratio = self.target_ratios[stage_idx]
        raw = max(1, int((seq_len * factor + ratio - 1e-6) // ratio) + 1)
        align = self.capacity_align
        aligned = ((raw + align - 1) // align) * align
        return min(seq_len, max(1, aligned))

    def byte_to_token_id(self, value: int) -> int:
        if value < 0 or value >= self.byte_vocab_size:
            raise ValueError(f"byte value out of range: {value}")
        return value + self.offset
