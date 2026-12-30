# bitnet

Experimental Apple Silicon / Metal (MLX) repo with three research tracks:

- deep ternary BitNet-style LM around a hybrid PaTH-FoX + Infini-Attention + RFMoE block (`mlx_model.py`, `mlx_train.py`)
- byte-level **BitLoom** H-Net + Mamba-3 + BitNet-main stack (`hnet/`)
- separate ternary Byte Latent Transformer (`blt/`) stack for BLT training & cached-teacher distillation

Early-stage research code. Interfaces, defaults, training behavior evolving fast.

⚠️ **No checkpoint compatibility before 1.0.** Checkpoints are not portable across
commits. Architecture and optimizer state layout change whenever a change is worth
more than the old runs, and there is no migration path — resume from a checkpoint
only within the commit that wrote it. Known *loadable* retired keys (dropped, not
migrated): activation-quant mix/bit fields (`activation_bits`, `activation_dtype`,
`use_4bit_activations`, `quantize_activations`, mix arrays) and Mamba/QK-Clip
fields. Most recent structural breaks: DiffusionBlocks is the MLX default and adds
`sigma_embed` / AdaRMS / `dblock_noise_in` (dblock checkpoints from before the
clean-context rewrite do not load, and ones from before the DiT σ grid load but
decode wrong: `sigma_embed` now reads `ln(σ)/4` on frequencies ≤ 1); the output head is untied by default
(`--no-tie-word-embeddings`), which adds `lm_head.weight` and splits the optimizer
into three groups.

**Distillation teacher.** This repo distills from [Ornith 1.0](https://huggingface.co/deepreinforce-ai) (DeepReinforce AI) — an open-weights, MIT-licensed model family on HuggingFace. Open-weights teachers under permissive licenses only.

⚠️ **Not for Claude distillation.** This repo cannot and should not be used to distill Claude or any Anthropic model. See the Anthropic Terms of Service for policies on model distillation and derivative use.

## What Is In This Repo

Three MLX/Metal model & training paths (pure Apple Silicon / Metal, no PyTorch or CUDA).

### 1. BitNet-style Hybrid LM

Around:

- `mlx_model.py`
- `mlx_train.py`
- `mlx_generate.py`
- `run_mlx_1b.sh`

Key properties:

- ternary linear layers via `MLXHBitLinear` — STE from step 0 (no mix ramp)
- activations: MLX BitNet uses native fp8 e4m3 (`mx.to_fp8` / `mx.from_fp8` + STE);
  BLT and H-Net stay in the compute dtype. Absmax fake-quant and
  `--final-activation-bits` are gone
- MLX trains with **DiffusionBlocks** by default (`--train-mode dblock`, B=4): block-wise
  next-token denoiser, one block of layers trained per step. `--train-mode ar` is
  end-to-end next-token CE
- compact DeepSeek Engram conditional memory (default injects e.g. layers 1 and 15 when in range):
  hashed bigram/trigram lookup; table size auto-scales to **~5% of body params**
  (`--engram-param-fraction`, or force `--engram-vocab-size`; `--no-engram` disables)
- unified hybrid block every layer (`mlx_model.py`)
- each block combines:
  - PaTH-FoX data-dependent positional attention in bounded local windows
  - Infini-Attention style fixed-size memory for context beyond each window
  - local attention work scales linearly with sequence length at fixed
    `--path-window-size` (default 1024); no full-sequence attention matrix
  - **Sandwich RMSNorm** residual: `post(x + scale * sublayer(pre(x)))` on attn and FFN
    (pre-norm + residual-stream post-norm; stabilizes looped unrolls)
  - **Kimi Block AttnRes** (default): depth softmax over residual block history
    (`attn_res_mode=kimi`); legacy sandwich scale via `attn_res_mode=sandwich`.
    AttnRes stream **resets at each Hyperloop boundary** (HC mixes across loops).
- **looped / recurrent-depth** layout (default): 8 prelude + 32 unique recurrent × `R` loops + 8 coda
  - same 48 unique params as a flat 48-layer stack; effective depth = `8 + 32R + 8` (default `R=4` → 144)
  - CLI: `--num-prelude-layers`, `--num-recurrent-layers`, `--num-coda-layers`, `--num-loops`
  - flat ablation: `--num-layers N` alone → `(0, N, 0)` with `R=1`
  - test-time depth: `model(..., num_loops=R)` without new parameters
  - Infini memory **policy B**: every loop can **read** compressive memory; only the
    **last** recurrent loop **writes** (no R-fold self-pollution of the bank)
  - **Hyperloop-style loop HC** (always on for the recurrent core): 4 residual streams,
    input-dependent `H_pre`/`H_post`, **diagonal** `H_res=diag(σ(·))` (no Sinkhorn),
    plus loop position embeddings — applied only at loop boundaries (Zeitoun et al.)
  - **Trainability:** R curriculum (`--min-num-loops`→`--num-loops` from
    `--loop-curriculum-start-ratio` to `--loop-curriculum-ratio`, default 1→4 over
    0–20% tokens). **Recommended for local wall-clock-limited training:** use the 30–70%
    schedule with `--loop-curriculum-start-ratio 0.3 --loop-curriculum-ratio 0.7`; it won
    the measured equal-wall-clock comparison by processing more tokens. Use 0–20% when
    optimizing quality per token;
    gradient checkpointing
    default on / compile off (XOR); `--checkpoint-granularity loop|layer` —
    **loop** (default) fewer recompute segments, **layer** max VRAM save;
    small-scale sublayer outs; logs `active_loops` + HC/AttnRes health
- hierarchical tokenizer path under `tokenizer/`
- streaming Hugging Face dataset training in `mlx_train.py`

### 2. BitLoom (H-Net + Mamba-3 + BitNet Main)

Byte-level hierarchical language model under `hnet/`:

- `hnet/mlx_model.py` / `hnet/mlx_layers.py` / `hnet/mlx_kernels.py`: multi-stage Mamba-3 encoder/decoder + dynamic byte routing & dechunking
- `hnet/mlx_main.py`: BitLoom BitNet inner transformer with MoD looping, RFMoE, Engrams, PaTH-FoX + Infini-Attention
- `hnet/mlx_train.py` / `hnet/mlx_generate.py`: compiled MLX trainer, Byte-Trie KL distillation, reasoning SFT, and streaming generation

### 3. Separate Ternary BLT Stack

Isolated MLX BLT path under `blt/`:

- raw-byte input instead of hierarchical tokenizer
- separate local encoder, global latent transformer, local decoder
- cached-teacher distillation via `blt/teacher_cache.py`
- separate CLI entrypoint via `python3 -m blt`

## Repository Layout

### Top-level BitNet MLX path

- `config.py`: BitNet model and trainer config (loop structure + effective depth)
- `data/`: dataset presets, mixture parsing, NumPy packing & `PrefetchStream`
- `training/token_progress.py`: token-progress ramps and loop curriculum helpers
- `mlx_model.py` / `mlx_train.py`: native MLX model and curriculum trainer
  (DiffusionBlocks default; `--train-mode ar` for end-to-end next-token CE)
- `mlx_generate.py`: AR (+ MTP speculative) generate; dblock checkpoints decode token
  by token, B denoiser evals per token
- `mlx_block_diffusion.py`: separate experimental ternary token-block diffusion
  model with local-corpus training, held-out evaluation, and parallel generation
- `mlx_path_kernel.py`: trainable custom Metal solve for PaTH-FoX
- `mlx_rfmoe_kernel.py`: differentiable conditional Metal expert projections
- `mlx_ternary_kernel.py`: packed 2-bit recurrent ternary Metal matmul with STE backward
- `mlx_decode_kernels.py`: fused Metal decode kernels
- `mlx_optim.py`: native blockwise C-MUD with default int8 matrix momentum and int8 C-Lion
- `dblocks/`: DiffusionBlocks VE/EDM schedule (`schedule.py`) and Fourier σ /
  AdaRMS conditioning (`condition.py`)
- `tokenizer/`: hierarchical tokenizer
- `run_mlx_1b.sh`: M1 Max 32 GiB 1B BitNet MLX launcher

### H-Net / BitLoom path

- `hnet/config.py`: `TernaryHNetConfig`
- `hnet/mlx_model.py`, `hnet/mlx_layers.py`, `hnet/mlx_kernels.py`: MLX H-Net + fused Mamba-3 Metal kernels
- `hnet/mlx_main.py`: BitLoom inner BitNet + RFMoE + Engram + MoD loop wrapper
- `hnet/mlx_train.py`, `hnet/mlx_generate.py`: CLI trainer and streaming generator

### BLT path

- `blt/config.py`: `TernaryBLTConfig`
- `blt/mlx_model.py`, `blt/mlx_layers.py`, `blt/mlx_global.py`: MLX ternary BLT student
- `blt/mlx_data.py`, `blt/mlx_patching.py`, `blt/mlx_entropy_model.py`, `blt/mlx_train_entropy.py`: raw-byte corpus and patching
- `blt/mlx_losses.py`, `blt/mlx_train.py`, `blt/mlx_generate.py`: MLX trainer, distillation losses, and BLT-S generation
- `blt/teacher_cache.py`: on-disk NumPy top-k teacher cache
- `blt/README.md`: BLT-specific notes

### Tests

Repo uses pytest (`python3 -m pytest`).

Examples:

- `tests/test_hnet.py`, `tests/test_hnet_mlx_main.py`
- `tests/test_mlx_dblock.py`, `tests/test_mlx_fp8_activations.py`, `tests/test_mlx_optim.py`
- `tests/test_blt_mlx_model.py`, `tests/test_blt_mlx_layers.py`, `tests/test_blt_mlx_train.py`
- `tests/test_config_validation.py`, `tests/test_dblocks_schedule.py`

## Dependencies

Install repo deps:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

`requirements.txt` includes `mlx`, `numpy`, `datasets`, `tiktoken`, and `pytest`.

## Quick Start

### BitNet 1B MLX launcher

```bash
./run_mlx_1b.sh
```

### MLX generation

Generate from a native MLX checkpoint. Checkpoints trained with `--mtp-depth` use exact
greedy speculative decoding by default; pass `--no-speculative` for the vanilla baseline.
Weights are ternary from step 0; generation pins them for the cache lifetime and uses
packed 2-bit matmul when packing is valid (`min(shape) >= 32`, last dim `% 32 == 0`).

```bash
python3 mlx_generate.py runs/bitnet/checkpoints/final.safetensors \
  --prompt "The quick brown fox" --max-new-tokens 64
```

A `--train-mode dblock` checkpoint decodes greedily token by token. Each new token starts
at σ_max noise and runs equi-probability σ evals down to σ_min (B>1: one per block, paper
T=B; B=1: `--dblock-euler-steps`, paper 50, independent of `--num-loops`), conditioned on
the clean prefix. B>1 keeps one PaTH cache per block: a past position's noise is drawn
once, when its token is committed, so each token runs B one-position queries plus B
one-position commits. Per-σ AdaRMS is folded into the RMSNorm weights (plus a shift the
fused MLP kernel adds), and each block's graph goes to the GPU while the next is built.
The B commits run as one chain: layer j of every block shares each kernel dispatch
(stacked weights, a second copy of the packed weights: ~236 MB at 1B), and the queries
read batch-row views of the stacked caches. The network runs in the model dtype (bf16),
as in training; only the Euler state stays fp32.
1B, window 64: ~19 ms/token flat vs 162/353 ms at a 64/256 prompt re-running the prefix.
`--dblock-compile` (off) compiles each token step; no warm gain since decode is GPU-bound. B=1 still re-runs the prefix per eval. `--dblock-infer loops`
is a B=1 debug unroll of Huginn R.

### MLX quantization

Ternary STE is on from step 0. There is no `--stage1-ratio` / weight-activation mix
ramp, and `--final-activation-bits` / `activation_bits` are gone.

- **Weights:** per-output abs-mean ternary `{-1, 0, 1}` with STE on every `HBitLinear`.
- **MLX BitNet activations:** native fp8 e4m3. `mx.from_fp8` has no VJP, so
  `prepare_input` uses an identity STE: `x + stop_gradient(q - x)`. Compute dtype is
  `--precision {bfloat16,float32}` (float16 is not a trainer option). Startup logs
  `activations=fp8-e4m3`.
- **PyTorch BitNet and BLT:** activations stay in the compute dtype (Hadamard only).

Packed 2-bit *training* matmul (`--recurrent-quantized-matmul`) still requires
sequence length ≥ 128.

### DiffusionBlocks (MLX default)

`mlx_train.py` trains with DiffusionBlocks (Shing, Koyama, Akiba, ICLR 2026,
[arXiv:2506.14202](https://arxiv.org/abs/2506.14202)), autoregressive variant (§5.4, App. E.4).
`--train-mode ar` restores end-to-end next-token CE.

- **Blocks:** unique layers split into `B` equal slices (`--dblock-blocks`, default 4 = paper
  LM setting). Each optimizer step samples one block; only its layers plus the shared
  embedding / head / σ-embed update. Idle-block gradients are dropped, not zeroed, so
  momentum and weight decay leave them alone. Activation memory is one slice.
  `B=1` is the Huginn variant: whole stack, single pass, no BPTT over loops.
- **Noise:** EDM VE, `log σ ~ N(-1.2, 1.2²)` on `[0.002, 80]`, equi-probability block edges,
  overlap γ=0.1. σ is sampled per sequence inside the chosen block.
- **Denoiser:** position *i* gets clean token *i* plus `noise_in(c_in · z)`, where `z` is
  the L2-normalized embedding of token *i+1* plus σ noise. Causal attention sees only clean
  context ≤ *i*; the clean target first shows up at *i+1*. AdaRMS conditions on σ.
  This is a single-stream stand-in for the paper's clean|noisy concatenation mask, which
  PaTH/Infini don't support. Past positions also carry their own noisy targets, so
  sampling re-noises them at the current σ to match training.
- **Loss:** `w(σ) · CE(next token)`, with `w(σ) = (σ² + σ_data²)/(σ·σ_data)²`.
- **Constraints:** Engram forced off; MTP is AR-only (the CLI zeroes it).

```bash
python3 mlx_train.py                       # DiffusionBlocks, B=4
python3 mlx_train.py --dblock-blocks 1     # Huginn single-pass
python3 mlx_train.py --train-mode ar       # end-to-end AR
```

### Experimental token-block diffusion (parallel token generation)

`mlx_block_diffusion.py` implements **blocks of tokens**, unlike DiffusionBlocks'
groups of layers. A completed prefix is cached with causal attention; every
position in the active block can attend to that prefix and the entire active
block. The sampler starts with mask tokens and greedily reveals the most
confident positions over `--denoise-steps` passes. Accepted positions stay fixed.
For example, a 32-token block and 4 steps reveals 8 positions per pass.

This is a new model/checkpoint format, trained from scratch. It reuses
`MLXHBitLinear` (ternary STE weights and fp8 activation simulation), with standard
scaled dot-product attention, RoPE positions, and dense embeddings/output head.
It does not include PaTH, Infini, recurrent loops, Engram, MTP, or layer-wise
DiffusionBlocks training.

**Why RoPE here and PaTH-FoX in the main model:** PaTH as implemented is causal.
A backward (j > i) direction is mathematically definable, since each Householder
factor is symmetric and the reversed product needs no inverse, but it would need a
non-causal kernel, transforms that cross from the clean stream into the noisy one for
`all_blocks_loss`, and validation with [MASK]-derived transforms. RoPE is relative,
works in both directions, and needs none of that. Planned hybrid if token diffusion becomes the main path: PaTH on
the clean causal prefix, the active block placed at the prefix-end PaTH position, and
RoPE for order inside the block. `positions="learned"` keeps the original absolute
embeddings; checkpoints saved before RoPE load as learned. The 29 October pilot
results used learned positions. Existing AR/dblock checkpoints cannot be loaded into it.
The prototype currently uses dense effective ternary weights, not packed inference
kernels; reduced sequential passes are not a guarantee of lower wall-clock latency.

Train on a local UTF-8 corpus (the corpus is tokenized into memory):

```bash
.venv/bin/python mlx_block_diffusion.py train \
  --text /path/to/train.txt --output-dir runs/token_diffusion \
  --token-block-size 32 --max-seq-len 512 --steps 1000

.venv/bin/python mlx_block_diffusion.py evaluate \
  --checkpoint runs/token_diffusion --text /path/to/heldout.txt

.venv/bin/python mlx_block_diffusion.py generate \
  --checkpoint runs/token_diffusion --prompt 'Once upon a time' \
  --max-new-tokens 128 --denoise-steps 4
```

The default tokenizer is the existing hierarchical tokenizer. `--tokenizer byte`
uses UTF-8 bytes plus BOS/EOS for a small, self-contained smoke experiment; byte
throughput should not be compared directly to hierarchical-token throughput.
Training samples varying prefix/block lengths and mask rates, with 10% fully
masked examples. Its loss is masked reconstruction CE, not an ELBO or AR
perplexity. Evaluation reports masked CE and accuracy at 25%, 50%, and 100%
corruption on a separate held-out file. These metrics alone do not establish
multi-step generation quality.

After each completed block the sampler recomputes its clean causal K/V before
extending the cache. No noisy-block cache is reused across denoising passes. The
final block needs no cache commit. Generation reports denoising and commit forward
counts, elapsed time (including prompt prefill, excluding checkpoint loading), and
tokens/second. Output length includes EOS if generated. Requests exceeding the
configured context are rejected rather than silently truncating the prefix.

Before scaling up, compare held-out reconstruction and generated samples across
step counts (for example 1/2/4/8), then measure end-to-end latency against a matched
AR baseline on the same hardware, tokenizer, and output lengths. The
[initial benchmark](benchmarks/2026-10-29-token-diffusion.md) measures faster
generation against a matched dense AR baseline, with poor diffusion text quality.
A quality-preserving advantage over packed AR remains unproven. Checkpoints save
model weights/configuration only; optimizer resume is not implemented.

`benchmark_block_diffusion.py` trains matched byte-level AR and diffusion arms
from identical initial weights, using identical corpus windows, AdamW, fp32, and
optimizer-step budgets. It splits the corpus contiguously 90/10 before sampling.
AR supervises every next byte; diffusion supervises only masked positions in the
last token block, so supervised-target counts are reported separately. This is a
pilot of the standard-attention backbone, not a comparison against the optimized
PaTH AR decoder or a chatbot quality evaluation.

```bash
mkdir -p runs/token-diffusion-benchmark
curl -fsSL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt \
  -o runs/token-diffusion-benchmark/shakespeare.txt
.venv/bin/python benchmark_block_diffusion.py \
  --text runs/token-diffusion-benchmark/shakespeare.txt \
  --output-dir runs/token-diffusion-benchmark/pilot
```

Results include training logs/checkpoints, held-out reconstruction metrics,
next-byte predictions with no future text visible, held-out continuation samples,
and warm fixed-length generation timings (including prefill/cache commits).
The timing sweep runs both ordinary effective ternary weights and precomputed
dense ternary weights (`pinned_dense_ternary`), with warmup and repeated trials.
Both use fp8 activation simulation and dense matmuls, not packed kernels.
Use `--arms diffusion --steps 6400` for a longer diffusion diagnostic, or
`--inference-only --widths 512 1024 --num-layers 8` to test latency scaling without
training/quality claims. Prompts longer than the training sequence are timing
tests only, since their learned position embeddings have not been trained.

### MLX activation checkpointing

For memory-constrained recurrent training, checkpoint only the repeated core:

```bash
python3 mlx_train.py --gradient-checkpointing
```

This recurrent-only scope saved 0.82 GiB and improved throughput in the full-1.089B,
sequence-256 benchmark. `--gradient-checkpoint-scope all` also recomputes prelude and coda;
use it only when the extra scope is required. Checkpointing remains off by default.

Profile real trainer phase costs before performance work:

```bash
python3 mlx_train.py --profile-phases
```

Logs separate data, forward/backward, CMUD, synchronization wait, and validation timing.
Synchronization wait overlaps compute phases because MLX evaluates lazy graphs in `mx.eval`.

New MLX runs use batched 32-row CMUD whitening (A/B vs 64). `--mud-block-size` remains
available; `run_mlx_1b.sh` still passes 64. Resumed checkpoints retain their saved block size.

New MLX runs store MUD matrix masters in BF16 while retaining FP32 C-Lion masters for
embeddings and other fallback parameters. `--cmud-master-dtype float32` restores FP32 MUD
masters; resumed checkpoints retain their saved dtype.

## Testing

Run the full test suite from the repo root:

```bash
python3 -m pytest
```

Syntax-only verification for edited files:

```bash
python3 -m py_compile path/to/file.py
```

## Notes

- Use `mlx_train.py` / `run_mlx_1b.sh` for the BitNet MLX path.
- Use `python3 -m hnet.mlx_train` for the BitLoom / H-Net path.
- Use `python3 -m blt` for the BLT MLX path (see `blt/README.md`).
