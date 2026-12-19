# bitnet

Experimental PyTorch repo, two research tracks:

- deep ternary BitNet-style LM around hybrid transformer block
- separate ternary Byte Latent Transformer (`blt/`) stack for BLT distillation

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

Two distinct model/training paths.

### 1. BitNet-style Hybrid LM

Original path, around:

- `model.py`
- `train.py`
- `run_train.sh`
- `run_local_train.sh`

Key properties:

- ternary linear layers via `HBitLinear` — STE from step 0 (no mix ramp)
- activations: MLX BitNet uses native fp8 e4m3 (`mx.to_fp8` / `mx.from_fp8` + STE);
  PyTorch BitNet and BLT stay in the compute dtype. Absmax fake-quant and
  `--final-activation-bits` are gone
- MLX trains with **DiffusionBlocks** by default (`--train-mode dblock`, B=4): block-wise
  next-token denoiser, one block of layers trained per step. `--train-mode ar` is
  end-to-end next-token CE
- compact DeepSeek Engram conditional memory (default injects e.g. layers 1 and 15 when in range):
  hashed bigram/trigram lookup; table size auto-scales to **~5% of body params**
  (`--engram-param-fraction`, or force `--engram-vocab-size`; `--no-engram` disables)
- unified hybrid block every layer (`layers/hybrid_block.py`)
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
- streaming Hugging Face dataset training in `train.py`

### 2. Separate Ternary BLT Stack

Newer, isolated BLT path under `blt/`.

Key properties:

- raw-byte input instead of hierarchical tokenizer
- separate local encoder, global latent transformer, local decoder
- optional teacher-guided distillation from Meta BLT
- student patcher training and rollout
- separate CLI entrypoint via `python3 -m blt`
- separate runner scripts in `blt/`

BLT code isolated from `train.py` path so BLT experiments don't entangle original BitNet trainer.

## Repository Layout

### Top-level BitNet path

- `config.py`: BitNet model and trainer config (loop structure + effective depth)
- `model.py`: main `BitNetDeep` model (looped prelude/core/coda forward; checkpointing + MTP)
- `train.py`: CLI + training loop
- `data/`: dataset presets, mixture parsing, packing
- `training/`: losses, schedules, checkpoints, runtime helpers
- `mlx_model.py` / `mlx_train.py`: native MLX model and curriculum trainer
  (DiffusionBlocks default; `--train-mode ar` for end-to-end next-token CE)
- `mlx_generate.py`: AR (+ MTP speculative) generate; dblock checkpoints decode token
  by token, B denoiser evals per token
- `mlx_block_diffusion.py`: separate experimental ternary token-block diffusion
  model with local-corpus training, held-out evaluation, and parallel generation
- `mlx_convert.py`: warm-convert PyTorch C-MUD checkpoints to MLX
- `mlx_path_kernel.py`: trainable custom Metal solve for PaTH-FoX
- `mlx_rfmoe_kernel.py`: differentiable conditional Metal expert projections
- `mlx_ternary_kernel.py`: packed 2-bit recurrent ternary Metal matmul with STE backward
- `mlx_optim.py`: native blockwise C-MUD with default int8 matrix momentum and int8 C-Lion
- `dblocks/`: DiffusionBlocks VE/EDM schedule (`schedule.py`) and Fourier σ /
  AdaRMS conditioning (`condition.py`)
- `utils.py`: shared BLT RoPE, attention-mask, and checkpoint helpers
- `data/streams.py`: packing + PrefetchStream
- `training/runtime.py`: choose_device, AMP, logger, evaluate
- `layers/hybrid_block.py`: main hybrid transformer block
- `layers/engram.py`: DeepSeek Engram-style hashed N-gram conditional memory
- `layers/infini_attention.py`: local PaTH-FoX attention + Infini memory handling
- `layers/h_bitlinear.py`: ternary / Hadamard linear (torch; activations unquantized)
- `layers/rfmoe.py`: routing-free MoE FFN
- `tokenizer/`: hierarchical tokenizer
- `run_train.sh`: full BitNet training launcher
- `run_local_train.sh`: smaller local BitNet launcher

### BLT path

- `blt/config.py`: `TernaryBLTConfig`
- `blt/model.py`: full ternary BLT student model
- `blt/data.py`: raw-byte dataset and batch stream utils
- `blt/losses.py`: BLT distillation losses
- `blt/train_distill.py`: BLT CLI, trainer, checkpointing, eval, resume flow
- `blt/teacher/facebook_blt.py`: optional adapter for Meta BLT teacher inference
- `blt/patching/teacher_patcher.py`: patch-length helpers and teacher-forced patch utils
- `blt/patching/student_entropy.py`: student boundary model for learned patching
- `blt/layers/`: BLT local encoder / global transformer / local decoder / cross-attention modules
- `blt/run_blt_distill.sh`: real BLT distillation runner
- `blt/run_blt_local.sh`: quick local BLT smoke runner
- `blt/README.md`: BLT-specific notes

### Tests

Repo uses pytest (`python3 -m pytest tests/`).

BitNet path examples:

- `tests/test_hybrid_block.py`
- `tests/test_infini_attention_memory.py`
- `tests/test_h_bitlinear.py`
- `tests/test_config_validation.py`
- `tests/test_mlx_dblock.py`
- `tests/test_mlx_fp8_activations.py`
- `tests/test_dblocks_schedule.py`

BLT path examples:

- `tests/test_blt_shapes.py`
- `tests/test_blt_distill_smoke.py`
- `tests/test_blt_patching.py`
- `tests/test_blt_masking.py`
- `tests/test_blt_teacher_adapter.py`
- `tests/test_blt_train_cli.py`
- `tests/test_blt_resume_eval_patcher.py`

## Dependencies

Install repo deps:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

`requirements.txt` currently includes:

- `torch`
- `datasets`
- `tiktoken`
- optional: `pytest`

Dependency notes:

- `train.py` needs `datasets` and `tiktoken`
- `python3 -m blt --hf-dataset ...` needs `datasets`
- real Meta BLT distillation also needs:
  - gated access to `facebook/blt-1b`
  - gated access to `facebook/blt-entropy`
  - local checkout of `facebookresearch/blt`
  - upstream BLT runtime deps that project uses

## Quick Start

### BitNet forward smoke test

```bash
python3 tests/test_train_smoke.py
```

Exercises:

- hybrid BitNet model stack
- hierarchical tokenizer path
- `HBitLinear`

### BitNet training launchers

Local smoke profile:

```bash
./run_local_train.sh
```

Fuller GPU profile:

```bash
./run_train.sh
```

These launchers drive `train.py`, not BLT stack.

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

### BLT local smoke run

```bash
./blt/run_blt_local.sh
```

Easiest end-to-end BLT check. It:

- stays on CPU by default
- uses inline text
- runs without teacher
- exercises BLT trainer, eval loop, checkpoint save path, CLI entrypoint

### BLT teacher-guided distillation run

```bash
BLT_UPSTREAM_REPO=/path/to/facebookresearch/blt ./blt/run_blt_distill.sh
```

That launcher:

- runs `python3 -m blt`
- uses `facebook/blt-1b` as default teacher model
- uses `facebook/blt-entropy` as default entropy model
- defaults student patcher rollout mode to `teacher_then_student`

## BitNet Training Path

Original BitNet path uses `train.py`, supports:

- streaming Hugging Face datasets
- train/validation mixtures
- curriculum switching between early and late mixtures
- progressive block growth
- gradient checkpointing
- optional `torch.compile`

### Optimizer: C-MUD (+ 8-bit C-Lion fallback)

Default optimizer for BitNet path is **C-MUD**: cautious variant of **MUD**
(MomentUm Decorrelation, from *Beyond Muon: MUD (MomentUm Decorrelation) for
Faster Transformer Training*, Southworth & Thomas 2026). MUD decorrelates the
matrix-valued momentum update, like Muon, but replaces Muon's polar /
Newton-Schulz iteration with cheaper **triangular whitening** surrogate: per
pass it row-normalizes momentum, forms row Gram `G = Q Qᵀ`, takes lower
triangle `T = tril(G)` as Cholesky-like factor, applies forward triangular
solve `Q ← T⁻¹ Q`, re-normalizes. Single pass (MUD1, default) costs one `k×k`
triangular solve under full-matrix whitening, where `k = min(rows, cols)`.
New runs instead batch independent 64-row solves, reducing large-matrix cost;
old checkpoints without block metadata retain full-matrix whitening. Additional
passes move each block toward row-orthonormality. Matrix update scaled by
`0.2·√(max(rows, cols))`.

**C-** prefix is cautious-optimizer mod from *Cautious Optimizers: Improving
Training with One Line of Code*, which zeroes any per-coordinate update whose
sign disagrees with current gradient (and rescales survivors to preserve mean
step size). Same cautious mask applied to fallback below.

Usage:

- **C-MUD for 2D matrix weights** — bulk of model (`HBitLinear` projections,
  attention and FFN weights). Where triangular momentum decorrelation defined.
- **8-bit C-Lion on the token-indexed tables** — input embedding, loop embedding,
  and the untied `lm_head`. These are lookups, not matrices; whitening is the wrong
  treatment. MLX puts them in own optimizer group so they can run at own rate
  (`--embedding-learning-rate`), which is what makes untied head pay off.
- **8-bit C-Lion as fallback** for everything else MUD doesn't target:
  RMSNorm/SubLN gains, biases, scalar/vector gates and AttnRes scales. Cautious
  variant of Lion (not plain Lion), 8-bit optimizer state to keep memory low.

Implementation: `optim.py` provides `CMUD` (one `torch.optim.Optimizer`
dispatching per parameter group) plus `build_cmud` / `split_parameters_for_cmud`
for routing. `train.py` builds it by default; legacy full-precision `Lion`
still available via `--optimizer lion`.

Relevant flags:

- `--optimizer {cmud,lion}` (default `cmud`)
- `--learning-rate` — LR for C-Lion fallback group (and legacy Lion path)
- `--embedding-learning-rate` (MLX only) — LR for embedding / `lm_head` group;
  defaults to **4× `--learning-rate`** (2M liked 10×; 540M blew val at 10×, stable
  at 5× — default 4× for margin; override if needed)
- `--clion-interval` (MLX only) — apply C-Lion groups every N steps (MUD always);
  default `1`. `2` is speedrun R39; small A/B did not win speed or quality
- `--tie-word-embeddings` / `--no-tie-word-embeddings` (MLX only, default untied)
- `--mud-learning-rate` — LR for MUD matrix group (MUD paper default `1e-3`)
- `--mud-momentum` — peak MUD heavy-ball momentum (default `0.95`)
- `--mud-momentum-start` — start of momentum ramp over LR warmup (default `0.85`,
  speedrun R9; set equal to `--mud-momentum` to disable)
- `--initial-micro-batch-size` / `--micro-batch-size` / `--batch-growth-ratio` —
  R46 batch ramp. **Default 1→4** over full token progress (1.01B A/B: ~15%
  wall win vs fixed b1). Set initial=peak to disable. 540M can go higher
  (1→6–8); 1→6 thrash at ~1B on 32 GB.
- `--initial-sequence-length` / `--seq-growth-ratio` — R72 max-seq ramp
  (snapped to nearest multiple of `--path-window-size`; default: no ramp).
  540M seq 64→128 was slower wall with no quality free lunch
- `--mud-passes` — triangular-whitening passes `p` (default `1` = MUD1; `2` for
  harder landscapes)
- `--mud-block-size` — independent whitening rows per block (default `32`;
  `run_mlx_1b.sh` keeps 64)
- `--no-cautious` — drop cautious mask (plain MUD + Lion)
- `--no-optimizer-8bit` — keep C-Lion fallback momentum full precision

8-bit state applied to fallback params at or above 2048-element block size, so
main beneficiary is large embedding / tied output table; small tensors (norms,
biases, scalar gates) keep full-precision momentum.

### Current BitNet launcher defaults

`run_train.sh` uses larger research profile:

- hidden size `1024`
- `64` layers
- `32` heads
- sequence length `1024`
- broader early web mixture, later code/math-heavier curriculum

`run_local_train.sh` uses smaller local profile:

- hidden size `512`
- `12` layers
- `16` heads
- sequence length `512`

### Programming data presets

`train.py` includes built-in streaming programming presets based on CodeSearchNet shards:

- `code_search_net_all`
- `code_search_net_python`
- `code_search_net_go`
- `code_search_net_javascript`
- `code_search_net_java`
- `code_search_net_php`
- `code_search_net_ruby`

Recommended default for broader coding coverage:

- `code_search_net_all`

Example:

```bash
python3 train.py \
  --train-mixture fineweb_edu=0.55,dclm=0.25,code_search_net_all=0.20 \
  --val-mixture fineweb_edu=0.5,code_search_net_all=0.5
```

Custom Hugging Face dataset entries also supported, form:

```text
path|config|split|text_field=weight
```

Example:

```bash
python3 train.py \
  --train-mixture fineweb_edu=0.8,bigcode/starcoderdata|python|train|content=0.2
```

Requires appropriate authenticated Hugging Face access.

### Math data presets

Built-in math presets currently include:

- `finemath_3plus`
- `open_web_math`

Example:

```bash
python3 train.py \
  --train-mixture fineweb_edu=0.45,dclm=0.20,code_search_net_python=0.10,finemath_3plus=0.25 \
  --val-mixture fineweb_edu=0.30,code_search_net_python=0.20,finemath_3plus=0.50
```

### Early / late data curriculum

`train.py` supports switching mixtures during training with:

- `--early-train-mixture`
- `--late-train-mixture`
- `--mixture-switch-ratio`

Example:

```bash
python3 train.py \
  --early-train-mixture fineweb_edu=0.60,dclm=0.25,code_search_net_all=0.10,finemath_3plus=0.05 \
  --late-train-mixture fineweb_edu=0.35,dclm=0.15,code_search_net_all=0.20,finemath_3plus=0.30 \
  --mixture-switch-ratio 0.70 \
  --val-mixture fineweb_edu=0.35,dclm=0.15,code_search_net_all=0.20,finemath_3plus=0.30
```

## BLT Path

BLT stack is separate research implementation, distills Meta BLT behavior into ternary student.

### BLT architecture in this repo

BLT student path includes:

- local byte encoder
- latent/global transformer over patches
- local byte decoder
- teacher-forced patch utils
- optional student patcher training
- online teacher-guided distillation
- resume/eval/checkpoint support

Implementation under:

- `blt/model.py`
- `blt/layers/`
- `blt/train_distill.py`

### BLT CLI entrypoint

Everything runs through:

```bash
python3 -m blt --help
```

CLI supports:

- inline text: `--text`
- text files: `--text-file`
- streaming Hugging Face datasets: `--hf-dataset`
- eval sources via `--eval-text`, `--eval-text-file`, `--eval-hf-dataset` (if omitted, trainer reuses training stream, prints warning)
- checkpoint save / resume
- student patcher training and rollout (`distill_only`, `teacher_then_student`, `student`)
- teacher disable via `--no-teacher`
- teacher entropy patch disable via `--disable-teacher-patcher`

### BLT teacher adapter requirements

Real teacher adapter in `blt/teacher/facebook_blt.py` optional, not needed for local smoke runs.

Expects:

- local `facebookresearch/blt` checkout
- gated model access to:
  - `facebook/blt-1b`
  - `facebook/blt-entropy`
- upstream BLT runtime deps installed in active environment

### BLT current behavior / contracts

BLT path currently assumes:

- suffix-padded masks only
- patch lengths correspond to valid prefix, not full padded width
- padded rows zeroed in encoder and decoder outputs
- when student patcher takes over, teacher rerun on selected patch layout so patch-level distillation targets stay aligned

### BLT local example

Quick local smoke run:

```bash
./blt/run_blt_local.sh
```

Equivalent direct CLI shape:

```bash
python3 -m blt \
  --text "Byte latent transformers can be distilled into a ternary student." \
  --text "This local runner is only a quick smoke test for the BLT package." \
  --eval-text "Short held out text for a local BLT smoke evaluation." \
  --no-teacher \
  --device cpu \
  --steps 2 \
  --batch-size 2 \
  --sequence-length 32 \
  --save-path checkpoints/blt_local.pt
```

### BLT distillation example

Recommended entrypoint is runner script:

```bash
BLT_UPSTREAM_REPO=/path/to/facebookresearch/blt ./blt/run_blt_distill.sh
```

Equivalent direct CLI shape:

```bash
python3 -m blt \
  --hf-dataset HuggingFaceFW/fineweb-edu \
  --hf-split train \
  --hf-text-field text \
  --eval-text "A short held-out eval sample for BLT distillation." \
  --teacher-upstream-repo /path/to/facebookresearch/blt \
  --teacher-model-id facebook/blt-1b \
  --teacher-entropy-model-id facebook/blt-entropy \
  --device cuda \
  --teacher-device cuda \
  --steps 100 \
  --batch-size 2 \
  --sequence-length 256 \
  --save-path checkpoints/blt_distill.pt \
  --save-every 20 \
  --student-patcher-mode teacher_then_student \
  --student-patcher-warmup-steps 50
```

## Testing

Repo relies on script-style tests, run directly with `python3`.

Examples:

```bash
python3 tests/test_train_smoke.py
python3 tests/test_hybrid_block.py
python3 tests/test_infini_attention_memory.py
python3 tests/test_utils.py
python3 tests/test_tokenizer_roundtrip.py
python3 tests/test_train_smoke.py
python3 tests/test_blt_shapes.py
python3 tests/test_blt_masking.py
python3 tests/test_blt_patching.py
python3 tests/test_blt_distill_smoke.py
python3 tests/test_blt_teacher_adapter.py
python3 tests/test_blt_train_cli.py
python3 tests/test_blt_resume_eval_patcher.py
```

Or run the full suite with pytest from the repo root:

```bash
python3 -m pytest
```

Syntax-only verification for edited files:

```bash
python3 -m py_compile path/to/file.py
```

## Current Caveats

- Research code, not production training framework.
- Resume restores optimizer/scheduler (and BLT student-patcher) state only. Training streams restart from beginning of each dataset; RNG state not checkpointed.
- Real Meta BLT teacher path designed and regression-tested through local stubs and interface checks here, but actual upstream Meta runtime still depends on external gated assets and upstream packages.
- BLT path explicitly supports suffix-padded masks; non-suffix masks rejected.
- BLT local smoke runner is functionality check, not quality benchmark.
- Cache and performance optimizations must be benchmarked with at least 500M physical
  parameters, preferably the full 1B configuration. Smaller shapes are smoke tests only.
- BitNet and BLT paths intentionally separate; features added to one not auto-mirrored in other.
  Native fp8-e4m3 activations are MLX BitNet only; BLT activations stay full precision.
- `--train-mode dblock` eval is per-block next-token denoise-CE, not AR perplexity
  (paper §5.4: not ELBO-derived). Logged train `loss` is EDM-weighted, so it spikes on
  rare low-σ samples; compare runs on `val_denoise_ce`.

## Notes

- Use `run_train.sh` / `run_local_train.sh` for older BitNet path.
- Use `blt/run_blt_distill.sh` / `blt/run_blt_local.sh` or `python3 -m blt` for BLT path.
- See `blt/README.md` for BLT-specific notes scoped to that directory.
