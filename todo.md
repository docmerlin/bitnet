# TODO

Direction: MoE for **local, memory-bound** inference (single node, VRAM/RAM/disk),
not data-center load-balanced serving. Concentrate expert usage into small hot set,
stay VRAM-resident; offload cold tail. Self-gating experts → also extensible
(append experts to cold tier). Repo already got ternary weights (STE from step 0) + logit z-loss.
MLX BitNet activations are native fp8 e4m3 (`mx.to_fp8` / `mx.from_fp8` + STE);
torch `HBitLinear` and BLT keep compute-dtype activations. Absmax fake-quant
(`activation_bits`, mix ramps) is gone.

## Status

**Training status: Phases 1–4 COMPLETE on 55.85M BitLoom-RFMoE-Engram-MTP3 (`2.10 GB` base checkpoint `1.473 bpb`).** Base checkpoints (`runs/bitloom_rfmoe_engram_2gb/ckpt_best`), Phase 3 inference/sparsity/16K-context eval, and Phase 4 extensible cold-expert append (`E=8 -> 10`, zero base drift) are all empirically verified.

Training progress:
- [x] Model, loss, curriculum, checkpoint, and RFMoE append paths implemented.
- [x] Unit tests pass.
- [x] Phase 1: run a short end-to-end smoke train; verify finite loss, gradients,
  checkpoint save/resume, and memory/runtime behavior.
- [x] Phase 2: choose data and model scale; train the first base model from scratch
  (`runs/bitloom_rfmoe_engram_base/` 262 MB → `1.677 bpb`; `runs/bitloom_rfmoe_engram_2gb/` 2.10 GB → **`1.473 bpb`**).
- [x] Phase 3: evaluate base-model loss/quality, RFMoE density, expert usage, locality,
  loop health, and inference performance (`benchmarks/eval_bitloom_phase3.py`).
- [x] Phase 4: append cold experts onto the trained base checkpoint and run the
  new-domain retention/specialization experiment (`benchmarks/exp_bitloom_phase4_extensible.py`).

Phase 1 smoke result (2026-07-11, MPS, FineWeb-Edu, 0.03M-parameter RFMoE diagnostic):
- Step 1: 64 tokens, train loss 6.24388, grad norm 1.38943, val loss 6.20489.
- Resumed from saved checkpoint for step 2: 128 total tokens, train loss 6.23199,
  grad norm 1.38470, val loss 6.20075; final checkpoint saved under `runs/smoke-resume/`.
- RFMoE density was 1.0, expected during flat warmup; no sparsity conclusion possible.
- MPS requires sequence length divisible by Infini-Attention memory dimension 64;
  training CLI now rejects incompatible lengths before startup.
- This proves wiring only. Token count and model size are intentionally too small for
  quality, convergence, throughput, or RFMoE specialization claims.
- PaTH-FoX follow-up smoke (MPS): two checkpointed RFMoE steps with 16-token local
  windows completed and resumed successfully; loss stayed finite (6.28328 → 6.27290).

Implemented (see `layers/rfmoe.py`, `train.py`, `config.py`, `model.py`):
- RFMoE self-gating FFN, off by default behind `use_rfmoe`. θ inference knob.
- Adaptive-λ density control → global density target. `--rfmoe-density-target/-eta`.
- Staircase locality loss KL(π‖sorted p), EMA-ranked stop-grad. `--rfmoe-locality-coef/-zipf-s/-uniform-alpha`.
- Flat→skew curriculum (anneal s:0→s, α:1→α). `--rfmoe-curriculum-ratio`.
- Functional-diversity loss (decorrelate per-token firing). `--rfmoe-diversity-coef`.
- MTP (multi-token prediction) for AR data efficiency, k extra heads reuse tied unembedding. `--mtp-depth/-loss-coef`.
- **Looped / recurrent-depth BitNetDeep:** prelude 8 + recurrent 32 × R + coda 8 (default R=4).
  Flat `layers.i` ModuleList; forward schedules loops. CLI structure flags + `--num-loops`.
  Infini policy B: read every loop, write only last recurrent loop. Eval override: `num_loops=`.
- **Hyperloop loop HC** (`layers/loop_mhc.py`): 4 streams, diagonal `H_res` (no Sinkhorn),
  pre/post + loop embeds at each recurrent iteration. Hardcoded, not config knobs.
- RFMoE grouped/padded GEMM execution: scores batch across experts; active token/expert pairs
  pack into batched expert-body matmuls while checkpoint parameter keys stay stable.
- Ternary RFMoE experts: all score, gate, and body projections use `HBitLinear`
  (ternary STE weights; MLX also fp8-e4m3 activations) while retaining grouped execution.
- Extensible RFMoE primitive: append cold experts dynamically, inherit quantization state,
  grow usage buffers, freeze old model weights, and train only appended experts with existing
  diversity loss as niche objective. Model config tracks new count for checkpoint reconstruction.
- PaTH-FoX replaces RoPE/YaRN in the BitNet path: low-rank data-dependent Householder
  transitions plus forget gates use paper-exact logits. Local UT attention is capped by
  `--path-window-size` (64 default), so attention storage/work stays linear in total context;
  fixed-size Infini memory carries compressed information beyond local windows. BLT keeps RoPE.
- **DiffusionBlocks** (MLX default, `--train-mode dblock`, B=4): block-wise next-token
  denoiser with clean-context conditioning, AR decode. See README / `training.md`.
  B>1 decode is cached per block; B=1 still re-runs the prefix. Open: quality A/B vs `--train-mode ar` at ≥500M.

## Next actions

1. **First smoke train:** use a small configuration and short run to validate the complete
   data→forward→loss→backward→optimizer→checkpoint/resume path. This is not a quality run.
2. **First base-model run:** choose dataset, tokenizer/checkpoint strategy, model scale,
   token budget, batch/accumulation, and evaluation cadence; then train from scratch.
3. **Base-model evaluation:** establish loss/quality baseline and measure RFMoE density,
   expert usage/locality, loop health, PaTH long-context retrieval, throughput, and memory
   before adding experts. Compare 8K/16K/32K/64K contexts and local-window ablations.
4. **Extensible MoE experiment:** choose domain/task boundary, append experts (`b≈1.5`),
   train new-only with diversity + **~15% negative-domain replay** (85% new / 15% old, base 100% frozen)
   so `a_gate` learns not to fire on old domains, then raise bias into cold tier and measure retained old-domain loss.
5. **Serving:** tier experts by usage (hot→VRAM, warm→RAM, cold→SSD), offload + prefetch.
   Optional temporal-stickiness loss (penalize active-set change token-to-token → less page thrash).
6. **PaTH performance:** replace the current correct PyTorch PaTH-FoX UT reference path with
   a full optimized Triton kernel (FlashLinearAttention-style block scan, online softmax,
   efficient transformed-query/key preprocessing, and decode/cache support).
7. **Diffusion (thread 3):** embedding-space DiffusionBlocks is in (`--train-mode dblock`).
   Token-level diffusion + local MoE serving is still open (see below).
8. **Looped follow-ups (optional):** stochastic/Poisson R, input injection each loop,
   adaptive halt at eval, thinner middle rebalance.
9. **Implemented trainability (2026-07):** R curriculum (`--min-num-loops` → `--num-loops` over
   `--loop-curriculum-ratio`), loop health metrics in logger, checkpoint XOR compile
   (checkpoint default on), ×0.01 init scale on attn `o_proj` + FFN down for deep residual.

Note: linear R curriculum is the default train path; full always-max R via
`--loop-curriculum-ratio 0`.

### MLX inference performance

Full-depth synthetic 1.085B BF16 baseline on M1 Max, batch one and a 32-token
prompt: prefill took 1.02-1.18s, cached vanilla decode reached 1.10 tok/s, and
the four-head MTP proposal path reached 1.07 calls/s. Peak memory was 2.87 GiB
without MTP drafts and 3.37 GiB with them. Random weights cannot measure useful
speculative acceptance; repeat generated-token throughput on a trained 1B checkpoint.

Small-model diagnosis (2026-07-19, M1 Max): a trained 1.8M h96 probe
(`1+4×4+1` = 18 effective layers) only reached ~44–56 tok/s vanilla decode; a
10.5M h256 probe with the same looped depth stayed ~44 tok/s. Speed is nearly
flat in param count, so decode is architecture/launch-bound, not FLOP-bound.
Main costs: looped depth multiplies work; PaTH `incremental` re-runs full
`path_chunk` (triangular solve + local logits) on the open chunk every token;
~7 HBitLinear + 2 Linear per block (~126 ternary matmuls/token at 18 execs);
uncompiled eager graphs with per-token `mx.eval`; packed 2-bit matmul gated
off when `min(weight.shape) < 512`; production Infini/PaTH geometry
(`infini_memory_dim=64`, `path_window_size=64`) oversized for tiny probes.

- [x] **Persist inference ternary weights.** Each generation cache now retains effective or
  packed weights from first use; speculative branch clones share that immutable cache.
- [x] **Use the inference weight cache everywhere.** `prefill`, `inference_step`, and
  `inference_extend` now share one cache instead of re-scaling, thresholding, casting, and
  running fresh dense BF16 weights on every token and recurrent loop. Fully ternary checkpoints
  loaded by `mlx_generate.py` enable packed inference automatically.
- [x] **Fused ternary M=1 decode kernel.** `ternary_fused_linear_m1` (ternary add/sub GEMV) and `ternary_fused_ffn_m1` (up/mid/down) in one Metal dispatch for token decode; wired into `MLXHBitLinear` / dense FFN when M=1. Activations are already fp8-e4m3 from `prepare_input`; the kernel no longer absmax-quantizes them.
- [x] **Benchmark the 2-bit decode kernel at M=1.** An interleaved six-sample full-depth
  1.086B BF16 benchmark measured uncached dense at 1.23 tok/s, persistent dense at 3.71 tok/s,
  and persistent packed `mx.quantized_matmul` at 4.38 tok/s. The generic packed kernel wins;
  defer a custom Metal GEMV until profiling shows another kernel can recover meaningful time.
- [x] **True incremental PaTH decode.** Open-chunk T = S^{-1}D is **border-updated O(L²) per
  token** via `path_border_update_t` (not a full L×L re-solve). Last-query attention uses
  `path_chunk_last_with_t` without rebuilding the system. Prefill/extend seed T with one
  full solve for the residual open chunk. `--path-decode recompute` keeps the old full
  open-chunk baseline. Parity tests cover border T vs full solve and incremental vs recompute.
- [x] **Compile static incremental work.** Functionalized cache flatten/apply + `mx.compile` specialized per open-chunk length; enabled by default in `mlx_generate.py` (`--compile-step`). Falls back cleanly if compile fails. Functionalize cache arrays as explicit graph
  inputs/outputs and benchmark `mx.compile` around one physical block, recurrent loop, or
  full `inference_step`. A direct compiled closure fails today because mutable cache arrays
  are not explicit outputs. Biggest expected win for small hidden sizes where Metal launch
  and Python graph rebuild dominate FLOPs. Avoid one giant full-depth graph unless MLX
  compiler limits and compile latency prove acceptable.
- [x] **Eval-time loop override.** `mlx_generate.py --num-loops N` overrides checkpoint schedule; default remains curriculum/scheduled R. Expose `num_loops=1` (or lower R) for interactive
  generation; linear speedup vs full curriculum depth. Keep training/eval quality path at
  scheduled R.
- [ ] **Simpler generate-time FFN path.** Decode currently pays the full 3-mat dense FFN
  (`up` → square `mid` → `down`) plus PaTH extras every block. Consider a generate-only
  simplification or fused kernel if quality allows; otherwise fuse the three matmuls into
  fewer launches.
- [x] **Lower packed-kernel size gate / always-cache effective weights.** Removed `min(shape)>=512` gate; `pin_inference_weights()` materializes one dense/packed weight per HBitLinear for the generation lifetime (default on in generate). Packed ternary
  matmul only runs when `min(weight.shape) >= 512` and last dim % 32 == 0, so h96/h256
  probes never hit it and stay launch-bound dense GEMVs. Revisit the 512 gate, or ensure
  small-width decode always uses a single cached effective weight without per-call
  rematerialization overhead.
- [ ] **Scale Infini/PaTH geometry with model size.** Keep production `infini_memory_dim=64`
  and `path_window_size=64` for full models, but default smaller probes to matching dims /
  chunk widths so open-chunk solves and memory scores are not production-sized on toy nets.
- [x] **Instrument generate phase breakdown.** `mlx_generate.py --profile` reports prefill/decode/eval-sync and e2e tok/s. Add optional timing in `mlx_generate.py` /
  a small harness for prefill, `path_chunk`, linear/HBit, Infini, Engram, and `mx.eval` sync
  so future optimizations report end-to-end tok/s plus per-phase ms at 2M, 10M, and 1B.
- [x] **Batch speculative verification.** `inference_extend` already evaluates candidate
  spans together, converting several token-wise GEMVs toward GEMMs. Measure its net benefit
  and accepted tokens/target call once a trained 1B MTP checkpoint exists.

CMUD momentum, BF16 optimizer masters, backward fusion, and activation checkpointing are
training-only and do not apply to inference.

### MLX training performance

Priority order after current cache/MTP inference work:

- [x] **Reuse effective ternary weights across recurrent loops.** Small 32M-parameter tests
  were inconclusive, so the decision benchmark used the full 1.089B-parameter physical
  model at hidden 1024, `8 + 48×4 + 8` layers, sequence 64, and BF16. Two 20-step runs per
  mode measured median throughput of 69.35 tok/s normally and 73.38 tok/s with reuse
  (+5.8%). Loss and gradients match exactly; reuse is enabled by default.
- [x] **Benchmark a delayed loop-depth curriculum.** Full-1B phase measurements project
  141.31 effective tok/s for a 70–90% ramp versus 77.56 for the current 0–20% schedule
  (1.82x). Equal-token 48.33M sweeps measured 30–70% at 243.8s/PPL 20.51, 50–80% at
  218.6s/PPL 22.13, and 70–90% at 191.4s/PPL 23.14, versus the 0–20% baseline at
  285s/PPL 18.58. An equal-wall-clock 30–70% follow-up processed 770,048 tokens in
  265.8s and reached best PPL 17.73; 819,200 tokens in 303.2s reached PPL 16.64.
  Delayed start remains opt-in pending larger-scale/multi-seed confirmation.
- [x] **Quantize CMUD matrix momentum state to 8-bit.** At 1.089B scale, optimizer state
  dropped 7.68→5.03 GiB (-2.64 GiB), peak initialization memory dropped 9.98→7.28 GiB,
  and CMUD apply throughput improved 0.123→0.234 steps/s (1.91x). An equal-token 48.33M
  run measured 246.8s/PPL 18.91 versus FP32 momentum at 247.3s/PPL 18.67. Enabled by
  default for new MLX runs; full-1B sequence-256 CMUD training measured 5.11→18.24 tok/s
  (3.57x) with matching loss. `--no-cmud-momentum-8bit` restores FP32 momentum. Production
  still uses CMUD only. Follow-up batched independent 64-row whitening cut 48M CMUD time
  0.286→0.046s and raised end-to-end throughput 2,319→2,900 tok/s (+25%). At physical
  1.089B scale with one active loop, CMUD fell 2.405→0.893s and end-to-end throughput rose
  75.17→134.09 tok/s (+78%). The equal-token 48.33M run reached PPL 17.19 versus 18.91
  with 256-row blocks. New MLX runs therefore default to 64 rows; saved configs retain their
  original block size.
- [x] **Add selective MLX activation checkpointing.** `--gradient-checkpointing` now
  checkpoints only the repeated recurrent core by default; `--gradient-checkpoint-scope all`
  preserves full-stack behavior. At full 1.089B scale and sequence 256, no checkpointing,
  recurrent-only, and all-block scopes measured 13.257/12.434/12.490 GiB peak memory and
  19.56/26.80/24.34 tok/s. A repeated recurrent/no-checkpoint A/B under thermal slowdown
  remained faster at 20.70/17.76 tok/s. Recurrent-only therefore saves 0.82 GiB without
  paying needless prelude/coda recomputation; checkpointing remains opt-in.
- [x] **Build fused recurrent ternary Metal training kernel.** Packed 2-bit affine codes
  preserve ternary values; custom Metal packs weights and MLX `quantized_matmul` handles
  forward/input-gradient with STE weight gradients. Full-1B sequence-256 throughput improved
  44.19→55.38 tok/s (+25.3%). Equal-token 48.33M training improved 285→247.3s (1.15x)
  while validation PPL moved 18.58→18.67 (+0.5%). Enabled for new MLX runs at sequence ≥128;
  old checkpoints resume without it unless their saved arguments opted in.
- [x] **Profile phase costs before each optimization.** `mlx_train.py --profile-phases`
  reports per-step data, forward/backward, CMUD, and synchronization wait plus validation
  wall time; `mlx_benchmark.py --profile-phases` provides the same split without checkpoint
  writes. At steady-state 48.33M scale, data/forward-backward/CMUD were 0.011/2.823/0.289s
  and validation was 0.312s. Initial stream refills instead cost 2.6–3.1s. At full 1.089B
  scale with materialized gradients, forward/backward took 12.37s, CMUD 25.95s, validation
  5.66s, and peak memory reached 15.00 GiB. Synchronization wait overlaps compute phases
  because MLX executes lazy graphs during `mx.eval`; it was 3.03s at 48M and 37.32s at 1B.
  Future optimizations must report end-to-end throughput at both representative scales.
- [x] **Reject final-backward/CMUD fusion after measurement.** Exact accumulation, global
  clipping, and CMUD fusion preserved loss and optimizer state but reduced throughput from
  2,661→2,354 tok/s at 50.43M. A three-warmup, five-step physical-1.093B active-loop-1
  test measured 119.74 tok/s split versus 85.63 lazy-fused; fusion saved only 0.131 GiB peak.
  Monolithic compiled fusion was slower still, so production retains separate compiled graphs.
- [ ] **Deferred: use faster/distributed hardware for full 1B training.** Hardware changes
  are unavailable for now. Single M1 Max estimates are roughly 30–60 tok/s at 1B scale;
  revisit PyTorch/CUDA or distributed benchmarking when hardware access changes.

  Measured 2026-07-31, BLT byte front end + `MLXBitNetGlobalTransformer`, compiled step
  including the optimizer, at each size's best batch on a 32 GB M1 Max:

  | params | best batch | bytes/s | peak | 1 TB, one epoch |
  |---|---|---|---|---|
  | 51M | 16 | 11,252 | 15.2 GB | 2.8 years |
  | 227M | 2 | 2,096 | 8.1 GB | 15.1 years |
  | 522M | 8 | 1,241 | 23.6 GB | 25.6 years |
  | ~1B | — | ~700 (extrapolated) | — | ~45 years |

  Throughput at 522M by batch: 425 / 673 / 968 / 1,241 for 1 / 2 / 4 / 8 — still rising at
  batch 8 but only +28% for the last doubling, and 23.6 GB leaves no headroom, so ~1.4 KB/s
  is this machine's ceiling at that size.

  A 1 TB epoch is not the right target anyway. At ~4 bytes per patch, 1 TB is roughly 250B
  patches, i.e. Chinchilla-optimal (20 tokens/param) for a **~12B** model, not 1B. For 1B the
  matched budget is ~80 GB, which is still ~3.6 years here. What *is* feasible on this box:
  a 51M model at its Chinchilla budget (~4 GB) is a **4.2 day** run. 227M at ~18 GB is
  ~100 days. Everything above that needs different hardware — 1 TB at 1B in 30 days requires
  ~386 KB/s, about **550x** this machine.

#### BLT + BitNet throughput pass (2026-07-31)

Profiled the combined stack rather than the BitNet half. Forward at batch 16 x 1024 bytes
splits local encoder 124 ms / global BitNet 143 ms / local decoder 151 ms — **the byte-level
models are 67%**, because they run over 4x the positions the global model sees. Step phases:
forward 449 ms, backward 806 ms (1.8x, healthy), optimizer 120 ms, other overhead 12 ms.
No hidden pathology left; the remaining time is genuinely arithmetic.

- [x] **Fused straight-through activation quantiser** (`mlx_ternary_kernel.ste_activation_quantize`).
  `prepare_input` was ~9 elementwise passes over the activation tensor — absmax, divide,
  round, clip, rescale, and the `x + stop_gradient(q - x)` STE — costing **41% / 49% / 75%**
  of a 256->1024 / 1024->1024 / 1024->256 projection. Down-projections are worst because the
  pass count scales with the *input* width while the matmul scales with input x output; that
  layer measured **4.10x a plain matmul**. One Metal kernel, one threadgroup per row: 2-7x on
  the quantiser, and the down projection drops to 1.80x a plain matmul (5.37 -> 2.60 ms).
  **Superseded 2026-09:** absmax fake-quant and this kernel are gone
  (`tests/test_mlx_fused_activation_quant.py` deleted). MLX BitNet `prepare_input` now
  uses native `mx.to_fp8` / `mx.from_fp8` (e4m3) with the same STE identity because
  `from_fp8` has no VJP. Torch/BLT activations stay compute dtype. `--precision`
  is `bfloat16` or `float32` (float16 dropped).
- [x] **Chunked local sliding-window attention.** `local_window=256` at sequence 1024 built a
  dense [1024, 1024] bias and threw away 75% of the scores. Each query block now sees only the
  previous and current key blocks, folded onto the batch axis — one SDPA call, bit-identical
  output. Worth 1.4% end to end: real but small, since the SDPA is only 3.9 ms of a 30 ms block.
- [x] **Removed `use_ffn_mid` from both stacks; the square FFN mid is now unconditional.**
  It was briefly added to BLT to quantify the cost (below) and then taken out along with the
  BitNet stack's copy: the mid is load-bearing and the flag was one more architecture axis to
  keep two implementations honest about. The measurement stands as a record of what the mid
  costs, not as an option.

End to end, BLT + BitNet at 51M, batch 16, interleaved against master:

| configuration | bytes/s | vs master |
|---|---|---|
| master at session start | 7,790 | 1.00x |
| now, identical architecture | 11,907 | **1.53x** |
| (measured, then removed: no square FFN mid) | 13,621 | 1.75x |

The square FFN mid is unconditional -- the flag that produced the middle row was removed after
the measurement. A 200-step smoke on repeating text reached loss 2.279 with the mid and 2.457
without, so it earns its 16%.

- [x] **Rejected: gathering the decoder cross-attention.** Implemented and measured at
  **0.85x** -- slower than the masked-dense path -- then reverted. The 3.7x headroom this file
  previously claimed was a bad comparison: it timed the full cross-attention layer (norms plus
  q/k/v/out projections) against a bare attention core with no projections. Isolated, the
  `take_along_axis` gathers for k and v cost 1.40 ms against 1.67 ms of dense scores, and the
  explicit sum/softmax over `[B, H, L, K, head_dim]` materialises 8.4M-element intermediates
  that fused SDPA never forms. The 0.391% mask density is real, it just does not convert:
  MLX's fused SDPA beats hand-written gather arithmetic at these sizes. Only worth revisiting
  as a single Metal kernel that gathers and attends in one pass.
- [ ] **`--recurrent-quantized-matmul` is likely wrong at small scale.** The packed 2-bit path
  loses to a dense matmul at every training token count measured: 1024->2048 bf16 runs
  0.96/0.81/0.87/0.93/0.55/0.38/0.61x dense at 1/16/64/256/1024/4096/16384 tokens, and
  1024->1024 never exceeds 0.85x. It only wins below ~16 tokens on narrow shapes, i.e. decode.
  On the 52M BitNet step, turning it off measured 599 -> 543 ms forward (**1.10x**) with
  identical peak memory. But this file records +25.3% for the same flag at full 1.089B and
  sequence 256, the opposite sign -- plausibly a memory effect, since packing shrinks the
  weights 16x and 1B is memory-bound on a 32 GB machine. Do not flip the default from the
  small-scale measurement alone; gate on token count and validate at 1B first.
- [x] **Hash n-gram embeddings added** (`blt/ngram_hash.py`, `blt/layers/ngram.py`,
  `MLXHashNgramEmbedding`). Meta's eq. 3 -- a rolling polynomial hash over the n-gram ending
  at each position, one table per n, summed into the byte embedding -- with Engram's narrow
  tables plus a projection instead of Meta's full-width tables, which at 500K x local_dim
  would be 128M parameters against a 51M model. Defaults n = 3..8, 16384 hashes per size,
  width `local_dim // 4`.

  Both stacks index the same tables, so `blt/ngram_hash.reference_ngram_hashes` is the
  executable spec and both are tested bit-for-bit against it. Every path -- training and both
  generation paths -- routes through a new `embed_bytes`, so the n-grams cannot be skipped at
  decode. Cost: +6.3M params (51.0 -> 57.3M) and 3.1% throughput. A 200-step smoke on
  repeating text reached 2.076 against 2.177 without, which is suggestive and nothing more.

  Two things this shook out. Eq. 3 has no normaliser; an earlier draft followed a summary that
  said "normalised by count of n-gram sizes plus one" and that measured as dividing the byte
  embedding by 7 (std 0.994 -> 0.204). And four generate tests were passing on a coin flip:
  they called `generate()` without `eos_id`, which falls back to `config.eos_id`, so whether
  an untrained model stopped early was luck that any architecture change re-tosses. They now
  pass `eos_id=-1` where they mean unbounded.
- [x] **Local decoder raised to 7 layers.** `n_layers_local_decoder` 4 -> 7, giving a 1/7
  split. Follows Meta's encoder-light/decoder-heavy budget (1/9 at 400M-1B, 3/7 at 2B-8B):
  the decoder turns a patch latent back into individual bytes and, unlike the encoder, has no
  hash n-gram embeddings to lean on. Costs +1.77M parameters and 193 vs 146 ms/step. Adopted
  on the published architecture, not on a local quality measurement -- held-out loss does not
  separate 1/4 from 1/7 at this scale (see the noise floor below).

- [x] **Local encoder cut to 1 layer.** `n_layers_local_encoder` 4 -> 1, matching Meta's
  400M/1B configuration now that hash n-gram embeddings are in. 3.4x on the encoder forward,
  1.19x end to end.

  A/B at 600 steps on the repo's own source as a byte corpus, 13-15M parameters, held-out
  loss on a 10% split -- runnable only after the NaN fix below, since 4 encoder layers used
  to die on the first update:

  | encoder / decoder | params | train | held-out | ms/step |
  |---|---|---|---|---|
  | 4 / 4 (old default) | 15.04M | 0.8811 | 3.0982 | 177 |
  | **1 / 4 (new default)** | 13.46M | 0.8688 | 3.0465 | **146** |
  | 1 / 7 (Meta's shape) | 15.23M | 0.8622 | 3.0786 | 193 |

  **These held-out numbers do not separate the configurations.** Re-running the 1/4 config at
  three seeds gave 3.0635 / 3.1909 / 3.0529 -- a spread of 0.138 against a 4-vs-1 gap of
  0.052. The speed column is solid; the quality column is noise. Ternary vs full precision at
  1 encoder layer is the same story: 3.0771 vs 3.0950, a 0.018 gap inside a 0.138 band.

  The cause is the corpus, not the seed: 1.07 MB against 600 x 8 x 512 = 2.4M bytes of
  training, so 2.3 epochs and heavy overfitting (train 0.87, held-out 3.05). A real
  comparison needs a corpus large enough to stay in one epoch, and several seeds. Until then
  the 1-layer encoder rests on Meta's architecture plus 1.19x measured throughput, and the
  honest statement is that no quality claim -- better *or* no worse -- is supported.

- [x] **FIXED: L2 norms with a NaN gradient at zero.** `mx.linalg.norm` differentiates to
  `x / ||x||`, which is 0/0 at the origin. The code guarded the *result* --
  `x / mx.maximum(mx.linalg.norm(x), eps)` -- which fixes the forward and does nothing for
  the backward: `maximum` multiplies the already-NaN cotangent by zero, and NaN survives
  that. Six sites in `mlx_model.py`, now `_safe_norm` / `_safe_normalize`, which put eps
  inside the square root.

  This was the divergence. Localised by dumping which parameter gradients went non-finite
  first: everything downstream of the global backbone was clean, `blocks.1` had NaN on
  exactly `path_down`, `path_up` and `path_conv_weight` while `qkv`, `out` and `path_beta`
  stayed finite -- and those three are precisely what forms the PaTH Householder vector in
  `_path_vectors`. A collapsed activation (encoder_patches std 2.6e-5) drove one of those
  vectors to exactly zero and the NaN propagated back through every parameter feeding it.
  Depth mattered only because more encoder layers made the collapse more likely.

  Also resolves `test_blt_mlx_optimization.py::test_training_survives_the_quantisation_ramp[True]`,
  which had been failing in full-suite order for the whole session with the same signature.

- [x] **FIXED: the identity FFN mid was not an identity in the forward pass.** Every site
  setting `mid.weight = eye(N)` -- torch and MLX `TernaryMLP`, `MLXHybridBlock.mid`, and both
  RFMoE experts -- was defeated by ternarisation. `effective_weight` scales each output
  channel by `mean(|row|)`, and an identity row is one 1 and N-1 zeros, so the scale is `1/N`
  and the quantised weight came out as `eye(N)/N`: a 1/1024 attenuator, not a pass-through.
  A signal through the mid arrived at std 0.000977 against 1.0 in.

  Fixed by initialising `eye(N) * N`, which makes `mean(|row|) = 1` so the quantised weight is
  exactly `eye(N)`, and pinning that layer's weight mix -- the straight-through blend only
  means anything when raw and quantised share a scale, and here they differ by N.

  Two follow-ons. The STE is now `stop_gradient(q) + (w - stop_gradient(w))` rather than
  `w + stop_gradient(q - w)`: same value, same identity gradient, but the old form computed
  `q - w` with `w ~ N` against `q ~ 1` and lost most of its significant digits. And three
  tests asserted the *raw* weight was `eye(N)`, which is what let this survive -- they now
  check the effective weight.

#### NanoGPT-speedrun audit

Full pass over modded-nanogpt's 86 records (KellerJordan/modded-nanogpt, read 2026-07-31).

**Already in this repo.** R2 rotary embeddings; R3/R4 Muon (as MUD, a triangular-whitening
variant, plus cautious masking); R5 zero-init output projections (`out`/`down` x 0.01) and
QK-norm; R10 bf16 activations; R13 attention-window warmup (`--initial-blocks` /
`--final-blocks`); R20 merged QKV weights and batched Muon (batched 64-row block whitening);
R53 multi-token prediction; R62 bigram hash embedding (Engram, a stronger hashed-n-gram
version); R73/R77 hyperconnections (Hyperloop); R11 U-net skip connections (approximately —
Kimi AttnRes does depth mixing over a residual stream).

**Adopted in this pass.** R8 untied embedding/head; R37 cross entropy at the logits' dtype
(3-4% on the step, measured isolated: 2403/2245 vs 2494/2308 ms; peak memory unchanged
because MLX frees the fp32 copy before the peak); R43/R50 Cautious Weight Decay; R19/R72
LR decays to a floor rather than to zero; R26 long cooldown fraction (their `cooldown_frac`
is 0.45-0.60, `--lr-schedule wsd` enforces >= 0.1 and documents ~0.4).

**Not applicable.** FP8 *weights* for the head / MLP up-projection (R19, R84) — weights
here are ternary. MLX BitNet *activations* now *are* native fp8 e4m3 (`mx.to_fp8`).
Triton kernels (R27, R59, R60, R79) — would be Metal kernels, and the fused-FFN M=1
decode kernel already exists. Flash Attention 3 (R29). All the
distributed-communication records (R6, R22-24, R36, R71) — single device. PyTorch version
bumps.

**Worth doing, in value order:**

- [x] **NorMuon / mud-neuron-norm — rejected.** NorMuon (arXiv:2510.05491) adds a
  per-neuron second-moment rescale after Muon's polar step. MUD already replaces that
  polar step with cheaper triangular whitening; a stateless neuron-row re-normalise was
  tried as ``--mud-neuron-norm``. Small A/B (1.50M, 100k tok, softcap=30) **regressed**
  ~0.04 val CE (3.240 → 3.282 at step 150). Code removed; old checkpoints that saved
  ``neuron_norm`` still resume (field dropped on load). EMA "C-NorMUD" not worth building
  unless a medium-scale run shows clear tall-matrix undertraining.
- [x] **Logit softcap (R9, R18, R54).** Implemented as Gemma/speedrun form
  ``cap * tanh(z / cap)`` (not the later sigmoid variant). Train-only; eval CE stays
  uncapped. Wired in `training/losses.py` + `mlx_train.create_gradient_step`; CLI
  `--logit-softcap` (default **30** after A/B). Coexists with z-loss (z-loss on capped
  logits).

  **Small A/B (2026-08-05, same 1.50M setup as DyT, seed 1337, 100k tokens):**

  | step | softcap=0 val (ppl) | softcap=30 val (ppl) |
  |---|---|---|
  | 50 | 7.534 (1870) | **7.509 (1825)** |
  | 100 | 3.791 (44.3) | **3.737 (42.0)** |
  | 150 | 3.261 (26.1) | **3.240 (25.5)** |
  | final train | 3.183 | 3.165 |

  Modest but consistent win on uncapped val CE; no throughput regression (~14s both).
  Logs: `runs/softcap_ab/`. Default on at 30; `--logit-softcap 0` restores old behaviour.
- [ ] **Tie early, untie at 2/3 of training (R51, R53).** The current head-tying default here
  (untied from step 0) matches R8-R50. Their later refinement re-ties (R51) and then splits at
  2/3 through the run, copying optimizer state from `lm_head` to `embed` at the split. Needs a
  mid-run parameter and optimizer-state transition, so it is real work, not a flag.
- [x] **Per-head-pair / MUD block-size vs head_dim (R80).** No-code A/B on
  `--mud-block-size` for head_dim=32 (h128 / 4 heads). Logs: `runs/mud_block_ab/`.

  | step | b32 (head_dim) | b48 (misaligned) | b64 (old default) |
  |---|---|---|---|
  | 50 val | **7.429 (1684)** | 7.460 (1737) | 7.511 (1828) |
  | 100 val | **3.670 (39.3)** | 3.691 (40.1) | 3.736 (41.9) |
  | 150 val | **3.209 (24.8)** | 3.216 (24.9) | 3.242 (25.6) |
  | final train | **3.109** | 3.131 | 3.167 |
  | wall | **13.5s** | 14.3s | 14.3s |

  Smaller blocks win; ranking b32 > b48 > b64 (not pure "alignment only" — 48 sits
  between). **Default `--mud-block-size` → 32** (torch+MLX+optim). Large-width recipes
  may still pass 64 if CMUD step time matters (`run_mlx_1b.sh` keeps explicit 64).
- [ ] **ReLU^2 MLP (R5).** Two matmuls instead of SwiGLU's three (here four, with the square
  `mid`). A real FLOP cut, but the identity-initialised `mid` is a deliberate design here,
  so this is an architecture A/B rather than a swap.
- [ ] **Value embeddings (R14-R17, R55, R63, R65, R70).** Seven records' worth of tuning and
  one of their largest architectural wins: per-token learned V injected as an alternative
  value stream, adding capacity without FLOPs. Needs token ids, so for BLT it belongs in the
  byte-level encoder rather than the patch-level global model.
- [x] **Batch-size schedule (R46) and max_seq_len schedule (R72).** Wired in ``mlx_train``:
  ``--initial-micro-batch-size`` / ``--batch-growth-ratio``, ``--initial-sequence-length``
  / ``--seq-growth-ratio``. Live stream mutation; token-budget step estimate for LR.
  Seq snaps to nearest multiple of ``--path-window-size``. **Batch default 1→4**
  (peak ``--micro-batch-size`` 4); seq schedule still opt-in (initial=None).
  - **2M** (`runs/batch_seq_ab/`, 100k tok): batch 1→4 best val (**2.417** vs fixed
    2.598) but ~2× wall; seq 64→128 mid; both ≈ batch slower.
  - **540.5M** (`runs/batch_seq_500m_ab/`, 100k tok, h1024 `8+16×1+8`, seed 1337):
    | arm | wall | late tok/s | last3 train | last val |
    |---|---|---|---|---|
    | fixed b1 a2 s128 | 583s | 176 | 2.28 | 4.01 @90k |
    | seq 64→128 | 854s | 179 | 2.72 | 3.97 |
    | batch 1→2 a1 | 629s | 226 | 2.25 | 5.66 |
    | batch 1→3 a1 | 526s | 304 | 2.24 | 4.25 |
    | batch 1→4 a1 | 462s | 365 | 2.26 | 3.37 |
    | batch **1→6** a1 | **386s** | **493** peak | 2.31 | **2.64** |
    | batch **1→8** a1 | **342s** | 488 peak | **2.10** | **2.39** |
    | batch 1→12 a1 | 535s | thrash ~93 late | 2.17 | **2.29** |
    Peaks b3–b12 all fit (ckpt). **Wall sweet spot ≈ 1→8** (~41% faster than
    fixed); 1→6 close. 1→12 fits but **memory thrash** (tok/s collapses past
    ~b7–11) → slower wall despite best late val. 1→2 too mild. Val 2-batch
    noisy but larger peaks look more stable here. Still **opt-in**.
  - **1.014B** (`runs/batch_seq_1b_ab/`, 100k tok, h1024 `8+48×1+8`, seed 1337):
    | arm | wall | late tok/s | last3 train | last val |
    |---|---|---|---|---|
    | fixed b1 a2 | 1199s | 88 | 2.19 | 3.17 |
    | batch **1→4** | **1024s** | **122** | 2.26 | 3.23 |
    | batch 1→6 | 1805s | thrash **~27** | 2.28 | **2.77** |
    Peak b4/b6 both probe-OK. **1→4 still wins wall** (~15% faster than fixed).
    **1→6 thrash on 1B** past ~b5 (tok/s 150→20) — probe peak is fine but sustained
    full-run is not. Prefer **1→4 at ~1B**, 1→6–8 only if memory headroom like 540M.
- [x] **Drop the first MLP layer (R30) and the first attention layer (R35).** Flags
  ``--skip-first-prelude-mlp`` / ``--skip-first-prelude-attn``; A/Bs did not adopt
  (MLP flat speed + slight loss; attn faster but clear quality regression).
- [x] **Update the elementwise optimizer only every other step (R39).** Wired as
  ``--clion-interval``; A/B did not beat every-step (see lowest-risk section).
- [ ] **Smear token embeddings one position forward (R34).** Very cheap, but Engram already
  supplies a much stronger version of the same signal — low expected value here.

Superseded detail from the earlier pass:

- [x] **Untie the LM head from the embedding and give the embedding its own rate.**
  Default is now untied (`tie_word_embeddings=False`, `--no-tie-word-embeddings` on the MLX
  trainer); `MLXBitNet.logits_from` is the single place that knows which. CMUD gained a
  third group so the token-indexed tables — input embedding, loop embedding, Engram tables
  and the untied `lm_head` — run at `--embedding-learning-rate` while MUD keeps the body,
  matching the speedrun's split. The torch side (`split_parameters_for_cmud`) routes
  `lm_head.weight` the same way, and `mlx_convert` maps PyTorch's single C-Lion group across
  the two MLX groups. Costs 16.8M params at vocab 32768 / hidden 512 and ~nothing in step
  time: 2,405 vs 2,829 ms fwd+bwd at batch 4, peak 20.31 vs 20.27 GB. Checkpoint
  compatibility deliberately not preserved — see the README note.
- [x] **Sweep `--embedding-learning-rate`.** 2M A/B (`runs/emb_lr_ab/`): 10× best,
  30× overshot. 540M: 10× blew val; 5× stable (`runs/emb_lr_500m_ab/x5`). **Default
  now 4× body** for stability margin. Explicit absolute rate still overrides.
- [x] **Decide the attention-window curriculum direction.** Default was 8→16 blocks
  (window shrinks). A/B 2M, seq 128 (`runs/attn_window_ab/`): grow 16→4 slightly beat
  shrink 4→16 on val@150 (2.597 vs 2.606) and wall (16.5s vs 17.8s); fixed wide 4→4
  was fastest (13.4s) with similar val. **Default now 16→8** (grow windows).
- [x] **Momentum warmup in MUD (R9, 0.85 -> 0.95).** Wired: live momentum is an
  ``mx.array`` arg to ``apply_step`` (compile-safe). Linear ramp over LR warmup via
  ``--mud-momentum-start`` (default **0.85**) → ``--mud-momentum`` (0.95). A/B 2M
  (`runs/mud_mom_warmup_ab/`): val@150 **warmup 2.597** vs fixed 2.602; train final
  2.505 vs 2.507. Small consistent win → default on.

### BLT as the main model

- [x] **Resolved: the NaN was a missing quantisation ramp, not CMUD.** Bisected to 4-bit
  *activation* quantisation from a cold start: at `activation_mix=1.0` from step 0 the
  model collapses to uniform output after one update (loss lands exactly on ln(vocab))
  and NaNs on the next, at every width, learning rate and optimizer variant tried.
  Ternary weights are innocent -- `weight_mix=1.0` with `activation_mix=0.0` trains fine.
  Historical: `mlx_train.py` ramped `--stage1-activation-mix-start`; BLT did not.
- [x] **Resolved by 8-bit activations, then superseded.** Residual instability was
  specific to 4-bit absmax fake-quant. 8-bit trained (5.674 -> 5.561) at the same
  wall-clock because fake-quant left the tensor float. **2026-09:** absmax fake-quant,
  mix ramps, `--final-activation-bits`, and `activation_bits` are gone. Ternary STE
  is on from step 0. MLX BitNet activations are native fp8 e4m3 (`mx.to_fp8` /
  `mx.from_fp8` + STE; `from_fp8` has no VJP). BLT `MLXHBitLinear` activations stay
  full precision. Old mix/bit checkpoint keys still load and are dropped
  (`migrate_quant_config` / `RETIRED_CONFIG_FIELDS`).
- [x] **BitNet activation width defaulted to 8, then dropped.** See 2026-09 native
  fp8-e4m3 note above. Checkpoints that saved `final_activation_bits: 4` still load;
  the field is ignored.

- [ ] **Padding is not inert for the BitNet backbone.** Zero-length patches perturb it:
  measured drift 0.0 / 1.4e-3 / 2.2e-1 at 1 / 2 / 8 layers, the last a relative error of
  1.0. It does not grow with the amount of padding, so a small perturbation is being
  amplified through depth. Originally blamed on 4-bit absmax fake-quant (a step
  function -- one flipped bucket cascades); that path is gone. Re-measure under
  native fp8-e4m3 before treating it as the same bug. Worked around by patching to a
  fixed count (`patches_per_sequence`) so no padding exists; worth finding the real
  cause, since it also means the backbone's output depends on sequence length in a
  way it probably should not.
- [x] **Hash n-gram embeddings in the local encoder.** Landed (`blt/ngram_hash.py`,
  `MLXHashNgramEmbedding`); Engram still cannot follow BLT into the global model
  (patches have no ids). See throughput-pass note above.
- [ ] **Deduplicate HBitLinear.** Three implementations: `layers/h_bitlinear.py` (torch),
  `mlx_model.py` (BitNet MLX), `blt/mlx_layers.py` (BLT MLX). Weight STE maths still
  match (abs-mean ternary + `sg(q)+(w-sg(w))`), but BitNet MLX now also does native
  fp8-e4m3 STE in `prepare_input`, plus weight pinning and packed ternary kernels
  that BLT's layer lacks. BLT activations stay full precision on purpose. Blocker is
  no longer `activation_bits` (removed); it is that BitNet's layer takes
  `MLXBitNetConfig` and the fp8 path is BitNet-only. The two MLX transformer blocks
  are *not* redundant: BLT's plain SwiGLU block is right for the local encoder/decoder,
  where PaTH and Infini would not be.

### BLT generation performance

- [ ] **Deferred: evaluate BLT-S self-speculation once a BLT student is trained.** BLT-S
  (Kallini et al., *Fast Byte Latent Transformer*, arXiv:2605.08044, §5.1) lets the local
  decoder draft past patch boundaries against the last available latent; one full forward
  re-patches the candidate and accepts bytes up to the first mismatch. Under greedy decoding
  the output is byte-identical to plain autoregressive decoding, so it costs no quality —
  the paper reports the same BLEU/pass@1 to two decimals at every window k, at both 1B and
  3B. It is inference-only: no architectural change, no retraining. `blt/generate.py`
  implements it behind `speculation_window`; `GenerationStats` reports the per-component
  forward counts needed to judge it. **Blocked on a trained `StudentEntropyModel`, not on
  code.** The whole saving is skipped global-model passes, and the baseline already runs the
  global model only once per patch, so the win collapses as patch length grows. With the
  current 9.38M encoder / 67.12M global / 9.64M decoder split the ceiling is
  `patch < 1.14·(k+1)`: k=8 can win only below patch 10, k=4 only below 5.7. At the
  `patch_size=4` default (lowered from 6 on 2026-07-30 to sit nearer Meta's ~4.5-byte
  teacher) best case at 100% acceptance is 31% for k=8 and 40% for k=16, with break-even
  acceptance at 66% / 58% against the 91% / 77% the paper measures. Finer still would help:
  at patch 2 the ceiling is 54% and break-even drops to 40%. So this is worth revisiting
  only if the trained student patches at roughly 2–4 bytes, BLT's actual design point. Note large patches and BLT-S are substitutes, not complements — both buy speed by
  running the global model less, and coarser patches pay for it in quality. Measure
  `GenerationStats.bytes_per_global_pass` and `acceptance_rate` on the trained model rather
  than assuming these projections hold.
- [x] **Add a KV cache to the BLT MLX decode path.** Encoder/decoder self-attn `prefill` /
  `extend` with K/V cache; draft loop keeps caches across bytes and invalidates after each
  global pass. Hash n-grams still embed over the full prefix (lone-tail embed was wrong).
  Interleaved A/B on h256 / 1+4+4, prompt 32 + 64 new, both modes pinned, M1 Max: no-cache
  109 B/s vs cache 154–157 B/s (**~1.43×**). Byte-identical to torch generate. Batch-1 still;
  torch `blt/generate.py` not yet ported.
- [ ] **Deferred: BLT-D / BLT-DV block diffusion.** Same paper, §3 and §5.2. Much faster than
  BLT-S (up to 86% bandwidth reduction at block 16) but requires retraining with a block
  diffusion objective and costs real quality: at 1B, best-setting D-8 loses 14% BLEU on
  FR→EN, 20% on DE→EN, and 38–39% pass@1 on HumanEval/MBPP; D-16 loses up to 52%. DV
  recovers part of it and is not even monotonic (DV-4 scores below D-4 on HumanEval). Table 1
  shows 3–8 points on the likelihood benchmarks before decoding starts. Not worth it unless
  generation speed becomes the binding constraint and the quality loss is acceptable.

#### Performance backlog (2026-08-04 audit)

Prioritized after the BLT + BitNet throughput pass. Byte-level encoder/decoder still own ~⅔ of
forward time; generation is O(L²) without a KV cache; several NanoGPT-speedrun knobs and
default gates remain unmeasured. **Bench after each big change; commit between goals so
regressions can be reverted.**

**2026-09-06 audit: remove repeated work before adding kernels.**

These are source-backed candidates, not measured speedups. The audit inspected the
current worktree, including uncommitted changes, without modifying implementation files.
Suggested first batch: bounded draft embeddings, patcher bookkeeping, and corpus indexing;
then compiled-decode warmup and frozen-latent K/V reuse. Historical results below remain
separate from this audit.

**5M-token A/B (2026-09-06, M1 Max):** equal-token MLX BitNet, 8.53M, `2+4×4+2`,
seq 1024, batch 1→8, seed 1337. Baseline `a40c3bb` first, current second.

| arm | wall | e2e tok/s | median late tok/s | last train | last val PPL |
|---|---|---|---|---|---|
| baseline | 526.4s | 9,576 | 10,483 | 2.343 | 4.442 |
| current | 535.4s | 9,372 | 10,199 | 2.349 | 4.446 |

Train is **0.98×** (noise / second-arm thermal). Tokenizer cache is the only BitNet
train-path change; data was already a few ms of a multi-second step. Quality matched.

Follow-up interleaved BLT generate (h256, 1+4+4, prompt 32 + 256 new, 6 pairs):
geo **197.5 → 210.0 B/s (1.06×)**; 1.04× if pair 1 is dropped as cold. Not 500M+.

- [x] **Remove dummy prefills from MLX compiled decode initialization.**
  Compile against the incoming cache and consume the first real decode; no dummy
  prefill or discarded dummy token. Lazy per-open-len specialization and
  compile-error fallback are unchanged. Unit-tested; 500M+ cold/warm A/B not run.
- [x] **Bound BLT draft embedding work to the required n-gram suffix.**
  Draft extend embeds only the final `max(ngram_sizes)` bytes (1 when n-grams
  are off). Short prefixes, custom sizes, and torch generation parity are covered.
- [x] **Cache BLT cross-attention projections of frozen draft latents.**
  `_DraftCache` keeps prepared latents plus per-layer K/V (values at k=1) for the
  draft lifetime and drops them on global refresh / speculative rollback. Existing
  SDPA path kept. Unit-tested; bytes/s vs prefix length not measured at 500M+.
- [x] **Route known-unpadded BLT batches through existing windowed attention.**
  The trainer identifies unpadded corpus/teacher-cache data once on the host.
  Explicit `unpadded` flags reach both local stacks; pooling/loss/global masks
  remain intact. Fixed an intermediate implementation that treated explicit None
  as "use the original mask" and silently disabled chunking. Whole-model dispatch,
  logits, gradients, and suffix-padding regression tests pass.
- [x] **Reuse PaTH solve results and restrict speculative verification to new queries.**
  `path_chunk_with_state` returns T and accepts `query_start`; extend retains its
  one solve and computes only appended query rows. Aligned-vector, rejection,
  continuation, and Infini chunk-boundary tests pass. At 593.81M physical parameters,
  an eight-token extension at open length 47 measured 63.75 → 59.15 ms (1.08×).
- [x] **Batch independent PaTH local chunks during generation prefill.**
  Complete chunks share `_batched_path_chunks`; the remainder is solved separately.
  Infini reads/writes retain chronological order. At 593.81M, 256-token prefill
  measured 190.81 → 138.24 ms (1.38×), with peak memory 2.433 → 2.461 GiB.
  The 32-token prompt was unchanged (53.15 → 53.40 ms).
- [x] **Evaluate avoiding old-old PaTH products during last-query decode.**
  Implemented border-appended WK with cache clone/flatten/rollback support, but
  **disabled by default**: 593.81M eight-token decode measured 260.07 → 262.31 ms
  while retaining another 7.39 MiB at open length 55. Available for profiling via
  `attention.cache_path_products = True`. Kept the separate batched-matmul T border
  update: 267.31 → 262.95 ms in the same setup (1.02×, modest). Neither change
  makes all decode work linear; stable triangular solves remain in use.
- [x] **Replace entropy-patcher fixpoint and fixed-count bookkeeping.**
  `cap_patch_lengths` is one prefix scan plus cap-multiples in each original
  interval (torch mirror too). Fixed-count `predict_patch_lengths` uses
  `ceil(j*L/P)` widths; no host count extract or `[B,P,L]` membership. Cap still
  disabled at `max<=0`; fixed-count still precedes the cap.
- [x] **Make mmap corpus index metadata proportional to files, not sequences.**
  `ByteCorpus` stores per-file counts and a cumulative; `np.searchsorted` plus
  `local * stride` recovers starts. Sampling order, custom strides, skipped short
  files, file boundaries, and dropped tails preserved.
- [x] **Make MLX compiled-inference weight policy consistent.**
  Dense pins now suppress `_packed_weight`, so compiled M=1 decode uses the
  selected dense pin instead of live-packing. Packed pins still take the fused
  path. Compile-failure fallback still re-pins packed. 500M+ packed vs compiled
  A/B not run.
- [x] **Compile BLT clipping/optimizer application separately from gradients.**
  Compiled apply captures model/optimizer state and receives the dynamic LR scale;
  gradients are materialized before apply, including accumulation. CMUD and Adam
  update/norm/state parity is covered on identical gradients. Optimizer masters are
  initialized from parameters in eager mode too: lazy MLX initialization otherwise
  used gradients as master weights on the first update.
  At 629.00M physical parameters, the combined windowed/compiled path measured
  **1.52×** at 128 bytes (0.844 → 0.556 s/update; 151.7 → 230.4 B/s) and **1.40×**
  at 1024 bytes (1.079 → 0.769 s/update; 949.4 → 1331.3 B/s). Five interleaved
  samples per mode after cold tracing and two warmup rounds, BF16 storage with
  FP32 projections (corrected in the September 7 follow-up), batch one,
  fixed synthetic corpus, all ingestion/gradient/optimizer synchronization included.
  Peak memory rose 8.924 → 9.648 GiB at 128 bytes but fell 10.944 → 10.645 GiB
  at 1024 bytes. Windowing alone was timing-neutral at this batch, saving 0.300 GiB
  on the long sequence. Measurements use separate processes per length: the initial
  multi-length process retained old compiled state and gave noisy, inflated peaks.
- [x] **Cache deterministic second-stage tokenizer patches.**
  Per-instance token-ID cache; returned lists are copies. First-stage tokenization,
  merge order, special tokens, and Unicode round-trip preserved.
- [x] **Serialize periodic checkpoints once instead of twice.**
  PyTorch uses atomic hard-link replacement (copy fallback). MLX publishes relative
  symlinks, committing the model pointer last; resume/generate resolve it once and
  derive all sidecars from the numbered path. This prevents mixed-state loading if
  alias updates are interrupted. MLX writes through temporary files, and numbered
  MLX snapshots reject overwrites. Alias updates do not serialize weights/state.
  Tests cover interruption, loading, and overwriting last without changing numbered
  files. Retention must preserve the numbered target of an MLX last alias.
- [x] **Port incremental BLT encoder/decoder KV caching to PyTorch generation.**
  Drafts retain both local stacks' self-attention caches and frozen cross projections,
  use bounded n-gram suffixes, and discard caches on refresh/rejection. Both backends
  now also handle multi-query extensions causally with correct sliding-window history.
  Greedy/speculative parity, custom n-grams, patch boundaries, and EOS tests pass.
  Production-scale PyTorch generation latency has not been measured.
- [x] **Support activation checkpointing for PyTorch Kimi AttnRes mode.**
  Layer checkpoints snapshot immutable tuples of stream tensors and host bookkeeping;
  loop checkpoints create streams inside recomputation. No stacking/copying the entire
  completed history or GPU scalar reads for stream bookkeeping. Checkpoint regions
  isolate effective/grouped weight caches for identical forward/backward operation
  counts and restore Infini state. Output/gradient/memory parity passes for layer/loop,
  group sizes 1/2, dense/RFMoE, and already-initialized banks. Capacity/throughput effects
  still need a representative PyTorch hardware benchmark.
- [x] **Reuse grouped PyTorch RFMoE weights and quantify padding waste.**
  Forward-scoped grouped ternary stacks are reused across recurrent executions, with
  separate checkpoint-region scopes. Logs now include `rfmoe_padding_waste` beside
  density. Repeated-use gradients, expert append, and idle routing tests pass; no
  bucketed/ragged rewrite or claimed production throughput gain.

September completion verification: full repository suite passed (732 tests before the
six additional optional-WK cases; those pass too). Reproducible PaTH harness:
`benchmark_performance_audit.py --pairs 4` (593.81M, BF16, 40 physical/executed layers,
M1 Max, window 64, pinned dense weights, eager inference). Four warmed interleaved
pairs per case with explicit evaluation; cold samples reported separately. Synthetic
weights measure runtime, not quality/acceptance. `benchmark_blt_audit.py` measures
raw-byte ingestion through CMUD at short/long sequences; neither harness runs training
quality experiments or substitutes for a trained checkpoint evaluation.
Raw records: `benchmarks/2026-09-06-path.jsonl`, `benchmarks/2026-09-06-blt-short.jsonl`,
and `benchmarks/2026-09-06-blt-long.jsonl`. BLT samples continue training across arms;
losses are logged to check finiteness, not compared as a quality A/B. Validation and
checkpoint pauses are outside these step timings; checkpoint serialization reduction
is checked structurally and by regression tests, not timed at production scale.

### September 7 performance follow-up

- [x] Preserve MLX BLT weight/activation dtype through ternarization and pinned
  inference weights. CE/KL/MTP loss calculations use FP32. The September 6 BLT
  measurements labeled BF16 used BF16 parameter storage but FP32 projections.
- [x] Expose `TrainingConfig.mud_eight_bit` and `mud_master_dtype`, also available
  as `--mud-eight-bit --mud-master-dtype bfloat16` in `blt.mlx_train`. Keep FP32
  MUD state as the default: compact state learns in the regression smoke test,
  but long-run quality equivalence has not been established. Model exports carry
  training settings; this does not add optimizer resume support.
- [x] Use unpadded windowed local attention for MLX generation refresh and
  verification, retaining explicit byte masks for pooling/global attention.
- [x] Share encoder prefill with draft initialization and reuse verification
  encoder K/V after truncating rejected bytes and encoding the correction.
  Prepare decoder cross projections once, including PyTorch draft prefill.
- [x] Cache MLX entropy patcher K/V, absolute positions, and completed boundaries
  for each generation call. Score only appended/replaced suffixes; token prefix
  comparison handles same-length replacements and speculative rollback.
- [x] Pool trusted uniform patches with masked reshape/reduction, including
  partial tails and suffix padding. Arbitrary patch layouts retain membership
  pooling; supplied teacher patches never acquire an inferred uniform hint.
- [x] Bound each PyTorch attention-bias cache to 64 MiB and 128 entries (128 MiB
  combined), evicting by storage bytes and skipping oversized allocations.

Validation: **758 tests passed**, covering FP32/BF16/FP16 projection dtype and STE,
masked pooling outputs/gradients, incremental patching replacement/rollback,
cross-projection reuse, greedy/speculative bytes, compact-state learning, and
cache eviction. The benchmark uses **629,004,800 physical parameters** on M1 Max.
Random weights/corpus measure execution and finiteness, not trained model quality.

Reproduction: extract commit `3257f70` into a separate directory, then run
`benchmark_blt_followup.py --baseline PATH`. Training uses `--mode legacy`,
`--mode native`, or `--mode compact` with `--length 128` or `--length 1024`.
Generation uses `--workload generation`, optionally `--entropy` and
`--speculation-window 0`. Generation arms share one FP32 model, check identical
committed bytes, and alternate order for three warmed pairs after two warmups.
Training modes use independent processes with the same initialization and byte
order; two runs per mode reverse process order, each with three warmed samples.
All timed training steps include ingestion, gradient calculation, clipping, and
optimizer application; all measured outputs/state are explicitly evaluated.
Cold timings are separate. Validation/checkpoint pauses are outside these timings.
Training comparisons include a change from promoted FP32 to native BF16 compute.
Raw records live in `benchmarks/2026-09-07-*.jsonl`.

Training medians (seconds/update, bytes/s, maximum warmed peak GiB):

| Bytes | Previous FP32 projections | Native BF16, FP32 MUD | Native BF16, compact MUD |
| --- | --- | --- | --- |
| 128 | 0.5578 / 229.5 / 9.648 | 0.5435 / 235.5 / 9.648 | 0.5573 / 229.7 / 6.448 |
| 1024 | 0.7429 / 1378.4 / 10.644 | 0.7218 / 1418.7 / 9.648 | 0.7358 / 1391.6 / 6.448 |

Native BF16 is about 3% faster here. Compact MUD primarily saves memory:
optimizer arrays shrink **4.651 → 1.782 GiB**, with throughput close to the
previous implementation. Long-prefix speculative generation with uniform patches
measures **0.8266 → 0.8044 s** per 16 bytes (~3% faster); with a 4-layer, dim-256
entropy patcher it measures **0.6333 → 0.5731 s** (~10% faster). These runs use a
speculation window of four. The synthetic entropy threshold is 100 nats, so
boundaries come from the 32-byte cap; this isolates patcher execution cost and
does not model a calibrated patcher's acceptance rate. Uniform and entropy
patching produce different patch counts, so compare each only to its own baseline.
At the same 1024-byte prefix with entropy patching and ordinary greedy decoding,
16 bytes take **0.3506 → 0.2684 s** (45.6 → 59.6 B/s, ~31% more throughput).
Short-prefix uniform speculative generation is close to neutral:
**0.3429 → 0.3352 s** for 16 bytes (~2%). Generation memory peaks remain near
5.4 GiB because FP32 parameters and pinned weights dominate these cases.

Original audit verification: existing n-gram/windowed-attention tests passed (12 tests).
In-memory candidate checks passed 20 final-embedding cases (maximum absolute error 0)
and 269 patch-capping/fixed-count cases. These checks are not committed regression tests
and do not establish speedups; add focused regression coverage with each implementation.
No production-scale throughput benchmark was run during that original audit. Performance claims require at least
500M physical parameters, preferably 1B, with interleaved warmed A/B runs and explicit
MLX synchronization. For full-stack training, include raw-byte ingestion through optimizer
application; report bytes/s, seconds/update, memory, and validation/checkpoint pauses.
Keep rejected BLT QKV/gate-up fusion, multi-slot gather attention, monolithic backward/CMUD
fusion, and unstable Neumann-series PaTH solves out of this work unless new evidence warrants
revisiting them.

**Training throughput (Metal / M1 Max):**

- [x] **Rejected: fuse BLT QKV and SwiGLU gate+up.** Implemented both stacks (torch+MLX),
  bit-identical layout (per-row ternary scales), then measured. Decoder-shaped 7× block
  stack, batch 16 × 1024 × h512, interleaved A/B on M1 Max:

  | mode | fwd 7-block | train fwd+bwd | small launch |
  |---|---|---|---|
  | separate (baseline) | 411–421 ms | 1184–1307 ms | 23.5–23.8 ms |
  | fused QKV+gate/up | 411–421 ms | 1197–1198 ms | 22.7–23.2 ms |

  Steady-state train step: baseline 1184 ms vs fused 1197 ms — **noise / slightly
  slower**, not a win. Forward is flat. Shared `prepare_input` (already landed) was the
  real duplicate-work fix; fewer GEMM launches do not convert at these Metal sizes.
  Checkpoint rename churn not worth zero speedup. Reverted 2026-08-04.
- [ ] **Unify BLT `MLXHBitLinear` with BitNet's.** Inherit packed ternary matmul, fused M=1
  decode, and training-time `effective_weight` cache. Blocker: BitNet's layer takes
  `MLXBitNetConfig`; factor a shared protocol so both configs work. Torch `HBitLinear`
  can stay separate. Dense pin already landed separately (below).
- [x] **Pin BLT inference ternary weights.** `MLXHBitLinear.pin_inference_weight` +
  `MLXTernaryBLTModel.pin_inference_weights` (also forwards to BitNet global backbone).
  `blt/mlx_generate.generate` pins for the call lifetime. Interleaved A/B, h256 / 1+4+4
  layers, prompt 32 + 64 new bytes, uniform patch 4, M1 Max: unpinned 101–104 B/s vs
  pinned 140–145 B/s (**~1.39×** geo mean). Logit-identical to unpinned (max abs 0).
- [ ] **Step-scoped effective-weight cache on BLT training locals.** BitNet loop reuse
  measured +5.8% at 1B because the same block runs R times; BLT locals each fire once
  per forward so a per-step cache only helps under grad accum if the same graph reuses
  arrays. Measure before adopting; prefer full unify + packed path for train.
- [x] **Re-measured `--recurrent-quantized-matmul` (2026-08-04); keep default on.** Prior note
  claimed packed loses at every small training token count and only wins at full 1B. Fresh
  interleaved A/B on current kernels (train fwd+bwd; then: weight_mix=1, act 8-bit
  fake-quant — both retired; packed path now gates on seq ≥ 128 only):

  | setup | dense | packed | packed/dense |
  |---|---|---|---|
  | h256 L4×2 b4 s128 (512 tok) | 65.2 ms | 62.7 ms | **0.96×** |
  | h512 L4×2 b4 s256 (1024 tok) | 145.0 ms | 142.4 ms | **0.98×** |
  | h1024 L2×1 b1 s256 (256 tok) | 59.8 ms | 53.6 ms | **0.90×** |

  Isolated 1024→2048 GEMM still slows at ≥1024 tokens (1.10–1.12×), but end-to-end steps
  stay mildly faster with packed on — the old 52M “turn it off → 1.10×” result does not
  reproduce. Keep CLI default True with the remaining guard (`seq ≥ 128`). The
  `weight_mix ≥ 1` gate is gone (ternary STE from step 0). No scale gate flip.
- [x] **Wall-clock curricula:** batch R46 default **1→4**; seq R72 still opt-in.
  Attention-window direction decided: default **grows** windows (16→8 blocks).
- [x] **Drop first prelude MLP / first attention (R30/R35).** Implemented as flags;
  small A/Bs: MLP no speed win + slight quality loss; attn ~12% faster but clear
  quality loss. Defaults off.
- [x] **BitNet activation width → 8-bit default, then dropped.** 4-bit absmax collapsed
  after the ramp; 8-bit fake-quant was flat vs no-quant on train ms. **2026-09:** mix/bit
  ramps and `--final-activation-bits` removed. MLX BitNet uses native fp8 e4m3 STE;
  BLT stays full-precision activations. Old `final_activation_bits: 4` keys still load
  and are ignored.
- [x] **DiffusionBlocks on MLX** (`--train-mode dblock`). Embedding-space VE
  (arXiv:2506.14202): Huginn B=1 unique stack, 50 Euler evals independent of
  `--num-loops`; B>1 equal unique-layer slices. EDM-weighted CE on noised tokens;
  val is denoise-CE. Engram off, MTP off. Generate is full-window Euler, not AR
  decode. Not the MoE+token-diffusion local-serving bet in thread 3 below.

**Generation:**

- [x] **KV cache on BLT MLX decode** (see BLT generation performance). ~1.43× on top of pin.
- [ ] **Generate-only FFN simplification** for BitNet (skip or fuse mid when quality allows);
  scale Infini/PaTH geometry for probe models.

**Quality-per-token (not step ms):**

- [x] **Embedding LR sweep.** 2M (`runs/emb_lr_ab/`): 1× 3.497 / **10× 2.585** / 30× 4.061.
  540M: **10× val collapse**; **5× stable** (`runs/emb_lr_500m_ab/x5`). **Default = 4×
  body** (margin under 5×). Value embeddings / byte MTP still open.
  (Logit softcap done — default 30. mud-neuron-norm removed after A/B loss.)

#### Training efficiency from 2025–26 literature (2026-08-05)

Literature pass after the NanoGPT-speedrun audit and BLT throughput work. Goal: **faster
time-to-loss** (sample efficiency and wall-clock), not only inference tok/s. Split into
**best options** (highest expected leverage for this stack) and **lowest risk** (cheap to
try, hard to regress). Several items compose with MUD/CMUD, ternary BitNet, BLT patches,
and RFMoE already in-tree.

**Best options (highest expected impact):**

- [x] **MuonClip / QK-Clip — tried, no effect; removed.** Implemented post-update
  per-head Q/K weight rescale (Kimi K2 style) after MUD steps. Equal-token A/Bs at
  **2M** and **540.5M** (`runs/qk_clip_ab/`, `runs/qk_clip_500m_ab/`): under our
  QK-norm + short PaTH windows, max attention logits stayed ~5–8, so τ∈{30,100}
  **never fired**; wall and quality flat vs off. Code deleted; not worth carrying.
  Revisit only if S_max actually spikes at larger scale / longer context.
- [ ] **Keep pushing BLT patch coarseness + thinner global depth as first-class knobs.**
  Already the largest measured wall-clock lever on this machine (coarser patches ~+25%,
  thinner recurrent ~+44%, combo ~1.75× vs 48×3 p128). Treat as ongoing schedule: patch
  size / `patches_per_sequence`, global R and width, encoder/decoder depth — with
  equal-byte and equal-wall-clock A/Bs, not only step ms. Complements entropy patching;
  large patches and BLT-S are substitutes (see generation section).
- [ ] **Hybrid linear attention on the global path (Gated DeltaNet / KDA style).** 2025
  production pattern (Qwen3-Next, Kimi Linear): ~3:1 linear-state layers : full attention
  for long context at near-linear cost while keeping occasional softmax layers for hard
  dependencies. Best applied to BLT's **global** transformer (or BitNet recurrent core),
  not the tiny byte locals. Prototype: replace every 4th global block's full/PaTH attn
  with a Gated DeltaNet (or Mamba-2) block; measure train tokens/s, peak memory at long
  sequences, and loss vs dense baseline. Higher implementation cost than DyT;
  high ceiling if patch sequences grow. Refs: Gated DeltaNet (Yang et al.); Kimi Linear
  (arXiv:2510.26692); Raschka architecture comparison 2025.
- [ ] **RFMoE quality + fused grouped expert GEMM (train path).** Sparse capacity is the
  other 2025 default for quality-per-active-FLOP (DeepSeek-style fine-grained MoE + shared
  experts). We have RFMoE + Metal sparse kernel scaffolding; open work is (1) base-model
  density/quality after a real train, (2) fused grouped/padded expert body matmuls so
  sparsity wins wall-clock not only FLOPs, (3) shared+routed split / aux-free balance
  ideas where they map onto self-gating. Blocked on Phase 2+ base train (Status).
- [ ] **SOAP (or similar second-order) trial vs MUD at small/medium scale.** SOAP
  (Shampoo + Adam in eigenbasis) reports ~40% fewer iterations / ~35% wall-clock vs AdamW
  in large-batch LM pretrain. Heavier optimizer state than MUD; only interesting if
  step-efficiency beats MUD enough to pay memory. Run a fair equal-token A/B on ~50M with
  matched LR search before any production swap. Ref: Vyas et al. SOAP (ICLR / arXiv:2409.11321).

**Lowest risk (cheap A/B, additive, or free at decode):**

- [~] **DyT (Dynamic Tanh) as drop-in for residual-stream RMSNorms.** Implemented
  (`layers/dyt.py`, `MLXDynamicTanh`, `--norm-type {rms,dyt}`, `--dyt-alpha-init`).
  Replaces pre-attn/pre-mlp, final, subln, AttnRes, Engram, loop-HC, MTP norms; **QK-norm
  stays RMSNorm**. Paper: arXiv:2503.10622.

  **Small A/B (2026-08-05, M1 Max):** 1.50M BitNet, h128, 1+2×1+1, seq 128, 100k tokens,
  same seed/data/LR, full quant ramp, no Engram/MTP. Logs under `runs/dyt_ab/`.

  | step | RMS val loss (ppl) | DyT val loss (ppl) |
  |---|---|---|
  | 50 | 7.53 (1872) | 7.91 (2736) |
  | 100 | 3.79 (44) | 6.53 (682) |
  | 150 | **3.26 (26)** | 4.83 (126) |
  | final train | **~3.18** | ~4.32 |

  DyT started lower loss (~8.3 vs ~10.9) but **converged much worse**; grad norms stayed
  elevated (~6 vs ~0.8 late). Mean tok/s step≥20: RMS ~9.6k vs DyT ~7.6k (not faster on
  this size). Learned DyT α moved off 0.5 (see run). **Keep default `rms`.** Possible
  follow-ups only if motivated: LR retune for DyT, α init sweep, or DyT only on locals
  (BLT) while global stays RMS. Derf not worth it until DyT beats RMS.
- [x] **Logit softcap (speedrun R9/R18/R54)** — landed; default 30. See NanoGPT audit.
- [x] **`--mud-neuron-norm`** — A/B lost; **code removed** (see NanoGPT "Worth doing").
- [x] **Align MUD block size to head_dim (R80-style)** — A/B: default **32** beats 64.
  See NanoGPT "Worth doing".
- [x] **Wall-clock curricula** (batch-size R46, max-seq R72) — batch default **1→4**;
  seq opt-in (see NanoGPT "Worth doing"). Attention-window grow default already on.
- [x] **MuonClip QK-Clip** — tried at 2M + 540M; no effect (inert under QK-norm);
  **removed** (see Best options).
- [ ] **BLT-S self-speculation** — already implemented and deferred pending a trained
  entropy student (see BLT generation performance). Zero train risk; inference-only;
  quality-preserving under greedy. Revisit when student patches ~2–4 bytes.
- [x] **Drop first prelude MLP / first attention (R30/R35)** — flags + A/B; defaults off
  (see Training throughput backlog).
- [x] **Elementwise optimizer every other step (R39)** — implemented as
  ``--clion-interval`` (MUD every step; C-Lion every N).
  - 2M toy (`runs/clion_interval_ab/`): val@150 2.592 vs 2.603; no wall win.
  - **540.5M** h1024 `8+16×1+8` untied emb10× 100k tok (`runs/clion_500m_ab/`):
    wall **640.7s → 629.2s** (~1.8%); mean tok/s **160 → 168** (~5%); final train
    **2.453 vs 2.469**. val@50 **4.39 vs 4.01** (every2 better early); late val
    unstable both arms on this short budget. **Keep default 1** — modest speed,
    not a clear quality free lunch.

**Explicitly not prioritizing for train wall-clock (keep on ice):**

- **MLA (Multi-Head Latent Attention):** mainly KV-cache / long-decode; adopt if global
  patch context becomes long and memory-bound.
- **BLT-D / BLT-DV block diffusion:** large gen win, real quality cost + retrain — already
  deferred under BLT generation.
- **nGPT hypersphere residual stream:** strong sample-efficiency claims (4–20× fewer
  steps) but high integration risk with ternary STE / BitLinear; revisit only after DyT
  is settled (DyT A/B kept RMS default).

Refs (short): SOAP arXiv:2409.11321; DyT arXiv:2503.10622;
Gated DeltaNet / Kimi Linear arXiv:2510.26692; Fast BLT arXiv:2605.08044; nGPT
arXiv:2410.01131; Raschka "State of LLMs 2025" architecture comparison.

### BitLoom (H-Net + Looped MLXBitNet) optimizations

**BitLoom** is the union of H-Net's tokenizer-free dynamic chunking (`hnet/`) with the
looped `MLXBitNet` core (`hnet/mlx_main.py` -> `MLXBitNetMainNetwork`, PaTH + Infini +
Block AttnRes + Hyperloop recurrence + optional RFMoE).

Baseline smoke (2026-12-14, M-series Metal, 4.45M params, 1-stage Mamba-2 `stage_dims=(128, 256)`,
`MLXBitNet` `1+2×2+1`, `seq_len=256`, `batch_size=4`, 200 steps on 970 KB repo source,
`README.md` held out): 13.0s wall (~16.4–17.0k B/s), 0.34 GiB peak, train CE 5.80 → 1.72,
val BPB 8.29 → 4.00, learned compression 2.02x → 3.42x (target 4.0x), streaming decode 316 B/s.

**Training:**
- [x] **Freeze or skip dead `embedding` / `lm_head` inside `MLXBitNetMainNetwork`.**
  `MLXBitNetMainNetwork.__init__` freezes `backbone.embedding` (and `backbone.lm_head` if
  untied) so `HNetCMUD` allocates zero dead optimizer state (-133K dead params even at V=260;
  saves ~67–134M dead params if a 128k config is passed).
- [x] **Enforce `block_size=1` in `MLXBitNetMainNetwork` (Astra P0).**
  Rejects `block_size > 1` so Infini/PaTH partitions cannot shift with sequence/capacity
  length and break causality.
- [x] **Track capacity overflow & overflow-aware annealing, replace `mx.argsort` (Astra P0).**
  Replaced $O(L \log L)$ `mx.argsort` in `hnet/mlx_layers.py` with an $O(L)$ zero-sync
  prefix-sum scatter-add. Added `overflow_fraction` and `max_boundary_count` to
  `MLXChunkOutput` / `MLXStageMetrics` / trainer metrics; `active_capacity_factor_at`
  refuses annealing until observed rolling boundary peaks fit inside the annealed capacity.
- [x] **Align BF16 streaming parity (Astra P1).**
  Kept `MLXTernaryMamba2Block._ssd_chunked` and `MLXDeChunkLayer.step` EMA state in FP32
  (eliminating per-boundary BF16 rounding drift; 256-byte FP32 diff `1.79e-6`, BF16 diff
  `0.047` prior to knife-edge `|p - 0.5| < 0.005` ties).
- [x] **Wire looped-core fast paths, `loop_gate_warmup_steps`, `mud_momentum_start`, and sync-free accumulation (Astra P1/P2).**
  Added progressive loop curriculum (`min_loops`, `loop_curriculum_ratio`), `loop_gate_warmup_steps`
  so ponder reg doesn't dominate tiny initial CE gradients, `mud_momentum_start=0.85` so
  `mud_momentum_warmup` actually ramps `0.85 → 0.95`, and on-device metric accumulation with
  `mx.async_eval` across microbatches (single `mx.eval` per optimizer step).
- [x] **Optimize Mamba-2 outer shell and `HNetCMUD`.**
  Native grouped `mx.conv1d(..., groups=channels)` in `_causal_depthwise_conv`, cached
  `[Q, Q]` causal masks in `_ssd_chunked`, and fallback C-Lion routing for `loop_hc`,
  `span_cond`, and `loop_gate_proj`.
- [x] **Capacity bucketing for padded backbone compute (Astra).**
  Added overflow-aware multi-bucket `capacity_buckets` (`--capacity-buckets`, e.g. `1.1 1.25 1.5`)
  in `hnet/mlx_train.py`: dynamically picks the tightest bucket covering the rolling observed
  peak boundary count (at most 2–3 compiled graph shapes) and steps back up immediately on
  overflow spikes.
- [x] **Custom Metal kernels for scan + Mamba-2 streaming step (`hnet/mlx_kernels.py`, via Astra).**
  Implemented three custom Metal kernels (`bitloom_scan`, `bitloom_scan_vjp`, `bitloom_mamba_step`)
  with exact reverse-scan VJP, broadcast suffix reduction, and `USE_METAL` toggle against
  pure-MLX references (`tests/test_hnet_mlx_kernels.py`, 69/69 tests pass; max scan grad diff
  `3.81e-5`, 12/12 identical generation A/B pairs).
  Measured on Apple M1 Max (MLX 0.32.0, BF16, 4 enc/dec layers, 2 BitNet loops, batch 4×1024 B):
  - SSD inter-chunk scan fwd+bwd: `1.644 ms → 0.336 ms` (**4.89×**)
  - EMA dechunk scan fwd+bwd: `1.119 ms → 0.644 ms` (**1.74×**)
  - Fused Mamba-2 streaming conv+SSM step: `0.374 ms → 0.265 ms` (**1.41×**)
  - End-to-end BitLoom training: `23,093 → 24,464 B/s` (**+5.9%**)
  - End-to-end BitLoom streaming generation: `396.76 → 487.05 B/s` (**+22.8%**)

**Inference / Streaming Decode:**
- [x] **Compile both the fast outer byte step and the `inputs_embeds`/`loop_gate` core step (Astra).**
  Functionalized Mamba-2 outer encode/route and decode/head into `mx.compile` closures in
  `hnet/mlx_model.py` (`enable_compiled_decode()` / `disable_compiled_decode()`), extended
  `MLXBitNet.enable_compiled_inference()` in `mlx_model.py` with compiled `inputs_embeds` +
  `loop_gate` steps, and wired `compile_decode=True` into `hnet/mlx_generate.py` (preserving
  persistent warm sessions when pinned/enabled by the caller).
  Measured on M1 Max (BF16, 4 enc/dec Mamba-2, 6L×2-loop BitNet, 96 B, bit-for-bit match):
  - Pure MLX + Eager: `418.2 B/s` (`1.00×`)
  - Metal Kernels + Eager: `521.6 B/s` (**1.25×**)
  - Metal Kernels + Compiled (warm session): **`574.9 B/s`** (**1.37×** vs Pure MLX, **+10.2%** over Metal-only eager)
- [x] **Byte-level MTP speculative decoding in `hnet/mlx_generate.py`.**
  Added `extend_with_snapshots` (`hnet/mlx_layers.py`) and compiled batched `extend_with_hidden`
  (`hnet/mlx_model.py`) with O(1) cache snapshot rollback, wired into `hnet.mlx_generate.generate(..., speculative=True)`
  whenever `mtp_depth > 0`. Verifies `[y_0, d_1..d_K]` in one batched outer pass (single router
  host sync; invokes `MLXBitNet` only on verified boundary crossings) with exact greedy parity.
  Measured on M1 Max (BF16, trained 120 steps, `mtp_depth=3`, 22 real BitNet core passes over 96 B):
  - Compiled 1-byte decode: `466.5 B/s` (`1.00×`)
  - Compiled + MTP-3 speculative: **`693.6 B/s`** (**1.49×** on top of compiled+Metal; 71/71 accepted, 24 verify passes, bit-for-bit exact match)
- [x] **Unify packed ternary kernels for outer Mamba-2 projections.**
  Wired `prefer_packed` 2-bit ternary packing (`pack_ternary_weight` + `ternary_fused_linear_m1`
  at M=1 / `mx.quantized_matmul` at M>1) into `blt.mlx_layers.MLXHBitLinear`, exposed via
  `model.pin_inference_weights(prefer_packed=True)` and `generate(..., packed_outer=True)`.
  Measured on M1 Max (BF16, 4 enc/dec Mamba-2 `dim=256`, warm compiled decode, 96 B):
  - Outer weight footprint: `6,432 KiB → 904.5 KiB` (**7.1× smaller**)
  - Speed at `dim=256`: `596.9 B/s` (pinned dense) vs `421.1 B/s` (packed M=1) — launch-bound
    at small outer width since `mx.compile` fuses native GEMV better. Kept opt-in (`packed_outer=False`
    default) for memory-constrained / wider (`dim >= 1024`) deployments.
- [x] **Cache-consistent hard loop skipping (Astra).**
  Defined monotonic early-exit per-loop sparse cache semantics (`loop_skip_threshold > 0`):
  loop 0 runs on all chunks; loop `r >= 1` runs only on chunks with `g_k >= threshold` for all
  `1 <= k <= r` in both `MLXBitNet.prefill` (gathering active prompt chunks into loop `r`'s
  cache) and `MLXBitNet.inference_step` (skipping halted loops with zero FLOPs and untouched
  caches). Verified `< 1e-4` `prefill(full) == prefill(prefix) + step(suffix)` parity across
  heterogeneous per-loop `open_len` caches (`tests/test_hnet_mlx_main.py`).
  Measured on M1 Max (`6L 1+4×4+1` width-512 BitNet core, 24 chunks, BF16):
  - No skip (`thresh=0.0`, 96/96 loops): `345.2 ms` (`14.38 ms/chunk`, `1.00×`)
  - Adaptive skip (`thresh=0.80`, 60/96 loops, 36 skipped): **`230.4 ms`** (`9.60 ms/chunk`, **1.50×**)
  - Aggressive skip (`thresh=0.99`, 24/96 loops, 72 skipped): **`189.0 ms`** (`7.87 ms/chunk`, **1.83×**)

**BitLoom Architecture Synergies:**
- [x] **Surprise-gated adaptive looping** (`adaptive_looping=True` in `hnet/mlx_main.py`).
  Learned causal gate over `(log1p(prev_span), surprise)` modulates Hyperloop write-back
  per chunk and per loop (`loop_gate` in `MLXBitNet.hidden_states`, `prefill`, and
  `inference_step`), with exact streaming parity and optional `loop_gate_coef` ponder reg.
  *(Follow-up: optional hard early-exit skipping at inference when `g_r < threshold`.)*
- [x] **Nested MoD-Loop via prefix-sum chunk packing (#4: sparse training + inference loop parity).**
  Added `mod_loop_capacity` (e.g. `0.5`), `mod_loop_threshold` (`0.5`), and loop-0 hidden-state
  routing `hidden_loop_gate=True` (`loop_hidden_gate: Linear(main_dim, extra_loops)` conditioned
  on loop-0 folded state `h_0`, routed to C-Lion fallback in `HNetCMUD`) across `mlx_model.py`,
  `hnet/mlx_main.py`, `hnet/mlx_model.py`, and `hnet/mlx_train.py`. In loops `r >= 1`, training
  physically packs only active chunks (`g_r >= threshold`, monotonic effective nesting across
  loops) into fixed static capacity `align(ceil(M * cap^r))` via O(M) zero-sync prefix-sum index
  table (`.at[].add` on int32 indices) + gather-based float unpack (100% `mx.compile`-friendly,
  strictly causal), balanced by an H-Net-style `mod_ratio_loss` over smooth unclipped sigmoid
  surrogates (`--mod-ratio-loss-weight 0.03`). Inference (`prefill`/`step`, `batch_size=1`)
  automatically applies `mod_loop_threshold`, matching training `< 1e-4` in FP32 (and `< 1e-2` in
  BF16) across multiple `path_window_size` Infini flushes whenever thresholds/packing match and
  there is no static capacity overflow (verified for both `identity_path_gate=True` and `False`,
  plus exact greedy streaming `generate()` match).
  Controlled 4-arm A/B (M1 Max, BF16, 150 steps, `B=4, L=512`, seed 42, `README.md` val):
  - `R=2`: Dense `#2` `15,871 B/s` (`19.73s`, `0.75 GiB`, `4.357 bpb`) → MoD-Loop `#4` (`cap=0.5`, `h0-gate`):
    **`19,238 B/s`** (**+21.2%**), **`16.29s`**, **`0.66 GiB`** (**-12%**), `4.399 bpb`, `gate=0.500`, `ovf=2.0%`
  - `R=4`: Dense `#2` `10,569 B/s` (`29.38s`, `1.01 GiB`, `4.414 bpb`) → MoD-Loop `#4` (`cap=0.5`, `h0-gate`):
    **`17,573 B/s`** (**+66.3%**, faster than dense `R=2`!), **`17.71s`**, **`0.74 GiB`** (**-27%**), **`4.356 bpb`**, `gate=0.455`, `ovf=2.1%`
- [x] **Algebraic Identity-Transition PaTH (#2: zero train–inference mismatch within a PaTH window).**
  In loops `r >= 1` (`identity_path_gate=True`, `hard_concrete_gate=True`, default on in
  `MLXBitNetMainNetwork` / `build_bitloom`), driving a chunk's stretched hard-sigmoid monotonic
  gate `g_{m,r} -> 0.0` collapses all 6 stateful PaTH-FoX + Infini + Hyperloop transitions to
  exact algebraic identities: pointwise lag-0 `path_conv` (`_path_pointwise_mode`), `beta *= g`
  (Householder `I - 0·ww^T = I`), `log_forget *= g` (FoX decay `e^0 = 1`), off-diagonal causal
  key logit bias `log(g)` (`-1e4` at `g=0`, keeping diagonal `k==q` unpenalized so skipped rows
  never NaN softmax), Infini `sk *= g` (with zero-write `memory_initialized` guard), and
  Hyperloop residual `streams + g·(next - streams)`. Verified **`0.000e+00`** max diff between
  dense training forward (`g_m == 0.0`) and sparse hard-skip `prefill`/`step` (`threshold=0.5`),
  plus finite checkpointed gradients (`tests/test_hnet_mlx_main.py`).
- [x] **Span-aware chunk conditioning** (`span_conditioning=True` in `hnet/mlx_main.py`).
  Strictly causal `prev_spans` (`order[m] - order[m-1]`, tracked via `last_boundary_offset`
  in streaming `MLXStageCache`) + router boundary prob `p_t` feed a zero-initialized 2-layer
  residual MLP (`2 -> 32 -> main_dim`) before `MLXBitNet`.
- [x] **3-Stage H-Net + MoD-Loop as BitLoom default (`bitloom_config`, `build_bitloom`, CLI `--main-backend bitnet`).**
  - Short multi-domain 1- vs 2- vs 3-stage A/B (`4.10 MB`, `B=4×1024`, MoD `R=4`, M1 Max):
    - 1-Stage (`4.0×`, `5.31M`): `2.746 bpb`, `3.74×` comp, `21.6 KB/s` (`194.5s`, `1.14 GiB`), `166 B/s` gen
    - 2-Stage (`3.0²`, `5.89M`): `2.721 bpb`, `10.79×` comp, `31.6 KB/s` (`130.7s`, `1.01 GiB`), `256 B/s` gen
    - 3-Stage (`2.5³`, `6.29M`): **`2.707 bpb`**, **`17.59×`** comp, **`44.3 KB/s`** (`93.1s`, `0.99 GiB`), **`595 B/s`** gen
  - Long-horizon parameter-matched 2- vs 3-stage decision A/B (`24.58 MB`, `3,000 steps × B=8×1024`,
    `73.7 KB` disjoint Text/Math/Code val, `runs/bitloom_2v3_horizon/`):
    - 2-Stage (`6.09M`, `(128,224,256)`, `3.0²`): `2.371 bpb` (`T 2.166 / M 2.578 / C 2.368`),
      late-pos `2.382`, `9.67×` comp, `43.7 KB/s` (`572.0s`, `1.89 GiB`), `383.5 B/s` real-byte stream
    - 3-Stage (`6.29M`, `(128,160,192,256)`, `2.5³`): **`2.365 bpb`** (**−0.006** equal-bytes, **−0.048**
      equal-wall-clock @ 458s; `T 2.153 / M 2.583 / C 2.360`), late-pos **`2.374`**, **`17.96×`** comp,
      **`54.6 KB/s`** (+25%, `458.1s`, `1.76 GiB`), **`553.5 B/s`** (+44%, ~2× on Math/Code) real-byte stream
  - Promoted 3-Stage (`stage_dims=(256, 320, 384, 512)`, `enc/dec=(2, 1, 1)`, `target_ratios=(2.5, 2.5, 2.5)`,
    `capacity_factor=1.2`, `capacity_align=8`) + 4-loop MoD-Loop (`cap=0.5, hidden_loop_gate=True`) to
    BitLoom's default in `hnet/mlx_main.py` (`bitloom_config`, `build_bitloom`) and `hnet/mlx_train.py`
    (`--main-backend bitnet`, `--bitloom-stages {1,2,3}`), plus cumulative multi-stage compression/overflow
    logging in `MLXHNetTrainer`.
- [x] **Calibrated router + causal intra-chunk offset FiLM in 3-Stage BitLoom (`router_calibrated=True`, `dechunk_offset_conditioning=True`).**
  - Controlled 3-arm A/B (`8.19 MB`, `B=8×1024`, 3-Stage MoD `R=4`, `runs/bitloom_3s_upgrades_ab/`):
    - Baseline 3-Stage (`6.29M`): `2.598 bpb` (`T 2.348 / M 2.828 / C 2.619`), comp `20.34±1.89×`
    - `+CalRouter +OffsetFiLM` (`6.32M`): **`2.590 bpb`** (**−0.008** overall, beats all 3 domains: `T 2.341 / M 2.813 / C 2.617`; −0.033 to −0.041 early), comp `17.41±1.87×` (closer to `15.6×` target)
    - `+MTP-3` (`6.37M`, `mtp_loss_coef=0.3`): `2.601 bpb`, `54.4%` greedy acceptance (`0.78×` vs greedy) at 6M scale — kept opt-in (`--mtp-depth 3`, default `0`) until larger 30–50M models reach ≥70% acceptance.
  - Caught and eliminated a **−27% Metal `mx.take` backward atomic-contention bottleneck** (`37.1 → 54.0+ KB/s`) by replacing `mx.take` with a fused one-hot GEMM in `MLXDeChunkLayer.apply_offset` for `size > 4`. Promoted both flags to `bitloom_config()` defaults.
- [x] **56.6M BitLoom-3S-6L base run + FFN SubLN & MUD per-row RMS ceiling (`ffn_subln=True`, `mud_max_row_rms=0.5`, keeping Cautious MUD intact).**
  - First full-epoch 56.61M base run (`runs/bitloom_56m_base/`, `262.14 MB`, `16,000 steps × B=16×1024`, BF16, 8-bit CMUD, `2.31h`, `31.0 KB/s`, `6.07 GiB` peak, `506.7 B/s` real-byte streaming): hit best Val BPB **`2.081`** (`Text 1.937 / Math 2.303 / Code 2.004`) at step 6,000 before 3 runaway SwiGLU super-neurons in `blk.5.up` (`row_scale 1.88`, `max_w 32.0`) saturated FP8 E4M3 (`448.0`) and bumped Val to `2.196 → 2.088`.
  - Controlled 56.6M A/B (`1,500 steps = 24.6 MB`, identical `16,000`-step LR schedule & seed, `73.7 KB` disjoint val):
    - Baseline: Val@500 `2.736`, Val@1000 `2.489`, `max_w = 6.12 → ~8.0` (→ `32.0` @ 6k)
    - **`#1+#3` (`ffn_subln` + `mud_max_row_rms=0.5`)**: Val@500 **`2.699`**, Val@1000 **`2.447`** (**−0.042 bpb** across all 3 domains), Val@1500 **`2.348`** (`T 2.147 / M 2.571 / C 2.327`), `blk.0..5.up` `row_rms` pinned cleanly at `<= 0.500` (`max 1.45–3.31`, zero speed overhead, fused into M=1 `mid.fused_decode`)
    - `#1+#3+#2` (`+ per_tensor_weight_scale`): Val@1000 `2.497`, Val@1500 `2.378` (`+0.030–0.050` worse, no steady-state speedup, slower decode `376` vs `446 B/s`) — kept opt-in (`False` default).
  - Promoted `ffn_subln=True` and `mud_max_row_rms=0.5` to BitLoom defaults (`main_config_for`, `--main-backend bitnet`, `train_bitloom_base.py`).
- [x] **Wire RFMoE auxiliary losses, adaptive density controller, Zipfian curriculum, and checkpoint filtering into BitLoom (`hnet/mlx_train.py`).**
  - Added `rfmoe_density_target/eta/lambda_init`, `rfmoe_locality_coef`, `rfmoe_diversity_coef`, `rfmoe_zipf_s`, `rfmoe_uniform_alpha`, `rfmoe_curriculum_ratio` to `HNetTrainingConfig` and CLI (`--rfmoe-*`), passing `mx.array` scalars into the compiled step for zero recompilations. Filtered transient `.last_gate/.last_usage/.last_density` buffers on `save()`/`load_hnet_model()` while preserving `usage_ema`. Verified compiled 3-stage MoD-Loop + Metal RFMoE training, checkpoint roundtrip, and exact streaming `generate()` parity (**101/101** tests).
  - Controlled 3-arm A/B (`runs/bitloom_rfmoe_ab/`, `8.19 MB`, `1,000 steps × B=8×1024`, 3-Stage MoD `R=4`, `mud_max_row_rms=0.5`):
    - Dense BitLoom (`6.32M`, `ffn_subln`): `2.602 bpb` (`T 2.342 / M 2.847 / C 2.618`), **`52.8 KB/s`**, `1.72 GiB`, **`636.0 B/s`** stream
    - RFMoE Density-Only (`9.53M`, `E=8`, `d=0.25`, `metal`): **`2.589 bpb`** (**−0.013**, beats Dense on all 3 domains: `T 2.335 / M 2.822 / C 2.611`), `12.6 KB/s`, `1.89 GiB`, `468.2 B/s` stream; density overshot `0.71 → 0.21 → 0.000` once `lam` peaked at `0.263` (zero-grad collapse after ReLU gate cutoff)
    - RFMoE + Zipf + Div (`9.53M`, `loc=0.02`, `div=0.01`, `curr=0.3`): `2.704 bpb`, `12.9 KB/s`, `1.94 GiB`, `347.2 B/s` stream; prevented full collapse (`d=0.125`, 1/8 expert active) but `loc=0.02` over-concentrated usage (`top2=96.4%`, `top4=97.9%`).
  - Follow-ups: test RFMoE-Zipf at 56M+ scale and higher Zipf skew `s=1.5–2.0` for VRAM hot/cold offloading.
- [x] **51.9M BitLoom-RFMoE-Zipf (22.4M active) vs 56.6M Dense SubLN+RMS head-to-head (`24.6 MB`, `1,500 steps`, `B=16×1024`).**
  - Ran `benchmarks/train_bitloom_base.py` with identical 16,000-step LR schedule, `mud_max_row_rms=0.5`, seed 42, and disjoint 73.7 KB Text/Math/Code val (`runs/bitloom_74m_rfmoe_zipf/` vs `runs/bitloom_56m_subln_rms/`):
    - `56.62M` Dense (`56.6M` active): Val@500 `2.699`, Val@1000 `2.447`, Val@1500 `2.348` (`T 2.147 / M 2.571 / C 2.327`), `23.3 KB/s` (`1078s`), `5.93 GiB`, `445.9 B/s` stream.
    - **`51.89M` RFMoE-Zipf (`22.4M` active, `E=8 × 512, r=32, d=0.25, s=1.0, α=0.1`)**: Val@500 `2.716`, Val@1000 `2.450`, **Val@1500 `2.336`** (**−0.012 bpb** overall; `T 2.123 (−0.024) / M 2.591 / C 2.293 (−0.034)`), **`26.9 KB/s` (+15.5% faster, `921s`)**, `6.31 GiB`, **`453.7 B/s` (+1.7% faster) stream**, `max_w=4.78`, `rf_d=0.239`, **`top2=50.9% / top4=73.7%`** (matching `52.1% / 73.9%` theoretical Zipf).
  - At `D=512`, Astra's `simdgroup_matrix` sparse MMA kernel + Option A bias controller flips RFMoE from slower-than-dense to **faster than dense in both training and streaming decode** while beating dense on Val BPB with **2.5× fewer active parameters**. Checkpoint ready to `--resume` to full 16,000 steps (`262 MB`, ~2.2h remaining).
- [x] **SISO Mamba-3 (`mixer="mamba3"`) + Fused Metal Kernels (`hnet/mlx_kernels.py`, `hnet/mlx_layers.py`, `benchmarks/ab_bitloom_mamba3.py`).**
  - Implemented SISO Mamba-3 (exponential-trapezoidal discretization eliminating `conv1d`/`conv_state`, complex-valued state via data-dependent RoPE on `B`/`C`, BC RMSNorm + channel biases) with strict FP32/BF16 causality and compiled streaming/MTP-3 parity.
  - Built fused Metal kernels: (1) strictly-lower-triangular `TRAP` mode in `simdgroup_float8x8` `mamba3_ssd` + VJP (zero diagonal subtraction, BF16-native inputs); (2) register-resident `mamba3_step` & `mamba3_extend_snapshots` with double-buffered `B` in threadgroup memory.
  - Controlled 3-arm 8.19 MB A/B (`runs/bitloom_mamba3_ab/`): `mamba3_n32` beat `mamba2_n64` (`2.525` vs `2.531 bpb`, Math `2.935` vs `2.965 = −0.030`, decode `+18%` vanilla / `+27%` MTP-3) at half state size (`N=32`, no `conv1d`).
  - Post-fusion speed (`D=256, B=16×1024` Stage-0 block): `Mamba-3 (N=32)` **`16.63 ms`** vs fused `Mamba-2 (N=64)` `19.08 ms` (**`1.15×` faster**); `extend S=4` dropped `0.736 → 0.486 ms` (**`1.51×` faster**); full 55.8M trainer step (`B=32×1024`) **`35.2` vs `34.3 KB/s`**, peak **`8.79` vs `8.83 GiB`**. Promoted to default mixer (`TernaryHNetConfig`, `bitloom_config`, CLI `--mixer mamba3`, with `--mixer mamba2` opt-in and legacy Mamba-2 checkpoint compat in `load_hnet_model`).
- [x] **Fused Apple Silicon Metal kernels for Mamba-2 (`hnet/mlx_kernels.py`, `hnet/mlx_layers.py`, Astra).**
  - Built three fused Metal kernels with exact analytical VJPs and `mx.compile` support (keeping `USE_METAL=False` reference fallback intact): (1) `causal_conv1d_silu` + VJP (zero pad-concat / zero intermediate conv buffer); (2) `simdgroup_float8x8` register-tiled `mamba_ssd` + VJP (all 4 contractions `Y`/`dXs`/`dC`/`dB` + `dcs` identity without materializing `[B, H, K, Q, Q]` in VRAM); (3) register-resident multi-step `mamba_extend_snapshots` for MTP speculative decode verification.
  - Measured on 55.85M 3-Stage BitLoom (`B=16/32 × L=1024`, BF16, compiled):
    - Stage-0 Mamba-2 fwd+bwd: `conv1d+silu` **`2.05×`** (`4.73 → 2.31 ms`), `mamba_ssd` **`2.42×`** (`13.01 → 5.38 ms`, **`1.63×`** vs `_SCAN`-hybrid `8.78 ms`), full Stage-0 block **`1.79×`** (`30.77 → 17.18 ms`, **`1.52×`** vs prior `26.04 ms`).
    - Full 55.85M trainer step (`B=32×1024`, 8-bit CMUD + RFMoE + MTP-3): **`30.9 → 37.0 KB/s` (+19.7% vs MLX, +10.8% vs prior `_SCAN`-hybrid `33.4 KB/s` at identical warmup steps)** and **−33% peak training memory (`13.08 → 8.77 GiB`, saving `4.3 GiB` RAM!)**.
    - MTP-3 `S=4` outer verify (`packed=True`): `1.56 → 1.42 ms` (`+10%`, `0.355 ms/byte`).
- [x] **Reclaim unused MoD-Loop compute (Phase 3 flat `R=1..4` diagnosis, `benchmarks/ab_bitloom_modloop.py`, `mlx_model.py`).**
  - Diagnosed `runs/bitloom_rfmoe_engram_2gb/ckpt_best`: MoD-Loop gates did *not* collapse (`47.6–51.5% / 23.3–26.4% / 12.7–14.2%` active vs `50/25/12.5%` geometric targets). Instead, two compounding bugs flattened `R=1..4` (`+0.0002 bpb` even when forcing `gate=1.0` on 100% of chunks):
    1. `Kimi AttnRes` (`group_size=1`) inside `loop_hc` loops: on Loop 0 `blk.4.mlp_res_mix` put `92.7%` softmax weight on `blk.1..4` (post-recurrent space), so when `loop_hc` fed `out_0` back as `entry 0` (`seed`) on Loops 1..3, the same query slammed `92.0%` softmax weight onto `entry 0` (`[0.9196, 0.019, 0.006, 0.021, 0.034]`), bypassing 92% of extra loops (`fold` cosine `0.99914`).
    2. `MLXRFMoEExpert.w_down` lacked dense FFN's `× 0.01` residual init, causing step-0 `rms=207` blowup on Prelude `blk.0` so `blk.0.mlp_res_mix` collapsed to `[1.0, 0.0]` (100% dead: `+0.00000 bpb` when zeroed!).
  - Applied `w_down.weight *= 0.01` in `MLXRFMoEExpert.__init__` and ran a controlled 4-arm 8.19 MB A/B (`1,000 steps × B=8×1024`, 3-Stage Mamba-3 `N=32`, 6L RFMoE `E=8`, `#1/#2` Engram + MTP-3, `runs/bitloom_modloop_ab/results.json`):
    - `baseline_kimi_r4` (`kimi`, `1.0×`, `R=4`): `2.525 bpb` (`M 2.962`), `R=1..4` flat `2.5250`, `35.6 KB/s`, `234 B/s`.
    - `kimi_wdown001_r4` (`kimi`, `0.01×`, `R=4`): **`2.522 bpb`** (`M 2.940 = -0.022`), `R=1..4` flat `2.5223→2.5224`, `35.8 KB/s`, `305 B/s`.
    - `sandwich_w001_r4` (`sandwich`, `0.01×`, `R=4`): `2.527 bpb`, `cos` unlocked (`0.999→0.949`) yet `R=1..4` still flat (`2.5273→2.5272`, because 50% MoD exit forces Loop 0 to carry 99.9% of prediction), `38.5 KB/s`, `271 B/s`.
    - **`sandwich_w001_r1` (`sandwich`, `0.01×`, `R=1`)**: **`2.524 bpb`** (beats `baseline_kimi_r4` and `sandwich_w001_r4`), **`44.2 KB/s` (`+24.2%` train)**, **`353 B/s` (`+50.9%` decode)**.
  - Recommendation: keep `w_down * 0.01`; for future runs either drop default `num_loops=1` (unified 6L stack for `+24%` train / `+30–50%` decode) or keep `R=4` for reasoning/logic (see logic-looping follow-up below; note deep supervision hurt logic tasks).
- [x] **Reasoning SFT: switch MoD-Loop to high capacity (`0.85–1.0`) or learned un-capped gating (keep `cap=0.5` for prose pretraining).**
  - Evidence from 5-arm logic A/B (`benchmarks/ab_bitloom_logic_loop.py`, `1.23M` `MLXBitNet` core `1+2×R+1`, BF16, CMUD):
    - **Looping crushes `R=1` on logic at identical param count:**
      - NC¹ nested boolean trees (`bool_tree`, `d=1..5` ID / `d=6,7` OOD): `r1_flat` hits a hard wall at `d≥3` (`62.1%` ID / `48.7%` OOD), whereas `r4_mod_sand` (`sandwich` + MoD `cap=0.5`) reaches **`81.5%` ID (+19.4 pp) / `61.5%` OOD (+12.8 pp)** (`d=3`: `81.8%` vs `47.9%`), and `r4_dense_kimi` hits `76.5%` ID / `57.8%` OOD.
      - Non-abelian $D_4$ group state machine (`d4_group`, 8-way, `L=2..16` ID / `L=20,24` OOD): `r1_flat` collapses at `L≥8` (`47.0%` ID / `24.6%` OOD), whereas `r4_dense_kimi` reaches **`75.2%` ID (+28.2 pp) / `47.5%` OOD** (`L=8`: `87.5%` vs `28.5%`) and **extrapolates zero-shot to unseen test-time loops**: `R=1→2→3→4→6→8` = **`49.4→65.4→71.2→75.2→81.9→86.8%`** ID (OOD `24.6→47.5→52.7%` at `R=6`), and `r4_dense_sand` reaches `64.6%` ID / **`52.5%` OOD**.
    - **Why MoD `cap=0.5` must be relaxed for reasoning SFT:** On sparse-compute tasks (`bool_tree` / prose), ~80% of tokens are easy and MoD `cap=0.5` routes compute to hard `)`/`=` tokens (`81.5%`, best arm). On dense serial reasoning chains ($D_4$), *every* token is a required link in the recurrence — forcing 50% early exit at Loop 1 broke the chain (`r4_mod_sand` collapsed to `48.3%` ≈ `r1_flat` `47.0%`).
    - **Avoid naive per-loop deep supervision:** `r4_deepsup_sand` hurt both benchmarks (`59.2%` on `bool_tree`, flat `R=1..8` `60.9→62.6→62.3%` on $D_4$) because forcing Loop 0 to predict deep answers directly destroys the incentive to learn an iterative multi-step update.
  - Implemented `--reasoning-sft` preset in `hnet/mlx_train.py` and `benchmarks/train_bitloom_base.py` (un-capped MoD-Loop `cap=1.0`, `mod_ratio_loss_weight=0.0`, `loop_gate_coef=1e-3`, `hidden_loop_gate=True`, plus `--no-mod-loop` dense learned hard-concrete early-exit with persisted `loop_skip_threshold`, and `--mod-loop-capacity 0.85–0.95` high-cap mode), plus `load_hnet_weights_into()` warm-start (`--init-from` across `R=1→4`, `MTP-0→3`, MoD cap changes) with unit tests in `tests/test_hnet_mlx_main.py`.
- [x] **Byte-Trie KL Distillation (BPE Teacher → Byte-Level BitLoom, `hnet/distill.py`, `hnet/mlx_train.py`, `benchmarks/train_bitloom_base.py`, `benchmarks/cache_distill_teacher.py`, `benchmarks/ab_bitloom_distill.py`).**
  - Implemented exact prefix-trie BPE→byte conditional marginalization (`project_bpe_topk_to_bytes`), compact `uint8`+deflate `.npz` shards (`save_distill_shard`), universal byte-space multi-teacher ensembling (`merge_distill_shards`), `ByteCorpus`-compatible `DistillByteCorpus`, compiled sparse soft-KL loss (`soft_byte_kl_loss`), and full `--distill-shard` / `--distill-alpha` / `--distill-temperature` wiring into `MLXHNetTrainer` and `benchmarks/train_bitloom_base.py` (`tests/test_hnet_distill.py`).
  - Cached top-64 BPE teacher shards from local 8B `Ternary-Bonsai-8B-mlx-2bit` (Qwen3 `152K` vocab) on `539.1 KB` (`117,248` tokens, Text/Math/Code): `top64_hit=91.3%`, `94.3%` vocab mass, **`94.1%` exact byte coverage**, `H_byte=0.45 bpb`.
  - Controlled 1,000-step A/B (`3.13M` BitLoom-3S Mamba-3 + RFMoE-Zipf + Engram, `B=8×512`, `lr=2.5e-3`, disjoint `73.7 KB` T/M/C val, `runs/bitloom_distill_ab/results.json`):
    - `pure_ce` (`α=0.0`): best Val **`3.273 bpb`** @ step 600 (`T 2.945 / M 3.595 / C 3.280`), overfit to `3.347` by step 1000 (`41.0 KB/s`, `0.32 GiB`).
    - **`distill_a08_T1` (`α=0.8, T=1.0`)**: best Val **`3.198 bpb` (−0.075 bpb!)** @ step 600 — beat pure CE on all 3 domains (`T 2.883 [−0.062] / M 3.508 [−0.087] / C 3.202 [−0.078]`), resisted overfitting at step 1000 (**`3.221` = −0.126 bpb vs pure CE**), zero speed/RAM overhead (`45.0 KB/s`, `0.34 GiB`).
    - `distill_a09_T15` (`α=0.9, T=1.5` power-softened): `3.666 bpb` — confirms exact **`T=1.0`** probability-preserving Byte-Trie KL is the right default.
  - Hardened multi-dictionary extraction for heterogeneous pre-RL base teachers (`distill_teachers.md`): fixed SentencePiece `<0xHH>` byte-fallback & `▁` metaspace decoding in `build_byte_vocab()`, added canonical UTF-8 window slicing (`slice_utf8_windows`) + exact suffix/NFKC alignment (`align_projected_bytes_to_target`), added multi-shard LRU + zero-copy `mmap` (`save_distill_mmap`) support to `DistillByteCorpus`, and added `--merge-shards`/`--mmap` to `benchmarks/cache_distill_teacher.py`.
  - Live 3-dictionary Apache-2.0 pre-RL base A/B (`540.0 KB` T/M/C, `528` canonical `1024B+256B` windows, `3.13M` BitLoom-3S, 1,000 steps, `B=8×512`, `runs/bitloom_2dict_ab/results.json`):
    - Shard stats (bit-exact `540,000`-byte alignment): `olmo3_7b` (`100K` BPE) `cov=96.28% / teacher_ce=0.704`; `ministral3_3b` (`131K` Tekken) `cov=96.06% / 0.735`; `qwen35_2b` (`248K` BPE) `cov=95.13% / 0.811` → **`ens_2dict` (`100+131K`) `cov=97.33% / 0.681 bpb`**; **`ens_3dict` (`100+131+248K`) `cov=97.56%` (-34% blind spots) / `0.685 bpb`**.
    - Student Val BPB (disjoint `73.7 KB` T/M/C): `pure_ce` `3.291` (`T 2.903 / M 3.645 / C 3.325`, final `3.372`); `olmo3_7b` `3.238` (`-0.052`, final `3.253`); **`ministral3_3b` `3.205` (`-0.086`, best Math `3.534`, beating prior 8B RL-tuned Bonsai `-0.075`!)**; `ens_2dict` `3.224` (`-0.067`, fastest at step 400: `3.224` vs `3.248`/`3.250`); **`ens_3dict` `3.208` (`-0.082`, best Text `2.854` & best Code `3.197` across all 5 arms despite 30% weight on weaker 2B teacher)**. Confirms pre-RL base advantage + dictionary staggering (keep ensemble teachers matched in quality/scale so weaker teachers don't dilute strong domains like Math).
- [x] **Productized Signed-Gate Cold Engram Adapters (`hnet/mlx_layers.py`, `hnet/mlx_model.py`, `hnet/mlx_main.py`, `hnet/mlx_train.py`, `adding_experts.md`).**
  - Added `MLXColdByteEngramAdapter` (post-Stage-0 decoder contextual signed hyperplane `ReLU(w·RMSNorm(h_dec) - b)`, zero-init `val_proj` for exact `0.0` step-0 diff, FP32 frozen `bias`), `append_bitloom_cold_engram()`, and `shift_bitloom_cold_engram_bias()`.
  - Full eager + compiled streaming parity (`prefill`/`step` + batched `extend_with_hidden` for MTP-3), dynamic `_history_len` tracking, C-Lion routing in `HNetCMUD`, and `cold_engrams.json` checkpoint roundtrip (`tests/test_hnet_mlx_main.py`).
- [x] **3D Stacked `[E, out, in]` RFMoE + Batched 3D Cautious MUD (`mlx_model.py`, `mlx_optim.py`, `hnet/mlx_train.py`).**
  - Replaced `E` separate 2D expert modules in `MLXRFMoE` with `MLXRFMoEBank` (5 contiguous 3D `[E, out, in]` tensors + 1D FP32 `bias`) plus natively unfrozen `cold_experts` list for Phase-4 frozen-base appends; added auto-migration for legacy `.moe.experts.{i}.*` checkpoints in `load_hnet_model()` / `load_hnet_weights_into()`.
  - Generalized `mud_decorrelate`, `cautious_mask` (per-expert `axis=(-2, -1)` reduction), `MUD.apply_single` (3D `_fused_mud_momentum` reshape + `max(out, in)` scale), and `CMUD._is_mud_parameter` to batch 3D expert whitening with bit-exact parity (`0.00e+00`, verified in `tests/test_hnet_mlx_main.py`).
  - Microbenchmarked speedups: **56M** (`240 → 30` RFMoE tensors): **`3.10×`** 8-bit CMUD opt, **`1.48×`** RFMoE fwd+bwd, **`1.70×`** effective `accum=4` step; **500M** (`960 → 60` tensors): **`2.73×`** compile, **`1.73×`** opt. Full 55.68M BitLoom-3S-6L RFMoE + Engram + Mamba-3: `299` trainable tensors, **`36.4 KB/s`** (`B=32×2`, `7.04 GiB`) / **`37.9 KB/s`** (`B=32×4`, `7.41 GiB`) at `R=1`, **`31.6 KB/s`** (`9.34 GiB`) at `R=4, MTP-3`.
- [x] **1B Training Speedups — STE Cache + 8×8 SIMD MUD + 64×64 SRAM RFMoE & `segmented_mm` `dW` (`mlx_model.py`, `hnet/mlx_train.py`, `mlx_optim.py`, `mlx_rfmoe_kernel.py`).**
  - **#1 Step-scoped STE `effective_weight` cache (`mlx_model.py`, `hnet/mlx_train.py`):** Pre-ternarize `MLXRFMoEBank` + `MLXHBitLinear` weights once per optimizer step (`_compiled_prequant`, auto-enabled whenever `accum > 1` or `checkpoint_activations` or `num_loops > 1`), thread explicit `cached_ste` into compiled `_step` via zero-copy custom VJP `_ste_cached_weight` (preserving `w_mid` non-cancellation STE), and free `cached_ste` before `grad_clip`/optimizer (`+0.00 GiB` peak overhead, bit-exact parity verified in `test_step_ste_weight_cache_parity`). Also replaced `a_gate` `einsum` with a single dense GEMM (`1.59 → 1.33 ms/mb`).
  - **#2 8×8 SIMD-blocked Metal MUD triangular solve (`mlx_optim.py`, `tests/test_mlx_optim.py`, Astra):** Replaced serial 1-thread-per-column `_RECTANGULAR_LOWER_SOLVE` / `_BATCHED_RECTANGULAR_LOWER_SOLVE` with a shared `simdgroup_float8x8` + threadgroup-SRAM Metal kernel preserving non-unit `L[r,r] + eps` and both Cautious MUD masks (`1.70×` on `[16,768,1024]`, `1.41×` on `[16,768,768]`, `2.15×` on `[3072,1024]`; full 1B 8-bit `HNetCMUD.update` **`913.6 → 608.8 ms/st` = `1.50×`**).
  - **#3 64×64 Multi-SIMD SRAM RFMoE `_MMA` + `mx.segmented_mm` `dW` (`mlx_rfmoe_kernel.py`, Astra):** Upgraded `_MMA` `FWD`/`dX` from 1-SIMD 32×32 (no SRAM) to multi-SIMD-group 64×64 / 32×64 bank-padded threadgroup-SRAM tiling + fused single-pass `_PACK_DW` + native `mx.segmented_mm(dy_p.T, x_p, segments)` for `dW` (keeping 100% exact zero-truncation routing; single-layer 1B `MLXRFMoE` fwd+bwd dropped `14.91 → 12.19 ms/mb`).
  - **#4 Selective checkpointing (`mlx_model.py`, `hnet/mlx_train.py`):** Split Attention vs RFMoE checkpointing with `attn`, `moe`/`mlp`, `every2`, `recurrent_attn`, `recurrent_moe`, and `recurrent_every2` scopes (plus `--bitnet-checkpoint` CLI), verified bit-exact in `test_selective_checkpointing_and_fused_accum_parity`.
  - **#5 Fused gradient accumulation & scale-clip-update (`hnet/mlx_train.py`):** Compiled gradient accumulation `add`, fused `1/accum` averaging into BF16-preserving global-norm clipping inside compiled `_apply_step`, and promptly released obsolete gradient trees (`-0.34 GiB` peak RAM on 1B `ckpt=all`).
  - **Measured end-to-end speedups on M1 Max (`32 GiB`, BF16, `d=0.25`, 8-bit Cautious MUD):**
    - **Deep-1B `R=1` `ckpt=none` (`1000.9M`, `24L D=1024 E=16×768`, `B=8×4×1024`):** `4,827 ms` (`6.63 KB/s`) → **`3,842 ms` (`8.33 KB/s`, `+25.6%`, `15.24 GiB`)**.
    - **Deep-1B `R=1` `B=8×4` selective ckpt:** `ckpt=all` `5,906 → 4,692 ms` (`6.82 KB/s`, `13.51 GiB`); `ckpt=every2` **`4,331 ms` (`7.39 KB/s`, `13.44 GiB`)**; `ckpt=attn` **`4,158 ms` (`7.70 KB/s`, `13.97 GiB`)**.
    - **Deep-1B `R=1` `B=16×2` selective ckpt:** `ckpt=all` `5,655 → 4,779 ms` (`6.70 KB/s`) → `ckpt=every2` `4,299 ms` (`7.44 KB/s`, `16.22 GiB`) → `ckpt=attn` **`4,142 ms` (`7.73 KB/s`, `+36.6%` vs `5,655 ms`, `17.37 GiB`)**.
    - **Deep-1B `R=4 MoD=0.5` `B=8×4`:** `9,537 ms` (`3.36 KB/s`, `ckpt=all`) → `8,018 ms` (`3.99 KB/s`, #1–#3) → `ckpt=recurrent_every2` **`7,145 ms` (`4.48 KB/s`, `+33.3%`, `16.72 GiB`)** (`ckpt=recurrent_moe` `7,427 ms`, `4.31 KB/s`, `16.66 GiB`).
    - **56M `R=1`** (`ckpt_best`, `B=32×2×1024`): `59.60 KB/s` → `61.00–61.48 KB/s` → **`81.87 KB/s`** (`800.5 ms/st`, `6.46 GiB`, **`+16.3%`** vs `70.4 KB/s` pre-pass / `1.65×` vs original `49.7 KB/s`) after **Round-2 Training Speedups**: packed-contiguous zero-truncation Metal RFMoE (`rfmoe_packed_forward`, eliminating zero-fills, `_PACK_DW`, inactive FWHT/FP8/activations, and `[E,T,D]`), fused Metal Mamba-3 `mamba3_split_silu` + `mamba3_gated_rmsnorm` (`30.77 → 25.52 ms` on Stage-0), fused Metal `path_causal_softmax` (`1.33×–1.81×`), and outer `hnet.mlx_blocks.MLXHBitLinear` step-scoped STE caching.
    - **56M `R=4 + MTP-3`** (`ckpt_best`, `B=32×2×1024`): `49.31 KB/s` → **`65.09 KB/s`** (`1,006.8 ms/st`, **`+32.0%`**, `8.15 GiB`).
    - **500M `R=1`** (`504.3M`, `12L D=1024 E=16×768`, calibrated `d=0.25`): `B=8×4 ckpt=attn` **`17.91 KB/s`** (`1,829 ms`, `7.87 GiB`); `B=16×2 ckpt=attn` `18.54 →` **`19.57 KB/s`** (`1,675 ms`); `B=16×2 ckpt=none` **`20.45 KB/s`** (`1,603 ms`, `11.64 GiB`); **`B=16×4 ckpt=none` `23.21 KB/s`** (`2,824 ms`, `12.49 GiB`). **500M `R=4 MoD=0.5`** (`B=8×4 ckpt=recurrent_every2`): **`11.91 KB/s`** (`2,751 ms`, `9.58 GiB`).
- [x] **Stage-0 Width (`d_0`) Scaling Ablation (`runs/bitloom_d0_ablation/results.json`, `results_1024.json`).**
  - Controlled multi-domain T/M/C ablations holding Stage-1/2/Core 100% identical with power-of-2 `d_0` (Hadamard ON in `MLXHBitLinear` across all arms):
    - **50M class (`inner_dim=512`, `42.39M` shared, `400 steps = 13.11 MB`):** `d_0=512` (`51.59M`, `47.4 KB/s`, `4.03 GiB`) beat `d_0=256` (`45.99M`, `68.0 KB/s`, `3.25 GiB`) by **`-0.1079 bpb`** equal-bytes (`2.3810` vs `2.4889`; Code `-0.1285`), while `d_0=256` won equal-wall-clock (`279.5s`, `18.87 MB`: **`2.3570` vs `2.3810` = `-0.0240 bpb`**) and streaming decode (`462.1` vs `435.6 B/s`).
    - **130M–155M class (`inner_dim=1024`, `124.10M` shared, `180 steps = 5.90 MB`):** `d_0=256` (`3.0127`, `26.0 KB/s`) → **`d_0=512` (`2.7656` = `-0.2471 bpb` for `+5.6M` params, `20.5 KB/s`)** → `d_0=1024` (`2.6701` = `-0.0955 bpb` for `+21.9M` params, `10×` lower bpb/M, `12.4 KB/s`). On equal wall-clock, **`d_0=512` beat BOTH** `d_0=256` (`2.8077` vs `3.0127` = **`-0.205 bpb`** @ `218s`) and `d_0=1024` (`2.5231` vs `2.6701` = **`-0.147 bpb`** @ `297` vs `180` steps).
  - **Architectural rule:** Keep `d_0` a power-of-2 with at most a `2:1` `d_1→d_0` slice (`d_0=256` for ≤100M fast iteration; **`d_0=512`** sweet spot for 100M–1B `D=1024`, e.g. `(512, 512, 1024, 1024)` instead of non-power-of-2 `384`/`768`; reserve `d_0=1024` for 3B–10B+ where Stage-0 is `<10%` of compute). Productized in `bitloom_stage_dims(d_main, num_stages=3)` (`hnet/mlx_main.py`, `--d-main` in `benchmarks/train_bitloom_base.py`).
- [x] **Outer 3-Stage Depth Asymmetry Ablation (`runs/bitloom_stage_depth_ablation/results.json`, `hnet/mlx_main.py`).**
  - Controlled 8-arm ablation at canonical `stage_dims=(512, 512, 1024, 1024)` (`91.24M` shared `6L D=1024` PaTH-FoX + `8×512` RFMoE-Zipf + Core Engram, `200 steps = 6.55 MB` T/M/C, `B=8×4×1024`):
    - `sym_1_1_1` (`118.02M`, `836 ms`, `39.2 KB/s`, `563.6 B/s` decode): `2.7419`
    - `asym_111_211` (`119.65M`, `910 ms`, `36.0 KB/s`, `462.3 B/s`): `2.7385` (`-0.003` vs `1_1_1` — 2nd S0 decoder layer adds almost nothing)
    - `asym_211_111` (`119.65M`, `919 ms`, `35.6 KB/s`, **`556.5 B/s`**): `2.7148` (`-0.027` vs `1_1_1`, `8×` higher gain than 2nd S0 decoder layer)
    - `sym_2_2_1` (`124.55M`, `1,118 ms`, `29.3 KB/s`): `2.7042` (`+0.010` **worse** than `sym_2_1_1` — 2nd Stage-1 layer is negative ROI)
    - `sym_2_1_1` (`121.29M`, `999 ms`, `32.8 KB/s`, `3.74 GiB`): `2.6946` (old mirrored default)
    - `asym_321_111` (`122.92M`, `1,047 ms`, `31.3 KB/s`): `2.6464` (`+0.0015` worse than `311_111`, confirming Stage-1 stays `1` layer)
    - **`asym_311_111` (`enc=(3,1,1), dec=(1,1,1)`, `121.29M`, `994 ms`, `33.0 KB/s`, `3.53 GiB`): `2.6449` (`-0.0497 bpb` vs param/speed-matched `sym_2_1_1`: `T -0.037 / M -0.066 / C -0.046`, `-210 MB` RAM, matching `sym_2_1_1`'s 200-step loss in 150 steps!)**
    - `asym_411_111` (`122.92M`, `1,093 ms`, `30.0 KB/s`): `2.6329` (`-0.0120` vs `311_111` — `6×` diminishing returns past `E_0=3`, mostly Code `-0.029`).
  - **Set `encoder_layers=(3, 1, 1), decoder_layers=(1, 1, 1)` as the new canonical 3-stage default in `hnet/mlx_main.py`:** because `dec_in = residual_proj(enc) + dechunked`, moving a layer from Stage-0 decoder to encoder preserves `3+1=4` byte-to-logit depth while upgrading the representation seen by the Stage-0 router, Stage-1, Stage-2, and the inner core for free.
- [x] **Fused Per-Head Gated RMSNorm for Mamba-3 (`hnet/mlx_kernels.py`, `hnet/mlx_layers.py`, `runs/bitloom_mamba3_outnorm_ab/results.json`).**
  - Controlled 4-arm ablation on canonical `121.29M` (`stage_dims=(512,512,1024,1024)`, `enc=(3,1,1)/dec=(1,1,1)`, `200 steps = 6.55 MB` T/M/C):
    - **`perhead_after` (`RMSNorm_head(y * silu(z)) * w`):** **`2.5672 bpb` (`-0.0688 bpb` vs global! `T 2.3031 / M 2.8087 / C 2.5897`, `984.8 ms`, `33.3 KB/s`)** — beats `global_after`'s 200-step loss by step 150 (`2.6141` @ `4.92 MB`).
    - `global_after` (prior default): `2.6360 bpb` (`991.6 ms`, `33.0 KB/s`).
    - `perhead_before` (`RMSNorm_head(y) * w * silu(z)`): `2.6550 bpb` (`+0.019` worse — gating after norm breaks SubLN before ternary `out_proj`).
    - `none` (BC-norm only, FP16 Mamba-3 style): `2.8520 bpb` (`+0.216` worse — confirms ternary `out_proj` strictly requires post-gate SubLN).
  - Generalized fused Metal `mamba3_gated_rmsnorm(..., group_size=head_dim)` (fwd + deterministic `(rg, h)` 2D-grid VJP with `K=2` registers/lane) and wired per-head gated RMSNorm across `_forward_impl`, `step`, and `extend_with_snapshots`. Combined with `(3,1,1)/(1,1,1)`, dropped `121.3M` Val BPB at `6.55 MB` from **`2.6946 → 2.5672` (`-0.1274 bpb`)** for zero extra params and faster step time.
- [x] **Iso-Parameter Engram vs RFMoE Sparsity Allocation U-Curve (`runs/bitloom_engram_alloc_ab/results.json`, `hnet/mlx_main.py`).**
  - Controlled 6-point strictly iso-parameter (`56.21M ± 0.002M`) and iso-active-FLOPs (`4.0` active experts × `256` = `1024` active FFN dim) ablation on canonical 3-stage BitLoom (`stage_dims=(256,256,512,512)`, `enc=(3,1,1)/dec=(1,1,1)`, per-head Mamba-3 norm, `500 steps = 16.38 MB` T/M/C, 70/30 `#1/#2` prime tables):
    - `5%` (`E=19`, `2.12M` Engram, old default): `2.3644 bpb` (`448.6 ms`, `73.0 KB/s`)
    - `20%` (`E=16`, `8.46M`): `2.3122 bpb` (`-0.0522`, `415.2 ms`, `78.9 KB/s`)
    - `25%` (`E=15`, `10.57M`): `2.3114 bpb` (`-0.0530`, `412.7 ms`, `79.4 KB/s`)
    - **`35%` (`E=13`, `14.80M`, knee):** **`2.3000 bpb` (`-0.0644`, `T 2.0445 / M 2.5516 / C 2.3039`, `407.5 ms`, `80.4 KB/s` = `+10.1%` faster!)**
    - `50%` (`E=10`, `21.14M`): `2.3014 bpb` (`401.7 ms`, `81.6 KB/s` — flat)
    - `65%` (`E=7`, `27.48M`): `2.2981 bpb` (`398.7 ms`, `82.2 KB/s` — flat)
  - **Rule & productization (`bitloom_engram_config(d_main)` in `hnet/mlx_main.py`):** Allocate **`~25–35%` of sparse params** to prime-sized Engram tables (`70/30` `#1/#2` split — shifted `+5–10%` above DeepSeek's BPE law because raw-byte BitLoom has no 128K BPE embedding table), auto-scaling from `38,543 / 24,781` at `d_main=512` (`10.6M`) → `262,139 / 131,071` at `d_main=1024` (`100.7M`) → `1,048,573 / 524,287` at `d_main=2048` (`537M`) → `4,194,301 / 2,097,143` at `d_main=4096` (`2.4B`).
- [x] **2-Mat Paper-Faithful `sig_glu` RFMoE — Strip `w_mid` (`mlx_model.py`, `mlx_rfmoe_kernel.py`, `runs/bitloom_rfmoe_2mat_ab/results.json`).**
  - Controlled 6-arm ablation on canonical `d_main=512` (`stage_dims=(256,256,512,512)`, `enc=(3,1,1)/dec=(1,1,1)`, per-head Mamba-3 norm, `~30%` prime Engram, `E_dim=512, r=32, d=0.25`, `500 steps = 16.38 MB` T/M/C):
    - **`2mat_sigglu_e12`** (`64.62M`, `W_down(σ(z B_gate) ⊙ (x W_up))`): **`2.2951 bpb`** (`T 2.0523 / M 2.5365 / C 2.2963`, **`79.5 KB/s`**, `3.32 GiB`) — **best overall** (`-0.0140` vs iso-param `3mat_e8`, **`-0.0125` better AND `+8.0%` faster than `83.5M` `3mat_e12`!**).
    - `2mat_relu2_subln_e12` (`63.44M`, no `w_mid`, no `b_gate`): `2.3001 bpb` (`T 2.0509 / M 2.5548 / C 2.2945`, `79.7 KB/s`, `3.24 GiB`).
    - `2mat_sigsilu_e12` (`64.62M`): `2.3052 bpb` (`79.6 KB/s`).
    - `3mat_e12` (`83.50M`, `+18.9M` `w_mid`!): `2.3076 bpb` (`73.6 KB/s` — `w_mid` actively hurt Math `+0.025` while adding 18.9M params).
    - **`2mat_sigglu_e8`** (`51.25M`, `-32%` RFMoE): **`2.3077 bpb`** (`83.5 KB/s`, `3.03 GiB` — beat `63.8M` `3mat_e8` `2.3091` and tied `83.5M` `3mat_e12`!).
    - `3mat_e8` (`63.83M`, old baseline): `2.3091 bpb` (`77.6 KB/s`, `3.31 GiB`).
  - Removed `w_mid` from `MLXRFMoEBank`, `MLXRFMoEExpert`, `rfmoe_packed_forward` (dropping `_PACKED_SILU_PREP_FWD/BWD` + 1 packed GEMM), and `rfmoe_m1_forward` (3-launch M=1 decode, dropping `_RFMOE_M1_MID`). Also unlocks power-of-2 `E_dim=1024` (Hadamard ON!) at 500M/1B for fewer params/expert than old 3-mat `E_dim=768`.
- [x] **Latent-RFMoE + Full-Width Shared Expert & Scale-Aware Rule (`mlx_model.py`, `hnet/mlx_main.py`, `hnet/mlx_train.py`, `benchmarks/train_bitloom_base.py`, `tests/test_hnet_mlx_main.py`).**
  - Implemented NVIDIA LatentMoE (arXiv:2601.18089) inside `MLXRFMoE` (`rfmoe_latent_dim`, `rfmoe_shared_expert_dim`) using ternary Hadamard `latent_down`/`latent_up` projections (matched/beat BF16 bottleneck at 65M and stays 2-bit packable) + optional full-width ternary SwiGLU shared expert, reusing 100% of `rfmoe_packed_forward`, `rfmoe_m1_forward`, 3D `MUD`, and Phase-4 `add_expert()` cold-expert append (cold experts shrink `3.94×` at 1B!).
  - **4-scale crossover curve (WSD, MIMO `r=2`, multi-scale Infini decay, EAGLE-3 `MTP=4`, seed `42`, disjoint T/M/C val):**
    - **65M (`d=512 → l=256`, `8.19 MB`):** `base_e12` (`65.5M`) `2.4279` (`51.7 KB/s`, `4.35 GiB`, `top25%=52.5%`) vs `latent_e40` (`64.7M`) `2.4376` (`+0.0096`, `49.3 KB/s`, `5.09 GiB`, `top25%=62.0%`).
    - **318M (`d=1024 → l=512`, `6.55 MB`):** `base_e12` (`318.3M`) `2.3715` (`21.7 KB/s`, `5.53 GiB`, `top25%=49.1%`) vs `latent_e40` (`315.1M`) `2.3784` (`+0.0069`, `21.4 KB/s`, `6.03 GiB`, `top25%=57.3%`).
    - **600M (`d=1024 → l=512`, `8.19 MB`):** `base_e12` (`597.6M`) `2.3154` (`15.2 KB/s`, `8.71 GiB`, `top25%=51.2%`) vs `latent_e40` (`589.8M`) `2.3194` (`+0.0040`, **won Text `-0.0038` & Math `-0.0064`**, `14.7 KB/s`, `9.63 GiB`, `top25%=61.1%`).
    - **1.08B (`d=2048 → l=512` `4×` ratio, `6.55 MB`):** `base_e12` (`1,077.6M`) `2.3289` (`T 2.0674 / M 2.6409 / C 2.2785`, `8.6 KB/s`, `12.41 GiB`, `top25%=49.8%`) vs **`latent_e40` (`1,056.3M`, `-21.2M` fewer params):** **`2.3175` (`-0.0114 bpb` WIN; Math `-0.0474`!)**, **`8.6 KB/s` (tied)**, **`12.09 GiB` (`-320 MB` LESS RAM)**, `d=0.178`, **`top25%=58.4%`**, `3.94×` smaller cold experts!
  - Added `bitloom_rfmoe_config(d_main)` scaling rule (auto-applied in `main_config_for()` for `d_main >= 2048` and in `train_bitloom_base.py`): full-width `E=12` for `d_main < 2048` (65M–600M), and 4× Latent-RFMoE (`l = d_main // 4`, `E = 40`, `E_dim = d_main // 2`, `shared = l`, `r = max(32, l // 16)`, `d = 0.20`) for `d_main >= 2048` (1B–10B+).
  - [ ] **M5 Ultra re-calibration:** The `d_main >= 2048` Latent-RFMoE rule above is calibrated for **M1 Max** (compute-to-bandwidth ratio + 32 GiB RAM). When moving training to **M5 Ultra**, re-benchmark the crossover (ratio `d_main/l`, expert count `E`, density `d`, and `d_main` threshold) and establish a new M5 Ultra scaling rule.
- [x] **Outer Mixer Bench: Mamba-3 MIMO (`r=2`) vs Gated DeltaNet (`n_h=1`) & Gated DeltaProduct (`n_h=2`) — Keep Mamba-3 MIMO.**
  - Controlled 4-arm iso-state (`64*D`), ~iso-param 65M BitLoom-RFMoE (`E=12`, `R=4` MoD-Loop, EAGLE-3 `MTP=4`, WSD, `8.19 MB`, seed `42`, disjoint T/M/C val):
    - **`mamba3_mimo2` (`65.46M`, default):** **`2.4307 bpb`** (`T 2.1607 / M 2.6927 / C 2.4387`) | `51.9 KB/s` | `4.35 GiB` (**`-0.0321 bpb`** vs SISO under WSD; **`-0.1574 bpb`** vs earlier Cosine `2.5881` at equal 8.19 MB!)
    - `mamba3_siso` (`65.28M`): `2.4628 bpb` (`+0.0321`) | `57.9 KB/s` | `3.85 GiB`
    - `gated_deltaprod_h2` (`66.04M`, exact WY chunkwise + `k=4` short conv + $\beta\in(0,2)$): `2.6407 bpb` (`+0.2100` behind Mamba-3 MIMO; beat DeltaNet by `-0.0413`) | `28.1 KB/s` | `10.46 GiB`
    - `gated_deltanet_h1` (`64.16M`): `2.6820 bpb` (`+0.2513`) | `43.2 KB/s` | `6.82 GiB`
  - Standalone FFN-free H-Net outer byte stages strongly favor Mamba-3's `2×` expanded `d_inner` + `silu(z)` gate + direct `D·x` skip over `1×`-width L2-normalized DeltaNet/DeltaProduct. Reverted `deltaproduct` code; keep fused Metal rank-2 MIMO Mamba-3.
- [x] **Multi-Scale Learned Per-Head Infini Memory Decay (`#7`) & WSD LR Schedule (`#9`) — Promoted to Defaults (`mlx_model.py`, `hnet/mlx_main.py`, `hnet/mlx_train.py`, `benchmarks/train_bitloom_base.py`, `mlx_train.py`, `tests/test_infini_memory_gradient.py`, `tests/test_mlx_lr_schedule.py`).**
  - **#7 Multi-scale Infini decay (`infini_decay=True` default in BitLoom `main_config_for`, zero weight decay in fallback CLion):** Initialized per-head logits log-spaced across `[0.85, 7.0]` ($\gamma_h \in [0.70, 0.9991]$) so fast-forgetting heads prevent $1/N$ `z`-denominator dilution on topic shifts while slow heads resist short-context drift via tiny $\sigma'(7.0) \approx 0.0009$ and preserve 100+ flush recall (also added `infini_decay_freeze` option). Verified multi-flush gradients, freeze flag, and `<1e-4` prefill-vs-step decode parity across decayed flushes.
  - **3-arm multi-flush A/B (`L=4096, W=32` → ~8 flushes/seq, `8.19 MB`, 65M MIMO `r=2` + RFMoE `E=12` + WSD):**
    - `no_decay`: `4K 2.4864` | `16K (~32 flushes) 2.3590` | Passkey `1K/4K/8K/16K`: `-0.150 / -0.125 / -0.128 / -0.120` | `48.4 KB/s` | `4.25 GiB`
    - **`multiscale_learn` (new default):** **`4K 2.4632` (`-0.0232`)** | `16K 2.3601` (`+0.0011`, `4K–8K 2.2666`) | Passkey **`-0.011 / +0.006 / +0.002 / -0.060`** (best at all 4 lengths; slow heads stayed un-drifted at `[0.9876, 0.9949, 0.9978, 0.9991]`) | `47.9 KB/s` | `4.30 GiB`
    - `multiscale_frozen`: `4K 2.4787` (`-0.0077`) | `16K 2.3601` (`4K–8K 2.2629`) | Passkey `-0.196 / -0.183 / -0.213 / -0.218` | `48.5 KB/s` | `4.25 GiB`
  - **#9 WSD LR schedule (`lr_schedule="wsd"`, `wsd_decay_ratio=0.15`):** Defaulted across `HNetTrainingConfig`, `hnet/mlx_train.py`, `benchmarks/train_bitloom_base.py`, and `mlx_train.py` (with `wsd_decay_ratio=0.0` flat-plateau support and `--lr-schedule cosine` opt-in).
- [x] **Fused Metal Rank-2 Trapezoidal MIMO Mamba-3 (`#10`) — Promoted to BitLoom Default (`hnet/config.py`, `hnet/mlx_kernels.py`, `hnet/mlx_layers.py`, `hnet/mlx_main.py`, `hnet/mlx_train.py`, `benchmarks/train_bitloom_base.py`, `tests/test_hnet_mlx_kernels.py`).**
  - Implemented paper-faithful rank-$r$ exponential-trapezoidal + complex RoPE MIMO Mamba-3 (Dao & Gu, ICLR 2026) with lean per-channel `mimo_x`/`mimo_o` (keeping `in_proj` free of `x` bloat; `+0.18M` params total at 65M, zero extra SSM state) and exact `MIMO_R` intra-token causal masking (`lo < (hi & ~(MIMO_R - 1))`) in `_SSD_OUTPUT`/`_SSD_BC_GRAD` (`0.0/0.0` bit-exact BF16 causality, `vjp ≤ 6.89e-8`, `prefill-vs-step ≤ 4.77e-7`).
  - Built 4 fused Metal kernel sets (`mamba3_mimo_pre_ssd_prep`, `mamba3_mimo_x_expand`, `mamba3_mimo_post_combine_norm` fusing same-token trapezoidal combine + rank reduction + skip + per-head gated RMSNorm in registers, and register-resident O(1) `mamba3_mimo_step` / `mamba3_mimo_extend_snapshots`).
  - **Stage-0 layer (`B=16, L=1024, D=256` fwd+bwd):** `46.03 ms / 1,434 MB` (unfused) → **`17.12 ms / 716 MB`** (`2.69×` faster, `-718 MB`/layer; vs `siso_d32` `12.36 ms / 451 MB`).
  - **65M BitLoom-RFMoE (`E=12`, `R=4` MoD-Loop, EAGLE-3 `MTP=4`, `8.19 MB` T/M/C A/B, seed `42`):**
    - `siso_d32` (`65.28M`, old default): `2.6062 bpb` (`T 2.3000 / M 2.8792 / C 2.6393`) | `59.75 KB/s` | `3.86 GiB` | `825.7 B/s` decode
    - `siso_d64` (`65.49M`): `2.6015 bpb` (`-0.0046`) | `53.6 KB/s` | `3.99 GiB`
    - **`mimo_r2_d32` (`65.46M`, new default):** **`2.5881 bpb`** (**`-0.0181 bpb`** vs `siso_d32`, `-0.0134` vs iso-param `siso_d64`; wins every domain: `T 2.2894 / M 2.8528 / C 2.6219`) | **`54.34 KB/s`** (`+60%` vs unfused `33.9`, `91%` of SISO) | **`4.30 GiB`** (`-1.40 GiB` vs unfused) | **`841.4 B/s` decode** (zero decode penalty; `mimo_r4_d32` hits `45.23 KB/s / 5.15 GiB / 904.9 B/s`).
- [x] **Dropped ResFormer Value Residuals (`#8`) in favor of Block AttnRes (`attn_res_mode="kimi"`).**
  - Controlled 2×2 iso-parameter ablation (`sandwich`, `attnres`, `vres`, `attnres+vres`; identical seed `42`, `bitloom_mix_v1`, 250 steps = `8.19 MB`, `B=16×2×1024`, disjoint Text/Math/Code val) at both current 65M size and a deeper 16-layer inner core:
    - **65M (`69.2M`, `6L = 1+4+1`, `R=4` MoD-Loop `cap=0.5`, `group_size=1`):** `sandwich` `2.5981`, `attnres` `2.5995`, `vres` `2.6021` (`+0.0040`), `attnres+vres` `2.5965` (`-0.0030` vs `attnres`, within noise).
    - **Deep 16L (`153.6M`, `16L = 1+14+1`, `R=1`, `group_size=2`, 7–8 AttnRes blocks):** `sandwich` `2.6161`, **`attnres` `2.6014` (`-0.0148 bpb` vs `sandwich`, wins every domain: `T 2.2980 / M 2.8722 / C 2.6338`)**, `vres` `2.6231` (`+0.0069` vs `sandwich`, `+0.0217` behind `attnres`), `attnres+vres` `2.6028` (`+0.0014` worse than `attnres` alone).
  - Mechanistic gate signal in Deep 16L: under `sandwich`, deep layers pushed $\lambda_v$ up (`0.504→0.507`) to rescue lost early-layer signal; under `kimi` AttnRes, middle/deep layers `L7–L13` pushed $\lambda_v$ **down** (`0.498`) because Block AttnRes already delivers clean early-layer representations without forcing a 50% $V_0$ blend (and without breaking the fused `path_decode_step_m1` decode kernel). Code stripped; keep Block AttnRes (`kimi`) as the sole depth-residual mechanism.
- [x] **Zero-Master BF16 Stochastic-Rounding MUD (#5) & Fused Sparse BF16-SR Engram CLion (#6) (`mlx_optim.py`, `hnet/mlx_train.py`, `benchmarks/train_bitloom_base.py`, `tests/test_mlx_optim.py`).**
  - **#5 Zero-master BF16 stochastic rounding in `MUD` (`master_dtype="bf16_sr"`):** Added stateless SplitMix32 `_BF16_STOCHASTIC_ROUND` Metal kernel updating BF16 weights directly without storing a duplicate `float16` master copy (`-780 MB` at `600M`, `-4.5 GB` at `3B`, `-15 GB` at `10B`). Unbiased for sub-ULP steps (verified exact `<2e-4` expectation on `1/8`-ULP increments where deterministic BF16 stalls).
  - **#6 Fused sparse-momentum BF16-SR `CLion` for Engram/embeddings (`clion_master_dtype="bf16_sr"`, `clion_sparse_embeddings=True`):** Added single-pass `_FUSED_CLION_BF16_SR` Metal kernel eliminating the 4-byte/param FP32 `master_parameter` on large Engram tables (`-403 MB` at `600M`, `-2.15 GB` at `3B`, `-9.68 GB` at `10B`) and zeroing intermediate FP32 momentum/update buffers, with fast skip for untouched cold blocks and sparse momentum preservation (zero decay on untouched Engram rows). Kept tiny fallback group (`router q/k`, `residual_proj`, norms, EAGLE-3 drafter; `<4–7 MB`) in exact FP32 master weights.
  - **Measured M1 Max impact (`BF16`, 8-bit CMUD, `mtp=4` EAGLE-3 ON, `672/672` tests passing):**
    - **Optimizer RAM:** **600M** `1,624 MB →` **`~480 MB` (`-70.4%`, `-1.14 GB`)** | **65M** `211 MB →` **`70 MB` (`-66.8%`)**.
    - **Speed:** `600M` `opt_apply` `123.0 → 98.9 ms` (`-20%`); `600M @ 4K` `24.24 →` **`25.27 KB/s`** (`+4.2%`); `600M @ 16K` `22.93 →` **`23.57 KB/s`** (`+2.8%`).
    - **200-step 65M Quality A/B (`6.55 MB` T/M/C):** `legacy_f16_f32` `2.8035` (`T 2.4688 / M 3.2601 / C 2.6815`) vs `mud_sr_only` `2.8082` (`M 3.2602`) vs `bf16sr + sparse + fp32 fallback` `2.8148` (**Text `2.4630` beat legacy `-0.0058`**; sparse Engram beat dense by `-0.0058 bpb`). Legacy `float16/float32` remains available via `--mud-master-dtype float16 --clion-master-dtype float32`.
- [x] **Fused Metal Byte N-Gram Engram (#3) & Mamba-3 Pre-SSD Prep (#4) Kernels (`hnet/mlx_kernels.py`, `hnet/mlx_layers.py`, `tests/test_hnet_mlx_main.py`).**
  - **#3 Fused Byte N-Gram Engram (`ngram_embed_sum`, `core_engram_byte_memory`):** Lockstep 32-lane SIMD Metal kernels (zero threadgroup SRAM, zero barriers, 32-bit modulo) fusing 8-lag Mersenne-31 rolling hashing + embedding gather-sum / Core Engram FP32 concat in one pass (eliminating the `[S, B, L, D]` forward intermediate & 8-lag `int64` shift/concat ops). Microbench: **`1.41–1.43×` faster compiled fwd** (`-21 to -61 MB` RAM), bit-exact parity vs `_NGRAM_EMBED_SUM_M1` and `_rolling_byte_ngram_hashes`.
  - **#4 Fused Mamba-3 pre-SSD prep (`mamba3_pre_ssd_prep`):** Two SIMD-group Metal kernels (`_MAMBA3_META_PREP_FWD/BWD` + `_MAMBA3_ROPE_WEFF_FWD/BWD`) around `mx.cumsum(phi)` replacing ~25 full-`L` ops (`2× RMSNorm`, `softplus`, `sigmoid`, `mask`, `bc_dot`, `diag_skip`, `mean(dt)*theta`, shared `cos/sin` split-half rotation, and shifted trapezoidal `w_eff = gamma + shift(boa)`) with deterministic 2-stage backward reduction. Microbench: **`1.91×` faster fwd+bwd at `600M_4K`** (`2.95 → 1.54 ms`, `-51 MB`/layer) and **`1.25×` at `65M_64K`** (`11.16 → 8.91 ms`, `-188 MB`/layer).
  - **Measured M1 Max end-to-end (`BF16`, `mtp=4` EAGLE-3 ON, `d ≈ 0.25`, `auto` ckpt + `auto` RFMoE cap, `671/671` tests passing):** `65M @ 1K`: **`82.02 KB/s`** (`+3.3%`, `3.12 GiB`) | `65M @ 64K`: **`68.30 KB/s`** (`9.20 GiB`, `-130 MB`) | `600M @ 16K`: **`22.74 KB/s`** (`+2.3%`, `10.64 GiB`) | `600M @ 32K`: **`20.12 KB/s`** (`11.42 GiB`, `-90 MB`).
- [x] **Perf + RAM + Quality Sprint — EAGLE-3 Default, Compact BM=32 RFMoE, & Segment-Aware BF16 PaTH (`hnet/mlx_main.py`, `hnet/mlx_layers.py`, `hnet/mlx_train.py`, `mlx_rfmoe_kernel.py`, `mlx_path_kernel.py`, `mlx_model.py`, `benchmarks/train_bitloom_base.py`).**
  - **EAGLE-3 joint MTP-4 default (`hnet/mlx_main.py`, `hnet/mlx_layers.py`, `hnet/mlx_train.py`, `benchmarks/train_bitloom_base.py`):** Enabled `mtp_depth=4, mtp_mode="sequential"` by default in `bitloom_config()` and `train_bitloom_base.py`. Fixed a 4× redundant `mx.compile` cache bug where sequential EAGLE-3 still cycled `mtp_head_index` (`len(_compiled_steps): 4 → 1`). Added non-overlapping `stride=mtp_depth` windowing to `MLXSequentialByteDrafter.rollout_loss()` so every byte is predicted once across the 4 horizons at **1/4th the compute & logit RAM** (`65M_1K_mtp4`: `55.23 → 79.40 KB/s`, `-0.86 GiB`; `65M_64K_mtp4`: `49.29 → 72.16 KB/s`, `-2.2 GiB`).
  - **RFMoE `BM=32` occupancy + auto-compact packed capacity (`mlx_rfmoe_kernel.py`, `mlx_model.py`, `hnet/mlx_train.py`):** Switched `_mma_packed` forward tile from `BM=64` to `BM=32` (`1.30–1.93×` faster on Apple GPU — note MLX 0.32's `gather_mm(sorted_indices=True)` requires `lhs_indices` for correctness, which falls out of Steel and regressed 600M, so `BM=32` `_MMA_PACKED` won cleanly). Added safe clamped `packed_cap` + automatic live-density `rfmoe_packed_cap_buckets=(0.35, 0.45, 0.65, 1.0)` in `MLXHNetTrainer`, shrinking all 11 packed RFMoE activation buffers **`2.2–2.9×`** (`-1.2 GiB` peak RAM at `65M@64K` & `600M@4K` with zero truncation).
  - **Fix `path_causal_softmax` `segment_ids` bypass + BF16 PaTH matmuls (`mlx_path_kernel.py`, `mlx_model.py`):** Added native `HAS_SEG` `segment_ids` masking to `_PATH_CAUSAL_SOFTMAX_FWD` so BitLoom (`segment_ids` always present for static chunk pad isolation) no longer falls back to unfused 7-op FP32 softmax, and kept `gram / wk / qk / qw / corr` matmuls in BF16 (Apple GPU FP32 accum; exact FP32 triangular solve intact) — `1.20–1.22×` faster PaTH fwd+bwd and `-25%` attention RAM.
  - **Measured M1 Max end-to-end training throughput (`BF16`, 8-bit CMUD, `d ≈ 0.25`, `auto` ckpt, `mtp=4` EAGLE-3 ON, `670/670` tests passing):**
    - **65M (`65.3M`)**: `1K` **`79.40 KB/s`** (`3.11 GiB`; `mtp=0`: **`89.79 KB/s`**, `2.95 GiB`) | `64K` (`40` flushes, `cap=0.35`): **`67.58 KB/s`** (`9.33 GiB`; `mtp=0`: **`74.10 KB/s`**).
    - **600M (`494.7M`)**: `4K` (`cap=0.35`, `none/none`): **`24.30 KB/s`** (`10.59 GiB`, **`+18.8%` vs old `mtp=0` `20.45 KB/s`**) | `16K` (`10` flushes, `cap=0.35`, `none/none`): **`22.23 KB/s`** (`10.66 GiB`, **`+60%`**) | `32K` (`20` flushes, `cap=0.45`, `stage0/every2`): **`20.78 KB/s`** (`11.51 GiB`, **`+83%` vs old `11.34 KB/s`!**).
- [x] **Ultra-Long-Context Training Setup (`L = 4K–128K+` bytes with Active Infini-Attention Flushes, `mlx_model.py`, `hnet/mlx_model.py`, `hnet/mlx_main.py`, `hnet/mlx_train.py`, `hnet/data.py`, `data/download_bitloom_corpus.py`, `benchmarks/long_horizon_2v3.py`, `benchmarks/train_bitloom_base.py`).**
  - **Multi-window PaTH batching & Infini init fix (`mlx_model.py`):** Extended `MLXPaTHAttention.forward_arrays` to batch all leading equal-width full PaTH windows (`n_full >= 2`) via `_batched_path_chunks` even when a trailing remainder chunk exists (e.g. `336 = 128+128+80`, `5240 = 128×40+120`), and changed `memory_gate` init from `0.0` (`sigmoid = 0.50`) to `-2.0` (`sigmoid ≈ 0.119`, matching `topk_gate`) so context-ramp transitions past `path_window_size` have zero untrained-memory shock.
  - **Hardware-aware activation checkpointing (`hnet/mlx_model.py`, `hnet/mlx_main.py`, `hnet/mlx_train.py`):** Added `checkpoint_stages` modes (`"none"`, `"stage0"`, `"all"`) + `auto_checkpoint_policy()` calibrated against `mx.device_info()["max_recommended_working_set_size"]` (`<62%` → zero checkpointing for `+14–23%` speed; `62–80%` → `stage0+every2`; `>=80%` → `all+every2` to avoid the `4.2×` macOS GPU paging cliff). On M1 Max (`32 GiB`), `65M` up to `64K` and `600M` up to `16K` run **completely uncheckpointed**; on M5 Ultra (`256 GiB`), `600M–3B` stay uncheckpointed up to `64K–128K`.
  - **Single-document long corpus & curriculum (`hnet/data.py`, `data/download_bitloom_corpus.py`, `hnet/mlx_train.py`):** Added `ByteCorpus(..., doc_sep=b"\x00")` (indexes windows strictly within single documents `>= seq_len`, zero cross-document leakage into Infini memory) + `download_bitloom_corpus.py --long-context` (`min_chars=16384, max_chars=262144, doc_sep=NUL`, recorded in `manifest.json`). Added `build_seq_len_schedule()`, `default_long_context_schedule()` (`1K → 4K → 16K → 32K → 64K → 128K`), constant-bytes `active_batch_config_at()` (capped at `cur_batch <= 16` with `grad_accum` absorbing the rest), random crop offsets, stale compiled-graph eviction + `reset_memory(cur_batch)`, and live `infini_gate_mean` / `step_bytes` / `active_seq_len` telemetry.
  - **Long-context CLI & evaluation (`benchmarks/train_bitloom_base.py`, `benchmarks/long_horizon_2v3.py`, `benchmarks/train_multidomain_curve.py`):** Upgraded `--long-context` preset (defaults to `seq_len=16384`, scales cleanly to `128K+` at `64 KB/step`, `path_window_size=128`, `--checkpoint-stages auto|none|stage0|all`), wired `--infini-memory-expand` (`128`/`256`), `--infini-feature-map` (`elu`/`favor`), extended `position_bins_bpb` through `64K-128K`, and halved `>=16K` eval/passkey peak RAM via `B=1` eval batches.
  - **Measured M1 Max long-context Pareto throughput (`BF16`, 8-bit CMUD, canonical power-of-2 2-mat RFMoE + 30% Engram, `669/669` tests passing):**
    - **65M `R=1` (`64.6M`, `auto` policy picks optimal row automatically)**:
      - `L=1K (W=256, 0 flushes, none)`: **`87.28 KB/s`** (`3.34 GiB`)
      - `L=4K (W=128, 2 flushes, none)`: **`83.69 KB/s`** (`3.45 GiB`)
      - `L=8K (W=128, 5 flushes, attn)`: **`73.04 KB/s`** (`2.95 GiB`)
      - `L=16K (1×4, 10 flushes, none)`: **`61.28 KB/s`** (`3.42 GiB`, `+14.0%` vs `all+attn` `53.78`)
      - `L=32K (1×2, 20 flushes, none)`: **`63.11 KB/s`** (`5.84 GiB`, `+20.6%` vs `all+e2` `52.31`)
      - `L=64K (1×1, 40 flushes, none)`: **`63.53 KB/s`** (`10.42 GiB`, `+22.6%` vs `all+e2` `51.84` — **faster than 16K!**)
      - `L=128K (1×1, 81 flushes, all+e2)`: **`46.85 KB/s`** (`11.81 GiB` — **`4.23×` faster** than uncheckpointed `11.08 KB/s` @ `19.88 GiB` paging cliff!)
    - **65M `R=4 MoD=0.5`**: `L=4K (W=128, 2 flushes, ckpt=rec_e2)` **`64.12 KB/s`** (`3.42 GiB`).
    - **600M `R=1` (`492M–596M`, `12L D=1024`)**: `L=4K` **`20.45 KB/s`** (`11.70 GiB`) → `L=16K (none)` **`16.11 KB/s`** (`11.82 GiB`, `+16.8%` vs `all+e2`) → `L=32K (none / stage0+e2)` **`13.29 / 12.52 KB/s`** (`18.26 / 12.45 GiB`) → `L=64K (all+e2, 40 flushes)` **`5.81 KB/s`** (`18.87 GiB`).
- [x] **Ranked Training Speedups — 56M & 500M (`hnet/config.py`, `hnet/mlx_main.py`, `hnet/mlx_model.py`, `hnet/mlx_kernels.py`, `hnet/mlx_layers.py`, `hnet/mlx_train.py`, `benchmarks/train_bitloom_base.py`, `mlx_path_kernel.py`, `mlx_model.py`).**
  - **#1 Trim cubic 3-stage capacity padding:** Added per-stage `stage_capacity_factors` (`(1.25, 1.05)` 2-stage, `(1.20, 1.02, 1.02)` 3-stage default in `bitloom_config`, trimming `L=1024` caps `[496, 240, 120] → [496, 208, 88]`) with proportional `capacity_factor_override` scaling, `--stage-capacity-factors` CLI, and checkpoint compat. On 640 real T/M/C sequences (`ckpt_best`), Stage-2 overflow is only `0.10%` (`S0=1.87%, S1=1.33%, max=2.22%` vs `1.91%` cubic).
  - **#2 PaTH Attention triangular solve & dead-Infini pruning:** Replaced 1-thread-per-column Metal triangular solve in `mlx_path_kernel.py` with 8×8 SIMD-group Metal kernels + specialized `path_triangular_solve_unit_diag(matrix, beta_diag)` + VJP (`5.15×` at `120×120`: `8.613 → 1.674 ms`; `3.56×` at `80×80`: `2.516 → 0.706 ms`). Added bit-exact (`0.00e+00`) dead-Infini pruning in `MLXPaTHAttention` (skipping empty-initial `_retrieve_memory` and discarded final `_next_memory` when `persist_memory=False`: `66.99 → 62.66 ms` fwd+bwd on 6L `B=32, M=88`). Also fixed a pre-existing Metal 31-buffer argument limit on deep `>=8L` `R>=2` checkpointed stacks (`identity_path_gate=True`) via a bit-exact `_grad_fusion_barrier` on `token_gate`. (Kept `path_window_size=256` after A/B showed `W=256` beats `W=64` once `M<=88`.)
  - **#3 Fused Mamba-3 SSD backward + shared RoPE:** Added paired `_SSD_BC_GRAD` Metal kernel in `hnet/mlx_kernels.py` sharing lower-triangular `score_sm` in 16 KB threadgroup SRAM across `dB` and `dC` + threadgroup `cs_s` caching in `_SSD_OUTPUT` (`1.28×` faster: `4.08 → 3.18 ms` at `B=32, L=1024, H=8, P=64, N=32, Q=64`, exact parity `dC=0.0, dB=1.43e-6`), plus shared `cos`/`sin` (`_rot_neg_phase_pair`) in `hnet/mlx_layers.py`.
  - **#4 Zero-kernel multipliers:** Fixed `MLXRFMoE` `_effective_weight_cache` reuse across `R=4` recurrent loops during training (`~60 ms/mb` saved at 500M `R=4`), and added `L=512 → 1024` sequence-length warmup (`seq_len_start`, `seq_len_warmup_steps`, `--seq-len-start`, `--seq-len-warmup-ratio`) with exact per-step `bytes_seen_total` tracking.
  - **Measured end-to-end training speedups (M1 Max, BF16, Cautious MUD intact, `374/374` tests passing):**
    - **56M `R=1`** (`B=32×2×1024`, trained `ckpt_best`): `49.7 KB/s` baseline (`50.9 KB/s` cubic w/ new kernels) → **`59.6 KB/s`** (`+20.0%` vs baseline, `7.01 GiB`); `L=512` warmup: `596.0 ms/st` (`2.1×` step rate, `5.15 GiB`).
    - **56M `R=4 + MTP-3`** (`B=32×2×1024`, trained `ckpt_best`): `38.3 KB/s` baseline (`41.5 KB/s` cubic w/ new kernels) → **`47.5 KB/s`** (`+24.0%` vs baseline, **`7.37 GiB`** vs `9.49–10.42 GiB`).
    - **500M `R=1`** (`512.0M`, `12L, D=1024, E=16×768`, `B=8×4×1024`, ckpt=True, 8-bit CMUD): `3.73 KB/s` (`13.08 GiB`, cubic) → **`4.87 KB/s`** (**`+30.6%`**, `11.50 GiB`, `-1.58 GiB`); `L=512` warmup: `3945.3 ms/st` (`2.17×` step rate, `10.47 GiB`).
    - **500M `R=4`** (`512.0M`, `MoD cap=0.5`, `B=8×4×1024`, ckpt=True, 8-bit CMUD): `2.89 KB/s` (`16.82 GiB`, cubic) → **`3.55 KB/s`** (**`+22.8%`**, `14.44 GiB`, `-2.38 GiB`).
- [x] **Canonical Mamba-3 56M Base Checkpoint (`runs/bitloom_mamba3_56m_base_p1/`, `runs/bitloom_mamba3_56m_base/`).**
  - Trained 2-phase 262.14 MB 1-epoch canonical base combining all validated upgrades (SISO Mamba-3 `N=32`, 3-Stage H-Net `16×`, 3D stacked RFMoE-Zipf `E=8×512, d=0.25, w_down*0.01`, `#1+#2` Engram, Batched 3D 8-bit Cautious MUD, `B=32×2×1024 = 65,536 B/step`), resumable onto `runs/corpora/bitloom_mix_v2_2gb/`:
    - **Phase 1 (`222.82 MB`, 3,400/4,000 steps, `R=1, MTP-0`, `55.68M`):** Val BPB **`1.824`**, **`49.7 KB/s`**, `8.56 GiB`, `1.32h` active train wall, `510.8 B/s` streaming.
    - **Phase 2 Cooldown (`39.32 MB`, 600 steps warm-started via `--init-from`, `R=4, MTP-3, mod_loop_capacity=0.5`, `55.88M`):** Val BPB **`1.827`** (`T=1.702 / M=2.066 / C=1.712`, long-context gain `+0.091`), **`51.0 KB/s`** (`1.92×` faster than retired Mamba-2 262 MB run's `26.5 KB/s`), **`8.81 GiB`**, `0.21h` (`12.8m`), `comp=16.32×`, `gate=0.41`, `max_w=5.03`, `rf_d=0.253` (`top2=51.7% / top4=74.4%`).
    - **Inference (`ckpt_best`, 256 B T/M/C):** real-byte compiled streaming **`491.4 B/s`** (`T=541 / M=419 / C=515`, `+61%` vs retired Mamba-2 262 MB `304.7 B/s`); greedy autoregressive `402.0 B/s` (unpacked) → **`427.4 B/s`** (2-bit packed); packed + MTP-3 speculative **`65.9%` acceptance** (up to **`591 B/s`** on Code). Also fixed `MLXRFMoE.update_stats()` `_in_compiled_decode` guard and `model.eval()` in `benchmarks/train_bitloom_base.py` sampling/streaming helpers.
- [x] **Per-Expert RFMoE Engram A/B (`benchmarks/ab_rfmoe_engram.py`, `runs/bitloom_rfmoe_engram_exp/results.json`).**
  - **Part A — Pretraining (`9.83 MB` Text/Math/Code, `~11.3M` BitLoom-3S `R=1`, param-matched `262K` Core Engram table):**
    - `baseline_shared` (`11.20M`): **`2.538 bpb`** (`T 2.251 / M 2.797 / C 2.567`), **`74.2 KB/s`**, `1.18 GiB`.
    - `per_expert_private` (`11.43M`, `32` private tables): `2.716` vs `2.735` early (−0.019 @ 4.9 MB), tied **`2.538 bpb`** final (`71.8 KB/s`, `1.20 GiB`).
    - `shared_per_expert_gate` (`11.44M`, shared table + per-expert low-rank gate): **`2.537 bpb`** (−0.001, `71.0 KB/s`, `1.24 GiB`).
    - Verdict: keep simple **shared Stage-0 + shared Core L0 Engram** for general pretraining (same BPB, +3–4% faster).
  - **Part B — Phase-4 Frozen-Base Cold Append (`4.10 MB` of 85% French + 15% Old replay, base `French=4.211 / Old=2.538`, 0 base params mutated):**
    - `cold_rfmoe_only` (`1.64M` trainable): `db=0.0` French **`+0.375`** / Old `+0.0178`; **`db=2.0` French `+0.108` / Old `+0.0008`**.
    - **`cold_rfmoe_core_engram`** (`1.97M`, private Engram strictly gated by `gate_stack[8:10]`): `db=0.0` French **`+0.374`** / Old **`+0.0161`**; **`db=2.0` French `+0.274` (`2.54×` more gain!) / Old `+0.0031`**; `db≥4.0` exact `+0.0000` drift.
    - `cold_rfmoe_stage0_engram` (`1.91M`, naive uncontextualized `sigmoid` gate on `embed_bytes`): `db=0.0` French `+0.591`, but leaked `+0.0269` Old drift even at `db≥4.0` (sigmoid never shuts off to `0.0`).
    - `cold_s0_enc_relu_engram` / `cold_s0_dec_relu_engram` (`2.18M`, contextual unsigned L2 `ReLU(‖A·norm(h)‖ - b)` post-Stage-0 enc/dec): huge raw French gain (**`+0.792` / `+0.843 bpb`** at `db=0.0`), but unsigned `‖A·h‖ ≥ 0` still fired heavily on Old (`s0_fire = 97%/72%` at `db=6.0`, `+0.0078` drift).
    - **`cold_s0_dec_signed_engram`** (`2.18M`, **contextual signed hyperplane `ReLU(w·norm(h_dec) - b)`** post-Stage-0 decoder): **dominated the entire Pareto frontier** — `db=0.5` French **`+0.467`** / Old `+0.0148`; **`db=1.5` French `+0.371` (`3.4×` over `cold_rfmoe_only` at low drift!) / Old `+0.0042` (`s0_fire = 85% French / 9% Old` = `9.4×` selectivity!)**; **`db=2.0` French `+0.139` / Old `+0.0003` (`10.5×` selectivity: `21%/2%`)**; `db≥3.0` exact **`+0.0000` drift (`0%/0%`)**.
  - **Expert & Cold-Adapter Gate Design Note (verified):**
    - **Never use `sigmoid`** for cold/modular experts or cold Engrams — it never zeroes out and permanently leaks Old-domain drift.
    - **Base multi-domain RFMoE pretraining:** keep unsigned L2-norm **`ReLU(‖A·norm(h)‖ - b)`** (expressive multi-direction subspace gating + Zipfian bias controller).
    - **Cold-appended domain experts & private Engram adapters:** use a **contextual signed hyperplane gate `ReLU(w·norm(h) - b)`** (placed on multi-byte contextual states like post-Stage-0 decoder or inner core, trained with **15% negative-domain replay** and nonzero `init_bias > 0`). *Why:* unlike unsigned `‖A·h‖ ≥ 0` (which must push `A` orthogonal to every old domain), a signed dot product pushes old replay inputs strictly negative (`< 0 → exact 0.0` during training), giving ~`10×` domain selectivity and clean `0.0000` shutoff via `db`.
- [x] **True sparse early-exit + 2-bit packed M=1 decode in RFMoE (`mlx_rfmoe_kernel.py`, `mlx_model.py`, `hnet/mlx_main.py`).**
  - Diagnosed why Phase 3 `θ=2.0–3.5` (`-46%..-62%` active experts) showed zero decode speedup: `MLXRFMoE._metal_grouped_linear` bypassed pinned weights by re-stacking & re-ternarizing all `E` experts every step, `b_gate` (`rank=32`) failed `_GEMV`'s `I % 128 == 0` guard and ran dense, and RFMoE ignored 2-bit packed weights.
  - Added 4-launch fused early-exit M=1 Metal kernels (`rfmoe_m1_forward`: `_RFMOE_M1_SCORE`, `_RFMOE_M1_UP_BGATE`, `_RFMOE_M1_MID`, `_RFMOE_M1_DOWN_SUM`) supporting both 2-bit packed ternary (`PACKED=True`, `8×` less weight traffic) and pre-stacked pinned dense weights (`PACKED=False`), with inline Sylvester FWHT + FP8-E4M3 roundtrip, `if (!active[e]) return;` before reading any expert weight or activation, and zero host syncs (`mx.compile`-safe, dynamic runtime `theta`/`bias`). Also relaxed `_GEMV` `I % 128 → I % 4` for unpinned `b_gate`.
  - Measured (BF16, compiled, 6-layer pipelined RFMoE M=1): `D=512, E=8` **`3.726 → 0.627 ms`** at `1/8` active (**`5.94×`**, `0.535 ms` at `0/8` = `6.90×`); `D=1024, E=16` **`17.585 → 0.775 ms`** at `1/16` active (**`22.69×`**, `2.23×` faster than `16/16` `1.732 ms`; `0/16` `0.580 ms` = **`30.36×`**). On the 55.85M BitLoom checkpoint (`runs/bitloom_rfmoe_engram_2gb/ckpt_best`): inner 6L PaTH+RFMoE core step dropped **`10.19 → 4.94 ms` (`2.06×`)** at `θ=0.01` and **`8.81 → 4.74 ms` (`1.86×`)** at `θ=3.5`; end-to-end streaming rose `473 → 511 B/s` (`+8%`, inner core now only ~17% of byte latency).
- [ ] **3-Tier Hot-VRAM / Warm-RAM / Cold-SSD (`mmap` / async NVMe) weight & Engram tiering for `300M–10B+` RFMoE serving.**
  - Build on Phase 3's ~91% top-4 hot-set locality, `rfmoe_m1_forward`, and signed-gate private cold Engrams (`adding_experts.md`):
    - **Tier 0 (Hot VRAM / GPU wired):** Pin top-4 Zipf experts + shared Stage-0/L0 Engram in 2-bit packed GPU buffers (~91% of chunk steps hit zero paging).
    - **Tier 1 (Warm Host RAM):** Keep mid-frequency experts & active domain Engrams in pinned host RAM for fast unified/DMA fetch.
    - **Tier 2 (Cold NVMe SSD via `mmap` / async prefetch):** Store long-tail cold experts (e.g., Phase-4 appended languages/codebases) and their private post-Stage-0 decoder Engram tables on SSD (`2-bit` packed expert weights are tiny — ~1–4 MB/expert at 1B–10B scale, ~0.2–0.6 ms sequential NVMe read), paging them in lazily only when `ReLU(score - bias) > 0` fires (with optional early-layer lookahead prefetching).
- [x] **Phase 3 Base-Model Evaluation (`benchmarks/eval_bitloom_phase3.py`, `runs/bitloom_rfmoe_engram_2gb/phase3_eval.json` & `phase3_eval_dashboard.png`).**
  - **Inference decode modes (`256` bytes, Text/Math/Code):** unpacked vanilla `501.8 B/s` → packed vanilla `577.7 B/s` (+15.1%) → **packed + MTP-3 speculative `624.2 B/s` (+24.4%)** with **70.1–76.1% MTP-3 acceptance** (`2.82–2.88 B/verify`).
  - **Per-domain RFMoE hot-set locality:** Text `top2=77.6% / top4=89.5%`, Math `top2=80.4% / top4=91.4%`, Code `top2=80.2% / top4=91.7%` (~91% mass in 4/8 hot experts).
  - **RFMoE `θ` sparsity Pareto:** `θ=0.01` (`1.473 bpb`, `1.39/8` active) → **`θ=2.0` (`1.473 bpb`, +0.000 loss, `0.75/8` active = −46% expert evals)** → **`θ=3.5` (`1.474 bpb`, +0.001 loss, `0.53/8` = −62%)** → `θ=5.0` (`1.478`, `0.37/8` = −73%) → `θ=30.0` (`1.575`, `0.00/8` = +0.102 bpb).
  - **Eval-time loop depth (`R=1..4`):** Val BPB flat `1.473` across `R=1..4` (`R=2` streams at `490.8 B/s`).
  - **16K-byte context extrapolation (16× training length `L=1024`):** Disjoint Val BPB continues dropping smoothly from `1.470` (`0–512 B`) → `1.438` (`2K–4K`) → `1.391` (`4K–8K`) → **`1.390 bpb` (`8K–16K`: Text `1.305`, Code `1.043`, Math `1.823`)**. Passkey NLL recall gain `+0.590 bpb` at `1K` and `+0.155 bpb` at `2K`, tapering to `~0` at `4K–16K` (training `L=1024` never flushed a 256-chunk Infini window).
- [x] **Phase 4 Extensible RFMoE Cold-Expert Append (`mlx_model.py`, `hnet/mlx_main.py`, `benchmarks/exp_bitloom_phase4_extensible.py`, `runs/bitloom_rfmoe_engram_2gb/phase4_extensible_dashboard.png`).**
  - Ported `MLXRFMoE.add_expert()`, `MLXBitNet.add_rfmoe_experts()`, and `append_bitloom_rfmoe_experts()` with FP32 bias, frozen-base integrity guard in `MLXHNetTrainer`, and unit test coverage.
  - Appended `+2` experts/layer (`E=8 → 10`, `9.83M / 66.14M` trainable) onto frozen `ckpt_best` (`0.0` cold-append diff, **`0 / 538` base params mutated**, `0.0` reload diff on `ckpt_ext_french_e10`), evaluated on held-out French Wikipedia (`base 2.987 bpb`) vs Old Text/Math/Code (`base 1.473 bpb`) over `400` steps (`6.55 MB`):
    - **Arm A (100% French, zero replay):** `db=0` French `−0.102 bpb` / Old `+0.1667` → raised to cold tier `db=15.0`: French **`−0.050 bpb`**, Old **`+0.0026`**, selectivity **`3.02×`** (`21.7%` French vs `7.2%` Old fire).
    - **Arm B (85% French + 15% Old replay, base still 100% frozen):** `db=0` French **`−0.102 bpb`** / Old `+0.0110` (15× less forgetting!) → cold tier `db=4.5`: French **`−0.094 bpb`** / Old `+0.0046`; `db=6.0`: French **`−0.087 bpb`** / Old `+0.0028` (**+74% more gain than Arm A at equal drift**); `db=8.0`: French **`−0.072 bpb`** / Old **`+0.0010`** (`1.89×` sel); **`db=11.0`: French `−0.046 bpb` / Old `+0.0001` (zero forgetting, `4.36×` sel: `14.5%` vs `3.3%`)**; `db=15.0`: `14.90×` sel (`5.9%` vs `0.4%`, `+0.0000` drift).
- [x] **Phase 2 Base Runs: 55.6M/55.85M BitLoom-RFMoE-Zipf + #1/#2 Engram at 262 MB and 2.10 GB (`runs/bitloom_rfmoe_engram_base/`, `runs/bitloom_rfmoe_engram_2gb/`).**
  - **262.14 MB full epoch** (`16,000 steps × B=16×1024`, `55.65M`, `mtp=0`, `2.76h`, `26.5 KB/s`, `6.67 GiB`): Val BPB **`1.677`** (`T 1.590 / M 1.895 / C 1.546`), context gain **`+0.158`**, comp `16.39×`, `top2=50.6% / top4=73.4%`, `max_w=7.91`, streaming `304.7 B/s`. At step 1,000 (`16.38 MB`) already beat both non-Engram 51.9M RFMoE (`2.336`) and 56.6M Dense (`2.348`) at 1,500 steps (`24.58 MB`) with 33% less data (`2.316 bpb`).
  - **2.10 GB full epoch** (`64,000 steps × B=32×1024`, `55.85M`, `mtp_depth=3`, `15.74h`, `37.4 KB/s`, `12.35 GiB`, identical `10.53 MB` val split via `runs/corpora/bitloom_mix_v2_2gb/`):
    - Val BPB **`1.473 bpb`** (**−0.204** vs 262 MB): **Text `1.413`**, **Math `1.670`**, **Code `1.336`** (`Train EMA 1.454`, gap `0.019`).
    - Long-context gain (`0–255` vs `512–1023`): `1.632 → 1.427` (**`+0.205 bpb`**).
    - Hierarchy & MoD-Loop: domain-adaptive compression (`Code 15.8× / Text 13.8× / Math 12.6×`, overall `14.06×`), gate `0.28` (`0.0%` MoD ovf, `0.4%` chunk ovf), emergent 73-byte `#` banner collapse into 1 core chunk.
    - RFMoE-Zipf: `[29.7%, 17.3%, 13.7%, 10.4%, 9.2%, 7.9%, 6.7%, 5.2%]` (`top2=47.0% / top4=71.0%`, `rf_d=0.325`, `loc=0.065`, `max_w=8.62`, zero dead experts).
    - Compiled streaming decode: **`432.6 B/s`** (`T 446 / M 401 / C 451`, **+42%** vs 262 MB, `44–56%` loop skip); added byte-safe DRY + `min_p` sampling, `--mtp-depth`, `--init-from` to `benchmarks/train_bitloom_base.py` and `--workers` parallel download to `data/download_bitloom_corpus.py`.
- [x] **BitLoom Engram Ablation: #1 Stage-0 Byte Hash N-Grams vs #2 Core L0 Boundary-Invariant Pooled Engram vs #1+#2 (`runs/bitloom_engram_ab/`).**
  - Implemented `MLXByteNgramEmbedding` (#1, byte 3–8-grams at Stage 0) and `MLXCoreByteEngram` (#2, boundary-invariant chunk-span pooled byte 3–6-grams + DeepSeek context gating & 4-chunk causal conv at Core L0) in `hnet/config.py`, `hnet/mlx_layers.py`, `hnet/mlx_model.py`, and `hnet/mlx_train.py`, with strict causality, compiled streaming `generate()` parity, and `HNetCMUD` embedding-table routing (**252/252** tests passing).
  - Controlled 4-arm A/B (`8.19 MB`, `1,000 steps × B=8×1024`, 3-Stage RFMoE-Zipf `E=8, d=0.25`, `mud_max_row_rms=0.5`):
    - Baseline RFMoE-Zipf (`9.53M`): `2.594 bpb` (`T 2.345 / M 2.825 / C 2.612`), `38.7 KB/s`, `1.82 GiB`, `545.2 B/s` stream
    - **`#1` Stage-0 Byte N-Grams** (`11.11M`, `9.54M` body): **`2.452 bpb` (−0.142!)** (`T 2.170 / M 2.727 / C 2.459`), **`40.7 KB/s`**, `1.93 GiB`, `484.9 B/s` stream, `top2=54.0%`
    - `#2` Core L0 Pooled Engram (`10.09M`, `9.57M` body): `2.590 bpb` (−0.004) (`T 2.338 / M 2.814 / C 2.619`), `40.5 KB/s`, `2.03 GiB`, `428.2 B/s` stream
    - `#1 + #2` Combined (`11.67M`, `9.57M` body): **`2.444 bpb` (−0.150)** (`T 2.167 / M 2.699 / C 2.466`), `38.4 KB/s`, `2.11 GiB`, `349.1 B/s` stream
  - Fused `core_engram.byte_memory` + `cur_sum` + `_advance_byte_history` inside `_get_compiled_top_enc_route()` (`hnet/mlx_model.py`) and added a `step_len == 1` slice path in `_rolling_byte_ngram_hashes()` (`hnet/mlx_layers.py`), cutting `#1 + #2` streaming decode overhead from `−28%` to **`−1.5%` outer latency** (`810.4` vs `822.6 B/s`) / **`−1.7%` equal-loop streaming** (`203.4` vs `206.9 B/s`).
  - Promoted **`#1 + #2` (`byte_ngram_embeddings=True`, `core_engram=True`)** to `bitloom_config()` defaults (keeping `TernaryHNetConfig` defaults `False` for legacy checkpoint compat, with `--no-byte-ngram-embeddings` / `--no-core-engram` opt-outs and all Astra review P1/P2 fixes verified).
- [x] **Tiled `simdgroup_matrix` + zero-sync GPU compaction Metal kernels for RFMoE (Astra).**
  - Replaced naive scalar loops in `mlx_rfmoe_kernel.py` with: (1) `_COMPACT` (`simd_prefix_exclusive_sum`, 1 SIMD group/expert, zero CPU syncs, shared once across `b_gate`/`w_up`/`w_mid`/`w_down` + backward via `compact_routes`/`routed_grouped_linear` in `mlx_model.py`); (2) `_MMA` (`simdgroup_float8x8` 32×32 register-tiled hardware MMA for forward, `dX`, and `dW`, skipping inactive tiles/tokens along `M`/`K` with exact in-place zeroing); (3) `_GEMV` (4-SIMD-group reduced M=1 kernel) + compiled pinned decode path in `MLXRFMoE._metal_forward_arrays`.
  - Verified **282/282** tests passing (72 parametrized FP32/BF16/FP16 forward+VJP shape/mask/compile-trace tests + full BitLoom/H-Net/convert/audit/generate suites).
  - Measured on M1 Max (`E=8, d=0.25`, BF16, compiled):
    - Kernel fwd+bwd microbenchmark: `T=128 (256²)` **`4.84×`** (`1.873 → 0.387 ms`), `T=512 (256²)` **`15.98×`** (`6.538 → 0.409 ms`), `T=960 (256²)` **`23.38×`** (`11.770 → 0.503 ms`), `T=512 (512²)` **`37.50×`** (`24.894 → 0.664 ms`).
    - End-to-end 3-Stage BitLoom RFMoE-Zipf (`9.53M`, `B=8×1024`, `d=0.25`): training **`19.7 → 38.2 KB/s`** (**1.94×**, **3.03×** vs v1; 72% of `6.32M` Dense `53.3 KB/s`), peak **`1.90 GiB`**, streaming decode **`483.1 → 558.8 B/s`** (**+15.7%**, 88% of Dense `636.2 B/s`).
- [x] **Eliminate RFMoE expert collapse via Option A (aux-loss-free symmetric bias controller + `rfmoe_norm_scores` + masked multi-loop MoD stats).**
  - Root-caused v1 collapse via per-layer diagnostics (`L0`–`L3`): (1) one-sided `lam * ReLU(||z||-b)` + C-Lion `cautious_mask` created an irreversible dead-ReLU trap once `b > max ||z||`; (2) `mlp_norm.weight` shrank ~14× (`||z||` `2.44 → 0.17`) to cheat `density_loss` while sign-based C-Lion caused 200× multiplicative `lam` integral windup; (3) MoD-Loop recurrent blocks (`L1`/`L2`) overwrote Loops 0–2 with Loop 3's empty zero-padded buffer (`sh=128`, `d=0.000`); (4) layer-summed Zipf KL pushed Ranks 2–8 past the dead-ReLU cliff (`d=0.125`, `top2=96.4%`).
  - Fixes (`mlx_model.py`, `hnet/mlx_main.py`, `hnet/mlx_train.py`, `mlx_train.py`):
    - Symmetric scale-invariant per-expert bias controller (`update_rfmoe_biases`, DeepSeek-V3 style generalized to water-filled Zipf staircase target rates; freezes `bias` out of gradient descent so dead experts auto-revive even at `d=0.0`, default on via `rfmoe_bias_controller=True`, `--rfmoe-use-zipf-bias`).
    - Unit-RMS score input normalization (`rfmoe_norm_scores=True` default in BitLoom `main_config_for`) decouples routing scores from `mlp_norm.weight`.
    - Masked multi-loop stat accumulation (`_rfmoe_valid_mask`, `_rfmoe_accumulating`) across Loops `0..R-1` on real chunks only + layer-averaged `rfmoe_aux_losses(..., average=True)`.
  - Verified **150/150** tests passing (including dead-expert revival from `b=8.0` and MoD-Loop stat preservation).
  - Re-ran controlled 3-arm A/B (`runs/bitloom_rfmoe_ab_v2/`, `8.19 MB`, `1,000 steps × B=8×1024`):
    - Dense BitLoom (`6.32M`): `2.603 bpb` (`T 2.349 / M 2.834 / C 2.625`), `49.6 KB/s`, `1.72 GiB`, `580.3 B/s` stream
    - RFMoE BiasCtrl Uniform (`9.53M`, `E=8`, `d=0.25`): `2.598 bpb` (`T 2.359 / M 2.825 / C 2.611`), `19.6 KB/s`, `1.87 GiB`, `528.5 B/s` stream | **`d=0.250`**, `top2=27.7%`, `top4=53.1%`
    - **RFMoE BiasCtrl Zipf (`9.53M`, `E=8`, `d=0.25`, `s=1.0`, `α=0.1`)**: **`2.591 bpb`** (**−0.012** vs Dense, **−0.007** vs Uniform, **−0.113** vs v1 Zipf; beats Dense on all 3 domains: `T 2.347 / M 2.824 / C 2.601`), `19.7 KB/s` (**+56%** vs v1), `1.95 GiB`, `483.1 B/s` stream (**+39%** vs v1) | **`d=0.243`**, **`top2=51.0%`**, **`top4=72.8%`** (matching `52.1% / 73.9%` theoretical Zipf, `loc KL=0.106` vs `40.16` in v1!).

Controlled 3-arm A/B (2026-12-14, same 4.3M BitLoom setup, 200 steps, seed 42, `README.md` val):

| Arm | Trainable | Wall | Steady B/s | Peak | Val CE | Val BPB | Comp | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain (conv1d + O(L) scatter + frozen emb) | 4.32M | 13.18s | 16,217 | 0.35 GiB | 2.7653 | 3.989 | 3.09x | 1.000 |
| + Synergies (`span_cond` + `adaptive_loop`) | 4.33M | 13.24s | 15,751 | 0.38 GiB | **2.6718** | **3.855** | 2.91x | 0.851 |
| + Synergies + TrainOpts (`anneal 1.15`, `R 1->2`, `8bit-MUD`) | 4.33M | **11.10s** | **19,226** | 0.40 GiB | 2.6974 | 3.891 | 3.42x | 0.824 |

*(Single-seed 200-step diagnostic; multi-seed / larger-corpus validation still needed before
making any quality claim beyond this smoke scale.)*

---

## RFMoE design reference

Ref: RFMoE (arXiv 2604.00801), on AoE (2501.13074) + ReMoE.

Per expert body (3 mats, depth matches dense hybrid FFN):  
`E_i(x) = W_down(silu(W_mid([σ(x A_gate B_gate) ⊙ (x W_up)])))`.  
Expand gate is sigmoid-GLU (paper), not SwiGLU; mid/down are shared depth with dense up→mid→down.  
`A_gate` D×r dual-use (score + gate).
- Score `s_i = ‖x A_gate‖₂`; gate `G_i = ReLU(s_i − b_i)`; fire `1{G_i ≥ θ}`.
- `z = x A_gate` computed ONCE: norm decides, same z feeds B_gate. Skip path = FLOP saving
  (skip W_up/W_mid/W_down + B_gate when not firing).
- Combine `h = x + Σ G_i·E_i` — NO divide-by-count (score = mix weight; RMSNorm renormalizes).
- Sizing `r ≈ D/16`. Decision-dedicated params = scalar `b_i` + global `θ`.
- Expert tensors: `{A_gate, B_gate, W_up, W_mid, W_down, b_i}`.
- Train: pre-threshold `G_i` = differentiable proxy. Bias warmup `b_i≈1e-6` (all fire early),
  λ ramps sparsity. GLOBAL density target, not per-layer.
- Gains (paper, ≤0.8B): PPL −12–19%, θ gives 20× fewer acts / −31% FLOPs. UNPROVEN >0.8B. Research bet.

## Locality reg reference

Load-balance = data-center assumption. Local wants concentration: hot set VRAM-resident, tail offloads.
Target = staircase (uniform within memory tier, step down across): `π = (1−α)·Zipf(s) + α·Uniform(1/N)`.
- Head Zipf → hot-tier ordering; tail uniform → floor π_i ≥ α/N keeps cold experts alive.
- Knobs: `s` head skew (→ hot-set size), `α` tail floor. Set s so top-M (VRAM-fitting) mass ≥ ~0.95.
- Loss `λ_loc·KL(π ‖ sort_desc(p))`. p = usage EMA. KL(π‖p) direction → ∞ as p_i→0 (forbids dead expert).
- On RFMoE: bias `b_i` IS usage control; locality shapes b_i distribution; appended experts → high bias → cold.
- Curriculum: flat early (α≈1) so whole population trains, anneal to skew → cold experts competent but rare.

## Extensible MoE reference (thread 2)

Why self-gating enables it: standard router `G∈D×N` bakes in N — adding expert N+1 renormalizes ALL
routing (softmax over N), breaks load balance, needs router retrain. RFMoE has no central router: append
`{W_up, W_mid, W_down, A_gate, B_gate, b_i}`, existing fire decisions unchanged, residual-add preserves old behavior when frozen.

Procedure, after base training: append with low/moderate b_i (~1.5) so the new expert receives gradients → freeze
everything else → train it on **85% new domain + 15% negative-domain replay** + diversity term → raise b_i into
the cold tier → re-tune θ so density stays pinned (else cost grows with N).

Why 15% negative-domain replay is required: RFMoE has no central softmax router forcing experts to compete; each
appended expert gates itself independently via `ReLU(‖a_gate(x)‖ − b_i)`. On 100% new-domain batches, `a_gate` sees
zero gradient on old-domain inputs, so `‖a_gate(x)‖` grows generically large and fires ~100% on *all* domains,
corrupting old predictions (`+0.167 bpb` raw forgetting in Phase 4). Mixing ~15% old-domain replay (with the base
still 100% frozen) gives direct contrastive CE gradients: because frozen base experts already fit old tokens well,
firing a new-domain expert on old tokens raises old CE loss, actively pushing `‖a_gate(x_old)‖` down below `b_i`
while new-domain CE pushes `‖a_gate(x_new)‖` up above `b_i` — cutting raw forgetting 15×, delivering +74% more
new-domain gain at equal retention, and achieving 4.36×–14.9× niche selectivity at zero old drift once `b_i` is
raised into the cold tier.

Hard problems: niche-finding (bias too high=dead, too low=duplicates) is THE problem; density drift with N;
joint-optimality loss vs from-scratch (frozen olds can't co-adapt); new-expert under-training (train flat
first, then cold); needs task boundaries (online append unsolved).

## Diffusion + MoE (thread 3) — locality reg is LOAD-BEARING

Implemented on the MLX BitNet path, **not** this token-diffusion + MoE serving bet:
`--train-mode dblock` is embedding-space VE DiffusionBlocks (Huginn B=1, 50 Euler).
See README / `training.md`. The notes below are still the local-MoE + *token*
diffusion argument; they are not the dblock trainer.

Why: local inference (batch=1, idle parallel compute) → diffusion beats AR on latency (T≪N parallel
denoising steps vs N sequential). Mercury 2 ~1000 tok/s; LLaDA 2.0 = MoE+diffusion @100B; DiffusionGemma
26B-A4B. Production block size 128–256 (not ~32 ablation number).

The conflict — per-step expert union: MoE offload needs tiny active set. Diffusion runs whole block
in parallel → union touched ≈ `1−(1−k/E)^N`. AR 1 tok k=8 E=64 → 12.5% (offload works). 256-block →
≈100% (even E=256 → ≈99.97%). ⇒ ~all experts every step → sparse working set GONE → naive load-balanced
MoE+diffusion is WORST local combo (memory-bound on expert weights, offload thrashes).
- Survives: per-token FLOP saving (each token runs k experts). MoE HELPS diffusion (LLaDA 2.0 proof).
- Dies: memory/bandwidth/offload win — whole point of locality section.

The rescue: concentrated routing shrinks union — if ~90% mass on small hot set, parallel tokens
mostly pick SAME experts → union ≈ hot set → offload viable. So locality reg MORE valuable for
diffusion than AR. Bonus: across T denoising steps of ONE block it's same tokens → working set stable
→ load hot set once/block, amortize over T (pairs with temporal-stickiness loss).

Levers/risks: smaller block = smaller union but more sequential steps (measure curve); block-level routing
(all block tokens share expert set) kills per-token specialization; early denoising steps = noisy routing;
concentration NOT optional for local diffusion+MoE.

Full local stack (only composes if routing concentrated): diffusion (cut steps) + locality MoE (working
set resident despite parallelism) + ternary/low-bit (cut bandwidth).

## Prior art

- RFMoE 2604.00801 (github.com/liuyilun2000/RoutingFreeMoE); AoE 2501.13074; ReMoE.
- Aux-loss-free balancing: DeepSeek 2408.15664 (bias-nudge, retarget uniform→staircase).
- Offload: Mixtral-offloading, MoE-Infinity, Fiddler, Pre-gated MoE, EdgeMoE/AdapMoE. Objective: 2512.09277.
- Continual/extensible: Lifelong-MoE 2305.12281, MoE-Adapters 2403.11549 (CVPR24), R²MoE 2507.13107
  (redundancy/niche), CP-MoE 2605.20247, LLaVA-CMoE, TRGE 2508.07738, MoTE. Mostly router-patch, not
  pure self-gating — our angle under-explored.
- Diffusion: SEDD, MDLM/MD4, D3PM (absorbing >> uniform); BD3-LM (block: AR-over-blocks + diffusion-within,
  recovers KV-cache); LLaDA/LLaDA 2.0, DiffuLLaMA/DiffuGPT, Mercury 2; Fast-dLLM, dKV-Cache, d²Cache;
  distillation Di[M]O/T3D/CDLM. Masking schedule = inference algorithm (sets T = latency).
- Data efficiency (why diffusion/any-order learn more per token): Super Data Learners 2511.03276,
  What Makes DLMs SDL 2510.04071; any-order prior XLNet 1906.08237, u-PMLM 2004.11579; data-constrained
  scaling 2305.16264 / 2606.06888. MTP: 2404.19737.
