**Investigation of all-space output — 29 October 2026**

No implementation defect was demonstrated in token IDs, target alignment, loss
masking, gradient propagation, attention visibility, or clean-prefix caching.
The collapse is present in the model's logits before decoding. The greedy sampler
amplifies weak conditional predictions: space has only about 14–16% probability
in an inspected batch from the 6,400-step checkpoint, but is the highest-scoring
class at every masked position. Consequently every argmax is byte 32. This is
not a tokenizer display problem or a sampler forcing a particular token ID.

In the inspected long-run checkpoint, prefix changes have little effect on the
masked logits. Some attention heads saturate and residual magnitudes grow
substantially. These observations motivated a query/key normalization control;
that control did not resolve the collapse. Attention saturation alone was not
established as the cause.

Controls used the 0.77M backbone, original corpus/split, seed 1337, batch eight,
128-byte windows and 32-byte blocks. AdamW and the original warmup/cosine schedule
were retained. Next-byte metrics use the same 1,024 held-out prefixes as the pilot,
with no future text visible. Lower CE is better. Precision/normalization controls
used 800 steps; objective controls used 1,600. These are diagnostics of the pilot
regime, not comprehensive comparisons of alternative training recipes.

| Change | Steps | Next-byte CE | Accuracy | Greedy output |
|---|---:|---:|---:|---|
| Original pilot | 800 | 3.360 | 14.5% | Spaces |
| Normalize queries and keys per head | 800 | 3.360 | 14.5% | Spaces |
| Learning rate 0.0003 instead of 0.001 | 800 | 3.360 | 14.5% | Spaces |
| Disable fp8 activation simulation | 800 | 3.360 | 14.5% | Spaces |
| Full-precision weights and activations | 800 | 3.360 | 14.5% | Spaces |
| Average masked loss per nonempty sequence | 1,600 | 3.345 | 14.5% | Spaces |
| Fixed 25% masking during training | 1,600 | 3.226 | 15.0% | Spaces |
| Masked loss + AR loss, equal weights | 1,600 | 2.540 | 27.9% | Spaces and repeated letters |

The full-precision control bypassed both ternary weight conversion and fp8 input
conversion, retaining the same parameter shapes/initialization. The query/key
control RMS-normalized each query/key vector before attention without introducing
new trainable parameters. The auxiliary loss added a second, clean causal pass
over the same training window, so it increases compute and supervision; it is not
a speed-matched comparison or a completed fix. Its first saved four-step sample
was `      tttt t     tt hohhho n   t`, which is still poor text.

Two behavior checks support the implementation audit:

- An analytic fixed-logit loss test verifies the exact target indices and loss
  value, with zero gradient at prefix/visible positions and gradients toward the
  correct classes at masked positions.
- A ternary model learns to retrieve the **last** token of a 24-token random
  prefix and fill an eight-token masked block with it. Random distractors prevent
  solving this by averaging the prefix. Accuracy on 256 fresh prefixes was 100%
  after 601 steps. A shorter 120-step version also exceeds 99% and is retained as
  a regression test. This demonstrates ordered conditioning, not language ability.

The existing cache-parity and attention visibility tests also pass. The full
targeted suite, including the two new behavior tests and existing generation/
DiffusionBlocks checks, passes 74 tests.

These results support a training/decoding limitation of this particular pilot,
rather than a confirmed correctness bug. Greedy selection from near-unigram
predictions explains the visible spaces. Replacing argmax with random categorical
sampling would change that symptom without demonstrating better conditional
modeling. The auxiliary AR objective is a promising next experiment because it
improves conditional predictions, but should not be represented as a proven remedy
or silently enabled as the default. Production model, loss and sampler code were
left unchanged by this investigation.

[Raw control results and samples](2026-10-29-token-diffusion-debug.json). Local
diagnostic scripts, logs and checkpoints are under `runs/token-diffusion-debug/`:
`check_model.py`, `ablations.py`, `loss_ablations.py`, `overfit.py`, and
`order_check.py`. The original pilot and its checkpoints remain intact.

**Follow-up: cause is an optimization plateau, escaped by larger batches**

Tracking the spread of predictions across a held-out batch showed masked logits
become input-independent within the first ~100 steps, i.e. the model settles on
the unigram distribution and stays there. SDPA gradients match a manual
softmax-attention reference for the block mask, and initial gradients reach every
parameter. Adding RoPE did not change the 800-step batch-8 result (25%-mask CE
3.338). A [MASK] slot has no token identity of its own, unlike an AR position,
which gets bigram statistics through its residual stream; every bit of context
must be learned through attention, and batch-8 masked-block gradients are too
sparse/noisy to leave the unigram basin.

With batch 64 (same 0.77M model, lr 1e-3, 2,000 steps, ~57 s), 25%-mask CE stays
at 3.40 through step 400, then falls to 2.02 by step 2,000. Fully-masked
next-byte accuracy reaches 34.2% (CE 2.30), close to the 800-step batch-8 AR pilot
(34.6%, CE 2.19), but with ~20x the corpus windows. Greedy samples no longer
collapse to spaces but are still incoherent (`t tou tou tof tot to tot tou tof`).
Script: `runs/token-diffusion-debug/track.py <lr> <wd> <steps> <batch>`.

**Batch sweep (2,000 steps, lr 1e-3 unscaled, seed 1337, 0.77M model)**

| Batch | Time | 25%-mask CE | Next-byte acc / CE | Passes over train set |
|---:|---:|---:|---:|---:|
| 8 | 27 s | 3.226 | 16.6% / 3.115 | ~2 |
| 64 | 58 s | 2.062 | 32.3% / 2.305 | ~16 |
| 512 | 476 s | 1.576 | 41.9% / 2.010 | ~130 |
| 1024 | 988 s | 1.608 | 43.8% / 1.893 | ~260 |

Step time scales about linearly with batch on this machine, so larger batches buy
quality with proportional compute, not free parallelism. At equal windows seen
(128k: b64 step 2,000, b512 step 250, b1024 step 125) batch 64 is far ahead (2.06
vs ~3.2 vs ~3.38). Batch 8 escapes too slowly; 64 is the most compute-efficient
here. Learning rate was not scaled with batch, which likely handicaps 512/1024.
Logs: `runs/token-diffusion-debug/batch/`.

**All-blocks training and sequence length (batch 64, lr 1e-3, seed 1337)**

`all_blocks_loss` trains every 32-byte block per window in one 2L pass (BD3-LM
style; parity test against per-block inference passes). CE is 25%-masked block
CE after a clean prefix of length P; next-byte is from a fully masked block.

| Objective | Seq | Steps | Time | Targets | CE (P=96) | CE (P=992) | Next-byte acc / CE |
|---|---:|---:|---:|---:|---:|---:|---:|
| last block | 128 | 2,000 | 62 s | 2.25M | 2.091 | – | 28.9% / 2.454 (P=96) |
| all blocks | 128 | 2,000 | 154 s | 9.02M | 2.110 | – | 27.9% / 2.456 (P=96) |
| last block | 1024 | 2,000 | 1,943 s | 2.25M | 3.662 | 2.169 | 29.5% / 2.504 (P=992) |
| all blocks | 1024 | ~500* | ~2,400 s | – | 3.353 | 3.307 | – |

*Stopped by the 2-hour background limit; still on the unigram plateau at step 500,
where last-block 1024 also was (3.313).

4x the targets gave no per-step gain at sequence 128, at 2.5x the time. Sequence
1024 (last block) cost 31x the time, escaped the plateau later (~step 1,000 vs
~600), and finished no better at its own prefix length. With absolute position
embeddings and a block always at positions 992-1023, it fails at P=96 (3.66).
Logs: `runs/token-diffusion-debug/seqlen/`.

**RoPE replaces learned absolute positions (default `positions="rope"`)**

Why not PaTH-FoX (the main model's encoding): its implementation is causal. A
backward direction is definable but unbuilt (non-causal kernel, clean-to-noisy
transforms for all-blocks training, [MASK]-derived transforms untested). See the `mlx_block_diffusion.py` docstring for the planned hybrid.

Last-block training at sequence 256 (block always at 224-255), batch 64, 2,000
steps, then evaluated after a 96-byte and a 224-byte prefix:

| Positions | Time | CE (P=96) | CE (P=224) | Next-byte acc P=96 / P=224 |
|---|---:|---:|---:|---:|
| learned | 147 s | 4.676 | 2.144 | 4.9% / 29.1% |
| RoPE | 148 s | **1.972** | **1.941** | 29.9% / 33.6% |

Learned positions fail at block positions never trained (greedy output
`hhhhhhhhhhhhthhhh...`); RoPE transfers to the shorter prompt and is also better at
the trained length, at the same speed. Sample (RoPE, P=96, 32 steps):
`e tor ther the you the your,\nThe to you to you note thae to you`.

**AR vs diffusion, current recipe (31 October)**

`benchmark_block_diffusion.py --widths 128 --batch-size 64 --steps 2000`, RoPE,
seq 128, block 32, same init/windows/optimizer; 0.72M params. Raw:
`runs/token-diffusion-benchmark/rope-b64/results.json`.

| | AR | Diffusion |
|---|---:|---:|
| Train time / median step | 61.0 s / 29.9 ms | 59.9 s / 29.5 ms |
| Supervised targets | 16.3M | 2.25M |
| Next-byte acc / CE (same 1,024 prefixes) | **53.5% / 1.582** | 35.8% / 2.177 |
| 25%-masked block CE | – | 1.784 |

Generation, 128 bytes, pinned weights, median of 3 (noisy at this size; prompt 96):

| Decoder | Forwards | Bytes/s | Sample after `...Nay, come, Kat` |
|---|---:|---:|---|
| AR | 128 | 590 | `her shall be some to the sea,\nTh` |
| Diffusion, 1 step/block | 4+3 | 4,926 | all spaces |
| Diffusion, 4 steps | 16+3 | 1,902 | ` mo  I a  mo  to       I toee` |
| Diffusion, 8 steps | 32+3 | 1,077 | ` mo  now, your you to  loae.` |
| Diffusion, 32 steps | 128+3 | 630 | ` you now, your you you lomes.` |

Equal compute, AR is far ahead in quality. Diffusion is faster only by committing
several bytes per forward, and output degrades sharply as it does.
