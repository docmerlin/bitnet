**Ternary token-block diffusion pilot — 29 October 2026**

Token-block diffusion provides a measurable latency benefit in this implementation. Its current training recipe does not yet produce useful text. Keep this as an experiment until generation quality improves; these measurements do not justify replacing the main training path.

Apple M1 Max, 32 GB unified memory; MLX 0.31.2.dev20260426+72ec298. Batch-one greedy generation, fp32 model/compute with the existing fp8 activation simulation. Both arms use the same standard-attention ternary backbone, dense embeddings/output head, learned positions, and identical initial weights. AR uses causal next-token prediction; diffusion denoises 32-token blocks. Neither arm uses packed ternary inference kernels.

Timings below precompute dense effective ternary weights for both arms, avoiding repeated weight quantization. Each case has one warmup and three measured trials; numbers are medians including prompt prefill and all required clean-prefix cache commits. The prompt is 96 tokens, output is fixed at 128 tokens, and EOS stopping is disabled. Units are **byte-level model tokens/second**, not word/subword tokens.

| Parameters | Checkpoint | AR tokens/s | Diffusion, 4 steps | Speedup | Diffusion, 8 steps |
|---|---|---:|---:|---:|---:|
| 0.77M | 800 training steps | 724 | 2,092 | 2.89× | 1,054 |
| 2.85M | 800 training steps | 563 | 1,908 | 3.39× | 1,229 |
| 21.44M | Random weights, timing only | 286 | 1,126 | 3.93× | 618 |
| 84.83M | Random weights, timing only | 199 | 708 | 3.56× | 376 |

Four denoising steps over four blocks require 16 denoising forwards, three clean cache commits, and one prompt prefill. AR uses 128 forwards, including prefill. This is a reduction in sequential passes, not equivalent per-forward work. At 84.83M parameters the median falls from approximately 644 ms to 181 ms. One-step diffusion reaches about 1,630 tokens/s at that size; 16 steps falls to 207 tokens/s, close to the 199-token/s AR baseline. In the 2.85M pilot, using all 32 denoising steps is slower than AR (259 vs 563 tokens/s).

Raw results also contain unpinned timings, 256-token prompts, individual trial durations, and MLX peak allocations. Precomputing weights helps AR substantially, so unpinned results exaggerate the advantage relevant to a prepared inference engine. The 21M/84M runs use random weights: useful for fixed-shape timing, with no quality claim. These results do not establish a speedup over the repository’s packed/fused PaTH AR decoder.

Peak MLX allocation in the pinned 84.83M timing case is about 0.70 GiB for diffusion and 0.71 GiB for AR. These are absolute MLX allocations, not system RAM usage or theoretical 2-bit model sizes. Concurrency and total serving throughput were not measured. Training both objectives here retains all layers; this prototype does not implement layer-wise DiffusionBlocks training.

Training used [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare), 1,003,854 training bytes and a contiguous 111,540-byte holdout. Windows never cross the split. Each pilot arm used 800 AdamW steps, batch eight, 128-byte windows, learning rate 0.001 with warmup/cosine decay, seed 1337. AR supervises 127 targets per window; diffusion supervises only masked positions in the final 32-byte block. Thus the pilot matches window/step budgets, not target counts.

For a comparable prediction task, both models receive the same 96-byte clean prefixes and no future text. AR predicts the next byte; diffusion predicts the first byte of a fully masked 32-byte block. The table uses 1,024 identical held-out prefixes. CE is in nats; lower is better. It measures initial next-byte prediction, not multi-step sampler likelihood.

| Model | Steps | Supervised targets | Training seconds | Next-byte CE | Next-byte accuracy |
|---|---:|---:|---:|---:|---:|
| 0.77M ar | 800 | 812,800 | 11.9 | 2.190 | 34.6% |
| 0.77M diffusion | 800 | 112,076 | 11.7 | 3.360 | 14.5% |
| 2.85M ar | 800 | 812,800 | 14.2 | 2.249 | 35.4% |
| 2.85M diffusion | 800 | 112,076 | 14.2 | 3.361 | 14.5% |
| 2.85M diffusion | 6,400 | 902,865 | 115.7 | 3.156 | 15.2% |

The longer diffusion run received more targets than the 800-step AR run, at roughly eight times the compute time. It still mostly generates spaces at every tested step count, with repeated-trigram fractions around 95%. AR also produces poor repetitive text (for example, repeated “the”), but learns substantially better next-byte predictions. The longer diffusion run’s fully masked block CE is 3.340; a smoothed training-unigram baseline scores 3.348 over the entire holdout. This is consistent with near-unigram behavior, not useful conditional generation. The two unigram/block metrics use different held-out samples, so the small numerical difference should not be treated as a quality gain.

Quality samples use one 32-byte continuation within trained positions. Timing cases generate farther and include longer prompts with untrained position embeddings; those cases establish latency only. This is one small corpus and one seed, not evidence that ternary diffusion generally fails or that these speedups preserve quality. The current greedy sampler and training objective need a working quality baseline before scaling to a large model.

Reproduce the runs from the repository root after downloading the corpus as shown in the README:

```bash
.venv/bin/python benchmark_block_diffusion.py --text runs/token-diffusion-benchmark/shakespeare.txt --output-dir runs/token-diffusion-benchmark/pilot
.venv/bin/python benchmark_block_diffusion.py --text runs/token-diffusion-benchmark/shakespeare.txt --output-dir runs/token-diffusion-benchmark/long-diffusion --widths 256 --arms diffusion --steps 6400 --quality-prompts 16
.venv/bin/python benchmark_block_diffusion.py --text runs/token-diffusion-benchmark/shakespeare.txt --output-dir runs/token-diffusion-benchmark/scaling --inference-only --widths 512 1024 --num-layers 8 --arms diffusion ar --denoise-steps 1 2 4 8 16 --repeats 3
```

[Raw measurements, samples, hardware metadata and corpus hash](2026-10-29-token-diffusion.json). Training logs and weights are retained locally under `runs/token-diffusion-benchmark/`. The pilot’s next-byte metrics were rescored from saved checkpoints after training; timing data was retained unchanged. Tests covering AR cache parity, causal loss, inference-weight pinning and the diffusion prototype all pass (72 tests including existing generation/DiffusionBlocks regressions).
