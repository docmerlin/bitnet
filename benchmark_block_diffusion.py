"""Matched byte-level AR/token-diffusion pilot. Results are not chatbot benchmarks.

Both arms share initialization, corpus windows, architecture, dtype and optimizer.
AR has dense next-token supervision; diffusion supervises masked block positions.
Timing includes prefill and clean cache commits; generation always has fixed length.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
import platform
import statistics
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

from mlx_block_diffusion import (BlockDiffusionConfig, ByteTokenizer,
                                 TernaryBlockDiffusion, corrupt_block, generate,
                                 masked_loss)


def ar_loss(model, clean):
    logits, _ = model(clean[:, :-1], clean.shape[1] - 1)
    return nn.losses.cross_entropy(logits, clean[:, 1:], reduction="mean")


def ar_generate(model, prompt, count):
    if not prompt or count < 0 or len(prompt) + count > model.config.max_seq_len:
        raise ValueError("invalid generation length")
    tokens = list(prompt)
    cache = None
    started = time.perf_counter()
    for step in range(count):
        inputs = mx.array([tokens if step == 0 else tokens[-1:]])
        logits, cache = model(inputs, len(tokens), cache)
        token = mx.argmax(logits[0, -1]).item()
        tokens.append(token)
    return tokens, {"seconds": time.perf_counter() - started, "generated_tokens": count}


def pin_weights(model, enabled):
    for layer in model.layers:
        for name in ("qkv", "out", "up", "gate", "down"):
            linear = getattr(layer, name)
            if enabled:
                linear.pin_inference_weight(mx.float32, prefer_packed=False)
            else:
                linear.clear_pinned_inference_weight()
    mx.eval(model.parameters())
    if enabled:
        mx.eval([getattr(layer, name)._pinned_dense for layer in model.layers
                 for name in ("qkv", "out", "up", "gate", "down")])


def train_arm(config, corpus, args, arm, seed, destination):
    mx.random.seed(seed)
    model = TernaryBlockDiffusion(config)
    mx.eval(model.parameters())
    params = sum(x.size for _, x in tree_flatten(model.parameters()))
    optimizer = optim.AdamW(learning_rate=args.learning_rate, weight_decay=0.01)
    grad = nn.value_and_grad(model, ar_loss if arm == "ar" else masked_loss)
    # Identical corpus windows in both arms; corruption has its own MLX RNG.
    rng = np.random.default_rng(seed)
    losses, times, supervised = [], [], 0
    warmup = min(10, args.steps // 5)
    mx.reset_peak_memory()
    started = time.perf_counter()
    log = destination / "training.jsonl"
    with log.open("w") as stream:
        for step in range(args.steps):
            tick = time.perf_counter()
            starts = rng.integers(0, len(corpus) - args.seq_len, size=(args.batch_size, 1))
            clean = mx.array(corpus[starts + np.arange(args.seq_len)[None, :]])
            if arm == "ar":
                loss, grads = grad(model, clean)
                n = args.batch_size * (args.seq_len - 1)
            else:
                prefix = args.seq_len - config.token_block_size
                corrupted, masked = corrupt_block(clean[:, prefix:], config.mask_id)
                loss, grads = grad(model, clean, prefix, corrupted, masked)
                n = mx.sum(masked).item()
            # Same short warmup + cosine schedule for both objectives.
            lr = args.learning_rate * min(1, (step + 1) / max(warmup, 1))
            lr *= 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * step / args.steps))
            optimizer.learning_rate = lr
            optimizer.update(model, grads)
            mx.eval(loss, model.parameters(), optimizer.state)
            elapsed = time.perf_counter() - tick
            value = loss.item()
            if not np.isfinite(value):
                raise RuntimeError(f"nonfinite {arm} loss at {step}")
            losses.append(value)
            times.append(elapsed)
            supervised += n
            row = {"step": step + 1, "loss": value, "seconds": elapsed, "supervised_tokens": n}
            stream.write(json.dumps(row) + "\n")
            if step == 0 or (step + 1) % 100 == 0:
                print(json.dumps({"arm": arm, "width": config.hidden_size, "seed": seed, **row}), flush=True)
    seconds = time.perf_counter() - started
    summary = {"parameters": params, "seconds": seconds,
               "peak_gib": mx.get_peak_memory() / 2**30,
               "corpus_window_tokens": args.steps * args.batch_size * args.seq_len,
               "input_tokens": args.steps * args.batch_size * (args.seq_len - (arm == "ar")),
               "supervised_tokens": supervised,
               "first_50_loss": statistics.mean(losses[:50]),
               "last_50_loss": statistics.mean(losses[-50:]),
               "warm_step_median_ms": statistics.median(times[warmup:]) * 1000}
    model.save_weights(str(destination / "model.safetensors"))
    (destination / "config.json").write_text(json.dumps({"arm": arm, "model": asdict(config),
                                                       "seed": seed, "steps": args.steps}, indent=2))
    del optimizer, grad, grads, loss, clean
    gc.collect()
    mx.clear_cache()
    model.eval()
    return model, summary


def heldout_metrics(model, corpus, arm, args):
    rng = np.random.default_rng(934)
    mx.random.seed(934)
    records = []
    rates = [None] if arm == "ar" else [0.25, 0.5, 1.0]
    for rate in rates:
        loss_sum, hits, n = 0.0, 0, 0
        for _ in range(args.eval_batches):
            starts = rng.integers(0, len(corpus) - args.seq_len, (args.batch_size, 1))
            clean = mx.array(corpus[starts + np.arange(args.seq_len)[None, :]])
            prefix = args.seq_len - model.config.token_block_size
            if arm == "ar":
                logits, _ = model(clean[:, :-1], args.seq_len - 1)
                # Score only the same suffix diffusion reconstructs, with clean AR history.
                logits, targets = logits[:, prefix - 1:], clean[:, prefix:]
                mask = mx.ones(targets.shape, dtype=mx.bool_)
            else:
                targets = clean[:, prefix:]
                mask = mx.random.uniform(shape=targets.shape) < rate
                inputs = mx.concatenate([clean[:, :prefix], mx.where(mask, model.config.mask_id, targets)], axis=1)
                logits, _ = model(inputs, prefix)
                logits = logits[:, prefix:]
            loss_sum += mx.sum(nn.losses.cross_entropy(logits, targets) * mask).item()
            hits += mx.sum((mx.argmax(logits, axis=-1) == targets) & mask).item()
            n += mx.sum(mask).item()
        records.append({"mask_rate": rate, "ce": loss_sum / n if n else None,
                        "accuracy": hits / n if n else None, "targets": n})
    return records


def continuation_metrics(model, corpus, arm, args):
    """Common held-out continuation task; exact match is not general text quality."""
    rng = np.random.default_rng(701)
    prefix = args.seq_len - model.config.token_block_size
    starts = rng.integers(0, len(corpus) - args.seq_len, args.quality_prompts)
    records = []
    for steps in ([None] if arm == "ar" else args.denoise_steps):
        hits, first_hits, repetition, samples = 0, 0, [], []
        for start in starts:
            prompt = corpus[start:start + prefix].tolist()
            target = corpus[start + prefix:start + args.seq_len].tolist()
            if arm == "ar":
                output, _ = ar_generate(model, prompt, len(target))
            else:
                output, _ = generate(model, prompt, len(target), steps)
            predicted = output[len(prompt):]
            hits += sum(a == b for a, b in zip(predicted, target))
            first_hits += predicted[0] == target[0]
            trigrams = list(zip(predicted, predicted[1:], predicted[2:]))
            repetition.append(1 - len(set(trigrams)) / max(len(trigrams), 1))
            if len(samples) < 3:
                tok = ByteTokenizer()
                samples.append({"prompt": tok.decode(prompt), "reference": tok.decode(target),
                                "generated": tok.decode(predicted)})
        records.append({"steps": steps, "first_byte_accuracy": first_hits / len(starts),
                        "continuation_byte_accuracy": hits / (len(starts) * len(target)),
                        "repeated_trigram_fraction": statistics.mean(repetition), "samples": samples})
    return records


def next_byte_metrics(model, corpus, arm, args):
    """Both distributions see exactly the same clean prefix and no future text."""
    rng = np.random.default_rng(612)
    prefix = args.seq_len - model.config.token_block_size
    loss_sum, hits, count = 0.0, 0, 0
    for _ in range(getattr(args, "next_byte_eval_batches", args.eval_batches)):
        starts = rng.integers(0, len(corpus) - args.seq_len, (args.batch_size, 1))
        clean = mx.array(corpus[starts + np.arange(args.seq_len)[None, :]])
        if arm == "ar":
            logits, _ = model(clean[:, :prefix], prefix)
            prediction = logits[:, -1]
        else:
            masks = mx.full((args.batch_size, model.config.token_block_size), model.config.mask_id, dtype=mx.int32)
            logits, _ = model(mx.concatenate([clean[:, :prefix], masks], axis=1), prefix)
            prediction = logits[:, prefix]
        target = clean[:, prefix]
        loss_sum += nn.losses.cross_entropy(prediction, target, reduction="sum").item()
        hits += mx.sum(mx.argmax(prediction, axis=-1) == target).item()
        count += args.batch_size
    return {"ce": loss_sum / count, "accuracy": hits / count, "targets": count,
            "conditioning": ("first prediction from a fully masked block; no future text"
                             if arm == "diffusion" else "clean prefix only; no future text")}


def latency_sweep(model, corpus, arm, args):
    rows = []
    cases = [(p, s) for p in args.prompt_lengths
             for s in ([None] if arm == "ar" else args.denoise_steps)]
    for pinned in (False, True):
        pin_weights(model, pinned)
        # Deterministic shuffling reduces fixed order effects among cases.
        np.random.default_rng(71).shuffle(cases)
        for prefix, steps in cases:
            prompt = corpus[:prefix].tolist()
            def run():
                return (ar_generate(model, prompt, args.output_tokens) if arm == "ar" else
                        generate(model, prompt, args.output_tokens, steps))
            run()  # Warm the exact shape and sampler path; exclude this result.
            seconds, peaks = [], []
            work = None
            for _ in range(args.repeats):
                mx.reset_peak_memory()
                _, work = run()
                seconds.append(work["seconds"])
                peaks.append(mx.get_peak_memory() / 2**30)
            rows.append({"pinned_dense_ternary": pinned, "prompt_tokens": prefix,
                         "output_tokens": args.output_tokens, "steps": steps,
                         "median_seconds": statistics.median(seconds), "all_seconds": seconds,
                         "tokens_per_second": args.output_tokens / statistics.median(seconds),
                         "peak_gib": max(peaks), "denoise_forwards": work.get("denoise_forwards"),
                         "commit_forwards": work.get("commit_forwards")})
    pin_weights(model, False)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--widths", type=int, nargs="+", default=[128, 256])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1337])
    parser.add_argument("--arms", choices=("ar", "diffusion"), nargs="+", default=["ar", "diffusion"])
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--denoise-steps", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--prompt-lengths", type=int, nargs="+", default=[96, 256])
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--next-byte-eval-batches", type=int, default=128)
    parser.add_argument("--quality-prompts", type=int, default=32)
    parser.add_argument("--inference-only", action="store_true",
                        help="Random-weight scaling test; no training or quality claims")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.repeats, args.eval_batches,
           args.next_byte_eval_batches, args.quality_prompts) < 1:
        parser.error("counts must be positive")
    if not 0 < args.block_size < args.seq_len:
        parser.error("need 0 < block-size < seq-len")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw = args.text.read_bytes()
    # Contiguous 90/10 split before sampling prevents overlapping train/val windows.
    data = np.frombuffer(raw, dtype=np.uint8).astype(np.int32)
    split = int(0.9 * len(data))
    train, val = data[:split], data[split:]
    if min(len(train), len(val)) <= args.seq_len:
        parser.error("corpus too short for separate training and held-out windows")
    if min(args.prompt_lengths) < 1 or max(args.prompt_lengths) > len(val):
        parser.error("prompt lengths must fit in the held-out corpus")
    if args.output_tokens < 1 or min(args.denoise_steps) < 1:
        parser.error("output tokens and denoising steps must be positive")
    report = {"hardware": mx.device_info(), "mlx_version": mx.__version__,
              "platform": platform.platform(), "args": {k: str(v) if isinstance(v, Path) else v
                                                         for k, v in vars(args).items()},
              "corpus_sha256": hashlib.sha256(raw).hexdigest(),
              "train_bytes": len(train), "heldout_bytes": len(val), "runs": []}
    path = args.output_dir / "results.json"
    for width in args.widths:
        config = BlockDiffusionConfig(hidden_size=width, num_heads=4, intermediate_size=2 * width,
                                      num_layers=args.num_layers, token_block_size=args.block_size,
                                      max_seq_len=max(args.seq_len, max(args.prompt_lengths) + args.output_tokens))
        for seed in args.seeds:
            for arm in args.arms:
                destination = args.output_dir / f"w{width}-seed{seed}-{arm}"
                destination.mkdir(parents=True, exist_ok=True)
                if args.inference_only:
                    mx.random.seed(seed)
                    model = TernaryBlockDiffusion(config)
                    mx.eval(model.parameters())
                    training = {"initialization_only": True,
                                "parameters": sum(x.size for _, x in tree_flatten(model.parameters()))}
                else:
                    model, training = train_arm(config, train, args, arm, seed, destination)
                row = {"width": width, "seed": seed, "arm": arm, "training": training,
                       "heldout": [] if args.inference_only else heldout_metrics(model, val, arm, args),
                       "next_byte": None if args.inference_only else next_byte_metrics(model, val, arm, args),
                       "continuations": [] if args.inference_only else continuation_metrics(model, val, arm, args),
                       "latency": latency_sweep(model, val, arm, args)}
                report["runs"].append(row)
                path.write_text(json.dumps(report, indent=2))
                print(json.dumps({"finished": arm, "width": width, "seed": seed,
                                  "training": training, "results": str(path)}), flush=True)
                del model
                gc.collect()
                mx.clear_cache()


if __name__ == "__main__":
    main()
