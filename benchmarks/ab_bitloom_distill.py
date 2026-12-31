"""Controlled A/B: Pure Byte CE vs. Byte-Trie KL Distillation (BPE Teacher -> BitLoom-3S).

Trains identical 3-Stage BitLoom (Mamba-3 + RFMoE-Zipf + #1/#2 Engram) models on the
exact same multi-domain Text/Math/Code byte shard with identical seed, batch sampling,
and LR schedule, varying only the Byte-Trie KL blend weight ``alpha``:
  - ``pure_ce``       (alpha = 0.0)
  - ``distill_a05``   (alpha = 0.5)
  - ``distill_a08``   (alpha = 0.8)

Evaluates pure hard-CE Val BPB on the completely disjoint 73.7 KB Text/Math/Code
validation split across epochs to measure exact generalization gain from soft teacher
byte distributions.
"""

from __future__ import annotations

import argparse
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
from mlx.utils import tree_flatten, tree_map
import numpy as np

from benchmarks.long_horizon_2v3 import evaluate_domains_detailed
from benchmarks.train_multidomain_curve import _load_val_slices
from hnet.distill import DistillByteCorpus, soft_byte_kl_loss
from hnet.mlx_main import bitloom_config, build_bitloom, main_config_for
from hnet.mlx_train import HNetCMUD, HNetTrainingConfig, clip_gradients, learning_rate_at


def _count_params(model) -> int:
    return int(sum(v.size for _, v in tree_flatten(model.trainable_parameters())))


def run_arm(
    name: str,
    *,
    alpha: float,
    temperature: float = 1.0,
    lr: float = 1.5e-3,
    corpus: DistillByteCorpus,
    val_slices: dict[str, list[mx.array]],
    steps: int,
    batch_size: int,
    grad_accum: int,
    eval_every: int,
    seed: int,
) -> dict:
    mx.clear_cache()
    mx.random.seed(seed)
    mx.reset_peak_memory()

    cfg = bitloom_config(
        num_stages=3,
        stage_dims=(64, 96, 128, 160),
        encoder_layers=(2, 1, 1),
        decoder_layers=(2, 1, 1),
        target_ratios=(2.5, 2.5, 2.5),
        capacity_factor=1.2,
        capacity_align=8,
        mixer="mamba3",
        mamba_d_state=16,
        mamba_head_dim=32,
        mamba_chunk_size=64,
        n_layers_main=4,
        n_heads_main=4,
        ffn_multiplier_main=2.5,
        mtp_depth=0,
        byte_ngram_embeddings=True,
        byte_ngram_vocab_size=4096,
        byte_ngram_dim=24,
        core_engram=True,
        core_engram_vocab_size=2048,
        core_engram_head_dim=16,
    )
    main_cfg = main_config_for(
        cfg,
        num_loops=1,
        block_size=1,
        path_window_size=128,
        ffn_subln=True,
        use_rfmoe=True,
        rfmoe_num_experts=4,
        rfmoe_expert_dim=160,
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
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    n_params = _count_params(model)

    tcfg = HNetTrainingConfig(
        steps=steps,
        batch_size=batch_size,
        grad_accumulation_steps=grad_accum,
        learning_rate=lr,
        fallback_learning_rate=lr * 0.35,
        weight_decay=0.05,
        warmup_steps=max(10, steps // 10),
        grad_clip=1.0,
        mud_eight_bit=True,
        mud_momentum_start=0.85,
        mud_momentum_warmup=max(10, steps // 10),
        mud_max_row_rms=0.5,
        seed=seed,
    )
    opt = HNetCMUD(
        mud_learning_rate=tcfg.learning_rate,
        fallback_learning_rate=tcfg.fallback_learning_rate,
        weight_decay=tcfg.weight_decay,
        mud_eight_bit=True,
        mud_momentum_start=tcfg.mud_momentum_start,
        mud_max_row_rms=tcfg.mud_max_row_rms,
    )
    opt.init(model.trainable_parameters())
    mx.eval(opt.state)

    def _loss_fn(tokens, mask, t_ids, t_probs):
        out = model(tokens[:, :-1], attention_mask=mask[:, :-1], use_static_capacity=True)
        blended, hard_ce, soft_ce = soft_byte_kl_loss(
            out.logits,
            tokens[:, 1:],
            t_ids,
            t_probs,
            loss_mask=mask[:, 1:],
            alpha=alpha,
            temperature=temperature,
        )
        total = blended + cfg.ratio_loss_weight * out.total_ratio_loss
        return total, (hard_ce, soft_ce, out.total_ratio_loss)

    vg = nn.value_and_grad(model, _loss_fn)

    def _raw_grad(tokens, mask, t_ids, t_probs):
        return vg(tokens, mask, t_ids, t_probs)

    grad_step = mx.compile(_raw_grad, inputs=[model.state], outputs=[model.state])

    def _apply(grads, lr_scale, mom):
        opt.set_lr_multiplier(lr_scale)
        opt.set_mud_momentum(mom)
        clipped, gn = clip_gradients(grads, tcfg.grad_clip)
        opt.update(model, clipped)
        return gn

    apply_step = mx.compile(_apply, inputs=[model.state, opt.state], outputs=[model.state, opt.state])

    rng = np.random.default_rng(seed)
    bytes_per_step = batch_size * grad_accum * corpus.seq_len
    val_curve: list[dict] = []
    wall = 0.0
    bps_list: list[float] = []

    print(
        f"\n=== ARM: {name} (alpha={alpha}, T={temperature}, lr={lr}, params={n_params/1e6:.2f}M, "
        f"corpus={corpus.total_bytes/1e3:.1f} KB, steps={steps}, B={batch_size}x{grad_accum}x{corpus.seq_len}) ===",
        flush=True,
    )
    for s in range(steps):
        t0 = time.perf_counter()
        total_grad = None
        hce_acc = mx.array(0.0, dtype=mx.float32)
        sce_acc = mx.array(0.0, dtype=mx.float32)
        for micro in range(grad_accum):
            batch = corpus.sample_batch(batch_size, rng)
            (_, (hce, sce, _)), grads = grad_step(
                batch["tokens"], batch["mask"], batch["teacher_ids"], batch["teacher_probs"]
            )
            total_grad = grads if total_grad is None else tree_map(lambda a, b: a + b, total_grad, grads)
            hce_acc = hce_acc + hce
            sce_acc = sce_acc + sce
            if grad_accum > 1 and micro + 1 < grad_accum:
                mx.async_eval(total_grad, hce_acc, sce_acc)
        if grad_accum > 1:
            inv_a = 1.0 / grad_accum
            total_grad = tree_map(lambda g: g * inv_a, total_grad)
            hce_acc = hce_acc * inv_a
            sce_acc = sce_acc * inv_a

        lr = learning_rate_at(s, tcfg)
        lr_scale = mx.array(lr / tcfg.learning_rate, dtype=mx.float32)
        mom = mx.array(opt.momentum_at(s, tcfg.mud_momentum_warmup), dtype=mx.float32)
        gn = apply_step(total_grad, lr_scale, mom)
        mx.eval(model.state, opt.state, gn, hce_acc, sce_acc)

        # Keep RFMoE density regulated near 0.25
        model.inner_main_network.backbone.update_rfmoe_biases(
            density_target=0.25, bias_lr=0.05, use_zipf=True, s=1.0, alpha=0.1
        )
        dt = time.perf_counter() - t0
        wall += dt
        bps = bytes_per_step / max(dt, 1e-9)
        if s >= 3:
            bps_list.append(bps)

        step_num = s + 1
        if step_num % eval_every == 0 or step_num == steps:
            v = evaluate_domains_detailed(model, val_slices)
            d = v["domains"]
            epochs_seen = (step_num * bytes_per_step) / corpus.total_bytes
            pt = {
                "step": step_num,
                "epochs": round(epochs_seen, 2),
                "mb_seen": round(step_num * bytes_per_step / 1e6, 3),
                "train_hard_bpb": float(hce_acc.item()) / math.log(2.0),
                "train_soft_bpb": float(sce_acc.item()) / math.log(2.0),
                "val_bpb": v["overall_bpb"],
                "text_bpb": d["text"]["bpb"],
                "math_bpb": d["math"]["bpb"],
                "code_bpb": d["code"]["bpb"],
                "comp": v["overall_total_comp"],
            }
            val_curve.append(pt)
            print(
                f"  [step {step_num:3d}/{steps} | {epochs_seen:4.1f} ep] "
                f"tr_hard={pt['train_hard_bpb']:.3f} tr_soft={pt['train_soft_bpb']:.3f} | "
                f"VAL={pt['val_bpb']:.3f} (T={pt['text_bpb']:.3f} M={pt['math_bpb']:.3f} C={pt['code_bpb']:.3f}) | "
                f"comp={pt['comp']:.1f}x | {bps/1e3:.1f} KB/s",
                flush=True,
            )

    best_pt = min(val_curve, key=lambda r: r["val_bpb"])
    res = {
        "name": name,
        "alpha": alpha,
        "params": n_params,
        "steady_bps": float(np.median(bps_list)) if bps_list else 0.0,
        "wall_s": wall,
        "peak_gib": mx.get_peak_memory() / (1024 ** 3),
        "best_val_bpb": best_pt["val_bpb"],
        "best_step": best_pt["step"],
        "final_val_bpb": val_curve[-1]["val_bpb"],
        "val_curve": val_curve,
    }
    del opt, model
    gc.collect()
    mx.clear_cache()
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="A/B: Pure CE vs Byte-Trie KL distillation on BitLoom-3S.")
    parser.add_argument("--shard", type=str, default="runs/bitloom_distill_ab/teacher_shard.npz")
    parser.add_argument(
        "--arm",
        type=str,
        action="append",
        default=None,
        help="Optional arm spec NAME=SHARD_PATH[:ALPHA[:TEMP]] (repeatable; overrides default 3-arm sweep)",
    )
    parser.add_argument("--corpus-dir", type=str, default="runs/corpora/bitloom_mix_v1")
    parser.add_argument("--out-dir", type=str, default="runs/bitloom_distill_ab")
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--eval-every", type=int, default=40)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = json.loads((Path(args.corpus_dir) / "manifest.json").read_text(encoding="utf-8"))
    val_slices = _load_val_slices(manifest, seq_len=1024, seqs_per_domain=24)

    arm_specs: list[tuple[str, str, float, float]] = []
    if args.arm:
        for spec in args.arm:
            name, rest = spec.split("=", 1)
            parts = rest.split(":")
            shard_p = parts[0]
            alpha = float(parts[1]) if len(parts) > 1 else 0.8
            temp = float(parts[2]) if len(parts) > 2 else 1.0
            arm_specs.append((name, shard_p, alpha, temp))
    else:
        arm_specs = [
            ("pure_ce", args.shard, 0.0, 1.0),
            ("distill_a08_T1", args.shard, 0.8, 1.0),
            ("distill_a09_T15", args.shard, 0.9, 1.5),
        ]

    corpus_cache: dict[str, DistillByteCorpus] = {}
    results = []
    for name, shard_p, alpha, temp in arm_specs:
        if shard_p not in corpus_cache:
            corpus_cache[shard_p] = DistillByteCorpus(shard_p, seq_len=args.seq_len, offset=4)
        results.append(
            run_arm(
                name,
                alpha=alpha,
                temperature=temp,
                lr=args.lr,
                corpus=corpus_cache[shard_p],
                val_slices=val_slices,
                steps=args.steps,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                eval_every=args.eval_every,
                seed=args.seed,
            )
        )

    out_path = Path(args.out_dir) / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("\n=== SUMMARY ===", flush=True)
    base = results[0]["best_val_bpb"]
    for r in results:
        best_pt = min(r["val_curve"], key=lambda p: p["val_bpb"])
        print(
            f"  {r['name']:16s} (alpha={r['alpha']:.1f}) | best_val={r['best_val_bpb']:.3f} "
            f"({r['best_val_bpb'] - base:+.3f}) @ step {r['best_step']:4d} "
            f"[T={best_pt['text_bpb']:.3f} M={best_pt['math_bpb']:.3f} C={best_pt['code_bpb']:.3f}] | "
            f"final={r['final_val_bpb']:.3f} | {r['steady_bps']/1e3:.1f} KB/s | {r['peak_gib']:.2f} GiB",
            flush=True,
        )
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
