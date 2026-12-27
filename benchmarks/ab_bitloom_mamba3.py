"""Controlled 3-arm A/B: Mamba-2 (N=64) vs SISO Mamba-3 (N=32) vs SISO Mamba-3 (N=64).

Trains identical 3-Stage BitLoom + RFMoE-Zipf + #1/#2 Engram + MTP-3 models on the
8.19 MB multi-domain Text/Math/Code corpus (1,000 steps x B=8x1024) with identical seed,
LR schedule, and disjoint 73.7 KB validation slices. Measures Val BPB (T/M/C), steady
training KB/s, peak GiB, and compiled streaming + MTP-3 speculative decode B/s.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, os.getcwd())

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np

from blt.mlx_data import ByteCorpus
from benchmarks.long_horizon_2v3 import evaluate_domains_detailed
from benchmarks.train_multidomain_curve import DualCanvas, _draw_panel, _load_val_slices
from hnet.mlx_generate import generate
from hnet.mlx_main import bitloom_config, build_bitloom, main_config_for
from hnet.mlx_train import HNetTrainingConfig, MLXHNetTrainer


def _count_params(model) -> int:
    return int(sum(v.size for _, v in tree_flatten(model.trainable_parameters())))


def _bench_decode(model, val_slices: dict[str, list[mx.array]], *, max_new: int = 192) -> dict:
    model.eval()
    prompts = {dom: val_slices[dom][0][0:1, :128] for dom in ("text", "math", "code")}
    out: dict[str, float] = {}
    for label, packed, spec in [
        ("vanilla_bps", False, False),
        ("packed_mtp3_bps", True, True),
    ]:
        generate(
            model,
            prompts["text"][:, :64],
            max_new_bytes=16,
            eos_id=-1,
            pin_weights=True,
            packed_outer=packed,
            compile_decode=True,
            speculative=spec,
        )
        speeds = []
        accs = []
        for p in prompts.values():
            t0 = time.perf_counter()
            toks, st = generate(
                model,
                p,
                max_new_bytes=max_new,
                eos_id=-1,
                pin_weights=True,
                packed_outer=packed,
                compile_decode=True,
                speculative=spec,
            )
            mx.eval(toks)
            speeds.append(st.bytes_generated / max(time.perf_counter() - t0, 1e-9))
            accs.append(st.acceptance_rate)
        out[label] = float(np.mean(speeds))
        if spec:
            out["mtp3_acc"] = float(np.mean(accs))
    return out


def _run_arm(
    name: str,
    *,
    mixer: str,
    d_state: int,
    train_files: list[str],
    val_slices: dict[str, list[mx.array]],
    steps: int,
    batch_size: int,
    seq_len: int,
    seed: int,
) -> dict:
    print(f"\n================ ARM: {name} (mixer={mixer}, N={d_state}) ================", flush=True)
    mx.random.seed(seed)
    mx.reset_peak_memory()
    cfg = bitloom_config(
        num_stages=3,
        stage_dims=(128, 160, 192, 256),
        encoder_layers=(2, 1, 1),
        decoder_layers=(2, 1, 1),
        target_ratios=(2.5, 2.5, 2.5),
        capacity_factor=1.2,
        capacity_align=8,
        mixer=mixer,
        mamba_d_state=d_state,
        mamba_head_dim=32,
        mamba_chunk_size=64,
        n_layers_main=4,
        n_heads_main=4,
        ffn_multiplier_main=2.5,
        mtp_depth=3,
        byte_ngram_embeddings=True,
        byte_ngram_vocab_size=8192,
        byte_ngram_dim=32,
        core_engram=True,
        core_engram_vocab_size=4096,
        core_engram_head_dim=16,
    )
    main_cfg = main_config_for(
        cfg,
        num_loops=4,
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
        adaptive_looping=True,
        identity_path_gate=True,
        hard_concrete_gate=True,
        mod_loop_capacity=0.5,
        hidden_loop_gate=True,
    )
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    n_params = _count_params(model)

    corpus = ByteCorpus(train_files, seq_len=seq_len, offset=cfg.offset)
    trainer = MLXHNetTrainer(
        model,
        corpus,
        HNetTrainingConfig(
            steps=steps,
            batch_size=batch_size,
            learning_rate=1.2e-3,
            fallback_learning_rate=4e-4,
            weight_decay=0.05,
            warmup_steps=100,
            grad_clip=1.0,
            mud_eight_bit=True,
            mud_momentum_start=0.85,
            mud_momentum_warmup=100,
            mud_max_row_rms=0.5,
            compile_step=True,
            seed=seed,
            mod_ratio_loss_weight=0.03,
            mtp_loss_coef=0.3,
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

    bps_step = batch_size * seq_len
    eval_points = {250, 500, 750, steps}
    val_logs: list[dict] = []
    step_bps: list[float] = []
    wall = 0.0

    for s in range(steps):
        t0 = time.perf_counter()
        row = trainer.step(s)
        dt = time.perf_counter() - t0
        wall += dt
        step_num = s + 1
        bps = bps_step / max(dt, 1e-9)
        step_bps.append(bps)
        if step_num % 250 == 0 or step_num == 1:
            print(
                f"[{name:<11} {step_num:4d}/{steps}] ({step_num*bps_step/1e6:5.2f} MB, {wall:5.1f}s) | "
                f"tr_bpb={row['ce_loss']/math.log(2.0):.3f} comp={row['compression_ratio']:.1f}x "
                f"gn={row['grad_norm']:.2f} rf_d={row['rfmoe_density']:.3f} | {bps/1e3:.1f} KB/s",
                flush=True,
            )
        if step_num in eval_points:
            v = evaluate_domains_detailed(model, val_slices)
            d = v["domains"]
            val_logs.append(
                {
                    "step": step_num,
                    "mb_seen": step_num * bps_step / 1e6,
                    "wall_s": wall,
                    "overall_bpb": v["overall_bpb"],
                    "text_bpb": d["text"]["bpb"],
                    "math_bpb": d["math"]["bpb"],
                    "code_bpb": d["code"]["bpb"],
                    "comp": v["overall_total_comp"],
                }
            )
            print(
                f"  >>> [{name:<11}] EVAL @{step_num:4d}: VAL={v['overall_bpb']:.3f} "
                f"(T={d['text']['bpb']:.3f} M={d['math']['bpb']:.3f} C={d['code']['bpb']:.3f}) | "
                f"comp={v['overall_total_comp']:.2f}x",
                flush=True,
            )

    steady_bps = float(np.median(step_bps[30:])) if len(step_bps) > 30 else float(np.median(step_bps))
    peak_gib = mx.get_peak_memory() / (1024**3)
    dec = _bench_decode(model, val_slices, max_new=192)
    final_v = val_logs[-1]
    print(
        f"[{name:<11} DONE] params={n_params/1e6:.2f}M | VAL={final_v['overall_bpb']:.3f} "
        f"(T={final_v['text_bpb']:.3f} M={final_v['math_bpb']:.3f} C={final_v['code_bpb']:.3f}) | "
        f"train={steady_bps/1e3:.1f} KB/s ({wall:.1f}s) | peak={peak_gib:.2f} GiB | "
        f"van={dec['vanilla_bps']:.0f} B/s | mtp3={dec['packed_mtp3_bps']:.0f} B/s (acc {dec['mtp3_acc']*100:.1f}%)",
        flush=True,
    )
    del trainer, model
    mx.clear_cache()
    return {
        "name": name,
        "mixer": mixer,
        "d_state": d_state,
        "params": n_params,
        "wall_s": wall,
        "steady_kbps": steady_bps / 1e3,
        "peak_gib": peak_gib,
        "final_val": final_v,
        "val_logs": val_logs,
        "decode": dec,
    }


def _render_dashboard(results: list[dict], out_dir: Path) -> Path:
    c = DualCanvas(1480, 900)
    c.text(28, 36, "BitLoom SISO Mamba-3 vs Mamba-2 Controlled 3-Arm A/B (8.19 MB, 3-Stage RFMoE + Engram + MTP-3)", size=18, color="#f8fafc", bold=True)
    summary = " | ".join(
        f"{r['name']}: {r['final_val']['overall_bpb']:.3f} bpb, {r['steady_kbps']:.1f} KB/s, {r['peak_gib']:.2f} GiB"
        for r in results
    )
    c.text(28, 58, summary, size=13, color="#94a3b8")

    colors = ["#38bdf8", "#10b981", "#a78bfa"]
    pw, ph = 690, 365
    xs, ys = [28, 762], [84, 488]

    # Panel 1: Overall Val BPB vs MB
    all_v = [v["overall_bpb"] for r in results for v in r["val_logs"]]
    _draw_panel(
        c, (xs[0], ys[0], xs[0] + pw, ys[0] + ph),
        title="1. Overall Disjoint Val BPB vs Corpus Processed (MB)",
        xlabel="Corpus Processed (MB)", ylabel="Val BPB",
        series=[
            {"x": [v["mb_seen"] for v in r["val_logs"]], "y": [v["overall_bpb"] for v in r["val_logs"]], "color": colors[i], "width": 2.5, "label": f"{r['name']} ({r['final_val']['overall_bpb']:.3f})"}
            for i, r in enumerate(results)
        ],
        y_bounds=(min(all_v) - 0.05, max(all_v) + 0.05),
        legend_pos="tr",
    )

    # Panel 2: Overall Val BPB vs Wall Clock (s)
    _draw_panel(
        c, (xs[1], ys[0], xs[1] + pw, ys[0] + ph),
        title="2. Equal Wall-Clock Efficiency: Val BPB vs Training Time (s)",
        xlabel="Wall Clock (seconds)", ylabel="Val BPB",
        series=[
            {"x": [v["wall_s"] for v in r["val_logs"]], "y": [v["overall_bpb"] for v in r["val_logs"]], "color": colors[i], "width": 2.5, "label": f"{r['name']} ({r['steady_kbps']:.1f} KB/s)"}
            for i, r in enumerate(results)
        ],
        y_bounds=(min(all_v) - 0.05, max(all_v) + 0.05),
        legend_pos="tr",
    )

    # Panel 3: Code Val BPB vs MB (state-tracking sensitivity!)
    code_v = [v["code_bpb"] for r in results for v in r["val_logs"]]
    _draw_panel(
        c, (xs[0], ys[1], xs[0] + pw, ys[1] + ph),
        title="3. Code Val BPB (Bracket/Indent State-Tracking Test)",
        xlabel="Corpus Processed (MB)", ylabel="Code Val BPB",
        series=[
            {"x": [v["mb_seen"] for v in r["val_logs"]], "y": [v["code_bpb"] for v in r["val_logs"]], "color": colors[i], "width": 2.5, "label": f"{r['name']} ({r['final_val']['code_bpb']:.3f})"}
            for i, r in enumerate(results)
        ],
        y_bounds=(min(code_v) - 0.05, max(code_v) + 0.05),
        legend_pos="tr",
    )

    # Panel 4: Math Val BPB vs MB
    math_v = [v["math_bpb"] for r in results for v in r["val_logs"]]
    _draw_panel(
        c, (xs[1], ys[1], xs[1] + pw, ys[1] + ph),
        title="4. Math Val BPB (Symbolic/Digit Tracking Test)",
        xlabel="Corpus Processed (MB)", ylabel="Math Val BPB",
        series=[
            {"x": [v["mb_seen"] for v in r["val_logs"]], "y": [v["math_bpb"] for v in r["val_logs"]], "color": colors[i], "width": 2.5, "label": f"{r['name']} ({r['final_val']['math_bpb']:.3f})"}
            for i, r in enumerate(results)
        ],
        y_bounds=(min(math_v) - 0.05, max(math_v) + 0.05),
        legend_pos="tr",
    )

    png_path = out_dir / "mamba3_ab_dashboard.png"
    c.save(png_path, out_dir / "mamba3_ab_dashboard.svg")
    return png_path


def main() -> None:
    parser = argparse.ArgumentParser(description="3-arm A/B: Mamba-2 vs SISO Mamba-3.")
    parser.add_argument("--corpus-dir", type=str, default="runs/corpora/bitloom_mix_v1")
    parser.add_argument("--out-dir", type=str, default="runs/bitloom_mamba3_ab")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((Path(args.corpus_dir) / "manifest.json").read_text(encoding="utf-8"))
    val_slices = _load_val_slices(manifest, seq_len=args.seq_len, seqs_per_domain=16)

    arms = [
        ("mamba2_n64", "mamba2", 64),
        ("mamba3_n32", "mamba3", 32),
        ("mamba3_n64", "mamba3", 64),
    ]
    results = [
        _run_arm(
            name,
            mixer=mixer,
            d_state=n,
            train_files=manifest["train_files"],
            val_slices=val_slices,
            steps=args.steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            seed=args.seed,
        )
        for name, mixer, n in arms
    ]
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    png_path = _render_dashboard(results, out_dir)
    print(f"\nSaved Mamba-3 A/B -> {out_dir / 'results.json'}, {png_path}", flush=True)


if __name__ == "__main__":
    main()
