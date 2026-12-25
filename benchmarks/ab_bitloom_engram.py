"""Controlled 4-arm A/B: BitLoom 3-Stage RFMoE-Zipf Engram Ablation.

Arms (all 3-stage 2.5^3 = 15.6x, CalRouter + OffsetFiLM, MoD-Loop R=4 cap=0.5
h0-gate, RFMoE-Zipf E=8 d=0.25 s=1.0 alpha=0.1 BiasCtrl, MUD max_row_rms=0.5,
B=8 x L=1024 on runs/corpora/bitloom_mix_v1/):
  1. Baseline RFMoE-Zipf         (no Engram)
  2. #1 Stage-0 Byte N-Grams     (byte 3..8-grams, V=8192, d=32)
  3. #2 Core L0 Pooled Engram    (boundary-invariant chunk-pooled byte 3..6-grams, V=8192, h=16, k=4)
  4. #1 + #2 Combined            (both Stage-0 Byte N-Grams and Core L0 Pooled Engram)

Measures:
- Disjoint Val BPB (Overall + Text / Math / Code; 73.7 KB) vs MB seen and vs wall-clock time
- Early vs Late context BPB (long-range context gain)
- Compression ratio stability, RFMoE density & Zipf top-2/top-4 mass
- Train throughput (KB/s), peak RAM (GiB), and compiled real-byte streaming decode (B/s)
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
from benchmarks.ab_bitloom_rfmoe import _bench_decode, _rfmoe_usage_profile
from benchmarks.long_horizon_2v3 import evaluate_domains_detailed
from benchmarks.train_multidomain_curve import DualCanvas, _draw_panel, _load_val_slices
from hnet.mlx_main import bitloom_config, build_bitloom, main_config_for
from hnet.mlx_train import HNetTrainingConfig, MLXHNetTrainer


def _count_params(model) -> tuple[int, int]:
    total = 0
    lookup = 0
    for k, v in tree_flatten(model.trainable_parameters()):
        total += int(v.size)
        if k.endswith(("byte_ngrams.embedding.weight", "core_engram.embedding.weight")):
            lookup += int(v.size)
    return total, total - lookup


def _arm_specs() -> list[dict]:
    return [
        {
            "name": "Baseline (RFMoE-Zipf)",
            "short": "Baseline",
            "color": "#94a3b8",
            "byte_ngram_embeddings": False,
            "core_engram": False,
        },
        {
            "name": "#1 Stage-0 Byte N-Grams",
            "short": "#1 ByteNgram",
            "color": "#38bdf8",
            "byte_ngram_embeddings": True,
            "core_engram": False,
        },
        {
            "name": "#2 Core L0 Pooled Engram",
            "short": "#2 CoreEngram",
            "color": "#10b981",
            "byte_ngram_embeddings": False,
            "core_engram": True,
        },
        {
            "name": "#1 + #2 Combined",
            "short": "#1+#2 Both",
            "color": "#f59e0b",
            "byte_ngram_embeddings": True,
            "core_engram": True,
        },
    ]


def run_arm(
    spec: dict,
    train_files: list[str],
    val_slices: dict[str, list[mx.array]],
    *,
    steps: int,
    batch_size: int,
    seq_len: int,
    eval_every: int,
) -> dict:
    cfg = bitloom_config(
        num_stages=3,
        stage_dims=(128, 160, 192, 256),
        encoder_layers=(2, 1, 1),
        decoder_layers=(2, 1, 1),
        target_ratios=(2.5, 2.5, 2.5),
        mamba_d_state=16,
        mamba_d_conv=4,
        mamba_expand=2,
        mamba_head_dim=32,
        mamba_chunk_size=32,
        n_layers_main=4,
        n_heads_main=4,
        ffn_multiplier_main=2.5,
        capacity_factor=1.2,
        capacity_align=8,
        router_calibrated=True,
        dechunk_offset_conditioning=True,
        byte_ngram_embeddings=spec["byte_ngram_embeddings"],
        byte_ngram_sizes=(3, 4, 5, 6, 7, 8),
        byte_ngram_vocab_size=8192,
        byte_ngram_dim=32,
        core_engram=spec["core_engram"],
        core_engram_sizes=(3, 4, 5, 6),
        core_engram_vocab_size=8192,
        core_engram_head_dim=16,
        core_engram_kernel_size=4,
    )
    main_cfg = main_config_for(
        cfg,
        num_loops=4,
        block_size=1,
        path_window_size=256,
        use_rfmoe=True,
        rfmoe_num_experts=8,
        rfmoe_expert_dim=256,
        rfmoe_rank=32,
        rfmoe_theta=0.01,
        rfmoe_backend="metal",
        rfmoe_norm_scores=True,
    )

    mx.random.seed(42)
    mx.reset_peak_memory()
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

    total_params, body_params = _count_params(model)
    corpus = ByteCorpus(train_files, seq_len=seq_len, offset=cfg.offset)
    train_cfg = HNetTrainingConfig(
        steps=steps,
        batch_size=batch_size,
        learning_rate=3e-3,
        fallback_learning_rate=6e-4,
        weight_decay=0.02,
        warmup_steps=max(30, steps // 25),
        mud_max_row_rms=0.5,
        compile_step=True,
        log_every=eval_every,
        seed=42,
        mod_ratio_loss_weight=0.03,
        rfmoe_density_target=0.25,
        rfmoe_bias_controller=True,
        rfmoe_bias_lr=0.05,
        rfmoe_use_zipf_bias=True,
        rfmoe_zipf_s=1.0,
        rfmoe_uniform_alpha=0.1,
        rfmoe_curriculum_ratio=0.3,
        rfmoe_diversity_coef=0.01,
    )
    trainer = MLXHNetTrainer(model, corpus, train_cfg)

    bytes_per_step = batch_size * seq_len
    step_logs: list[dict] = []
    val_logs: list[dict] = []

    val0 = evaluate_domains_detailed(model, val_slices)
    val_logs.append({"step": 0, "mb_seen": 0.0, "wall_s": 0.0, **val0})
    print(f"\n[{spec['name']}] total={total_params/1e6:.2f}M (body={body_params/1e6:.2f}M)", flush=True)

    train_wall = 0.0
    for s in range(steps):
        t0 = time.perf_counter()
        row = trainer.step(s)
        dt = time.perf_counter() - t0
        train_wall += dt
        mb_seen = (s + 1) * bytes_per_step / 1e6
        bps = bytes_per_step / max(dt, 1e-9)
        step_logs.append({
            "step": s + 1,
            "mb_seen": mb_seen,
            "wall_s": train_wall,
            "train_bpb": row["ce_loss"] / math.log(2.0),
            "compression_ratio": row["compression_ratio"],
            "rfmoe_density": row["rfmoe_density"],
            "rfmoe_locality": row["rfmoe_locality"],
            "bytes_per_second": bps,
        })
        if (s + 1) % eval_every == 0 or (s + 1) == steps:
            v = evaluate_domains_detailed(model, val_slices)
            val_logs.append({"step": s + 1, "mb_seen": mb_seen, "wall_s": train_wall, **v})
            d = v["domains"]
            print(
                f"[{spec['short']:13s}] step {s+1:4d}/{steps} ({mb_seen:5.2f} MB, {train_wall:5.1f}s) | "
                f"val={v['overall_bpb']:.3f} (T={d['text']['bpb']:.3f} M={d['math']['bpb']:.3f} C={d['code']['bpb']:.3f}) | "
                f"comp={v['overall_total_comp']:.2f}x | d={row['rfmoe_density']:.3f} | {bps/1e3:.1f} KB/s",
                flush=True,
            )

    steady_bps = float(np.median([r["bytes_per_second"] for r in step_logs[min(30, len(step_logs) - 1) :]]))
    peak_gib = mx.get_peak_memory() / (1024**3)
    usage_prof = _rfmoe_usage_profile(model)
    decode_info = _bench_decode(model, val_slices, steps=256)

    print(
        f"[{spec['short']:13s}] DONE | final val={val_logs[-1]['overall_bpb']:.3f} | "
        f"steady={steady_bps/1e3:.1f} KB/s | peak={peak_gib:.2f} GiB | "
        f"stream={decode_info['real_byte_mean_bps']:.1f} B/s | "
        f"top2={usage_prof['top2_mass']*100:.1f}% top4={usage_prof['top4_mass']*100:.1f}%",
        flush=True,
    )

    return {
        "spec": spec,
        "total_params": total_params,
        "body_params": body_params,
        "train_wall_s": train_wall,
        "steady_bytes_per_sec": steady_bps,
        "peak_gib": peak_gib,
        "step_logs": step_logs,
        "val_logs": val_logs,
        "usage_profile": usage_prof,
        "decode": decode_info,
    }


def render_dashboard(results: list[dict], out_dir: Path) -> Path:
    c = DualCanvas(1680, 1020, bg="#0b1120")
    mb_total = results[0]["step_logs"][-1]["mb_seen"]
    c.text(44, 44, "BitLoom 3-Stage RFMoE-Zipf: Engram Ablation (Baseline vs #1 vs #2 vs #1+#2)", size=24, bold=True, color="#f8fafc")
    c.text(
        44,
        72,
        f"Disjoint Multi-Domain Val (Text / Math / Code, 73.7 KB) | {mb_total:.2f} MB | E=8 d=0.25 Zipf BiasCtrl | MoD-Loop R=4",
        size=13,
        color="#94a3b8",
    )

    # Panel 1: Overall Val BPB vs MB
    _draw_panel(
        c,
        (44, 96, 824, 516),
        title="Disjoint Val BPB vs Corpus Processed (MB)",
        xlabel="MB Seen",
        ylabel="Val BPB (lower is better)",
        series=[
            {
                "label": f"{r['spec']['short']} ({r['total_params']/1e6:.1f}M, {r['val_logs'][-1]['overall_bpb']:.3f})",
                "color": r["spec"]["color"],
                "x": [v["mb_seen"] for v in r["val_logs"][1:]],
                "y": [v["overall_bpb"] for v in r["val_logs"][1:]],
                "width": 2.6,
                "markers": True,
            }
            for r in results
        ],
        y_fmt="{:.3f}",
    )

    # Panel 2: Overall Val BPB vs Wall-Clock Time (s)
    _draw_panel(
        c,
        (856, 96, 1636, 516),
        title="Disjoint Val BPB vs Wall-Clock Time (s)",
        xlabel="Wall-Clock Seconds",
        ylabel="Val BPB (lower is better)",
        series=[
            {
                "label": f"{r['spec']['short']} ({r['steady_bytes_per_sec']/1e3:.1f} KB/s)",
                "color": r["spec"]["color"],
                "x": [v["wall_s"] for v in r["val_logs"][1:]],
                "y": [v["overall_bpb"] for v in r["val_logs"][1:]],
                "width": 2.6,
                "markers": True,
            }
            for r in results
        ],
        y_fmt="{:.3f}",
        x_fmt="{:.0f}",
    )

    # Panel 3: Text & Code Domain Val BPB vs MB (Text solid, Code dashed)
    dom_series = []
    for r in results:
        dom_series.append({
            "label": f"{r['spec']['short']} Text ({r['val_logs'][-1]['domains']['text']['bpb']:.3f})",
            "color": r["spec"]["color"],
            "x": [v["mb_seen"] for v in r["val_logs"][1:]],
            "y": [v["domains"]["text"]["bpb"] for v in r["val_logs"][1:]],
            "width": 2.4,
            "markers": True,
        })
    _draw_panel(
        c,
        (44, 546, 824, 966),
        title="English Text Val BPB vs Corpus (MB)",
        xlabel="MB Seen",
        ylabel="Text Val BPB",
        series=dom_series,
        y_fmt="{:.3f}",
    )

    # Panel 4: Code Val BPB vs MB
    code_series = [
        {
            "label": f"{r['spec']['short']} Code ({r['val_logs'][-1]['domains']['code']['bpb']:.3f}, stream {r['decode']['real_byte_mean_bps']:.0f} B/s)",
            "color": r["spec"]["color"],
            "x": [v["mb_seen"] for v in r["val_logs"][1:]],
            "y": [v["domains"]["code"]["bpb"] for v in r["val_logs"][1:]],
            "width": 2.4,
            "markers": True,
        }
        for r in results
    ]
    _draw_panel(
        c,
        (856, 546, 1636, 966),
        title="Code Val BPB vs Corpus (MB)",
        xlabel="MB Seen",
        ylabel="Code Val BPB",
        series=code_series,
        y_fmt="{:.3f}",
    )

    out_png = out_dir / "engram_ab_dashboard.png"
    c.save(out_png, out_dir / "engram_ab_dashboard.svg")
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", type=str, default="runs/corpora/bitloom_mix_v1")
    parser.add_argument("--out-dir", type=str, default="runs/bitloom_engram_ab")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--eval-every", type=int, default=200)
    args = parser.parse_args()

    corpus_dir = Path(args.corpus_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    train_files = manifest["train_files"]
    val_slices = _load_val_slices(manifest, seq_len=args.seq_len, seqs_per_domain=24)

    results = [
        run_arm(
            spec,
            train_files,
            val_slices,
            steps=args.steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            eval_every=args.eval_every,
        )
        for spec in _arm_specs()
    ]
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    png = render_dashboard(results, out_dir)

    base_val = results[0]["val_logs"][-1]["overall_bpb"]
    print("\n=== ENGRAM 4-ARM SUMMARY ===", flush=True)
    for r in results:
        v = r["val_logs"][-1]
        d = v["domains"]
        u = r["usage_profile"]
        delta = v["overall_bpb"] - base_val
        print(
            f"{r['spec']['name']:26s} | {r['total_params']/1e6:5.2f}M (body {r['body_params']/1e6:4.2f}M) | "
            f"val={v['overall_bpb']:.3f} ({delta:+.3f}) [T={d['text']['bpb']:.3f} M={d['math']['bpb']:.3f} C={d['code']['bpb']:.3f}] | "
            f"train={r['steady_bytes_per_sec']/1e3:4.1f} KB/s | peak={r['peak_gib']:.2f} GiB | "
            f"stream={r['decode']['real_byte_mean_bps']:5.1f} B/s | top2={u['top2_mass']*100:.1f}%",
            flush=True,
        )
    print(f"Dashboard: {png}", flush=True)


if __name__ == "__main__":
    main()
