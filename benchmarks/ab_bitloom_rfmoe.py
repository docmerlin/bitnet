"""Controlled 3-arm A/B: Dense BitLoom vs RFMoE BitLoom (Adaptive Density + Zipfian Locality).

Arms (all 3-stage 2.5^3 = 15.6x, CalRouter + OffsetFiLM, MoD-Loop R=4 cap=0.5
h0-gate, MUD max_row_rms=0.5, B=8 x L=1024):
  1. Dense BitLoom          (ffn_subln=True, intermediate=640)
  2. RFMoE Density-Only     (E=8, expert_dim=256, rank=32, target_density=0.25, metal)
  3. RFMoE + Zipf + Div     (same + locality_coef=0.02, diversity_coef=0.01, curriculum=0.3)

Measures:
- Disjoint Val BPB (Text, Math, Code; 73.7 KB) vs MB processed and vs wall-clock time
- RFMoE hard expert density convergence toward 0.25 and adaptive lambda trajectory
- Sorted per-expert usage_ema hot/cold concentration (top-2 and top-4 mass)
- Training throughput (KB/s), peak memory (GiB), and real-byte streaming decode (B/s)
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
from benchmarks.train_multidomain_curve import DualCanvas, _draw_panel, _ema, _load_val_slices
from hnet.mlx_main import bitloom_config, build_bitloom, main_config_for
from hnet.mlx_train import HNetTrainingConfig, MLXHNetTrainer


def _count_params(model) -> int:
    return int(sum(v.size for _, v in tree_flatten(model.trainable_parameters())))


def _rfmoe_usage_profile(model) -> dict:
    """Return layer-averaged sorted usage_ema distribution and top-k hot mass."""
    blocks = model.inner_main_network.backbone.blocks
    profiles = []
    for blk in blocks:
        if blk.moe is not None:
            ema = np.asarray(blk.moe.usage_ema.astype(mx.float32))
            total = float(np.sum(ema))
            normed = ema / max(total, 1e-8)
            profiles.append(np.sort(normed)[::-1])
    if not profiles:
        return {"sorted_mean": [], "top2_mass": 0.0, "top4_mass": 0.0, "entropy_ratio": 1.0}
    mean_sorted = np.mean(np.stack(profiles, axis=0), axis=0)
    ent = -float(np.sum(mean_sorted * np.log(np.maximum(mean_sorted, 1e-8))))
    max_ent = math.log(len(mean_sorted))
    return {
        "sorted_mean": [float(x) for x in mean_sorted],
        "top2_mass": float(np.sum(mean_sorted[:2])),
        "top4_mass": float(np.sum(mean_sorted[:4])),
        "entropy_ratio": ent / max(max_ent, 1e-8),
    }


def _bench_decode(model, val_slices: dict[str, list[mx.array]], *, steps: int = 256) -> dict:
    """Measure real held-out byte streaming speed (B/s) across Text, Math, Code."""
    model.pin_inference_weights(prefer_packed=False)
    model.enable_compiled_decode()
    try:
        warm_seq = val_slices["text"][0][0:1, :160]
        _, cache = model.prefill(warm_seq[:, :128])
        for t in range(128, 144):
            logits, cache = model.step(warm_seq[:, t : t + 1], cache)
            mx.eval(logits)

        tf_by_dom: dict[str, dict] = {}
        for dom in ("text", "math", "code"):
            seq = val_slices[dom][0][0:1, : 128 + steps]
            _, cache = model.prefill(seq[:, :128])
            mx.eval(cache.ema_state)
            counts = [0] * (model.config.num_stages + 1)
            t0 = time.perf_counter()
            for t in range(128, 128 + steps):
                logits, cache = model.step(seq[:, t : t + 1], cache, step_counts=counts)
                mx.eval(logits)
            dt = time.perf_counter() - t0
            tf_by_dom[dom] = {
                "bytes_per_sec": steps / max(dt, 1e-9),
                "stage_steps": counts[:-1],
                "main_steps": counts[-1],
                "bytes_per_core": steps / max(counts[-1], 1),
            }
        tf_mean_bps = float(np.mean([r["bytes_per_sec"] for r in tf_by_dom.values()]))
    finally:
        model.disable_compiled_decode()
        model.clear_pinned_inference_weights()

    return {
        "real_byte_mean_bps": tf_mean_bps,
        "real_byte_by_domain": tf_by_dom,
    }


def _arm_specs() -> list[dict]:
    return [
        {
            "name": "Dense BitLoom (SubLN+RMS)",
            "short": "Dense",
            "color": "#38bdf8",
            "use_rfmoe": False,
            "locality_coef": 0.0,
            "diversity_coef": 0.0,
            "curriculum_ratio": 0.0,
        },
        {
            "name": "RFMoE Density-Only (E=8, d=0.25)",
            "short": "RFMoE-Dens",
            "color": "#10b981",
            "use_rfmoe": True,
            "locality_coef": 0.0,
            "diversity_coef": 0.0,
            "curriculum_ratio": 0.0,
        },
        {
            "name": "RFMoE + Zipf + Div (E=8, d=0.25)",
            "short": "RFMoE-Zipf",
            "color": "#f59e0b",
            "use_rfmoe": True,
            "locality_coef": 0.02,
            "diversity_coef": 0.01,
            "curriculum_ratio": 0.3,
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
    )
    main_kwargs = dict(
        num_loops=4,
        block_size=1,
        path_window_size=256,
        ffn_subln=True,
        use_rfmoe=spec["use_rfmoe"],
    )
    if spec["use_rfmoe"]:
        main_kwargs.update(
            rfmoe_num_experts=8,
            rfmoe_expert_dim=256,
            rfmoe_rank=32,
            rfmoe_theta=0.01,
            rfmoe_backend="metal",
        )
    main_cfg = main_config_for(cfg, **main_kwargs)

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

    n_params = _count_params(model)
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
        rfmoe_density_eta=0.01,
        rfmoe_density_lambda_init=1e-3,
        rfmoe_locality_coef=spec["locality_coef"],
        rfmoe_diversity_coef=spec["diversity_coef"],
        rfmoe_zipf_s=1.0,
        rfmoe_uniform_alpha=0.1,
        rfmoe_curriculum_ratio=spec["curriculum_ratio"],
    )
    trainer = MLXHNetTrainer(model, corpus, train_cfg)

    bytes_per_step = batch_size * seq_len
    step_logs: list[dict] = []
    val_logs: list[dict] = []

    val0 = evaluate_domains_detailed(model, val_slices)
    val_logs.append({"step": 0, "mb_seen": 0.0, "wall_s": 0.0, **val0})
    print(f"\n[{spec['name']}] params={n_params/1e6:.2f}M", flush=True)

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
            "overflow_fraction": row["overflow_fraction"],
            "rfmoe_density": row["rfmoe_density"],
            "rfmoe_lambda": row["rfmoe_lambda"],
            "rfmoe_locality": row["rfmoe_locality"],
            "rfmoe_diversity": row["rfmoe_diversity"],
            "bytes_per_second": bps,
        })
        if (s + 1) % eval_every == 0 or (s + 1) == steps:
            v = evaluate_domains_detailed(model, val_slices)
            val_logs.append({"step": s + 1, "mb_seen": mb_seen, "wall_s": train_wall, **v})
            d = v["domains"]
            rf_s = (
                f" | d={row['rfmoe_density']:.3f} lam={row['rfmoe_lambda']:.2e} "
                f"loc={row['rfmoe_locality']:.3f} div={row['rfmoe_diversity']:.3f}"
                if spec["use_rfmoe"]
                else ""
            )
            print(
                f"[{spec['short']:10s}] step {s+1:4d}/{steps} ({mb_seen:5.2f} MB, {train_wall:5.1f}s) | "
                f"val={v['overall_bpb']:.3f} (T={d['text']['bpb']:.3f} M={d['math']['bpb']:.3f} C={d['code']['bpb']:.3f}) | "
                f"comp={v['overall_total_comp']:.2f}x{rf_s} | {bps/1e3:.1f} KB/s",
                flush=True,
            )

    steady_bps = float(np.median([r["bytes_per_second"] for r in step_logs[min(30, len(step_logs) - 1) :]]))
    peak_gib = mx.get_peak_memory() / (1024 ** 3)
    usage_prof = _rfmoe_usage_profile(model)
    decode_info = _bench_decode(model, val_slices, steps=256)

    print(
        f"[{spec['short']:10s}] DONE | final val={val_logs[-1]['overall_bpb']:.3f} | "
        f"steady={steady_bps/1e3:.1f} KB/s | peak={peak_gib:.2f} GiB | "
        f"stream={decode_info['real_byte_mean_bps']:.1f} B/s"
        + (
            f" | top2={usage_prof['top2_mass']*100:.1f}% top4={usage_prof['top4_mass']*100:.1f}%"
            if spec["use_rfmoe"]
            else ""
        ),
        flush=True,
    )

    return {
        "spec": spec,
        "params": n_params,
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
    c.text(44, 44, "BitLoom 3-Stage: Dense vs RFMoE (Adaptive Density + Zipfian Locality)", size=24, bold=True, color="#f8fafc")
    mb_total = results[0]["step_logs"][-1]["mb_seen"]
    c.text(
        44,
        72,
        f"Disjoint Multi-Domain Val (Text 60% / Math 20% / Code 20%) | {mb_total:.2f} MB | MoD-Loop R=4 cap=0.5 | MUD max_row_rms=0.5",
        size=13,
        color="#94a3b8",
    )

    # Panel 1: Val BPB vs MB seen
    series_mb = [
        {
            "label": f"{r['spec']['short']} ({r['params']/1e6:.1f}M, {r['val_logs'][-1]['overall_bpb']:.3f})",
            "color": r["spec"]["color"],
            "x": [v["mb_seen"] for v in r["val_logs"][1:]],
            "y": [v["overall_bpb"] for v in r["val_logs"][1:]],
            "width": 2.6,
            "markers": True,
        }
        for r in results
    ]
    _draw_panel(
        c,
        (44, 96, 824, 516),
        title="Disjoint Val BPB vs Corpus Processed (MB)",
        xlabel="MB Seen",
        ylabel="Val BPB (lower is better)",
        series=series_mb,
        y_fmt="{:.3f}",
    )

    # Panel 2: Val BPB vs Wall-Clock Time (s)
    series_time = [
        {
            "label": f"{r['spec']['short']} ({r['steady_bytes_per_sec']/1e3:.1f} KB/s)",
            "color": r["spec"]["color"],
            "x": [v["wall_s"] for v in r["val_logs"][1:]],
            "y": [v["overall_bpb"] for v in r["val_logs"][1:]],
            "width": 2.6,
            "markers": True,
        }
        for r in results
    ]
    _draw_panel(
        c,
        (856, 96, 1636, 516),
        title="Disjoint Val BPB vs Wall-Clock Time (s)",
        xlabel="Wall-Clock Seconds",
        ylabel="Val BPB (lower is better)",
        series=series_time,
        y_fmt="{:.3f}",
        x_fmt="{:.0f}",
    )

    # Panel 3: RFMoE Hard Expert Density vs MB seen
    series_dens = [
        {
            "label": f"{r['spec']['short']} (end d={r['step_logs'][-1]['rfmoe_density']:.3f}, lam={r['step_logs'][-1]['rfmoe_lambda']:.1e})",
            "color": r["spec"]["color"],
            "x": [s["mb_seen"] for s in r["step_logs"]],
            "y": _ema([s["rfmoe_density"] for s in r["step_logs"]], 0.08),
            "width": 2.4,
        }
        for r in results
        if r["spec"]["use_rfmoe"]
    ]
    _draw_panel(
        c,
        (44, 546, 824, 966),
        title="RFMoE Active Expert Density vs Corpus (Target = 0.25)",
        xlabel="MB Seen",
        ylabel="Active Fraction (EMA)",
        series=series_dens,
        hlines=[(0.25, "#f87171", "Target 0.25")],
        force_zero_y=True,
    )

    # Panel 4: Sorted usage_ema Distribution Across Experts (Rank 1..8)
    series_rank = []
    for r in results:
        if r["spec"]["use_rfmoe"]:
            prof = r["usage_profile"]
            series_rank.append(
                {
                    "label": f"{r['spec']['short']} (top2={prof['top2_mass']*100:.1f}%, top4={prof['top4_mass']*100:.1f}%)",
                    "color": r["spec"]["color"],
                    "x": [float(i + 1) for i in range(len(prof["sorted_mean"]))],
                    "y": [v * 100.0 for v in prof["sorted_mean"]],
                    "width": 2.6,
                    "markers": True,
                }
            )
    ranks = np.arange(1, 9, dtype=np.float64)
    z = ranks ** (-1.0)
    z = (0.9 * z / np.sum(z) + 0.1 / 8.0) * 100.0
    series_rank.append(
        {
            "label": "Target Zipf (s=1.0, a=0.1)",
            "color": "#94a3b8",
            "x": [float(i + 1) for i in range(8)],
            "y": [float(v) for v in z],
            "width": 1.8,
            "dashed": True,
        }
    )

    _draw_panel(
        c,
        (856, 546, 1636, 966),
        title="RFMoE Expert Usage Distribution (Sorted Rank 1..8)",
        xlabel="Expert Rank (Hot -> Cold)",
        ylabel="Share of Usage EMA (%)",
        series=series_rank,
        hlines=[(12.5, "#64748b", "Uniform 12.5%")],
        force_zero_y=True,
        x_fmt="{:.0f}",
        y_fmt="{:.1f}%",
    )

    out_png = out_dir / "rfmoe_ab_dashboard.png"
    c.save(out_png, out_dir / "rfmoe_ab_dashboard.svg")
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", type=str, default="runs/corpora/bitloom_mix_v1")
    parser.add_argument("--out-dir", type=str, default="runs/bitloom_rfmoe_ab")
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

    results = []
    for spec in _arm_specs():
        res = run_arm(
            spec,
            train_files,
            val_slices,
            steps=args.steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            eval_every=args.eval_every,
        )
        results.append(res)

    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    png = render_dashboard(results, out_dir)

    print("\n=== SUMMARY ===", flush=True)
    for r in results:
        v = r["val_logs"][-1]
        d = v["domains"]
        u = r["usage_profile"]
        extra = (
            f" | d={r['step_logs'][-1]['rfmoe_density']:.3f} top2={u['top2_mass']*100:.1f}% top4={u['top4_mass']*100:.1f}%"
            if r["spec"]["use_rfmoe"]
            else ""
        )
        print(
            f"{r['spec']['name']:34s} | {r['params']/1e6:5.2f}M | val={v['overall_bpb']:.3f} "
            f"(T={d['text']['bpb']:.3f} M={d['math']['bpb']:.3f} C={d['code']['bpb']:.3f}) | "
            f"train={r['steady_bytes_per_sec']/1e3:5.1f} KB/s | peak={r['peak_gib']:.2f} GiB | "
            f"stream={r['decode']['real_byte_mean_bps']:5.1f} B/s{extra}",
            flush=True,
        )
    print(f"Dashboard: {png}", flush=True)


if __name__ == "__main__":
    main()
