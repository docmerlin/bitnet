"""Controlled 3-arm A/B for 3-Stage BitLoom upgrades (Router + Dechunk Offset + MTP-3).

Arms (all 3-stage 2.5^3 = 15.6x, MoD-Loop R=4 cap=0.5 h0-gate, B=8 x L=1024):
  1. Baseline 3-Stage
  2. + Calibrated Router + Dechunk Offset FiLM
  3. + Calibrated Router + Dechunk Offset FiLM + Byte-Level MTP-3

Measures:
- Disjoint Val BPB (Text, Math, Code; 73.7 KB) per MB processed
- Compression ratio mean & stability (std dev across eval checkpoints)
- Training speed (KB/s) & peak memory (GiB)
- Real held-out teacher-forced streaming decode (B/s) + greedy MTP-3 speculative
  decode speedup, acceptance rate, and exact greedy parity check.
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
from hnet.mlx_generate import generate
from hnet.mlx_main import bitloom_config, build_bitloom, main_config_for
from hnet.mlx_train import HNetTrainingConfig, MLXHNetTrainer


def _count_params(model) -> int:
    return int(sum(v.size for _, v in tree_flatten(model.trainable_parameters())))


def _bench_decode(model, val_slices: dict[str, list[mx.array]], *, steps: int = 256) -> dict:
    """Measure both real-byte streaming step() speed and greedy speculative MTP-3 speedup."""
    model.pin_inference_weights(prefer_packed=False)
    model.enable_compiled_decode()
    try:
        # Warmup compiled decode
        warm_seq = val_slices["text"][0][0:1, :160]
        _, cache = model.prefill(warm_seq[:, :128])
        for t in range(128, 144):
            logits, cache = model.step(warm_seq[:, t : t + 1], cache)
            mx.eval(logits)

        # 1. Real held-out byte streaming (non-degenerate, zero repetition distortion)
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

        # 2. Greedy decode: non-speculative vs speculative MTP-3 (when mtp_depth > 0)
        prompt = val_slices["text"][0][0:1, :128]
        # Warmup greedy generate
        generate(model, prompt, max_new_bytes=16, eos_id=-1, pin_weights=False, compile_decode=False, speculative=False)
        t0 = time.perf_counter()
        toks_base, st_base = generate(
            model, prompt, max_new_bytes=steps, eos_id=-1, pin_weights=False, compile_decode=False, speculative=False
        )
        dt_base = time.perf_counter() - t0
        base_bps = st_base.bytes_generated / max(dt_base, 1e-9)

        spec_info = None
        if model.config.mtp_depth > 0:
            # Warmup speculative extend graph
            generate(model, prompt, max_new_bytes=16, eos_id=-1, pin_weights=False, compile_decode=False, speculative=True)
            t0 = time.perf_counter()
            toks_spec, st_spec = generate(
                model, prompt, max_new_bytes=steps, eos_id=-1, pin_weights=False, compile_decode=False, speculative=True
            )
            dt_spec = time.perf_counter() - t0
            spec_bps = st_spec.bytes_generated / max(dt_spec, 1e-9)
            mx.eval(toks_base, toks_spec)
            exact_match = toks_base[0].tolist() == toks_spec[0].tolist()
            spec_info = {
                "bytes_per_sec": spec_bps,
                "speedup_vs_greedy": spec_bps / max(base_bps, 1e-9),
                "acceptance_rate": float(st_spec.acceptance_rate),
                "accepted_drafts": int(st_spec.accepted_drafts),
                "rejected_drafts": int(st_spec.rejected_drafts),
                "verify_passes": int(st_spec.verify_passes),
                "exact_greedy_parity": exact_match,
            }
    finally:
        model.disable_compiled_decode()
        model.clear_pinned_inference_weights()

    return {
        "real_byte_mean_bps": tf_mean_bps,
        "real_byte_by_domain": tf_by_dom,
        "greedy_base_bps": base_bps,
        "greedy_spec_mtp": spec_info,
    }


def _arm_specs() -> list[dict]:
    return [
        {
            "name": "3-Stage Baseline",
            "short": "Baseline",
            "color": "#38bdf8",
            "router_calibrated": False,
            "dechunk_offset_conditioning": False,
            "mtp_depth": 0,
        },
        {
            "name": "+ CalRouter + OffsetFiLM",
            "short": "+Cal+FiLM",
            "color": "#10b981",
            "router_calibrated": True,
            "dechunk_offset_conditioning": True,
            "mtp_depth": 0,
        },
        {
            "name": "+ CalRouter + OffsetFiLM + MTP-3",
            "short": "+Cal+FiLM+MTP3",
            "color": "#f59e0b",
            "router_calibrated": True,
            "dechunk_offset_conditioning": True,
            "mtp_depth": 3,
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
        router_calibrated=spec["router_calibrated"],
        dechunk_offset_conditioning=spec["dechunk_offset_conditioning"],
        mtp_depth=spec["mtp_depth"],
    )
    main_cfg = main_config_for(cfg, num_loops=4, block_size=1, path_window_size=256)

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
        warmup_steps=max(30, steps // 25),
        compile_step=True,
        log_every=eval_every,
        seed=42,
        mtp_loss_coef=0.3,
        mod_ratio_loss_weight=0.03,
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
            "mod_overflow_fraction": row["mod_overflow_fraction"],
            "bytes_per_second": bps,
        })
        if (s + 1) % eval_every == 0 or (s + 1) == steps:
            v = evaluate_domains_detailed(model, val_slices)
            val_logs.append({"step": s + 1, "mb_seen": mb_seen, "wall_s": train_wall, **v})
            d = v["domains"]
            sc = "x".join(f"{c:.2f}" for c in v["overall_stage_comps"])
            print(
                f"[{spec['short']:14s}] step {s+1:4d}/{steps} ({mb_seen:5.2f} MB, {train_wall:5.1f}s) | "
                f"val={v['overall_bpb']:.3f} (T={d['text']['bpb']:.3f} M={d['math']['bpb']:.3f} C={d['code']['bpb']:.3f}) | "
                f"comp={v['overall_total_comp']:.2f}x ({sc}) | {bps/1e3:.1f} KB/s",
                flush=True,
            )

    steady_bps = float(np.median([r["bytes_per_second"] for r in step_logs[min(30, len(step_logs) - 1) :]]))
    peak_gib = mx.get_peak_memory() / (1024**3)
    post_comps = [r["overall_total_comp"] for r in val_logs[2:]]
    comp_std = float(np.std(post_comps)) if post_comps else 0.0
    comp_mean = float(np.mean(post_comps)) if post_comps else 0.0

    # Inspect learned router calibration scalars if enabled
    router_params = []
    node = model.backbone
    while hasattr(node, "router"):
        if node.router.calibrated:
            sc_v = float(mx.exp(mx.clip(node.router.log_scale.astype(mx.float32), -2.0, 2.5)).item())
            bi_v = float(node.router.logit_bias.astype(mx.float32).item())
            router_params.append({"scale": round(sc_v, 3), "bias": round(bi_v, 3)})
        node = node.main_network

    decode = _bench_decode(model, val_slices, steps=256)
    spec_str = ""
    if decode["greedy_spec_mtp"] is not None:
        sm = decode["greedy_spec_mtp"]
        spec_str = (
            f" | MTP-3 spec={sm['bytes_per_sec']:.1f} B/s "
            f"({sm['speedup_vs_greedy']:.2f}x vs greedy {decode['greedy_base_bps']:.1f} B/s, "
            f"accept={sm['acceptance_rate']*100:.1f}%, parity={sm['exact_greedy_parity']})"
        )
    print(
        f"[{spec['short']:14s}] DONE | val={val_logs[-1]['overall_bpb']:.3f} | "
        f"comp={comp_mean:.2f}±{comp_std:.2f}x | train={steady_bps/1e3:.1f} KB/s ({train_wall:.1f}s, {peak_gib:.2f}G) | "
        f"real_stream={decode['real_byte_mean_bps']:.1f} B/s{spec_str}",
        flush=True,
    )
    if router_params:
        print(f"[{spec['short']:14s}] router calibration: {router_params}", flush=True)

    return {
        "name": spec["name"],
        "short": spec["short"],
        "color": spec["color"],
        "params": n_params,
        "steps": steps,
        "mb_total": steps * bytes_per_step / 1e6,
        "train_wall_s": train_wall,
        "steady_bps": steady_bps,
        "peak_gib": peak_gib,
        "comp_mean": comp_mean,
        "comp_std": comp_std,
        "router_params": router_params,
        "decode": decode,
        "step_logs": step_logs,
        "val_logs": val_logs,
    }


def render_dashboard(data: dict, out_dir: Path) -> tuple[Path, Path]:
    arms = data["arms"]
    c = DualCanvas(1560, 960)
    c.text(
        28,
        36,
        f"3-Stage BitLoom Upgrades A/B: Calibrated Router + Offset FiLM + MTP-3  ({arms[0]['mb_total']:.1f} MB, B={data['batch_size']}x{data['seq_len']}, BF16)",
        size=19,
        color="#f8fafc",
        bold=True,
    )
    parts = [
        f"{a['short']}: val={a['val_logs'][-1]['overall_bpb']:.3f}, comp={a['comp_mean']:.1f}±{a['comp_std']:.2f}x, "
        f"{a['steady_bps']/1e3:.1f} KB/s, {a['decode']['real_byte_mean_bps']:.0f} B/s stream"
        for a in arms
    ]
    c.text(28, 58, "   |   ".join(parts), size=12, color="#94a3b8")

    pw, ph, gap = 492, 410, 18
    top_y, bot_y = 76, 76 + ph + gap
    xs = [24, 24 + pw + gap, 24 + 2 * (pw + gap)]
    vmb = [r["mb_seen"] for r in arms[0]["val_logs"][1:]]

    _draw_panel(
        c,
        (xs[0], top_y, xs[0] + pw, top_y + ph),
        title="1. Disjoint Val BPB vs MB Processed",
        xlabel="Corpus Processed (MB)",
        ylabel="Val BPB (lower better)",
        series=[
            {
                "x": vmb,
                "y": [r["overall_bpb"] for r in a["val_logs"][1:]],
                "color": a["color"],
                "width": 2.6,
                "markers": True,
                "label": f"{a['short']} ({a['val_logs'][-1]['overall_bpb']:.3f})",
            }
            for a in arms
        ],
    )

    # Panel 2: Val BPB Delta vs Baseline
    base = arms[0]["val_logs"][1:]
    _draw_panel(
        c,
        (xs[1], top_y, xs[1] + pw, top_y + ph),
        title="2. Val BPB Delta vs Baseline (< 0 = Better)",
        xlabel="Corpus Processed (MB)",
        ylabel="Δ BPB",
        series=[
            {
                "x": vmb,
                "y": [r["overall_bpb"] - b["overall_bpb"] for r, b in zip(a["val_logs"][1:], base)],
                "color": a["color"],
                "width": 2.6,
                "markers": True,
                "label": f"{a['short']} ({a['val_logs'][-1]['overall_bpb'] - base[-1]['overall_bpb']:+.3f})",
            }
            for a in arms[1:]
        ],
        hlines=[(0.0, "#64748b", "baseline")],
        y_fmt="{:+.3f}",
        legend_pos="tr",
    )

    # Panel 3: Compression Stability (Bytes / Core Chunk)
    _draw_panel(
        c,
        (xs[2], top_y, xs[2] + pw, top_y + ph),
        title="3. 3-Stage Compression Stability (Target 15.6x)",
        xlabel="Corpus Processed (MB)",
        ylabel="Bytes / Core Chunk",
        series=[
            {
                "x": vmb,
                "y": [r["overall_total_comp"] for r in a["val_logs"][1:]],
                "color": a["color"],
                "width": 2.6,
                "markers": True,
                "label": f"{a['short']} ({a['comp_mean']:.1f}±{a['comp_std']:.2f}x)",
            }
            for a in arms
        ],
        y_bounds=(10.0, 26.0),
        hlines=[(15.625, "#94a3b8", "target 15.6x")],
        y_fmt="{:.1f}x",
        legend_pos="tr",
    )

    # Panels 4-6: Text, Math, Code Val BPB
    for idx, (dom, label) in enumerate([("text", "4. English Text Val BPB"), ("math", "5. Math Val BPB"), ("code", "6. Code Val BPB")]):
        _draw_panel(
            c,
            (xs[idx], bot_y, xs[idx] + pw, bot_y + ph),
            title=label,
            xlabel="Corpus Processed (MB)",
            ylabel="Val BPB",
            series=[
                {
                    "x": vmb,
                    "y": [r["domains"][dom]["bpb"] for r in a["val_logs"][1:]],
                    "color": a["color"],
                    "width": 2.6,
                    "markers": True,
                    "label": f"{a['short']} ({a['val_logs'][-1]['domains'][dom]['bpb']:.3f})",
                }
                for a in arms
            ],
        )

    png_path = out_dir / "upgrades_dashboard.png"
    svg_path = out_dir / "upgrades_dashboard.svg"
    c.save(png_path, svg_path)
    return png_path, svg_path


def main() -> None:
    parser = argparse.ArgumentParser(description="3-Stage BitLoom upgrades A/B.")
    parser.add_argument("--corpus-dir", type=str, default="runs/corpora/bitloom_mix_v1")
    parser.add_argument("--out-dir", type=str, default="runs/bitloom_3s_upgrades_ab")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--replot-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"

    if args.replot_only and metrics_path.exists():
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    else:
        manifest = json.loads((Path(args.corpus_dir) / "manifest.json").read_text(encoding="utf-8"))
        val_slices = _load_val_slices(manifest, seq_len=args.seq_len, seqs_per_domain=24)
        train_files = manifest["train_files"]
        arms = [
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
        payload = {
            "corpus_dir": args.corpus_dir,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "eval_every": args.eval_every,
            "arms": arms,
        }
        metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    png, svg = render_dashboard(payload, out_dir)
    print(f"\nSaved -> {metrics_path}, {png}, {svg}", flush=True)


if __name__ == "__main__":
    main()
