"""Compare BitLoom with 1-stage, 2-stage, and 3-stage H-Net hierarchies.

Trains 1-stage (target 4.0x), 2-stage (target 3.0x3.0 = 9.0x), and 3-stage
(target 2.5x2.5x2.5 = 15.6x) BitLoom models sharing the exact same looped
MoD-Loop MLXBitNet core (R=4, cap=0.5, hidden_loop_gate=True) on the
multi-domain corpus (Text + Math + Code), evaluates disjoint per-domain
validation BPB, cumulative & per-stage bytes/chunk, executed loop depth,
training speed/memory, and streaming generation throughput, and renders
per-MB SVG + 2x-supersampled PNG comparison dashboards.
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
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from blt.mlx_data import ByteCorpus
from benchmarks.train_multidomain_curve import DualCanvas, _draw_panel, _ema, _load_val_slices
from hnet.config import TernaryHNetConfig
from hnet.mlx_generate import generate
from hnet.mlx_main import build_bitloom, main_config_for
from hnet.mlx_model import MLXHNetStage
from hnet.mlx_train import HNetTrainingConfig, MLXHNetTrainer


# ---------------------------------------------------------------------------
# Multi-stage evaluation & streaming benchmark helpers
# ---------------------------------------------------------------------------

def _count_trainable_params(model: nn.Module) -> int:
    return int(sum(v.size for _, v in tree_flatten(model.trainable_parameters())))


def _measure_multistage_inner(model, tokens: mx.array) -> tuple[float, list[float], float]:
    """Walk all recursive H-Net stages to measure exact inner chunk count, per-stage
    compression ratios, and average executed MoD-Loop depth on ``tokens``."""
    x = model.embed_bytes(tokens, None)
    mask: mx.array | None = None
    node = model.backbone
    stage_comps: list[float] = []
    chunked = None
    while isinstance(node, MLXHNetStage):
        enc = node.encoder(x, attention_mask=mask)
        routing = node.router(enc, attention_mask=mask)
        chunked = node.chunker(enc, routing.boundary_mask, routing.boundary_prob, capacity=None)
        if mask is not None:
            valid = mask.astype(mx.float32)
            b_frac = mx.sum(routing.boundary_mask.astype(mx.float32) * valid) / mx.maximum(
                mx.sum(valid), mx.array(1.0, dtype=mx.float32)
            )
        else:
            b_frac = mx.mean(routing.boundary_mask.astype(mx.float32))
        comp = 1.0 / mx.maximum(b_frac, mx.array(1e-6, dtype=mx.float32))
        mx.eval(comp)
        stage_comps.append(float(comp.item()))
        x = node._pad_to_inner(chunked.chunk_hidden)
        mask = chunked.chunk_mask
        node = node.main_network

    assert chunked is not None and mask is not None
    total_bytes = float(tokens.shape[0] * tokens.shape[1])
    inner_chunks = mx.sum(mask.astype(mx.float32))
    mx.eval(inner_chunks)
    total_comp = total_bytes / max(float(inner_chunks.item()), 1.0)

    # Measure exact executed MoD-Loop depth at the innermost MLXBitNet core.
    inner = model.inner_main_network
    num_loops = inner.main_config.num_loops
    if num_loops <= 1 or inner.loop_gate_proj is None:
        return total_comp, stage_comps, float(num_loops)

    conditioned, lg, _, lg_fn, _ = inner._prepare_synergies(
        x,
        chunk_probs=chunked.chunk_probs,
        prev_spans=chunked.prev_spans,
        mask=mask,
        num_loops=None,
    )
    if lg_fn is not None:
        bb = inner.backbone
        seg = mx.where(mask, mx.zeros(mask.shape, dtype=mx.int32), mx.ones(mask.shape, dtype=mx.int32))
        h = bb.subln(conditioned)
        pre_end = bb.config.num_prelude_layers
        rec_end = pre_end + bb.config.num_recurrent_layers
        h = bb._run_block_stack(bb.blocks[:pre_end], h, None, seg, True, False, None)
        streams = bb.loop_hc.expand(h)
        x0, post, res = bb.loop_hc.project_in(streams)
        x0 = bb._run_block_stack(bb.blocks[pre_end:rec_end], x0, None, seg, False, False, None)
        out0 = x0 + bb.loop_hc.loop_embed.weight[0].astype(x0.dtype)
        streams = bb.loop_hc.write_back(streams, out0, post, res)
        gate_res = lg_fn(bb.loop_hc.fold(streams))
        lg = gate_res[0] if isinstance(gate_res, tuple) else gate_res

    thresh = inner._effective_skip_threshold()
    if thresh <= 0.0:
        valid_f = mask.astype(mx.float32)
        depth_per_chunk = 1.0 + mx.sum(lg[:, :, 1:], axis=-1)
        avg = mx.sum(depth_per_chunk * valid_f) / mx.maximum(mx.sum(valid_f), mx.array(1.0, dtype=mx.float32))
    else:
        alive = mask
        total_loops = mask.astype(mx.float32)
        for r in range(1, num_loops):
            alive = alive & (lg[:, :, r] >= thresh)
            total_loops = total_loops + alive.astype(mx.float32)
        avg = mx.sum(total_loops) / mx.maximum(mx.sum(mask.astype(mx.float32)), mx.array(1.0, dtype=mx.float32))
    mx.eval(avg)
    return total_comp, stage_comps, float(avg.item())


def evaluate_domains(model, val_slices: dict[str, list[mx.array]]) -> dict:
    domain_stats: dict[str, dict] = {}
    all_nll = 0.0
    all_toks = 0
    all_total_comps: list[float] = []
    all_stage_comps: list[list[float]] = []

    for domain, batches in val_slices.items():
        dom_nll = 0.0
        dom_toks = 0
        t_comps: list[float] = []
        s_comps_list: list[list[float]] = []
        depths: list[float] = []
        for batch in batches:
            out = model(batch, use_static_capacity=False)
            logits = out.logits[:, :-1].astype(mx.float32)
            targets = batch[:, 1:]
            loss = nn.losses.cross_entropy(logits, targets, reduction="sum")
            mx.eval(loss)
            dom_nll += float(loss.item())
            dom_toks += int(targets.size)

            total_comp, stage_comps, depth = _measure_multistage_inner(model, batch)
            t_comps.append(total_comp)
            s_comps_list.append(stage_comps)
            depths.append(depth)
            all_total_comps.append(total_comp)
            all_stage_comps.append(stage_comps)

        ce = dom_nll / max(dom_toks, 1)
        mean_stage_comps = [
            float(np.mean([sc[i] for sc in s_comps_list])) for i in range(len(s_comps_list[0]))
        ]
        domain_stats[domain] = {
            "ce": ce,
            "bpb": ce / math.log(2.0),
            "total_comp": float(np.mean(t_comps)),
            "stage_comps": mean_stage_comps,
            "avg_depth": float(np.mean(depths)),
        }
        all_nll += dom_nll
        all_toks += dom_toks

    overall_ce = all_nll / max(all_toks, 1)
    overall_stage_comps = [
        float(np.mean([sc[i] for sc in all_stage_comps])) for i in range(len(all_stage_comps[0]))
    ]
    return {
        "overall_ce": overall_ce,
        "overall_bpb": overall_ce / math.log(2.0),
        "overall_total_comp": float(np.mean(all_total_comps)),
        "overall_stage_comps": overall_stage_comps,
        "domains": domain_stats,
    }


def bench_streaming_decode(model, prompt: mx.array, *, gen_bytes: int = 128) -> dict:
    """Measure warm compiled streaming generation throughput and stage/core firing counts."""
    model.pin_inference_weights(prefer_packed=False)
    model.enable_compiled_decode()
    try:
        # Warmup compilation
        generate(
            model,
            prompt,
            max_new_bytes=16,
            eos_id=-1,
            pin_weights=False,
            compile_decode=False,
            speculative=False,
        )
        t0 = time.perf_counter()
        _, stats = generate(
            model,
            prompt,
            max_new_bytes=gen_bytes,
            eos_id=-1,
            pin_weights=False,
            compile_decode=False,
            speculative=False,
        )
        elapsed = time.perf_counter() - t0
    finally:
        model.disable_compiled_decode()
        model.clear_pinned_inference_weights()

    total_loops = stats.executed_loops + stats.skipped_loops
    return {
        "gen_bytes": int(stats.bytes_generated),
        "wall_s": elapsed,
        "bytes_per_sec": stats.bytes_generated / max(elapsed, 1e-9),
        "stage_boundary_steps": list(stats.stage_boundary_steps),
        "main_steps": int(stats.main_steps),
        "bytes_per_main_step": float(stats.bytes_per_main_step),
        "executed_loops": int(stats.executed_loops),
        "skipped_loops": int(stats.skipped_loops),
        "loop_skip_frac": (stats.skipped_loops / total_loops) if total_loops > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# Stage specs & arm runner
# ---------------------------------------------------------------------------

def stage_specs() -> list[dict]:
    return [
        {
            "name": "1-Stage (4.0x)",
            "short": "1-Stage",
            "color": "#38bdf8",
            "stage_dims": (128, 256),
            "encoder_layers": (2,),
            "decoder_layers": (2,),
            "target_ratios": (4.0,),
            "capacity_factor": 1.4,
        },
        {
            "name": "2-Stage (3.0x3.0 = 9.0x)",
            "short": "2-Stage",
            "color": "#10b981",
            "stage_dims": (128, 192, 256),
            "encoder_layers": (2, 1),
            "decoder_layers": (2, 1),
            "target_ratios": (3.0, 3.0),
            "capacity_factor": 1.25,
        },
        {
            "name": "3-Stage (2.5^3 = 15.6x)",
            "short": "3-Stage",
            "color": "#f59e0b",
            "stage_dims": (128, 160, 192, 256),
            "encoder_layers": (2, 1, 1),
            "decoder_layers": (2, 1, 1),
            "target_ratios": (2.5, 2.5, 2.5),
            "capacity_factor": 1.2,
        },
    ]


def _static_caps(cfg: TernaryHNetConfig, seq_len: int) -> list[int]:
    caps: list[int] = []
    cur = seq_len
    for idx in range(cfg.num_stages):
        c = cfg.chunk_capacity(cur, idx)
        assert c is not None
        caps.append(c)
        cur = c
    return caps


def run_arm(
    spec: dict,
    train_files: list[str],
    val_slices: dict[str, list[mx.array]],
    *,
    steps: int,
    batch_size: int,
    seq_len: int,
    eval_every: int,
    num_loops: int,
    gen_bytes: int,
) -> dict:
    cfg = TernaryHNetConfig(
        stage_dims=spec["stage_dims"],
        encoder_layers=spec["encoder_layers"],
        decoder_layers=spec["decoder_layers"],
        target_ratios=spec["target_ratios"],
        mixer="mamba2",
        mamba_d_state=16,
        mamba_d_conv=4,
        mamba_expand=2,
        mamba_head_dim=32,
        mamba_chunk_size=32,
        n_layers_main=4,
        n_heads_main=4,
        ffn_multiplier_main=2.5,
        capacity_factor=spec["capacity_factor"],
        capacity_align=8,
    )
    main_cfg = main_config_for(cfg, num_loops=num_loops, block_size=1, path_window_size=256)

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

    n_params = _count_trainable_params(model)
    caps = _static_caps(cfg, seq_len)
    target_total = math.prod(cfg.target_ratios)

    corpus = ByteCorpus(train_files, seq_len=seq_len, offset=cfg.offset)
    train_cfg = HNetTrainingConfig(
        steps=steps,
        batch_size=batch_size,
        learning_rate=3e-3,
        fallback_learning_rate=6e-4,
        warmup_steps=max(20, steps // 20),
        compile_step=True,
        log_every=eval_every,
        seed=42,
        mod_ratio_loss_weight=0.03,
    )
    trainer = MLXHNetTrainer(model, corpus, train_cfg)

    bytes_per_step = batch_size * seq_len
    step_logs: list[dict] = []
    val_logs: list[dict] = []

    val0 = evaluate_domains(model, val_slices)
    val_logs.append({"step": 0, "mb_seen": 0.0, "wall_s": 0.0, **val0})
    print(
        f"\n[{spec['name']}] params={n_params/1e6:.2f}M | target={target_total:.2f}x | static_caps={caps}\n"
        f"[{spec['short']}] step    0/{steps} (0.00 MB) | val_bpb={val0['overall_bpb']:.3f} "
        f"| total_comp={val0['overall_total_comp']:.2f}x stages={[round(c, 2) for c in val0['overall_stage_comps']]}",
        flush=True,
    )

    train_wall = 0.0
    for s in range(steps):
        t0 = time.perf_counter()
        row = trainer.step(s)
        dt = time.perf_counter() - t0
        train_wall += dt
        mb_seen = (s + 1) * bytes_per_step / 1e6
        bps = bytes_per_step / max(dt, 1e-9)
        entry = {
            "step": s + 1,
            "mb_seen": mb_seen,
            "wall_s": train_wall,
            "train_ce": row["ce_loss"],
            "train_bpb": row["ce_loss"] / math.log(2.0),
            "loss": row["loss"],
            "ratio_loss": row["ratio_loss"],
            "stage0_comp": row["compression_ratio"],
            "stage0_overflow": row["overflow_fraction"],
            "loop_gate_mean": row["loop_gate_mean"],
            "mod_ratio_loss": row["mod_ratio_loss"],
            "mod_overflow_fraction": row["mod_overflow_fraction"],
            "grad_norm": row["grad_norm"],
            "lr": row["lr"],
            "bytes_per_second": bps,
        }
        step_logs.append(entry)

        if (s + 1) % eval_every == 0 or (s + 1) == steps:
            v = evaluate_domains(model, val_slices)
            val_logs.append({"step": s + 1, "mb_seen": mb_seen, "wall_s": train_wall, **v})
            d = v["domains"]
            sc_str = "x".join(f"{c:.2f}" for c in v["overall_stage_comps"])
            print(
                f"[{spec['short']}] step {s+1:4d}/{steps} ({mb_seen:4.2f} MB, {train_wall:5.1f}s) | "
                f"tr_bpb={entry['train_bpb']:.3f} val_bpb={v['overall_bpb']:.3f} "
                f"(T={d['text']['bpb']:.3f} M={d['math']['bpb']:.3f} C={d['code']['bpb']:.3f}) | "
                f"comp={v['overall_total_comp']:.2f}x ({sc_str}) | "
                f"ovf0={entry['stage0_overflow']*100:.1f}% mod_ovf={entry['mod_overflow_fraction']*100:.1f}% | "
                f"{bps/1e3:.1f} KB/s",
                flush=True,
            )

    steady_bps = float(np.median([r["bytes_per_second"] for r in step_logs[min(25, len(step_logs) - 1) :]]))
    peak_gib = mx.get_peak_memory() / (1024**3)

    prompt = val_slices["text"][0][0:1, :128]
    stream_stats = bench_streaming_decode(model, prompt, gen_bytes=gen_bytes)
    print(
        f"[{spec['short']}] STREAMING ({stream_stats['gen_bytes']} B): "
        f"{stream_stats['bytes_per_sec']:.1f} B/s | "
        f"stages={stream_stats['stage_boundary_steps']} main_steps={stream_stats['main_steps']} "
        f"({stream_stats['bytes_per_main_step']:.2f} B/core) | "
        f"loops_skipped={stream_stats['loop_skip_frac']*100:.1f}%",
        flush=True,
    )

    return {
        "name": spec["name"],
        "short": spec["short"],
        "color": spec["color"],
        "num_stages": cfg.num_stages,
        "stage_dims": list(cfg.stage_dims),
        "encoder_layers": list(cfg.encoder_layers),
        "decoder_layers": list(cfg.decoder_layers),
        "target_ratios": list(cfg.target_ratios),
        "target_total_comp": target_total,
        "static_caps": caps,
        "params": n_params,
        "num_loops": num_loops,
        "steps": steps,
        "mb_total": steps * bytes_per_step / 1e6,
        "train_wall_s": train_wall,
        "steady_bps": steady_bps,
        "peak_gib": peak_gib,
        "streaming": stream_stats,
        "step_logs": step_logs,
        "val_logs": val_logs,
    }


# ---------------------------------------------------------------------------
# Dual SVG + 2x-supersampled PNG Dashboards
# ---------------------------------------------------------------------------

def render_dashboards(data: dict, out_dir: Path) -> tuple[Path, Path, Path, Path]:
    arms = data["arms"]

    # ------------------------------------------------------------------
    # Dashboard 1: 6-panel core 1- vs 2- vs 3-stage comparison
    # ------------------------------------------------------------------
    c1 = DualCanvas(1560, 960)
    c1.text(
        28,
        36,
        f"BitLoom H-Net Depth Comparison: 1-Stage vs 2-Stage vs 3-Stage  (MoD-Loop R=4, B={data['batch_size']}x{data['seq_len']}, BF16, M1 Max)",
        size=19,
        color="#f8fafc",
        bold=True,
    )
    summary_parts = [
        f"{a['short']} ({a['params']/1e6:.2f}M): val={a['val_logs'][-1]['overall_bpb']:.3f} bpb, "
        f"{a['val_logs'][-1]['overall_total_comp']:.1f}x B/core, {a['steady_bps']/1e3:.1f} KB/s, "
        f"{a['streaming']['bytes_per_sec']:.0f} B/s gen"
        for a in arms
    ]
    c1.text(28, 58, "   |   ".join(summary_parts), size=12, color="#94a3b8")

    pw, ph, gap = 492, 410, 18
    top_y, bot_y = 76, 76 + ph + gap
    xs = [24, 24 + pw + gap, 24 + 2 * (pw + gap)]

    # Panel 1: Disjoint Val BPB vs MB Processed
    _draw_panel(
        c1,
        (xs[0], top_y, xs[0] + pw, top_y + ph),
        title="1. Disjoint Val BPB vs MB Processed",
        xlabel="Corpus Processed (MB)",
        ylabel="Val BPB (lower better)",
        series=[
            {
                "x": [r["mb_seen"] for r in a["val_logs"][1:]],
                "y": [r["overall_bpb"] for r in a["val_logs"][1:]],
                "color": a["color"],
                "width": 2.6,
                "markers": True,
                "label": f"{a['short']} ({a['val_logs'][-1]['overall_bpb']:.3f})",
            }
            for a in arms
        ],
    )

    # Panel 2: Disjoint Val BPB vs Wall-Clock Seconds
    _draw_panel(
        c1,
        (xs[1], top_y, xs[1] + pw, top_y + ph),
        title="2. Disjoint Val BPB vs Wall-Clock Time",
        xlabel="Training Wall Time (seconds)",
        ylabel="Val BPB",
        series=[
            {
                "x": [r["wall_s"] for r in a["val_logs"][1:]],
                "y": [r["overall_bpb"] for r in a["val_logs"][1:]],
                "color": a["color"],
                "width": 2.6,
                "markers": True,
                "label": f"{a['short']} ({a['train_wall_s']:.0f}s)",
            }
            for a in arms
        ],
        x_fmt="{:.0f}s",
    )

    # Panel 3: Cumulative Compression (Bytes per BitNet Core Chunk) vs MB
    max_comp = max(r["overall_total_comp"] for a in arms for r in a["val_logs"][1:])
    _draw_panel(
        c1,
        (xs[2], top_y, xs[2] + pw, top_y + ph),
        title="3. Cumulative Compression (Bytes / BitNet Chunk)",
        xlabel="Corpus Processed (MB)",
        ylabel="Bytes / Core Chunk",
        series=[
            {
                "x": [r["mb_seen"] for r in a["val_logs"][1:]],
                "y": [r["overall_total_comp"] for r in a["val_logs"][1:]],
                "color": a["color"],
                "width": 2.6,
                "markers": True,
                "label": f"{a['short']} ({a['val_logs'][-1]['overall_total_comp']:.1f}x / {a['target_total_comp']:.1f}x)",
            }
            for a in arms
        ],
        y_bounds=(0.0, max(25.0, min(max_comp * 1.35, 28.0))),
        hlines=[(4.0, "#38bdf8", "4x"), (9.0, "#10b981", "9x"), (15.625, "#f59e0b", "15.6x")],
        y_fmt="{:.1f}x",
        legend_pos="tr",
    )

    # Panel 4: Sustained Training Throughput (KB/s) vs MB
    max_kbps = max(a["steady_bps"] / 1e3 for a in arms)
    _draw_panel(
        c1,
        (xs[0], bot_y, xs[0] + pw, bot_y + ph),
        title="4. Sustained Training Throughput vs MB",
        xlabel="Corpus Processed (MB)",
        ylabel="KB / sec",
        series=[
            {
                "x": [r["mb_seen"] for r in a["step_logs"][5:]],
                "y": _ema([r["bytes_per_second"] / 1e3 for r in a["step_logs"][5:]], 0.12),
                "color": a["color"],
                "width": 2.4,
                "label": f"{a['short']} ({a['steady_bps']/1e3:.1f} KB/s, {a['peak_gib']:.2f}G)",
            }
            for a in arms
        ],
        y_bounds=(0.0, max_kbps * 1.3),
        y_fmt="{:.1f}",
        legend_pos="br",
    )

    # Panel 5: Train BPB (EMA) vs MB
    _draw_panel(
        c1,
        (xs[1], bot_y, xs[1] + pw, bot_y + ph),
        title="5. Smoothed Train BPB vs MB Processed",
        xlabel="Corpus Processed (MB)",
        ylabel="Train BPB (EMA)",
        series=[
            {
                "x": [r["mb_seen"] for r in a["step_logs"][25:]],
                "y": _ema([r["train_bpb"] for r in a["step_logs"]], 0.10)[25:],
                "color": a["color"],
                "width": 2.3,
                "label": f"{a['short']} (end {a['step_logs'][-1]['train_bpb']:.2f})",
            }
            for a in arms
        ],
    )

    # Panel 6: Effective BitNet Core Compute per Byte (Depth / Total Comp) vs MB
    _draw_panel(
        c1,
        (xs[2], bot_y, xs[2] + pw, bot_y + ph),
        title="6. Core Loops Executed per Byte (Depth / Comp)",
        xlabel="Corpus Processed (MB)",
        ylabel="BitNet Loops / Byte",
        series=[
            {
                "x": [r["mb_seen"] for r in a["val_logs"][1:]],
                "y": [
                    float(np.mean([d["avg_depth"] for d in r["domains"].values()])) / max(r["overall_total_comp"], 1e-6)
                    for r in a["val_logs"][1:]
                ],
                "color": a["color"],
                "width": 2.6,
                "markers": True,
                "label": f"{a['short']} ({float(np.mean([d['avg_depth'] for d in a['val_logs'][-1]['domains'].values()])) / max(a['val_logs'][-1]['overall_total_comp'], 1e-6):.2f} L/B)",
            }
            for a in arms
        ],
        force_zero_y=True,
        y_fmt="{:.2f}",
        legend_pos="tr",
    )

    d1_png = out_dir / "stages_dashboard.png"
    d1_svg = out_dir / "stages_dashboard.svg"
    c1.save(d1_png, d1_svg)

    # ------------------------------------------------------------------
    # Dashboard 2: 4-panel Per-Domain Val BPB & Compression across Stages
    # ------------------------------------------------------------------
    c2 = DualCanvas(1440, 900)
    c2.text(
        28,
        36,
        "BitLoom 1-, 2-, and 3-Stage Per-Domain Breakdown  (Text vs Math vs Code)",
        size=20,
        color="#f8fafc",
        bold=True,
    )
    c2.text(
        28,
        58,
        "Disjoint held-out validation per domain + adaptive hierarchical compression across English Text, Math, and Code",
        size=13,
        color="#94a3b8",
    )

    pw2, ph2, gap2 = 684, 385, 22
    ty2, by2 = 76, 76 + ph2 + gap2
    lx2, rx2 = 24, 24 + pw2 + gap2

    for idx, (dom, title_dom, box) in enumerate([
        ("text", "A. English Text Val BPB vs MB", (lx2, ty2, lx2 + pw2, ty2 + ph2)),
        ("math", "B. Math (FineMath-3+) Val BPB vs MB", (rx2, ty2, rx2 + pw2, ty2 + ph2)),
        ("code", "C. Code (Python/Multi) Val BPB vs MB", (lx2, by2, lx2 + pw2, by2 + ph2)),
    ]):
        _draw_panel(
            c2,
            box,
            title=title_dom,
            xlabel="Corpus Processed (MB)",
            ylabel="Val BPB",
            series=[
                {
                    "x": [r["mb_seen"] for r in a["val_logs"][1:]],
                    "y": [r["domains"][dom]["bpb"] for r in a["val_logs"][1:]],
                    "color": a["color"],
                    "width": 2.6,
                    "markers": True,
                    "label": f"{a['short']} ({a['val_logs'][-1]['domains'][dom]['bpb']:.3f}, {a['val_logs'][-1]['domains'][dom]['total_comp']:.1f}x)",
                }
                for a in arms
            ],
        )

    # Panel D: Per-Domain Cumulative Compression at final checkpoint + trajectory
    _draw_panel(
        c2,
        (rx2, by2, rx2 + pw2, by2 + ph2),
        title="D. Adaptive Bytes/Chunk by Domain (Thick=Text, Thin=Code)",
        xlabel="Corpus Processed (MB)",
        ylabel="Bytes / Core Chunk",
        series=[
            s
            for a in arms
            for s in (
                {
                    "x": [r["mb_seen"] for r in a["val_logs"][1:]],
                    "y": [r["domains"]["text"]["total_comp"] for r in a["val_logs"][1:]],
                    "color": a["color"],
                    "width": 2.8,
                    "markers": True,
                    "label": f"{a['short']} Text ({a['val_logs'][-1]['domains']['text']['total_comp']:.1f}x)",
                },
                {
                    "x": [r["mb_seen"] for r in a["val_logs"][1:]],
                    "y": [r["domains"]["code"]["total_comp"] for r in a["val_logs"][1:]],
                    "color": a["color"],
                    "width": 1.3,
                    "opacity": 0.65,
                    "label": f"{a['short']} Code ({a['val_logs'][-1]['domains']['code']['total_comp']:.1f}x)",
                },
            )
        ],
        y_bounds=(0.0, 28.0),
        y_fmt="{:.1f}x",
        legend_pos="tr",
    )

    d2_png = out_dir / "stages_domains.png"
    d2_svg = out_dir / "stages_domains.svg"
    c2.save(d2_png, d2_svg)
    return d1_png, d1_svg, d2_png, d2_svg


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare 1-, 2-, and 3-stage BitLoom H-Nets.")
    parser.add_argument("--corpus-dir", type=str, default="runs/corpora/bitloom_mix_v1")
    parser.add_argument("--out-dir", type=str, default="runs/bitloom_stages_ab")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--num-loops", type=int, default=4)
    parser.add_argument("--gen-bytes", type=int, default=128)
    parser.add_argument("--replot-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"

    if args.replot_only and metrics_path.exists():
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    else:
        manifest = json.loads((Path(args.corpus_dir) / "manifest.json").read_text(encoding="utf-8"))
        val_slices = _load_val_slices(manifest, seq_len=args.seq_len, seqs_per_domain=12)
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
                num_loops=args.num_loops,
                gen_bytes=args.gen_bytes,
            )
            for spec in stage_specs()
        ]
        payload = {
            "corpus_dir": args.corpus_dir,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "eval_every": args.eval_every,
            "num_loops": args.num_loops,
            "arms": arms,
        }
        metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    d1_png, d1_svg, d2_png, d2_svg = render_dashboards(payload, out_dir)
    print(f"\nSaved metrics -> {metrics_path}", flush=True)
    print(f"Saved graphs  -> {d1_png}, {d1_svg}", flush=True)
    print(f"Saved domains -> {d2_png}, {d2_svg}", flush=True)


if __name__ == "__main__":
    main()
