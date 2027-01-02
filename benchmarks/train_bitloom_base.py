"""Resumable base-model trainer for BitLoom-3S-6L (56.6M) on the 262 MB multi-domain corpus.

Trains the canonical 3-Stage BitLoom default (power-of-2 stage_dims via bitloom_stage_dims,
enc=(3, 1, 1), dec=(1, 1, 1), target_ratios=(2.5, 2.5, 2.5), router_calibrated=True,
dechunk_offset_conditioning=True, MoD-Loop R=4 cap=0.5 h0-gate) at B=16 x 4 x L=1024
(65,536 B/step with 4x gradient accumulation; 4,000 steps = 262.14 MB = 1 full epoch) on ``runs/corpora/bitloom_mix_v1/``.

Features:
- Full resumable checkpointing (model weights, 8-bit CMUD optimizer state, RNG state,
  step/wall counters, best-val checkpoint) via ``--resume``
- Disjoint 73.7 KB per-domain validation (Text, Math, Code) with early-vs-late context BPB
- Live-updated 6-panel vector SVG + 2x-supersampled PNG dashboard indexed by MB seen
- Periodic top-p sampled English, Math, and Python completions logged to ``samples.txt``
- Final compiled real-byte streaming decode benchmark & hierarchical boundary inspection.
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
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np

from hnet.data import ByteCorpus
from benchmarks.long_horizon_2v3 import (
    _decode_bytes,
    _visualize_hierarchy,
    evaluate_domains_detailed,
    evaluate_passkey_recall,
)
from benchmarks.train_multidomain_curve import DualCanvas, _draw_panel, _ema, _load_val_slices
from hnet.mlx_main import bitloom_config, bitloom_rfmoe_config, build_bitloom, main_config_for
from hnet.mlx_train import (
    HNetTrainingConfig,
    MLXHNetTrainer,
    auto_checkpoint_policy,
    build_seq_len_schedule,
    default_long_context_schedule,
    load_hnet_model,
    load_hnet_weights_into,
)


def _count_params(model) -> int:
    return int(sum(v.size for _, v in tree_flatten(model.trainable_parameters())))


def _save_optimizer_state(trainer: MLXHNetTrainer, path: Path) -> None:
    flat = {k: v for k, v in tree_flatten(trainer.optimizer.state) if isinstance(v, mx.array)}
    if flat:
        mx.save_safetensors(str(path), flat)


def _load_optimizer_state(trainer: MLXHNetTrainer, path: Path) -> None:
    if not path.exists():
        return
    loaded = mx.load(str(path))
    cur_flat = tree_flatten(trainer.optimizer.state)
    merged = [(k, loaded[k] if k in loaded else v) for k, v in cur_flat]
    restored = tree_unflatten(merged)
    # Mutate optimizer.state in-place so mx.compile's captured state dict reference stays valid.
    trainer.optimizer.state.clear()
    trainer.optimizer.state.update(restored)
    mx.eval(trainer.optimizer.state)


def _apply_dry_penalty(
    byte_scores: np.ndarray,
    history: list[int],
    *,
    multiplier: float = 0.8,
    base: float = 1.5,
    allowed_length: int = 5,
    window: int = 256,
) -> np.ndarray:
    """Byte-safe DRY ("Don't Repeat Yourself") penalty on raw 0..255 byte logits.

    Penalizes only the specific next byte that would extend an earlier verbatim
    suffix match of length >= ``allowed_length`` bytes, avoiding single-byte
    spelling damage from standard token repetition penalties.
    """
    if multiplier <= 0.0 or len(history) < allowed_length + 1:
        return byte_scores
    tail = history[-window:] if len(history) > window else history
    n = len(tail)
    last_b = tail[-1]
    max_match: dict[int, int] = {}
    for idx in range(n - 2, -1, -1):
        if tail[idx] != last_b:
            continue
        m = 1
        while m < 32 and idx - m >= 0 and tail[idx - m] == tail[n - 1 - m]:
            m += 1
        if m >= allowed_length:
            nxt = tail[idx + 1]
            if m > max_match.get(nxt, 0):
                max_match[nxt] = m
    if not max_match:
        return byte_scores
    out = byte_scores.copy()
    for b_val, m in max_match.items():
        if 0 <= b_val < out.shape[0]:
            pen = min(multiplier * (base ** (m - allowed_length)), 20.0)
            out[b_val] -= pen
    return out


def _sample_completion(
    model,
    prompt_str: str,
    *,
    max_new_bytes: int = 180,
    temperature: float = 0.75,
    top_p: float = 0.9,
    min_p: float = 0.05,
    dry_multiplier: float = 0.8,
    dry_allowed_length: int = 5,
    seed: int = 0,
) -> str:
    """Stream top-p + min-p + byte-safe DRY sampled bytes from a raw UTF-8 prompt string."""
    offset = model.config.offset
    raw_bytes = list(prompt_str.encode("utf-8"))
    ids = [offset + b for b in raw_bytes]
    prompt = mx.array([ids], dtype=mx.int32)
    rng = np.random.default_rng(seed)

    was_training = model.training
    model.eval()
    model.pin_inference_weights(prefer_packed=False)
    model.enable_compiled_decode()
    try:
        logits, cache = model.prefill(prompt)
        gen: list[int] = []
        hist_bytes = list(raw_bytes)
        for _ in range(max_new_bytes):
            last = logits[0, -1].astype(mx.float32)
            mx.eval(last)
            scores = np.asarray(last, dtype=np.float64)
            # Restrict sampling to valid UTF-8 byte range [offset, offset + 256)
            byte_scores = scores[offset : offset + 256] / max(temperature, 1e-4)
            byte_scores = _apply_dry_penalty(
                byte_scores,
                hist_bytes,
                multiplier=dry_multiplier,
                allowed_length=dry_allowed_length,
            )
            byte_scores = byte_scores - np.max(byte_scores)
            probs = np.exp(byte_scores)
            probs /= np.sum(probs)
            if min_p > 0.0:
                thresh = min_p * float(np.max(probs))
                probs = np.where(probs >= thresh, probs, 0.0)
                s_p = float(np.sum(probs))
                if s_p > 0.0:
                    probs /= s_p
            order = np.argsort(probs)[::-1]
            cdf = np.cumsum(probs[order])
            cutoff = int(np.searchsorted(cdf, top_p)) + 1
            top_idx = order[: max(1, cutoff)]
            top_probs = probs[top_idx]
            top_probs /= np.sum(top_probs)
            choice = int(rng.choice(top_idx, p=top_probs))
            hist_bytes.append(choice)
            tok_id = offset + choice
            gen.append(tok_id)
            logits, cache = model.step(mx.array([[tok_id]], dtype=mx.int32), cache)
    finally:
        model.disable_compiled_decode()
        model.clear_pinned_inference_weights()
        model.train(was_training)

    return _decode_bytes(gen, offset)


def _bench_real_streaming(model, val_slices: dict[str, list[mx.array]], *, steps: int = 256) -> dict:
    was_training = model.training
    model.eval()
    model.pin_inference_weights(prefer_packed=False)
    model.enable_compiled_decode()
    try:
        warm = val_slices["text"][0][0:1, :160]
        _, cache = model.prefill(warm[:, :128])
        for t in range(128, 144):
            logits, cache = model.step(warm[:, t : t + 1], cache)
            mx.eval(logits)

        by_dom: dict[str, dict] = {}
        for dom in ("text", "math", "code"):
            seq = val_slices[dom][0][0:1, : 128 + steps]
            _, cache = model.prefill(seq[:, :128])
            mx.eval(cache.ema_state)
            counts = [0] * (model.config.num_stages + 1)
            inner = model.inner_main_network
            inner.last_executed_loops = 0
            inner.last_skipped_loops = 0
            t0 = time.perf_counter()
            for t in range(128, 128 + steps):
                logits, cache = model.step(seq[:, t : t + 1], cache, step_counts=counts)
                mx.eval(logits)
            dt = time.perf_counter() - t0
            tot_l = inner.last_executed_loops + inner.last_skipped_loops
            by_dom[dom] = {
                "bytes_per_sec": steps / max(dt, 1e-9),
                "stage_steps": counts[:-1],
                "main_steps": counts[-1],
                "bytes_per_core": steps / max(counts[-1], 1),
                "loop_skip_frac": (inner.last_skipped_loops / tot_l) if tot_l > 0 else 0.0,
            }
    finally:
        model.disable_compiled_decode()
        model.clear_pinned_inference_weights()
        model.train(was_training)

    return {
        "mean_bytes_per_sec": float(np.mean([r["bytes_per_sec"] for r in by_dom.values()])),
        "by_domain": by_dom,
        "boundaries_text": _visualize_hierarchy(model, val_slices["text"][0][0:1, :160]),
        "boundaries_code": _visualize_hierarchy(model, val_slices["code"][0][0:1, :160]),
    }


def render_dashboard(payload: dict, out_dir: Path) -> tuple[Path, Path]:
    step_logs = payload["step_logs"]
    val_logs = payload["val_logs"]
    if len(val_logs) < 2 or len(step_logs) < 2:
        return out_dir / "dashboard_per_mb.png", out_dir / "dashboard_per_mb.svg"

    latest_val = val_logs[-1]
    steady_bps = payload.get("steady_bps", step_logs[-1]["bytes_per_second"])
    peak_gib = payload.get("peak_gib", 0.0)
    mb_now = step_logs[-1]["mb_seen"]
    wall_hr = step_logs[-1]["wall_s"] / 3600.0

    accum = int(payload.get("grad_accumulation_steps", 1))
    b_str = f"{payload['batch_size']}x{accum}x{payload['seq_len']}" if accum > 1 else f"{payload['batch_size']}x{payload['seq_len']}"
    n_layers_lbl = payload.get("n_layers_main", 6)
    loops_lbl = payload.get("num_loops", 4)
    c = DualCanvas(1560, 960)
    c.text(
        28,
        36,
        f"BitLoom-3S-{n_layers_lbl}L Base Training ({payload['params']/1e6:.1f}M, 3-Stage + CalRouter + OffsetFiLM + MoD R={loops_lbl}, B={b_str})",
        size=19,
        color="#f8fafc",
        bold=True,
    )
    d = latest_val["domains"]
    c.text(
        28,
        58,
        f"Progress: {mb_now:.1f} / {payload['mb_target']:.1f} MB ({wall_hr:.2f}h)   |   "
        f"Val BPB: {latest_val['overall_bpb']:.3f} (Text {d['text']['bpb']:.3f} / Math {d['math']['bpb']:.3f} / Code {d['code']['bpb']:.3f})   |   "
        f"Comp: {latest_val['overall_total_comp']:.1f}x   |   {steady_bps/1e3:.1f} KB/s, {peak_gib:.2f} GiB",
        size=12,
        color="#94a3b8",
    )

    pw, ph, gap = 492, 410, 18
    top_y, bot_y = 76, 76 + ph + gap
    xs = [24, 24 + pw + gap, 24 + 2 * (pw + gap)]

    stride = max(1, len(step_logs) // 400)
    s_mb = [r["mb_seen"] for r in step_logs[::stride]]
    v_mb = [r["mb_seen"] for r in val_logs[1:]]

    # Panel 1: Overall Train (EMA) & Disjoint Val BPB vs MB
    tr_ema = _ema([r["train_bpb"] for r in step_logs], 0.06)[::stride]
    _draw_panel(
        c,
        (xs[0], top_y, xs[0] + pw, top_y + ph),
        title="1. Train (EMA) & Disjoint Val BPB vs MB",
        xlabel="Corpus Processed (MB)",
        ylabel="Bits / Byte",
        series=[
            {"x": s_mb[2:] if len(s_mb) > 4 else s_mb, "y": tr_ema[2:] if len(tr_ema) > 4 else tr_ema, "color": "#60a5fa", "width": 1.8, "opacity": 0.75, "label": f"Train ({tr_ema[-1]:.3f})"},
            {"x": v_mb, "y": [r["overall_bpb"] for r in val_logs[1:]], "color": "#10b981", "width": 2.8, "markers": True, "label": f"Val ({latest_val['overall_bpb']:.3f})"},
        ],
    )

    # Panel 2: Per-Domain Disjoint Val BPB vs MB
    _draw_panel(
        c,
        (xs[1], top_y, xs[1] + pw, top_y + ph),
        title="2. Disjoint Val BPB by Domain (73.7 KB Val)",
        xlabel="Corpus Processed (MB)",
        ylabel="Val BPB",
        series=[
            {"x": v_mb, "y": [r["domains"]["text"]["bpb"] for r in val_logs[1:]], "color": "#38bdf8", "width": 2.6, "markers": True, "label": f"Text ({d['text']['bpb']:.3f})"},
            {"x": v_mb, "y": [r["domains"]["math"]["bpb"] for r in val_logs[1:]], "color": "#f59e0b", "width": 2.6, "markers": True, "label": f"Math ({d['math']['bpb']:.3f})"},
            {"x": v_mb, "y": [r["domains"]["code"]["bpb"] for r in val_logs[1:]], "color": "#a855f7", "width": 2.6, "markers": True, "label": f"Code ({d['code']['bpb']:.3f})"},
        ],
    )

    # Panel 3: Early (0-255) vs Late (512-1023) Long-Range Context BPB
    _draw_panel(
        c,
        (xs[2], top_y, xs[2] + pw, top_y + ph),
        title="3. Long-Range Context: Early (0-255) vs Late (512-1023)",
        xlabel="Corpus Processed (MB)",
        ylabel="Val BPB",
        series=[
            {"x": v_mb, "y": [r["early_bpb"] for r in val_logs[1:]], "color": "#94a3b8", "width": 2.0, "markers": True, "label": f"Early ({latest_val['early_bpb']:.3f})"},
            {"x": v_mb, "y": [r["late_bpb"] for r in val_logs[1:]], "color": "#10b981", "width": 2.6, "markers": True, "label": f"Late ({latest_val['late_bpb']:.3f}, gain {latest_val['context_gain_bpb']:+.3f})"},
        ],
    )

    # Panel 4: Cumulative 3-Stage Compression by Domain
    _draw_panel(
        c,
        (xs[0], bot_y, xs[0] + pw, bot_y + ph),
        title="4. 3-Stage Compression by Domain (Bytes / BitNet Chunk)",
        xlabel="Corpus Processed (MB)",
        ylabel="Bytes / Core Chunk",
        series=[
            {"x": v_mb, "y": [r["overall_total_comp"] for r in val_logs[1:]], "color": "#f8fafc", "width": 2.6, "markers": True, "label": f"Overall ({latest_val['overall_total_comp']:.1f}x)"},
            {"x": v_mb, "y": [r["domains"]["text"]["total_comp"] for r in val_logs[1:]], "color": "#38bdf8", "width": 1.8, "label": f"Text ({d['text']['total_comp']:.1f}x)"},
            {"x": v_mb, "y": [r["domains"]["math"]["total_comp"] for r in val_logs[1:]], "color": "#f59e0b", "width": 1.8, "label": f"Math ({d['math']['total_comp']:.1f}x)"},
            {"x": v_mb, "y": [r["domains"]["code"]["total_comp"] for r in val_logs[1:]], "color": "#a855f7", "width": 1.8, "label": f"Code ({d['code']['total_comp']:.1f}x)"},
        ],
        y_bounds=(6.0, 26.0),
        hlines=[(15.625, "#64748b", "target 15.6x")],
        y_fmt="{:.1f}x",
        legend_pos="tr",
    )

    # Panel 5: MoD-Loop Gate Mean, Overflow & Executed Depth
    _draw_panel(
        c,
        (xs[1], bot_y, xs[1] + pw, bot_y + ph),
        title="5. MoD-Loop Gate, Overflow & Avg Loops/Chunk",
        xlabel="Corpus Processed (MB)",
        ylabel="Fraction / Value",
        series=[
            {"x": s_mb, "y": _ema([r["loop_gate_mean"] for r in step_logs], 0.08)[::stride], "color": "#10b981", "width": 2.2, "label": f"Gate Mean ({step_logs[-1]['loop_gate_mean']:.2f})"},
            {"x": s_mb, "y": _ema([r["mod_overflow_fraction"] for r in step_logs], 0.08)[::stride], "color": "#f43f5e", "width": 1.8, "label": f"MoD Ovf ({step_logs[-1]['mod_overflow_fraction']*100:.1f}%)"},
            {"x": s_mb, "y": _ema([r["overflow_fraction"] for r in step_logs], 0.08)[::stride], "color": "#f59e0b", "width": 1.8, "label": f"Chunk Ovf ({step_logs[-1]['overflow_fraction']*100:.1f}%)"},
        ],
        y_bounds=(0.0, 1.0),
        hlines=[(0.5, "#64748b", "cap 0.50")],
    )

    # Panel 6: Sustained Throughput (KB/s) & Grad Norm
    kbps_ema = _ema([r["bytes_per_second"] / 1e3 for r in step_logs], 0.06)[::stride]
    _draw_panel(
        c,
        (xs[2], bot_y, xs[2] + pw, bot_y + ph),
        title="6. Sustained Training Throughput (KB/s)",
        xlabel="Corpus Processed (MB)",
        ylabel="KB / sec",
        series=[
            {"x": s_mb[1:] if len(s_mb) > 2 else s_mb, "y": kbps_ema[1:] if len(kbps_ema) > 2 else kbps_ema, "color": "#38bdf8", "width": 2.4, "label": f"Steady {steady_bps/1e3:.1f} KB/s ({peak_gib:.2f} GiB)"},
        ],
        y_bounds=(0.0, max(38.0, max(kbps_ema) * 1.25)),
        y_fmt="{:.1f}",
        legend_pos="br",
    )

    png_path = out_dir / "dashboard_per_mb.png"
    svg_path = out_dir / "dashboard_per_mb.svg"
    c.save(png_path, svg_path)
    return png_path, svg_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BitLoom-3S-6L (56.6M) base model on 262 MB corpus.")
    parser.add_argument("--corpus-dir", type=str, default="runs/corpora/bitloom_mix_v1")
    parser.add_argument("--out-dir", type=str, default="runs/bitloom_56m_base")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=None, help="Microbatch size (default: 16, auto-scaled to maintain 64 KB/step with --long-context)")
    parser.add_argument(
        "--grad-accumulation-steps",
        "--grad-accum",
        dest="grad_accumulation_steps",
        type=int,
        default=None,
        help="Microbatches accumulated per optimizer step (default: 4, auto-scaled with --long-context)",
    )
    parser.add_argument("--seq-len", type=int, default=None, help="Training sequence length (default: 16384 with --long-context, else 1024; supports up to 128K+)")
    parser.add_argument("--seq-len-start", type=int, default=None, help="Optional shorter seq_len during early warmup (e.g. 512 -> 1024)")
    parser.add_argument("--seq-len-warmup-ratio", type=float, default=0.0)
    parser.add_argument("--seq-len-schedule", type=int, nargs="+", default=None, help="Multi-stage context curriculum (e.g. 1024 4096 16384 32768) with constant-bytes microbatch scaling")
    parser.add_argument("--path-window-size", type=int, default=None, help="PaTH local window in core chunks before Infini flush (default: 128 with --long-context, else 256)")
    parser.add_argument(
        "--bitnet-checkpoint",
        type=str,
        default=None,
        choices=["none", "recurrent", "all", "attn", "moe", "mlp", "every2", "recurrent_attn", "recurrent_moe", "recurrent_every2"],
        help="Selective activation checkpointing scope for inner BitNet core",
    )
    parser.add_argument(
        "--checkpoint-stages",
        type=str,
        choices=["auto", "none", "stage0", "all"],
        default="auto",
        help="Outer H-Net stage checkpointing: auto (memory-budget based, off when RAM fits), none, stage0, or all",
    )
    parser.add_argument(
        "--infini-memory-expand",
        type=int,
        default=0,
        help="Widen Infini-attention key-feature dim Dm (0 = head_dim; e.g. 128 or 256 for 32K-128K+ capacity)",
    )
    parser.add_argument(
        "--infini-feature-map",
        type=str,
        choices=["elu", "favor"],
        default="elu",
        help="Infini-attention memory feature map (elu or favor)",
    )
    parser.add_argument("--infini-decay", action=argparse.BooleanOptionalAction, default=True, help="Enable multi-scale learned per-head Infini memory decay gamma_h across window flushes (default: True)")
    parser.add_argument("--attn-res-mode", type=str, choices=["kimi", "sandwich"], default="kimi", help="Core residual mode: kimi (Block AttnRes) or sandwich (standard residual)")
    parser.add_argument("--mamba-mimo-rank", type=int, default=2, help="Mamba-3 MIMO rank (default: 2=rank-2 MIMO; 1=SISO, 4=rank-4 MIMO)")
    parser.add_argument("--lr-schedule", type=str, choices=["wsd", "cosine"], default="wsd", help="Learning rate schedule: wsd (Warmup-Stable-Decay, default) or cosine")
    parser.add_argument("--wsd-decay-ratio", type=float, default=0.15, help="Fraction of post-warmup steps spent in WSD linear cooldown (default: 0.15)")
    parser.add_argument("--long-context", action="store_true", help="Long-context preset: seq_len=16384 (or explicit --seq-len up to 128K+), path_window=128, power-of-2 schedule, outer+inner ckpt, constant 64KB/step")
    parser.add_argument("--eval-passkey", action=argparse.BooleanOptionalAction, default=None, help="Run cross-window passkey NLL recall probe at eval points (auto-on when seq_len >= 2048)")
    parser.add_argument("--stage-capacity-factors", type=float, nargs="+", default=None, help="Optional per-stage capacity multipliers (default: (1.20, 1.02, 1.02))")
    parser.add_argument("--d-main", type=int, default=512, help="Power-of-2 main core width (auto-sizes stage_dims & n_heads_main)")
    parser.add_argument("--n-layers-main", type=int, default=6)
    parser.add_argument("--num-loops", type=int, default=4)
    parser.add_argument("--mod-loop-capacity", type=float, default=None, help="MoD-Loop capacity per extra loop (default: 0.5; 1.0 for --reasoning-sft)")
    parser.add_argument("--no-mod-loop", action="store_true", help="Use learned un-capped dense gating instead of MoD-Loop capacity packing")
    parser.add_argument("--mod-loop-threshold", type=float, default=0.5)
    parser.add_argument("--loop-skip-threshold", type=float, default=0.0)
    parser.add_argument("--mod-ratio-loss-weight", type=float, default=None)
    parser.add_argument("--loop-gate-coef", type=float, default=None)
    parser.add_argument("--reasoning-sft", action="store_true", help="Reasoning SFT preset: un-capped MoD-Loop (cap=1.0, mod_ratio_loss=0.0, loop_gate_coef=1e-3)")
    parser.add_argument("--ffn-subln", action="store_true", default=True)
    parser.add_argument("--no-ffn-subln", action="store_false", dest="ffn_subln")
    parser.add_argument("--per-tensor-weight-scale", action="store_true")
    parser.add_argument("--byte-ngram-embeddings", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--core-engram", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--mtp-depth", type=int, default=4, help="EAGLE-3 sequential joint MTP depth (default: 4; pass 0 to disable)")
    parser.add_argument("--mtp-loss-coef", type=float, default=0.3)
    parser.add_argument("--init-from", type=str, default=None, help="Optional checkpoint dir to warm-start weights into a fresh schedule")
    parser.add_argument("--distill-shard", type=str, default=None, help="Optional Byte-Trie KL teacher .npz shard")
    parser.add_argument("--distill-alpha", type=float, default=0.8, help="Soft Byte-Trie KL blend weight when --distill-shard is set")
    parser.add_argument("--distill-temperature", type=float, default=1.0)
    parser.add_argument("--mud-max-row-rms", type=float, default=0.5)
    parser.add_argument("--mud-master-dtype", choices=("float32", "float16", "bfloat16", "bf16_sr"), default="bf16_sr")
    parser.add_argument("--clion-master-dtype", choices=("float32", "bf16_sr"), default="bf16_sr")
    parser.add_argument("--clion-sparse-embeddings", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--clion-interval", type=int, default=1)
    parser.add_argument("--use-rfmoe", action="store_true")
    parser.add_argument("--rfmoe-num-experts", type=int, default=None, help="RFMoE experts (default: scale-matched via bitloom_rfmoe_config: 12 for <2048, 40 for >=2048)")
    parser.add_argument("--rfmoe-expert-dim", type=int, default=None, help="RFMoE expert width (default: scale-matched via bitloom_rfmoe_config)")
    parser.add_argument("--rfmoe-rank", type=int, default=None, help="RFMoE score/gate rank (default: scale-matched via bitloom_rfmoe_config)")
    parser.add_argument("--rfmoe-latent-dim", type=int, default=None, help="Latent-RFMoE bottleneck width (default: None for d_main<2048, d_main//4 for >=2048; pass 0 to disable)")
    parser.add_argument("--rfmoe-shared-expert-dim", type=int, default=None, help="Full-width SwiGLU shared expert width (default: 0 for d_main<2048, d_main//4 for >=2048)")
    parser.add_argument("--rfmoe-density-target", type=float, default=None, help="RFMoE density target (default: 0.25 for <2048, 0.20 for >=2048 Latent-RFMoE)")
    parser.add_argument("--rfmoe-bias-lr", type=float, default=0.05)
    parser.add_argument("--rfmoe-use-zipf-bias", action="store_true", default=True)
    parser.add_argument("--no-rfmoe-use-zipf-bias", action="store_false", dest="rfmoe_use_zipf_bias")
    parser.add_argument("--rfmoe-zipf-s", type=float, default=1.0)
    parser.add_argument("--rfmoe-uniform-alpha", type=float, default=0.1)
    parser.add_argument("--rfmoe-curriculum-ratio", type=float, default=0.05)
    parser.add_argument("--rfmoe-diversity-coef", type=float, default=0.01)
    parser.add_argument("--stop-after", type=int, default=None, help="Optional early stop step while keeping full --steps LR schedule")
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--fallback-lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-steps", type=int, default=125)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--mixer", choices=("mamba3", "transformer"), default="mamba3")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--replot-only", action="store_true")
    args = parser.parse_args()
    if args.seq_len is None:
        args.seq_len = 16384 if args.long_context else 1024
    if args.batch_size is None:
        args.batch_size = max(1, 16384 // args.seq_len) if args.long_context else 16
    if args.grad_accumulation_steps is None:
        args.grad_accumulation_steps = (
            max(1, 65536 // max(args.batch_size * args.seq_len, 1)) if args.long_context else 4
        )
    path_window_size = (
        int(args.path_window_size)
        if args.path_window_size is not None
        else (128 if args.long_context else 256)
    )
    ckpt_mode: bool | str = (
        False
        if args.bitnet_checkpoint in (None, "none")
        else args.bitnet_checkpoint
    )
    ckpt_stages = "none" if args.checkpoint_stages == "auto" else args.checkpoint_stages
    eval_passkey = bool(args.eval_passkey) if args.eval_passkey is not None else (args.seq_len >= 2048)
    seq_schedule = (
        build_seq_len_schedule(args.seq_len_schedule)
        if args.seq_len_schedule
        else (default_long_context_schedule(args.seq_len) if args.long_context and args.seq_len >= 2048 else None)
    )
    if args.grad_accumulation_steps < 1:
        raise ValueError(f"--grad-accumulation-steps must be >= 1, got {args.grad_accumulation_steps}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"
    samples_path = out_dir / "samples.txt"
    latest_dir = out_dir / "ckpt_latest"
    best_dir = out_dir / "ckpt_best"

    if args.replot_only and metrics_path.exists():
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        png, svg = render_dashboard(payload, out_dir)
        print(f"Replotted -> {png}, {svg}", flush=True)
        return

    manifest = json.loads((Path(args.corpus_dir) / "manifest.json").read_text(encoding="utf-8"))
    doc_sep = bytes.fromhex(str(manifest["doc_sep_hex"])) if manifest.get("doc_sep_hex") else None
    val_seqs_per_dom = (
        2 if args.seq_len >= 65536 else (4 if args.seq_len >= 16384 else (8 if args.seq_len >= 4096 else 24))
    )
    val_slices = _load_val_slices(
        manifest,
        seq_len=args.seq_len,
        seqs_per_domain=val_seqs_per_dom,
        doc_sep=doc_sep,
    )
    train_files = manifest["train_files"]

    mx.random.seed(args.seed)
    mx.reset_peak_memory()

    start_step = 0
    train_wall = 0.0
    best_val_bpb = float("inf")
    step_logs: list[dict] = []
    val_logs: list[dict] = []

    if args.no_mod_loop:
        mod_loop_cap = None
    elif args.mod_loop_capacity is not None:
        mod_loop_cap = float(args.mod_loop_capacity)
    else:
        mod_loop_cap = 1.0 if args.reasoning_sft else 0.5
    loop_skip_threshold = float(args.loop_skip_threshold)
    if args.reasoning_sft and mod_loop_cap is None and loop_skip_threshold <= 0.0:
        loop_skip_threshold = 1e-4
    mod_ratio_loss_weight = (
        float(args.mod_ratio_loss_weight)
        if args.mod_ratio_loss_weight is not None
        else (0.0 if args.reasoning_sft else 0.03)
    )
    loop_gate_coef = (
        float(args.loop_gate_coef)
        if args.loop_gate_coef is not None
        else (1e-3 if args.reasoning_sft else 0.0)
    )

    if args.resume and (latest_dir / "model.safetensors").exists():
        print(f"[resume] Loading checkpoint from {latest_dir} ...", flush=True)
        model = load_hnet_model(latest_dir, dtype=mx.bfloat16)
        model.set_checkpoint_stages(ckpt_stages)
        cfg = model.config
    else:
        cfg_overrides = {}
        if args.byte_ngram_embeddings is not None:
            cfg_overrides["byte_ngram_embeddings"] = bool(args.byte_ngram_embeddings)
        if args.core_engram is not None:
            cfg_overrides["core_engram"] = bool(args.core_engram)
        cfg_overrides["mtp_depth"] = int(args.mtp_depth)
        if args.stage_capacity_factors is not None:
            cfg_overrides["stage_capacity_factors"] = tuple(args.stage_capacity_factors)
        cfg = bitloom_config(
            num_stages=3,
            d_main=args.d_main,
            mixer=args.mixer,
            mamba_mimo_rank=int(args.mamba_mimo_rank),
            n_layers_main=args.n_layers_main,
            per_tensor_weight_scale=args.per_tensor_weight_scale,
            **cfg_overrides,
        )
        main_kwargs = dict(
            num_loops=args.num_loops,
            block_size=1,
            path_window_size=path_window_size,
            infini_memory_expand=int(args.infini_memory_expand),
            infini_feature_map=str(args.infini_feature_map),
            infini_decay=bool(args.infini_decay),
            attn_res_mode=str(args.attn_res_mode),
            ffn_subln=args.ffn_subln,
            per_tensor_weight_scale=args.per_tensor_weight_scale,
            use_rfmoe=args.use_rfmoe,
        )
        rf_defaults = bitloom_rfmoe_config(args.d_main)
        rfmoe_density_target = (
            float(args.rfmoe_density_target)
            if args.rfmoe_density_target is not None
            else float(rf_defaults["rfmoe_density_target"])
        )
        if args.use_rfmoe:
            lat_dim = (
                (int(args.rfmoe_latent_dim) or None)
                if args.rfmoe_latent_dim is not None
                else rf_defaults["rfmoe_latent_dim"]
            )
            main_kwargs.update(
                rfmoe_num_experts=(
                    int(args.rfmoe_num_experts)
                    if args.rfmoe_num_experts is not None
                    else int(rf_defaults["rfmoe_num_experts"])
                ),
                rfmoe_expert_dim=(
                    int(args.rfmoe_expert_dim)
                    if args.rfmoe_expert_dim is not None
                    else int(rf_defaults["rfmoe_expert_dim"])
                ),
                rfmoe_rank=(
                    int(args.rfmoe_rank)
                    if args.rfmoe_rank is not None
                    else int(rf_defaults["rfmoe_rank"])
                ),
                rfmoe_latent_dim=lat_dim,
                rfmoe_shared_expert_dim=(
                    int(args.rfmoe_shared_expert_dim)
                    if args.rfmoe_shared_expert_dim is not None
                    else int(rf_defaults["rfmoe_shared_expert_dim"])
                ),
                rfmoe_theta=0.01,
                rfmoe_backend="metal",
                rfmoe_norm_scores=True,
            )
        main_cfg = main_config_for(cfg, **main_kwargs)
        model = build_bitloom(
            cfg,
            main_cfg,
            checkpoint_activations=ckpt_mode,
            checkpoint_stages=ckpt_stages,
            span_conditioning=True,
            adaptive_looping=True,
            loop_skip_threshold=loop_skip_threshold,
            identity_path_gate=True,
            hard_concrete_gate=True,
            mod_loop_capacity=mod_loop_cap,
            mod_loop_threshold=float(args.mod_loop_threshold),
            hidden_loop_gate=True,
        )
        if args.init_from is not None:
            loaded_keys, newly_init = load_hnet_weights_into(model, args.init_from, dtype=mx.bfloat16)
            print(
                f"[init-from] Warm-started {len(loaded_keys)} tensors from {args.init_from} "
                f"({len(newly_init)} newly initialized: {newly_init[:6]})",
                flush=True,
            )
        else:
            model.set_dtype(mx.bfloat16)
            mx.eval(model.parameters())

    n_params = _count_params(model)
    auto_stage, auto_core, est_gib, budget_gib = auto_checkpoint_policy(
        cfg,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        num_params=n_params,
        num_loops=args.num_loops,
        mod_loop_capacity=mod_loop_cap,
    )
    eff_stage_ckpt = auto_stage if args.checkpoint_stages == "auto" else args.checkpoint_stages
    eff_core_ckpt: bool | str = (
        auto_core
        if args.bitnet_checkpoint is None
        else (False if args.bitnet_checkpoint == "none" else args.bitnet_checkpoint)
    )
    model.set_checkpoint_stages(eff_stage_ckpt)
    model.inner_main_network.checkpoint_activations = eff_core_ckpt
    if args.distill_shard:
        from hnet.distill import DistillByteCorpus

        corpus = DistillByteCorpus(args.distill_shard, seq_len=args.seq_len, offset=cfg.offset)
        distill_alpha = float(args.distill_alpha)
    else:
        corpus = ByteCorpus(train_files, seq_len=args.seq_len, offset=cfg.offset, doc_sep=doc_sep)
        distill_alpha = 0.0
    train_cfg = HNetTrainingConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accumulation_steps=args.grad_accumulation_steps,
        distill_alpha=distill_alpha,
        distill_temperature=float(args.distill_temperature),
        seq_len_start=args.seq_len_start,
        seq_len_warmup_steps=int(round(args.steps * float(args.seq_len_warmup_ratio))),
        seq_len_schedule=seq_schedule,
        learning_rate=args.lr,
        fallback_learning_rate=args.fallback_lr,
        lr_schedule=args.lr_schedule,
        wsd_decay_ratio=float(args.wsd_decay_ratio),
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        grad_clip=1.0,
        mud_eight_bit=True,
        mud_master_dtype=args.mud_master_dtype,
        clion_master_dtype=args.clion_master_dtype,
        clion_sparse_embeddings=args.clion_sparse_embeddings,
        clion_interval=args.clion_interval,
        mud_momentum_start=0.85,
        mud_momentum_warmup=min(300, max(1, args.steps // 10)),
        mud_max_row_rms=args.mud_max_row_rms,
        compile_step=True,
        log_every=args.log_every,
        seed=args.seed,
        mod_ratio_loss_weight=mod_ratio_loss_weight,
        loop_gate_coef=loop_gate_coef,
        mtp_loss_coef=args.mtp_loss_coef,
        rfmoe_density_target=(
            float(args.rfmoe_density_target)
            if args.rfmoe_density_target is not None
            else float(bitloom_rfmoe_config(cfg.main_dim)["rfmoe_density_target"])
        ),
        rfmoe_bias_controller=True,
        rfmoe_bias_lr=args.rfmoe_bias_lr,
        rfmoe_use_zipf_bias=args.rfmoe_use_zipf_bias,
        rfmoe_zipf_s=args.rfmoe_zipf_s,
        rfmoe_uniform_alpha=args.rfmoe_uniform_alpha,
        rfmoe_curriculum_ratio=args.rfmoe_curriculum_ratio,
        rfmoe_diversity_coef=args.rfmoe_diversity_coef,
    )
    trainer = MLXHNetTrainer(model, corpus, train_cfg)

    bytes_per_step = args.batch_size * args.seq_len * args.grad_accumulation_steps
    mb_target = args.steps * bytes_per_step / 1e6

    if args.resume and (latest_dir / "trainer_state.json").exists():
        _load_optimizer_state(trainer, latest_dir / "optimizer_state.safetensors")
        st = json.loads((latest_dir / "trainer_state.json").read_text(encoding="utf-8"))
        start_step = int(st["step"])
        train_wall = float(st["train_wall_s"])
        best_val_bpb = float(st["best_val_bpb"])
        if "rng_state" in st:
            trainer._rng.bit_generator.state = st["rng_state"]
        if metrics_path.exists():
            prev = json.loads(metrics_path.read_text(encoding="utf-8"))
            step_logs = prev.get("step_logs", [])
            val_logs = prev.get("val_logs", [])
        print(
            f"[resume] Resumed at step {start_step}/{args.steps} "
            f"({start_step * bytes_per_step / 1e6:.2f} MB, wall={train_wall/3600:.2f}h, best_val={best_val_bpb:.3f})",
            flush=True,
        )

    print(
        f"=== BitLoom-3S-{args.n_layers_main}L Base Training ===\n"
        f"params={n_params/1e6:.2f}M | stages={cfg.stage_dims} | ratios={cfg.target_ratios} | "
        f"B={args.batch_size}x{args.grad_accumulation_steps}x{args.seq_len} ({bytes_per_step} B/step) | "
        f"ckpt=stages:{eff_stage_ckpt}/core:{eff_core_ckpt or 'none'} (est {est_gib:.1f}/{budget_gib:.1f} GiB) | "
        f"steps={args.steps} ({mb_target:.2f} MB) | "
        f"lr={args.lr} fallback_lr={args.fallback_lr} warmup={args.warmup_steps}",
        flush=True,
    )

    sample_prompts = {
        "text": "The history of artificial intelligence began in the mid-twentieth century, when ",
        "math": "Problem: Find the sum of all positive integers n such that n^2 + 3n + 2 is divisible by ",
        "code": "def binary_search(arr: list[int], target: int) -> int:\n    ",
    }

    def _save_all(step_done: int, is_best: bool = False) -> None:
        steady_list = [r["bytes_per_second"] for r in step_logs[min(30, max(len(step_logs) - 1, 0)) :]]
        steady_bps = float(np.median(steady_list)) if steady_list else 0.0
        peak_gib = mx.get_peak_memory() / (1024**3)
        payload = {
            "params": n_params,
            "stage_dims": list(cfg.stage_dims),
            "target_ratios": list(cfg.target_ratios),
            "n_layers_main": args.n_layers_main,
            "num_loops": args.num_loops,
            "steps_target": args.steps,
            "step_done": step_done,
            "batch_size": args.batch_size,
            "grad_accumulation_steps": args.grad_accumulation_steps,
            "seq_len": args.seq_len,
            "mb_target": mb_target,
            "steady_bps": steady_bps,
            "peak_gib": peak_gib,
            "best_val_bpb": best_val_bpb,
            "step_logs": step_logs,
            "val_logs": val_logs,
        }
        metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        render_dashboard(payload, out_dir)

        trainer.save(latest_dir)
        _save_optimizer_state(trainer, latest_dir / "optimizer_state.safetensors")
        (latest_dir / "trainer_state.json").write_text(
            json.dumps(
                {
                    "step": step_done,
                    "train_wall_s": train_wall,
                    "best_val_bpb": best_val_bpb,
                    "rng_state": trainer._rng.bit_generator.state,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        if is_best:
            trainer.save(best_dir)

    if start_step == 0:
        val0 = evaluate_domains_detailed(model, val_slices)
        val_logs.append({"step": 0, "mb_seen": 0.0, "wall_s": 0.0, **val0})
        print(f"[step     0/{args.steps}] (  0.00 MB) | val={val0['overall_bpb']:.3f} | comp={val0['overall_total_comp']:.2f}x", flush=True)

    end_step = args.steps if args.stop_after is None else min(args.steps, int(args.stop_after))
    eval_points = set(range(args.eval_every, end_step + 1, args.eval_every))
    for early_s in (250, 500):
        if early_s < end_step:
            eval_points.add(early_s)
    eval_points.add(end_step)

    bytes_seen_total = (
        int(round(step_logs[-1]["mb_seen"] * 1e6))
        if step_logs
        else start_step * bytes_per_step
    )
    for s in range(start_step, end_step):
        t0 = time.perf_counter()
        row = trainer.step(s)
        dt = time.perf_counter() - t0
        train_wall += dt
        step_num = s + 1
        step_bytes = int(round(row["step_bytes"]))
        bytes_seen_total += step_bytes
        mb_seen = bytes_seen_total / 1e6
        bps = step_bytes / max(dt, 1e-9)

        entry = {
            "step": step_num,
            "mb_seen": mb_seen,
            "wall_s": train_wall,
            "active_seq_len": int(round(row["active_seq_len"])),
            "infini_gate_mean": row["infini_gate_mean"],
            "train_ce": row["ce_loss"],
            "train_bpb": row["ce_loss"] / math.log(2.0),
            "ratio_loss": row["ratio_loss"],
            "compression_ratio": row["compression_ratio"],
            "overflow_fraction": row["overflow_fraction"],
            "loop_gate_mean": row["loop_gate_mean"],
            "mod_ratio_loss": row["mod_ratio_loss"],
            "mod_overflow_fraction": row["mod_overflow_fraction"],
            "grad_norm": row["grad_norm"],
            "lr": row["lr"],
            "rfmoe_density": row["rfmoe_density"],
            "rfmoe_locality": row["rfmoe_locality"],
            "rfmoe_diversity": row["rfmoe_diversity"],
            "bytes_per_second": bps,
        }
        step_logs.append(entry)

        if step_num % args.log_every == 0 or step_num == 1:
            eta_h = ((args.steps - step_num) * (train_wall / max(step_num, 1))) / 3600.0
            rf_s = (
                f" rf_d={entry['rfmoe_density']:.3f} loc={entry['rfmoe_locality']:.3f}"
                if trainer._use_rfmoe
                else ""
            )
            lc_s = (
                f" L={entry['active_seq_len']} inf_g={entry['infini_gate_mean']:.3f}"
                if (args.seq_len >= 2048 or seq_schedule is not None)
                else ""
            )
            print(
                f"[step {step_num:5d}/{args.steps}] ({mb_seen:6.2f} MB, {train_wall/60:5.1f}m, ETA {eta_h:4.2f}h) | "
                f"tr_bpb={entry['train_bpb']:.3f} comp={entry['compression_ratio']:.1f}x "
                f"gate={entry['loop_gate_mean']:.2f} ovf={entry['overflow_fraction']*100:.1f}%/{entry['mod_overflow_fraction']*100:.1f}% "
                f"gn={entry['grad_norm']:.2f} lr={entry['lr']:.1e}{lc_s}{rf_s} | {bps/1e3:.1f} KB/s",
                flush=True,
            )

        if step_num in eval_points:
            v = evaluate_domains_detailed(model, val_slices)
            if eval_passkey:
                v["passkey"] = evaluate_passkey_recall(model, val_slices, seq_len=args.seq_len)
            rf_eval_str = ""
            if trainer._use_rfmoe:
                profs = []
                for blk in model.inner_main_network.backbone.blocks:
                    if blk.moe is not None:
                        ema = np.asarray(blk.moe.usage_ema.astype(mx.float32))
                        profs.append(np.sort(ema / max(float(np.sum(ema)), 1e-8))[::-1])
                mean_p = np.mean(np.stack(profs, axis=0), axis=0)
                v["rfmoe_top2_mass"] = float(np.sum(mean_p[:2]))
                v["rfmoe_top4_mass"] = float(np.sum(mean_p[:4]))
                v["rfmoe_sorted_ema"] = [float(x) for x in mean_p]
                rf_eval_str = (
                    f" | rf_d={row['rfmoe_density']:.3f} "
                    f"top2={v['rfmoe_top2_mass']*100:.1f}% top4={v['rfmoe_top4_mass']*100:.1f}%"
                )
            val_logs.append({"step": step_num, "mb_seen": mb_seen, "wall_s": train_wall, **v})
            d = v["domains"]
            sc = "x".join(f"{c:.2f}" for c in v["overall_stage_comps"])
            is_best = v["overall_bpb"] < best_val_bpb
            if is_best:
                best_val_bpb = v["overall_bpb"]
            max_w = max(
                float(mx.max(mx.abs(val.astype(mx.float32))).item())
                for _, val in tree_flatten(model.trainable_parameters())
                if val.size > 0
            )
            pk_str = (
                f" | passkey({v['passkey']['seq_len']})={v['passkey']['recall_gain_bpb']:+.3f}"
                if "passkey" in v
                else ""
            )
            print(
                f"  >>> EVAL step {step_num:5d} ({mb_seen:6.2f} MB) | "
                f"VAL={v['overall_bpb']:.3f}{'*' if is_best else ' '} "
                f"(T={d['text']['bpb']:.3f} M={d['math']['bpb']:.3f} C={d['code']['bpb']:.3f}) | "
                f"early={v['early_bpb']:.3f} late={v['late_bpb']:.3f} (gain={v['context_gain_bpb']:+.3f}) | "
                f"comp={v['overall_total_comp']:.2f}x ({sc}) | max_w={max_w:.2f}{rf_eval_str}{pk_str}",
                flush=True,
            )

            # Log qualitative sampled completions
            with samples_path.open("a", encoding="utf-8") as fh:
                fh.write(f"\n=== step {step_num} ({mb_seen:.2f} MB) | val_bpb={v['overall_bpb']:.3f} ===\n")
                for dom, p_txt in sample_prompts.items():
                    gen_txt = _sample_completion(model, p_txt, max_new_bytes=160, seed=step_num)
                    fh.write(f"[{dom}] {p_txt}{gen_txt}\n")
            _save_all(step_num, is_best=is_best)

    # Final streaming decode benchmark
    stream_stats = _bench_real_streaming(model, val_slices, steps=256)
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    payload["streaming"] = stream_stats
    metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n=== TRAINING COMPLETE ===\n"
        f"Best Val BPB: {best_val_bpb:.3f} | Final Val BPB: {val_logs[-1]['overall_bpb']:.3f} | "
        f"Wall: {train_wall/3600:.2f}h | Steady: {payload['steady_bps']/1e3:.1f} KB/s | "
        f"Peak: {payload['peak_gib']:.2f} GiB\n"
        f"Real-byte compiled streaming decode: {stream_stats['mean_bytes_per_sec']:.1f} B/s "
        f"(T={stream_stats['by_domain']['text']['bytes_per_sec']:.0f}, "
        f"M={stream_stats['by_domain']['math']['bytes_per_sec']:.0f}, "
        f"C={stream_stats['by_domain']['code']['bytes_per_sec']:.0f})\n"
        f"Checkpoints: {best_dir} (best), {latest_dir} (latest)\n"
        f"Dashboard:   {out_dir / 'dashboard_per_mb.png'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
