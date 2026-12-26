"""Phase 3 Base-Model Evaluation for BitLoom-RFMoE-Engram-MTP3.

Evaluates a trained checkpoint (default: ``runs/bitloom_rfmoe_engram_2gb/ckpt_best``) across:
1. Inference decode modes: compiled streaming (unpacked vs packed) and MTP-3 speculative
   decode (exact greedy parity, acceptance rate, B/s speedup).
2. RFMoE threshold ``theta`` sweep: quality (Val BPB) vs active expert density & decode B/s.
3. Eval-time loop depth override (``num_loops = 1..4``): quality vs speed curve.
4. Long-context scaling (up to 16,384 bytes = 16x training length): position-bucket Val BPB
   and needle-in-a-haystack passkey NLL retrieval delta at 1K/2K/4K/8K/16K bytes.
5. Per-domain RFMoE expert specialization & hot-set locality (Text vs Math vs Code).

Saves ``phase3_eval.json`` and a 4-panel vector SVG + PNG dashboard under the run directory.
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
import numpy as np

from benchmarks.long_horizon_2v3 import evaluate_domains_detailed
from benchmarks.train_multidomain_curve import DualCanvas, _draw_panel, _load_val_slices
from hnet.mlx_generate import generate
from hnet.mlx_train import load_hnet_model


def _set_rfmoe_theta(model, theta: float) -> None:
    for blk in model.inner_main_network.backbone.blocks:
        if blk.moe is not None:
            blk.moe.theta = float(theta)


def _eval_with_rfmoe_stats(model, val_slices: dict[str, list[mx.array]]) -> tuple[dict, dict]:
    """Evaluate Val BPB + exact per-domain RFMoE firing rates and mean density."""
    moes = [blk.moe for blk in model.inner_main_network.backbone.blocks if blk.moe is not None]
    prev_modes = [m.training for m in moes]
    try:
        model.eval()
        for m in moes:
            m.train()  # enables update_stats() only; does NOT touch usage_ema

        domain_fire: dict[str, np.ndarray] = {}
        domain_usage: dict[str, np.ndarray] = {}
        domain_density: dict[str, float] = {}
        domain_bpb: dict[str, float] = {}

        for dom, batches in val_slices.items():
            ce_sum = 0.0
            n_tok = 0
            fire_acc = np.zeros((len(moes), len(moes[0].experts)), dtype=np.float64)
            usage_acc = np.zeros((len(moes), len(moes[0].experts)), dtype=np.float64)
            dens_acc = 0.0
            for xb in batches:
                out = model(xb, use_static_capacity=False)
                logits = out.logits[:, :-1].astype(mx.float32)
                targets = xb[:, 1:]
                ce = float(mx.sum(nn.losses.cross_entropy(logits, targets, reduction="none")).item())
                ce_sum += ce
                n_tok += int(targets.size)
                mx.eval(*[m.last_fire_rate for m in moes], *[m.last_usage for m in moes], *[m.last_density for m in moes])
                for li, m in enumerate(moes):
                    fire_acc[li] += np.asarray(m.last_fire_rate.astype(mx.float32), dtype=np.float64)
                    usage_acc[li] += np.asarray(m.last_usage.astype(mx.float32), dtype=np.float64)
                dens_acc += float(np.mean([float(m.last_density.item()) for m in moes]))
            nb = max(len(batches), 1)
            domain_bpb[dom] = (ce_sum / max(n_tok, 1)) / math.log(2.0)
            domain_fire[dom] = fire_acc / nb
            domain_usage[dom] = usage_acc / nb
            domain_density[dom] = dens_acc / nb

        overall_bpb = float(np.mean(list(domain_bpb.values())))
        overall_dens = float(np.mean(list(domain_density.values())))
        return (
            {
                "overall_bpb": overall_bpb,
                "domains": domain_bpb,
                "mean_density": overall_dens,
                "domain_density": domain_density,
            },
            {"fire": domain_fire, "usage": domain_usage},
        )
    finally:
        for m, pm in zip(moes, prev_modes):
            m.train(pm)


def _bench_generate_modes(model, val_slices: dict[str, list[mx.array]], *, max_new: int = 256) -> dict:
    """Benchmark compiled streaming decode across packed/unpacked and vanilla/MTP-speculative."""
    model.eval()
    prompts = {dom: val_slices[dom][0][0:1, :128] for dom in ("text", "math", "code")}
    modes = [
        ("compiled_fp_vanilla", False, False),
        ("compiled_packed_vanilla", True, False),
        ("compiled_fp_mtp3_spec", False, True),
        ("compiled_packed_mtp3_spec", True, True),
    ]
    results: dict[str, dict] = {}
    ref_tokens: dict[str, list[int]] = {}

    for name, packed, spec in modes:
        # Warmup compile & weight pin on text prompt
        generate(
            model,
            prompts["text"][:, :64],
            max_new_bytes=24,
            eos_id=-1,
            pin_weights=True,
            packed_outer=packed,
            compile_decode=True,
            speculative=spec,
        )
        by_dom: dict[str, dict] = {}
        exact_matches = 0
        for dom, prompt in prompts.items():
            t0 = time.perf_counter()
            toks, stats = generate(
                model,
                prompt,
                max_new_bytes=max_new,
                eos_id=-1,
                pin_weights=True,
                packed_outer=packed,
                compile_decode=True,
                speculative=spec,
            )
            mx.eval(toks)
            dt = time.perf_counter() - t0
            tok_list = toks[0].tolist()
            if name == "compiled_fp_vanilla":
                ref_tokens[dom] = tok_list
                matched = True
            else:
                matched = tok_list == ref_tokens[dom]
            if matched:
                exact_matches += 1
            tot_l = stats.executed_loops + stats.skipped_loops
            by_dom[dom] = {
                "bytes_per_sec": stats.bytes_generated / max(dt, 1e-9),
                "bytes_generated": stats.bytes_generated,
                "elapsed_s": dt,
                "main_steps": stats.main_steps,
                "bytes_per_main_step": stats.bytes_per_main_step,
                "loop_skip_frac": (stats.skipped_loops / tot_l) if tot_l > 0 else 0.0,
                "verify_passes": stats.verify_passes,
                "accepted_drafts": stats.accepted_drafts,
                "rejected_drafts": stats.rejected_drafts,
                "acceptance_rate": stats.acceptance_rate,
                "bytes_per_verify": (stats.bytes_generated / stats.verify_passes) if stats.verify_passes > 0 else 0.0,
                "exact_greedy_match": matched,
            }
        mean_bps = float(np.mean([r["bytes_per_sec"] for r in by_dom.values()]))
        mean_acc = float(np.mean([r["acceptance_rate"] for r in by_dom.values()]))
        mean_bpv = float(np.mean([r["bytes_per_verify"] for r in by_dom.values()]))
        results[name] = {
            "packed_outer": packed,
            "speculative": spec,
            "mean_bytes_per_sec": mean_bps,
            "mean_acceptance_rate": mean_acc,
            "mean_bytes_per_verify": mean_bpv,
            "exact_matches": f"{exact_matches}/3",
            "by_domain": by_dom,
        }
        print(
            f"[decode] {name:<26} | {mean_bps:6.1f} B/s | acc={mean_acc*100:4.1f}% | "
            f"B/verify={mean_bpv:4.2f} | match={exact_matches}/3",
            flush=True,
        )
    return results


def _bench_streaming_speed(model, val_slices: dict[str, list[mx.array]], *, steps: int = 192, packed: bool = False) -> float:
    model.eval()
    model.pin_inference_weights(prefer_packed=packed)
    model.enable_compiled_decode()
    try:
        warm = val_slices["text"][0][0:1, :144]
        _, cache = model.prefill(warm[:, :128])
        for t in range(128, 140):
            logits, cache = model.step(warm[:, t : t + 1], cache)
            mx.eval(logits)
        speeds = []
        for dom in ("text", "math", "code"):
            seq = val_slices[dom][0][0:1, : 128 + steps]
            _, cache = model.prefill(seq[:, :128])
            mx.eval(cache.ema_state)
            t0 = time.perf_counter()
            for t in range(128, 128 + steps):
                logits, cache = model.step(seq[:, t : t + 1], cache)
                mx.eval(logits)
            dt = time.perf_counter() - t0
            speeds.append(steps / max(dt, 1e-9))
        return float(np.mean(speeds))
    finally:
        model.disable_compiled_decode()
        model.clear_pinned_inference_weights()


def _bench_theta_sweep(model, val_slices: dict[str, list[mx.array]], thetas: list[float]) -> list[dict]:
    rows: list[dict] = []
    n_exp = len(model.inner_main_network.backbone.blocks[0].moe.experts)
    orig_theta = float(model.inner_main_network.backbone.blocks[0].moe.theta)
    try:
        for th in thetas:
            _set_rfmoe_theta(model, th)
            ev, _ = _eval_with_rfmoe_stats(model, val_slices)
            bps = _bench_streaming_speed(model, val_slices, steps=160, packed=False)
            row = {
                "theta": th,
                "overall_bpb": ev["overall_bpb"],
                "text_bpb": ev["domains"]["text"],
                "math_bpb": ev["domains"]["math"],
                "code_bpb": ev["domains"]["code"],
                "density": ev["mean_density"],
                "active_experts": ev["mean_density"] * n_exp,
                "stream_bps": bps,
            }
            rows.append(row)
            print(
                f"[theta={th:4.2f}] VAL={row['overall_bpb']:.3f} "
                f"(T={row['text_bpb']:.3f} M={row['math_bpb']:.3f} C={row['code_bpb']:.3f}) | "
                f"d={row['density']:.3f} ({row['active_experts']:.2f}/{n_exp} exp) | {bps:5.1f} B/s",
                flush=True,
            )
    finally:
        _set_rfmoe_theta(model, orig_theta)
    return rows


def _bench_loop_sweep(model, val_slices: dict[str, list[mx.array]]) -> list[dict]:
    inner = model.inner_main_network
    orig_loops = int(inner.main_config.num_loops)
    rows: list[dict] = []
    try:
        for r in (1, 2, 3, 4):
            object.__setattr__(inner.main_config, "num_loops", r)
            model.eval()
            dom_bpb: dict[str, float] = {}
            for dom, batches in val_slices.items():
                ce_sum = 0.0
                n_tok = 0
                for xb in batches:
                    out = model(xb, use_static_capacity=False, num_loops=r)
                    ce = float(
                        mx.sum(nn.losses.cross_entropy(out.logits[:, :-1].astype(mx.float32), xb[:, 1:], reduction="none")).item()
                    )
                    ce_sum += ce
                    n_tok += int(xb[:, 1:].size)
                dom_bpb[dom] = (ce_sum / max(n_tok, 1)) / math.log(2.0)
            bps = _bench_streaming_speed(model, val_slices, steps=160, packed=False)
            row = {
                "num_loops": r,
                "overall_bpb": float(np.mean(list(dom_bpb.values()))),
                "text_bpb": dom_bpb["text"],
                "math_bpb": dom_bpb["math"],
                "code_bpb": dom_bpb["code"],
                "stream_bps": bps,
            }
            rows.append(row)
            print(
                f"[loops={r}] VAL={row['overall_bpb']:.3f} "
                f"(T={row['text_bpb']:.3f} M={row['math_bpb']:.3f} C={row['code_bpb']:.3f}) | {bps:5.1f} B/s",
                flush=True,
            )
    finally:
        object.__setattr__(inner.main_config, "num_loops", orig_loops)
    return rows


def _bench_long_context(model, manifest: dict) -> dict:
    """Evaluate 16K-byte position-bucket BPB and 1K..16K passkey retrieval NLL drop."""
    model.eval()
    offset = model.config.offset
    buckets = [(0, 512), (512, 1024), (1024, 2048), (2048, 4096), (4096, 8192), (8192, 16384)]
    max_len = 16384

    # 1. Position-bucket BPB across 6 contiguous 16K-byte val slices per domain
    val_by_dom: dict[str, list[Path]] = {"text": [], "math": [], "code": []}
    for src in manifest["sources"]:
        val_by_dom[src["domain"]].append(Path(src["val_path"]))

    bucket_sums = {b: 0.0 for b in buckets}
    bucket_cnts = {b: 0 for b in buckets}
    dom_bucket_bpb: dict[str, dict[str, float]] = {}

    for dom, paths in val_by_dom.items():
        raw = b"".join(p.read_bytes() for p in paths)
        n_slices = min(6, len(raw) // max_len)
        d_sums = {b: 0.0 for b in buckets}
        d_cnts = {b: 0 for b in buckets}
        for i in range(n_slices):
            chunk = raw[i * max_len : (i + 1) * max_len]
            arr = mx.array([[offset + b for b in chunk]], dtype=mx.int32)
            out = model(arr, use_static_capacity=False)
            nll = nn.losses.cross_entropy(out.logits[:, :-1].astype(mx.float32), arr[:, 1:], reduction="none")[0]
            mx.eval(nll)
            nll_np = np.asarray(nll, dtype=np.float64)
            for s, e in buckets:
                seg = nll_np[s : min(e, len(nll_np))]
                d_sums[(s, e)] += float(np.sum(seg))
                d_cnts[(s, e)] += int(seg.size)
                bucket_sums[(s, e)] += float(np.sum(seg))
                bucket_cnts[(s, e)] += int(seg.size)
        dom_bucket_bpb[dom] = {
            f"{s}-{e}": (d_sums[(s, e)] / max(d_cnts[(s, e)], 1)) / math.log(2.0) for s, e in buckets
        }

    overall_buckets = {
        f"{s}-{e}": (bucket_sums[(s, e)] / max(bucket_cnts[(s, e)], 1)) / math.log(2.0) for s, e in buckets
    }
    print("[long-ctx 16K buckets]", {k: round(v, 3) for k, v in overall_buckets.items()}, flush=True)

    # 2. Passkey / Needle-in-a-Haystack NLL drop at 1K, 2K, 4K, 8K, 16K bytes
    text_raw = val_by_dom["text"][0].read_bytes()
    passkeys = ["749281", "385014", "916427", "502839", "624175", "837902"]
    passkey_rows: list[dict] = []
    for ctx_len in (1024, 2048, 4096, 8192, 16384):
        nll_present = []
        nll_absent = []
        exact_hits = 0
        for trial, code in enumerate(passkeys):
            needle = f"\nNote: the secret verification code is {code}.\n".encode("utf-8")
            query = b"\nRepeat the secret verification code: "
            answer = code.encode("utf-8")
            hay_need = ctx_len - len(needle) - len(query) - len(answer) - 128
            base_off = (trial + 1) * 20000
            prefix = text_raw[base_off : base_off + 128]
            hay = text_raw[base_off + 128 : base_off + 128 + hay_need]
            seq_with = prefix + needle + hay + query + answer
            seq_without = prefix + text_raw[base_off + 200000 : base_off + 200000 + len(needle)] + hay + query + answer
            ans_len = len(answer)
            for seq_bytes, dst in ((seq_with, nll_present), (seq_without, nll_absent)):
                arr = mx.array([[offset + b for b in seq_bytes]], dtype=mx.int32)
                out = model(arr, use_static_capacity=False)
                # Positions predicting the answer bytes
                logits_ans = out.logits[:, -(ans_len + 1) : -1].astype(mx.float32)
                tgt_ans = arr[:, -ans_len:]
                bpb_ans = float(mx.mean(nn.losses.cross_entropy(logits_ans, tgt_ans, reduction="none")).item()) / math.log(2.0)
                dst.append(bpb_ans)
                if dst is nll_present:
                    pred = mx.argmax(logits_ans, axis=-1)[0].tolist()
                    if pred == tgt_ans[0].tolist():
                        exact_hits += 1
        row = {
            "ctx_bytes": ctx_len,
            "bpb_with_needle": float(np.mean(nll_present)),
            "bpb_without_needle": float(np.mean(nll_absent)),
            "retrieval_gain_bpb": float(np.mean(nll_absent) - np.mean(nll_present)),
            "exact_6digit_hits": f"{exact_hits}/{len(passkeys)}",
        }
        passkey_rows.append(row)
        print(
            f"[passkey {ctx_len:5d}B] with={row['bpb_with_needle']:.3f} vs without={row['bpb_without_needle']:.3f} "
            f"(gain={row['retrieval_gain_bpb']:+.3f} bpb, exact={row['exact_6digit_hits']})",
            flush=True,
        )

    return {
        "overall_16k_buckets_bpb": overall_buckets,
        "domain_16k_buckets_bpb": dom_bucket_bpb,
        "passkey_retrieval": passkey_rows,
    }


def _analyze_specialization(stats: dict) -> dict:
    """Compute per-domain expert concentration, cosine similarity, and top specialized experts."""
    fire = stats["fire"]
    usage = stats["usage"]
    doms = ("text", "math", "code")
    out: dict = {"per_domain": {}, "layer_mean_fire": {}, "cosine_similarity": {}}

    mean_usage_vec: dict[str, np.ndarray] = {}
    for dom in doms:
        u = usage[dom]  # (L, E)
        f = fire[dom]   # (L, E)
        norm_u = u / np.maximum(np.sum(u, axis=1, keepdims=True), 1e-8)
        sorted_u = np.sort(norm_u, axis=1)[:, ::-1]
        mean_sorted = np.mean(sorted_u, axis=0)
        out["per_domain"][dom] = {
            "mean_fire_rate": float(np.mean(f)),
            "top2_mass": float(np.sum(mean_sorted[:2])),
            "top4_mass": float(np.sum(mean_sorted[:4])),
            "mean_sorted_mass": [round(float(x), 4) for x in mean_sorted],
            "per_layer_fire": [[round(float(x), 4) for x in row] for row in f],
        }
        out["layer_mean_fire"][dom] = [round(float(x), 4) for x in np.mean(f, axis=0)]
        mean_usage_vec[dom] = norm_u.reshape(-1)

    for i, d1 in enumerate(doms):
        for d2 in doms[i + 1 :]:
            v1, v2 = mean_usage_vec[d1], mean_usage_vec[d2]
            cos = float(np.dot(v1, v2) / max(float(np.linalg.norm(v1) * np.linalg.norm(v2)), 1e-12))
            out["cosine_similarity"][f"{d1}_vs_{d2}"] = round(cos, 4)

    # Identify most domain-selective (layer, expert) pairs by max(fire) / mean(fire)
    all_f = np.stack([fire[d] for d in doms], axis=0)  # (3, L, E)
    specialists = []
    for li in range(all_f.shape[1]):
        for ei in range(all_f.shape[2]):
            vals = all_f[:, li, ei]
            mean_v = float(np.mean(vals))
            if mean_v < 0.02:
                continue
            best_i = int(np.argmax(vals))
            ratio = float(vals[best_i] / max(mean_v, 1e-8))
            specialists.append(
                {
                    "layer": li,
                    "expert": ei,
                    "top_domain": doms[best_i],
                    "selectivity": round(ratio, 3),
                    "rates": {doms[k]: round(float(vals[k]), 3) for k in range(3)},
                }
            )
    specialists.sort(key=lambda r: r["selectivity"], reverse=True)
    out["top_specialists"] = specialists[:10]
    return out


def _render_dashboard(payload: dict, out_dir: Path) -> tuple[Path, Path]:
    c = DualCanvas(1480, 920)
    c.text(
        28,
        36,
        "BitLoom-RFMoE-Engram-MTP3 (55.85M, 2.10 GB) — Phase 3 Base-Model Evaluation",
        size=19,
        color="#f8fafc",
        bold=True,
    )
    dec = payload["decode_modes"]
    best_dec = max(dec.values(), key=lambda r: r["mean_bytes_per_sec"])
    c.text(
        28,
        58,
        f"Base Val: 1.473 bpb | Fastest Decode: {best_dec['mean_bytes_per_sec']:.1f} B/s "
        f"(MTP-3 acc {dec['compiled_fp_mtp3_spec']['mean_acceptance_rate']*100:.1f}%) | "
        f"16K Context Val: {payload['long_context']['overall_16k_buckets_bpb']['8192-16384']:.3f} bpb",
        size=13,
        color="#94a3b8",
    )

    pw, ph = 690, 375
    xs = [28, 762]
    ys = [84, 496]

    # Panel 1: RFMoE theta sweep — Val BPB vs Active Density
    th_rows = payload["theta_sweep"]
    dens = [r["density"] for r in th_rows]
    bpb_all = [r["overall_bpb"] for r in th_rows]
    bpb_code = [r["code_bpb"] for r in th_rows]
    bpb_math = [r["math_bpb"] for r in th_rows]
    _draw_panel(
        c,
        (xs[0], ys[0], xs[0] + pw, ys[0] + ph),
        title="1. RFMoE Threshold Sweep: Val BPB vs Active Density",
        xlabel="Active Expert Density (fraction of 8 experts)",
        ylabel="Val BPB",
        series=[
            {"x": dens, "y": bpb_all, "color": "#38bdf8", "width": 2.6, "label": "Overall BPB"},
            {"x": dens, "y": bpb_code, "color": "#a78bfa", "width": 2.0, "label": "Code BPB"},
            {"x": dens, "y": bpb_math, "color": "#f59e0b", "width": 2.0, "label": "Math BPB"},
        ],
        y_bounds=(min(bpb_code) * 0.96, min(max(bpb_math) * 1.04, 3.0)),
        legend_pos="tr",
    )

    # Panel 2: RFMoE theta sweep — Streaming Decode B/s vs Theta
    thetas = [r["theta"] for r in th_rows]
    bps = [r["stream_bps"] for r in th_rows]
    _draw_panel(
        c,
        (xs[1], ys[0], xs[1] + pw, ys[0] + ph),
        title="2. RFMoE Threshold Sweep: Compiled Streaming Decode (B/s)",
        xlabel="Inference Threshold theta",
        ylabel="Bytes / sec",
        series=[
            {"x": thetas, "y": bps, "color": "#10b981", "width": 2.6, "label": f"Streaming B/s (max {max(bps):.0f})"},
        ],
        y_bounds=(min(bps) * 0.85, max(bps) * 1.15),
        y_fmt="{:.0f}",
        legend_pos="br",
    )

    # Panel 3: 16K Long-Context BPB by Position Window
    lc = payload["long_context"]
    b_labels = ["0-512", "512-1024", "1024-2048", "2048-4096", "4096-8192", "8192-16384"]
    x_mid = [0.25, 0.75, 1.5, 3.0, 6.0, 12.0]
    ov_y = [lc["overall_16k_buckets_bpb"][k] for k in b_labels]
    tx_y = [lc["domain_16k_buckets_bpb"]["text"][k] for k in b_labels]
    ma_y = [lc["domain_16k_buckets_bpb"]["math"][k] for k in b_labels]
    co_y = [lc["domain_16k_buckets_bpb"]["code"][k] for k in b_labels]
    _draw_panel(
        c,
        (xs[0], ys[1], xs[0] + pw, ys[1] + ph),
        title="3. 16K-Byte Context Extrapolation (Trained at 1K Bytes)",
        xlabel="Context Position (KB)",
        ylabel="Val BPB",
        series=[
            {"x": x_mid, "y": ov_y, "color": "#f8fafc", "width": 2.6, "label": f"Overall ({ov_y[-1]:.3f} @16K)"},
            {"x": x_mid, "y": tx_y, "color": "#38bdf8", "width": 2.0, "label": f"Text ({tx_y[-1]:.3f})"},
            {"x": x_mid, "y": ma_y, "color": "#f59e0b", "width": 2.0, "label": f"Math ({ma_y[-1]:.3f})"},
            {"x": x_mid, "y": co_y, "color": "#a78bfa", "width": 2.0, "label": f"Code ({co_y[-1]:.3f})"},
        ],
        y_bounds=(min(co_y) * 0.93, max(ma_y) * 1.05),
        legend_pos="tr",
    )

    # Panel 4: Eval-Time Loop Depth Override (R=1..4)
    l_rows = payload["loop_sweep"]
    lx = [r["num_loops"] for r in l_rows]
    lb = [r["overall_bpb"] for r in l_rows]
    _draw_panel(
        c,
        (xs[1], ys[1], xs[1] + pw, ys[1] + ph),
        title="4. Eval-Time Loop Depth Override (R = 1..4)",
        xlabel="Active Hyperloop Iterations (R)",
        ylabel="Val BPB",
        series=[
            {"x": lx, "y": lb, "color": "#f43f5e", "width": 2.6, "label": f"Overall BPB (R1={lb[0]:.3f} -> R4={lb[-1]:.3f})"},
            {"x": lx, "y": [r["code_bpb"] for r in l_rows], "color": "#a78bfa", "width": 2.0, "label": "Code BPB"},
            {"x": lx, "y": [r["math_bpb"] for r in l_rows], "color": "#f59e0b", "width": 2.0, "label": "Math BPB"},
        ],
        y_bounds=(min(r["code_bpb"] for r in l_rows) * 0.95, max(r["math_bpb"] for r in l_rows) * 1.05),
        legend_pos="tr",
    )

    png_path = out_dir / "phase3_eval_dashboard.png"
    svg_path = out_dir / "phase3_eval_dashboard.svg"
    c.save(png_path, svg_path)
    return png_path, svg_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 evaluation of trained BitLoom checkpoint.")
    parser.add_argument("--ckpt", type=str, default="runs/bitloom_rfmoe_engram_2gb/ckpt_best")
    parser.add_argument("--corpus-dir", type=str, default="runs/corpora/bitloom_mix_v2_2gb")
    parser.add_argument("--out-dir", type=str, default="runs/bitloom_rfmoe_engram_2gb")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((Path(args.corpus_dir) / "manifest.json").read_text(encoding="utf-8"))
    val_slices = _load_val_slices(manifest, seq_len=1024, seqs_per_domain=24)

    print(f"=== Loading {args.ckpt} ===", flush=True)
    model = load_hnet_model(args.ckpt, dtype=mx.bfloat16)
    model.eval()

    print("\n--- 1. Inference Decode Modes (Vanilla vs Packed vs MTP-3 Speculative) ---", flush=True)
    decode_modes = _bench_generate_modes(model, val_slices, max_new=256)

    print("\n--- 2. Per-Domain RFMoE Specialization & Hot-Set Locality ---", flush=True)
    base_ev, dom_stats = _eval_with_rfmoe_stats(model, val_slices)
    spec_report = _analyze_specialization(dom_stats)
    print("Domain routing cosine sim:", spec_report["cosine_similarity"], flush=True)
    for dom in ("text", "math", "code"):
        r = spec_report["per_domain"][dom]
        print(f"  {dom:<4}: fire={r['mean_fire_rate']:.3f} | top2={r['top2_mass']*100:.1f}% top4={r['top4_mass']*100:.1f}%", flush=True)

    print("\n--- 3. RFMoE Inference Threshold (theta) Sweep ---", flush=True)
    theta_sweep = _bench_theta_sweep(model, val_slices, [0.01, 0.25, 0.50, 1.0, 2.0, 3.5, 5.0, 7.5, 10.0, 15.0, 30.0])

    print("\n--- 4. Eval-Time Loop Depth Override (R=1..4) ---", flush=True)
    loop_sweep = _bench_loop_sweep(model, val_slices)

    print("\n--- 5. Long-Context Extrapolation (16K) & Passkey Recall ---", flush=True)
    long_ctx = _bench_long_context(model, manifest)

    payload = {
        "checkpoint": args.ckpt,
        "base_eval": base_ev,
        "decode_modes": decode_modes,
        "specialization": spec_report,
        "theta_sweep": theta_sweep,
        "loop_sweep": loop_sweep,
        "long_context": long_ctx,
    }
    json_path = out_dir / "phase3_eval.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    png_path, svg_path = _render_dashboard(payload, out_dir)
    print(f"\nSaved Phase 3 results -> {json_path}, {png_path}", flush=True)


if __name__ == "__main__":
    main()
