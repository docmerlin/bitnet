"""Long-horizon decision A/B: 2-Stage vs 3-Stage BitLoom (parameter-matched).

Trains near-param-matched 2-Stage (6.09M, target 3.0x3.0 = 9.0x) and
3-Stage (6.29M, target 2.5^3 = 15.6x) BitLoom models sharing the exact same
MoD-Loop MLXBitNet core (R=4, cap=0.5, hidden_loop_gate=True) for 3,000 steps
at B=8 x L=1024 (24.58 MB) on ``runs/corpora/bitloom_mix_v1/``.

Tracks:
- Disjoint held-out Val BPB overall & per domain (Text, Math, Code; 73.7 KB total)
- Early-context (pos 0..255) vs late-context (pos 512..1023) Val BPB to test
  whether deeper chunking helps or hurts long-range modeling
- Per-stage & cumulative compression ratios, executed MoD loop depth, overflow
- Training throughput (KB/s), wall-clock efficiency, peak memory (GiB)
- Warm compiled streaming decode throughput (B/s) across Text, Math, and Code
  prompts + hierarchical boundary visualization on a real validation snippet
- Saves final checkpoints and renders dual SVG + 2x-supersampled PNG dashboards.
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

from hnet.data import ByteCorpus
from benchmarks.compare_hnet_stages import _measure_multistage_inner, _static_caps, bench_streaming_decode
from benchmarks.train_multidomain_curve import DualCanvas, _draw_panel, _ema, _load_val_slices
from hnet.config import TernaryHNetConfig
from hnet.mlx_generate import generate
from hnet.mlx_main import build_bitloom, main_config_for
from hnet.mlx_model import MLXHNetStage
from hnet.mlx_train import HNetTrainingConfig, MLXHNetTrainer


def _count_trainable_params(model: nn.Module) -> int:
    return int(sum(v.size for _, v in tree_flatten(model.trainable_parameters())))


def evaluate_domains_detailed(model, val_slices: dict[str, list[mx.array]]) -> dict:
    """Disjoint per-domain evaluation with early/late & multi-bin long-context BPB."""
    domain_stats: dict[str, dict] = {}
    all_nll = 0.0
    all_toks = 0
    all_early_nll = 0.0
    all_early_toks = 0
    all_late_nll = 0.0
    all_late_toks = 0
    all_total_comps: list[float] = []
    all_stage_comps: list[list[float]] = []
    bin_specs = [
        ("0-512", 0, 512),
        ("512-2K", 512, 2048),
        ("2K-4K", 2048, 4096),
        ("4K-8K", 4096, 8192),
        ("8K-16K", 8192, 16384),
        ("16K-32K", 16384, 32768),
        ("32K-64K", 32768, 65536),
        ("64K-128K", 65536, 131072),
    ]
    bin_nll = {name: 0.0 for name, _, _ in bin_specs}
    bin_toks = {name: 0 for name, _, _ in bin_specs}

    for domain, batches in val_slices.items():
        dom_nll = 0.0
        dom_toks = 0
        dom_early_nll = 0.0
        dom_early_toks = 0
        dom_late_nll = 0.0
        dom_late_toks = 0
        t_comps: list[float] = []
        s_comps_list: list[list[float]] = []
        depths: list[float] = []

        for batch in batches:
            out = model(batch, use_static_capacity=False)
            logits = out.logits[:, :-1].astype(mx.float32)
            targets = batch[:, 1:]
            per_tok = nn.losses.cross_entropy(logits, targets, reduction="none")  # [B, L-1]
            seq_m1 = int(per_tok.shape[1])
            early_end = min(256, max(1, seq_m1 // 4))
            late_start = max(early_end, seq_m1 // 2)
            loss_sum = mx.sum(per_tok)
            early_sum = mx.sum(per_tok[:, :early_end])
            late_sum = mx.sum(per_tok[:, late_start:])
            active_bins = [(name, lo, min(hi, seq_m1)) for name, lo, hi in bin_specs if lo < seq_m1]
            b_sums = [mx.sum(per_tok[:, lo:hi]) for _, lo, hi in active_bins]
            mx.eval(loss_sum, early_sum, late_sum, *b_sums)

            dom_nll += float(loss_sum.item())
            dom_toks += int(targets.size)
            dom_early_nll += float(early_sum.item())
            dom_early_toks += int(per_tok[:, :early_end].size)
            dom_late_nll += float(late_sum.item())
            dom_late_toks += int(per_tok[:, late_start:].size)
            for (bname, lo, hi), bs in zip(active_bins, b_sums):
                bin_nll[bname] += float(bs.item())
                bin_toks[bname] += int(per_tok.shape[0] * (hi - lo))

            total_comp, stage_comps, depth = _measure_multistage_inner(model, batch)
            t_comps.append(total_comp)
            s_comps_list.append(stage_comps)
            depths.append(depth)
            all_total_comps.append(total_comp)
            all_stage_comps.append(stage_comps)

        ce = dom_nll / max(dom_toks, 1)
        early_ce = dom_early_nll / max(dom_early_toks, 1)
        late_ce = dom_late_nll / max(dom_late_toks, 1)
        mean_stage_comps = [
            float(np.mean([sc[i] for sc in s_comps_list])) for i in range(len(s_comps_list[0]))
        ]
        domain_stats[domain] = {
            "ce": ce,
            "bpb": ce / math.log(2.0),
            "early_bpb": early_ce / math.log(2.0),
            "late_bpb": late_ce / math.log(2.0),
            "context_gain_bpb": (early_ce - late_ce) / math.log(2.0),
            "total_comp": float(np.mean(t_comps)),
            "stage_comps": mean_stage_comps,
            "avg_depth": float(np.mean(depths)),
        }
        all_nll += dom_nll
        all_toks += dom_toks
        all_early_nll += dom_early_nll
        all_early_toks += dom_early_toks
        all_late_nll += dom_late_nll
        all_late_toks += dom_late_toks

    overall_ce = all_nll / max(all_toks, 1)
    overall_early_bpb = (all_early_nll / max(all_early_toks, 1)) / math.log(2.0)
    overall_late_bpb = (all_late_nll / max(all_late_toks, 1)) / math.log(2.0)
    overall_stage_comps = [
        float(np.mean([sc[i] for sc in all_stage_comps])) for i in range(len(all_stage_comps[0]))
    ]
    position_bins_bpb = {
        name: round((bin_nll[name] / bin_toks[name]) / math.log(2.0), 4)
        for name, _, _ in bin_specs
        if bin_toks[name] > 0
    }
    return {
        "overall_ce": overall_ce,
        "overall_bpb": overall_ce / math.log(2.0),
        "early_bpb": overall_early_bpb,
        "late_bpb": overall_late_bpb,
        "context_gain_bpb": overall_early_bpb - overall_late_bpb,
        "position_bins_bpb": position_bins_bpb,
        "overall_total_comp": float(np.mean(all_total_comps)),
        "overall_stage_comps": overall_stage_comps,
        "domains": domain_stats,
    }


def evaluate_passkey_recall(
    model,
    val_slices: dict[str, list[mx.array]],
    *,
    seq_len: int = 4096,
    num_trials: int = 6,
    seed: int = 123,
) -> dict[str, float]:
    """Measure cross-window passkey NLL recall gain (matched vs mismatched distractor).

    Embeds a random 6-digit passkey near byte ~64 of real text filler and queries
    it at the end of ``seq_len`` bytes (crossing Infini-attention flush boundaries).
    Positive ``recall_gain_bpb`` means the model retrieves the earlier passkey.
    """
    offset = int(model.config.offset)
    rng = np.random.default_rng(seed)
    filler_batches = val_slices.get("text") or next(iter(val_slices.values()))
    filler_flat = np.concatenate([np.asarray(b).reshape(-1) for b in filler_batches])
    filler_bytes = bytes(int(t) - offset for t in filler_flat if offset <= int(t) < offset + 256)
    if len(filler_bytes) < seq_len:
        filler_bytes = (filler_bytes * ((seq_len // max(len(filler_bytes), 1)) + 2))[:seq_len]

    was_training = model.training
    model.eval()
    match_bpbs: list[float] = []
    mismatch_bpbs: list[float] = []
    try:
        for i in range(num_trials):
            key = f"{int(rng.integers(100000, 999999))}"
            wrong = f"{(int(key) + 371829) % 900000 + 100000}"
            needle = f"\nThe secret passkey is {key}.\n".encode("utf-8")
            query_prefix = b"\nRecall the secret passkey from earlier: "
            key_b = key.encode("utf-8")
            wrong_b = wrong.encode("utf-8")

            prefix_len = 64
            mid_len = max(64, seq_len - prefix_len - len(needle) - len(query_prefix) - len(key_b))
            start = (i * 517) % max(1, len(filler_bytes) - (prefix_len + mid_len))
            head = filler_bytes[start : start + prefix_len]
            mid = filler_bytes[start + prefix_len : start + prefix_len + mid_len]

            seq_match = head + needle + mid + query_prefix + key_b
            seq_wrong = head + needle + mid + query_prefix + wrong_b
            klen = len(key_b)
            if seq_len >= 16384:
                # Run B=1 per candidate at 16K-128K+ to halve eval peak RAM.
                pair_bpbs = []
                for seq_cand in (seq_match, seq_wrong):
                    ids_1 = mx.array([[offset + b for b in seq_cand]], dtype=mx.int32)
                    out_1 = model(ids_1, use_static_capacity=False)
                    logits_1 = out_1.logits[:, -(klen + 1) : -1].astype(mx.float32)
                    targets_1 = ids_1[:, -klen:]
                    ce_1 = mx.mean(nn.losses.cross_entropy(logits_1, targets_1, reduction="none"))
                    mx.eval(ce_1)
                    pair_bpbs.append(float(ce_1.item()) / math.log(2.0))
                match_bpbs.append(pair_bpbs[0])
                mismatch_bpbs.append(pair_bpbs[1])
            else:
                ids = mx.array(
                    [
                        [offset + b for b in seq_match],
                        [offset + b for b in seq_wrong],
                    ],
                    dtype=mx.int32,
                )
                out = model(ids, use_static_capacity=False)
                logits = out.logits[:, -(klen + 1) : -1].astype(mx.float32)
                targets = ids[:, -klen:]
                ce = mx.mean(nn.losses.cross_entropy(logits, targets, reduction="none"), axis=-1)
                mx.eval(ce)
                match_bpbs.append(float(ce[0].item()) / math.log(2.0))
                mismatch_bpbs.append(float(ce[1].item()) / math.log(2.0))
    finally:
        model.train(was_training)

    m_bpb = float(np.mean(match_bpbs))
    w_bpb = float(np.mean(mismatch_bpbs))
    return {
        "seq_len": int(seq_len),
        "match_bpb": round(m_bpb, 4),
        "mismatch_bpb": round(w_bpb, 4),
        "recall_gain_bpb": round(w_bpb - m_bpb, 4),
    }


def _decode_bytes(token_ids: list[int], offset: int = 4) -> str:
    raw = bytes(t - offset for t in token_ids if offset <= t < offset + 256)
    return raw.decode("utf-8", errors="replace")


def _visualize_hierarchy(model, tokens_1d: mx.array, max_bytes: int = 160) -> str:
    """Format hierarchical chunk boundaries on a single prompt using | / || / ||| markers."""
    toks = tokens_1d[:, :max_bytes]
    x = model.embed_bytes(toks, None)
    mask: mx.array | None = None
    node = model.backbone
    # Map each stage's boundaries back to original byte positions
    cur_positions = list(range(int(toks.shape[1])))
    level_sets: list[set[int]] = []
    while isinstance(node, MLXHNetStage):
        enc = node.encoder(x, attention_mask=mask)
        routing = node.router(enc, attention_mask=mask)
        chunked = node.chunker(enc, routing.boundary_mask, routing.boundary_prob, capacity=None)
        mx.eval(routing.boundary_mask, chunked.chunk_positions, chunked.chunk_mask)
        b_flags = routing.boundary_mask[0].tolist()
        fired_byte_pos = {cur_positions[i] for i, flag in enumerate(b_flags) if flag and i < len(cur_positions)}
        level_sets.append(fired_byte_pos)
        valid_len = int(mx.sum(chunked.chunk_mask[0].astype(mx.int32)).item())
        pos_idx = chunked.chunk_positions[0, :valid_len].tolist()
        cur_positions = [cur_positions[i] for i in pos_idx if i < len(cur_positions)]
        x = node._pad_to_inner(chunked.chunk_hidden)
        mask = chunked.chunk_mask
        node = node.main_network

    ids = toks[0].tolist()
    offset = model.config.offset
    out: list[str] = []
    for i, tid in enumerate(ids):
        depth = 0
        for s_idx, s_set in enumerate(level_sets):
            if i in s_set:
                depth = s_idx + 1
        if i > 0 and depth > 0:
            out.append({1: "·", 2: "|", 3: "‖"}.get(depth, "‖"))
        if offset <= tid < offset + 256:
            ch = bytes([tid - offset]).decode("utf-8", errors="replace")
            out.append("\\n" if ch == "\n" else ch)
    return "".join(out)


def bench_streaming_suite(model, val_slices: dict[str, list[mx.array]], *, gen_bytes: int = 256) -> dict:
    """Measure warm compiled streaming generation across Text, Math, and Code prompts."""
    results: dict[str, dict] = {}
    samples: dict[str, str] = {}
    model.pin_inference_weights(prefer_packed=False)
    model.enable_compiled_decode()
    try:
        # One warmup call on text prompt
        warm_prompt = val_slices["text"][0][0:1, :128]
        generate(
            model,
            warm_prompt,
            max_new_bytes=16,
            eos_id=-1,
            pin_weights=False,
            compile_decode=False,
            speculative=False,
        )
        for dom in ("text", "math", "code"):
            prompt = val_slices[dom][0][0:1, :128]
            t0 = time.perf_counter()
            full_toks, stats = generate(
                model,
                prompt,
                max_new_bytes=gen_bytes,
                eos_id=-1,
                pin_weights=False,
                compile_decode=False,
                speculative=False,
            )
            elapsed = time.perf_counter() - t0
            total_loops = stats.executed_loops + stats.skipped_loops
            results[dom] = {
                "gen_bytes": int(stats.bytes_generated),
                "wall_s": elapsed,
                "bytes_per_sec": stats.bytes_generated / max(elapsed, 1e-9),
                "stage_boundary_steps": list(stats.stage_boundary_steps),
                "main_steps": int(stats.main_steps),
                "bytes_per_main_step": float(stats.bytes_per_main_step),
                "loop_skip_frac": (stats.skipped_loops / total_loops) if total_loops > 0 else 0.0,
            }
            gen_ids = full_toks[0, 128 : 128 + 160].tolist()
            samples[dom] = _decode_bytes(gen_ids, model.config.offset)
    finally:
        model.disable_compiled_decode()
        model.clear_pinned_inference_weights()

    mean_bps = float(np.mean([r["bytes_per_sec"] for r in results.values()]))
    mean_b_per_core = float(np.mean([r["bytes_per_main_step"] for r in results.values()]))
    boundaries_text = _visualize_hierarchy(model, val_slices["text"][0][0:1, :160])
    boundaries_code = _visualize_hierarchy(model, val_slices["code"][0][0:1, :160])
    return {
        "mean_bytes_per_sec": mean_bps,
        "mean_bytes_per_core": mean_b_per_core,
        "by_domain": results,
        "samples": samples,
        "boundaries_text": boundaries_text,
        "boundaries_code": boundaries_code,
    }


def arm_specs() -> list[dict]:
    return [
        {
            "name": "2-Stage (3.0x3.0 = 9.0x, 6.09M)",
            "short": "2-Stage",
            "slug": "2stage",
            "color": "#10b981",
            "stage_dims": (128, 224, 256),
            "encoder_layers": (2, 1),
            "decoder_layers": (2, 1),
            "target_ratios": (3.0, 3.0),
            "capacity_factor": 1.25,
        },
        {
            "name": "3-Stage (2.5^3 = 15.6x, 6.29M)",
            "short": "3-Stage",
            "slug": "3stage",
            "color": "#f59e0b",
            "stage_dims": (128, 160, 192, 256),
            "encoder_layers": (2, 1, 1),
            "decoder_layers": (2, 1, 1),
            "target_ratios": (2.5, 2.5, 2.5),
            "capacity_factor": 1.2,
        },
    ]


def run_arm(
    spec: dict,
    train_files: list[str],
    val_slices: dict[str, list[mx.array]],
    out_dir: Path,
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
        mixer="mamba3",
        mamba_d_state=16,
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
        warmup_steps=max(50, steps // 30),
        compile_step=True,
        log_every=eval_every,
        seed=42,
        mod_ratio_loss_weight=0.03,
    )
    trainer = MLXHNetTrainer(model, corpus, train_cfg)

    bytes_per_step = batch_size * seq_len
    step_logs: list[dict] = []
    val_logs: list[dict] = []

    val0 = evaluate_domains_detailed(model, val_slices)
    val_logs.append({"step": 0, "mb_seen": 0.0, "wall_s": 0.0, **val0})
    print(
        f"\n[{spec['name']}] params={n_params/1e6:.2f}M | target={target_total:.2f}x | static_caps={caps}\n"
        f"[{spec['short']}] step    0/{steps} ( 0.00 MB) | val_bpb={val0['overall_bpb']:.3f} "
        f"| comp={val0['overall_total_comp']:.2f}x",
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
            v = evaluate_domains_detailed(model, val_slices)
            val_logs.append({"step": s + 1, "mb_seen": mb_seen, "wall_s": train_wall, **v})
            d = v["domains"]
            sc_str = "x".join(f"{c:.2f}" for c in v["overall_stage_comps"])
            print(
                f"[{spec['short']}] step {s+1:4d}/{steps} ({mb_seen:5.2f} MB, {train_wall:5.1f}s) | "
                f"val={v['overall_bpb']:.3f} (T={d['text']['bpb']:.3f} M={d['math']['bpb']:.3f} C={d['code']['bpb']:.3f}) | "
                f"early={v['early_bpb']:.3f} late={v['late_bpb']:.3f} (gain={v['context_gain_bpb']:+.3f}) | "
                f"comp={v['overall_total_comp']:.2f}x ({sc_str}) | {bps/1e3:.1f} KB/s",
                flush=True,
            )

    steady_bps = float(np.median([r["bytes_per_second"] for r in step_logs[min(40, len(step_logs) - 1) :]]))
    peak_gib = mx.get_peak_memory() / (1024**3)

    ckpt_dir = trainer.save(out_dir / f"ckpt_{spec['slug']}")
    stream_suite = bench_streaming_suite(model, val_slices, gen_bytes=gen_bytes)
    print(
        f"[{spec['short']}] DONE | wall={train_wall:.1f}s | steady={steady_bps/1e3:.1f} KB/s | peak={peak_gib:.2f} GiB | "
        f"stream_mean={stream_suite['mean_bytes_per_sec']:.1f} B/s "
        f"(T={stream_suite['by_domain']['text']['bytes_per_sec']:.0f}, "
        f"M={stream_suite['by_domain']['math']['bytes_per_sec']:.0f}, "
        f"C={stream_suite['by_domain']['code']['bytes_per_sec']:.0f}) | "
        f"B/core={stream_suite['mean_bytes_per_core']:.1f} | ckpt={ckpt_dir}",
        flush=True,
    )

    return {
        "name": spec["name"],
        "short": spec["short"],
        "slug": spec["slug"],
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
        "streaming": stream_suite,
        "step_logs": step_logs,
        "val_logs": val_logs,
    }


def render_dashboards(data: dict, out_dir: Path) -> tuple[Path, Path, Path, Path]:
    a2, a3 = data["arms"][0], data["arms"][1]

    # ------------------------------------------------------------------
    # Dashboard 1: 6-panel Long-Horizon Decision Dashboard
    # ------------------------------------------------------------------
    c1 = DualCanvas(1560, 960)
    c1.text(
        28,
        36,
        f"BitLoom Long-Horizon Decision A/B: 2-Stage vs 3-Stage  ({a2['mb_total']:.1f} MB, B={data['batch_size']}x{data['seq_len']}, MoD R=4, BF16)",
        size=19,
        color="#f8fafc",
        bold=True,
    )
    c1.text(
        28,
        58,
        f"2-Stage ({a2['params']/1e6:.2f}M): val={a2['val_logs'][-1]['overall_bpb']:.3f} bpb, {a2['val_logs'][-1]['overall_total_comp']:.1f}x B/core, "
        f"{a2['steady_bps']/1e3:.1f} KB/s ({a2['train_wall_s']:.0f}s), {a2['streaming']['mean_bytes_per_sec']:.0f} B/s gen   |   "
        f"3-Stage ({a3['params']/1e6:.2f}M): val={a3['val_logs'][-1]['overall_bpb']:.3f} bpb, {a3['val_logs'][-1]['overall_total_comp']:.1f}x B/core, "
        f"{a3['steady_bps']/1e3:.1f} KB/s ({a3['train_wall_s']:.0f}s), {a3['streaming']['mean_bytes_per_sec']:.0f} B/s gen",
        size=12,
        color="#94a3b8",
    )

    pw, ph, gap = 492, 410, 18
    top_y, bot_y = 76, 76 + ph + gap
    xs = [24, 24 + pw + gap, 24 + 2 * (pw + gap)]

    # Panel 1: Overall Val BPB vs MB Processed
    _draw_panel(
        c1,
        (xs[0], top_y, xs[0] + pw, top_y + ph),
        title="1. Disjoint Val BPB vs MB Processed (73.7 KB Val)",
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
            for a in (a2, a3)
        ],
    )

    # Panel 2: Overall Val BPB vs Wall-Clock Seconds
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
            for a in (a2, a3)
        ],
        x_fmt="{:.0f}s",
    )

    # Panel 3: Val BPB Delta (3-Stage - 2-Stage) vs MB (overall + per domain)
    vmb = [r["mb_seen"] for r in a3["val_logs"][1:]]
    _draw_panel(
        c1,
        (xs[2], top_y, xs[2] + pw, top_y + ph),
        title="3. Val BPB Delta: 3-Stage − 2-Stage (< 0 = 3-Stage Wins)",
        xlabel="Corpus Processed (MB)",
        ylabel="Δ BPB",
        series=[
            {
                "x": vmb,
                "y": [r3["overall_bpb"] - r2["overall_bpb"] for r3, r2 in zip(a3["val_logs"][1:], a2["val_logs"][1:])],
                "color": "#f8fafc",
                "width": 2.8,
                "markers": True,
                "label": f"Overall ({a3['val_logs'][-1]['overall_bpb'] - a2['val_logs'][-1]['overall_bpb']:+.3f})",
            },
            {
                "x": vmb,
                "y": [r3["domains"]["text"]["bpb"] - r2["domains"]["text"]["bpb"] for r3, r2 in zip(a3["val_logs"][1:], a2["val_logs"][1:])],
                "color": "#38bdf8",
                "width": 2.0,
                "label": f"Text ({a3['val_logs'][-1]['domains']['text']['bpb'] - a2['val_logs'][-1]['domains']['text']['bpb']:+.3f})",
            },
            {
                "x": vmb,
                "y": [r3["domains"]["math"]["bpb"] - r2["domains"]["math"]["bpb"] for r3, r2 in zip(a3["val_logs"][1:], a2["val_logs"][1:])],
                "color": "#f59e0b",
                "width": 2.0,
                "label": f"Math ({a3['val_logs'][-1]['domains']['math']['bpb'] - a2['val_logs'][-1]['domains']['math']['bpb']:+.3f})",
            },
            {
                "x": vmb,
                "y": [r3["domains"]["code"]["bpb"] - r2["domains"]["code"]["bpb"] for r3, r2 in zip(a3["val_logs"][1:], a2["val_logs"][1:])],
                "color": "#a855f7",
                "width": 2.0,
                "label": f"Code ({a3['val_logs'][-1]['domains']['code']['bpb'] - a2['val_logs'][-1]['domains']['code']['bpb']:+.3f})",
            },
        ],
        hlines=[(0.0, "#64748b", "parity")],
        y_fmt="{:+.3f}",
        legend_pos="tr",
    )

    # Panel 4: Early (0..255) vs Late (512..1023) Context BPB vs MB
    _draw_panel(
        c1,
        (xs[0], bot_y, xs[0] + pw, bot_y + ph),
        title="4. Long-Range Context: Early (0-255) vs Late (512-1023) BPB",
        xlabel="Corpus Processed (MB)",
        ylabel="Val BPB",
        series=[
            {
                "x": vmb,
                "y": [r["early_bpb"] for r in a2["val_logs"][1:]],
                "color": a2["color"],
                "width": 1.6,
                "opacity": 0.65,
                "label": f"2-Stage Early ({a2['val_logs'][-1]['early_bpb']:.3f})",
            },
            {
                "x": vmb,
                "y": [r["late_bpb"] for r in a2["val_logs"][1:]],
                "color": a2["color"],
                "width": 2.6,
                "markers": True,
                "label": f"2-Stage Late ({a2['val_logs'][-1]['late_bpb']:.3f})",
            },
            {
                "x": vmb,
                "y": [r["early_bpb"] for r in a3["val_logs"][1:]],
                "color": a3["color"],
                "width": 1.6,
                "opacity": 0.65,
                "label": f"3-Stage Early ({a3['val_logs'][-1]['early_bpb']:.3f})",
            },
            {
                "x": vmb,
                "y": [r["late_bpb"] for r in a3["val_logs"][1:]],
                "color": a3["color"],
                "width": 2.6,
                "markers": True,
                "label": f"3-Stage Late ({a3['val_logs'][-1]['late_bpb']:.3f})",
            },
        ],
    )

    # Panel 5: Cumulative Compression & Throughput
    max_comp = max(r["overall_total_comp"] for a in (a2, a3) for r in a["val_logs"][1:])
    _draw_panel(
        c1,
        (xs[1], bot_y, xs[1] + pw, bot_y + ph),
        title="5. Cumulative Compression (Bytes / BitNet Chunk)",
        xlabel="Corpus Processed (MB)",
        ylabel="Bytes / Core Chunk",
        series=[
            {
                "x": vmb,
                "y": [r["overall_total_comp"] for r in a["val_logs"][1:]],
                "color": a["color"],
                "width": 2.6,
                "markers": True,
                "label": f"{a['short']} ({a['val_logs'][-1]['overall_total_comp']:.1f}x / {a['target_total_comp']:.1f}x)",
            }
            for a in (a2, a3)
        ],
        y_bounds=(0.0, max(24.0, min(max_comp * 1.35, 28.0))),
        hlines=[(9.0, "#10b981", "9.0x"), (15.625, "#f59e0b", "15.6x")],
        y_fmt="{:.1f}x",
        legend_pos="tr",
    )

    # Panel 6: Sustained Training Throughput (KB/s) vs MB
    max_kbps = max(a["steady_bps"] / 1e3 for a in (a2, a3))
    _draw_panel(
        c1,
        (xs[2], bot_y, xs[2] + pw, bot_y + ph),
        title="6. Sustained Training Throughput vs MB",
        xlabel="Corpus Processed (MB)",
        ylabel="KB / sec",
        series=[
            {
                "x": [r["mb_seen"] for r in a["step_logs"][10::5]],
                "y": _ema([r["bytes_per_second"] / 1e3 for r in a["step_logs"][10:]], 0.08)[::5],
                "color": a["color"],
                "width": 2.4,
                "label": f"{a['short']} ({a['steady_bps']/1e3:.1f} KB/s, {a['peak_gib']:.2f}G)",
            }
            for a in (a2, a3)
        ],
        y_bounds=(0.0, max_kbps * 1.3),
        y_fmt="{:.1f}",
        legend_pos="br",
    )

    d1_png = out_dir / "horizon_dashboard.png"
    d1_svg = out_dir / "horizon_dashboard.svg"
    c1.save(d1_png, d1_svg)

    # ------------------------------------------------------------------
    # Dashboard 2: 4-panel Per-Domain Long-Horizon Curves
    # ------------------------------------------------------------------
    c2 = DualCanvas(1440, 900)
    c2.text(
        28,
        36,
        f"BitLoom 2-Stage vs 3-Stage Per-Domain Long-Horizon Curves  ({a2['mb_total']:.1f} MB)",
        size=20,
        color="#f8fafc",
        bold=True,
    )
    c2.text(
        28,
        58,
        "Disjoint 73.7 KB validation split equally across English Text, FineMath-3+, and Code + Context Gain (Early − Late BPB)",
        size=13,
        color="#94a3b8",
    )

    pw2, ph2, gap2 = 684, 385, 22
    ty2, by2 = 76, 76 + ph2 + gap2
    lx2, rx2 = 24, 24 + pw2 + gap2

    for dom, title_dom, box in [
        ("text", "A. English Text Val BPB vs MB", (lx2, ty2, lx2 + pw2, ty2 + ph2)),
        ("math", "B. Math (FineMath-3+) Val BPB vs MB", (rx2, ty2, rx2 + pw2, ty2 + ph2)),
        ("code", "C. Code (Python/Multi) Val BPB vs MB", (lx2, by2, lx2 + pw2, by2 + ph2)),
    ]:
        _draw_panel(
            c2,
            box,
            title=title_dom,
            xlabel="Corpus Processed (MB)",
            ylabel="Val BPB",
            series=[
                {
                    "x": vmb,
                    "y": [r["domains"][dom]["bpb"] for r in a["val_logs"][1:]],
                    "color": a["color"],
                    "width": 2.6,
                    "markers": True,
                    "label": f"{a['short']} ({a['val_logs'][-1]['domains'][dom]['bpb']:.3f}, {a['val_logs'][-1]['domains'][dom]['total_comp']:.1f}x)",
                }
                for a in (a2, a3)
            ],
        )

    # Panel D: Context Gain (Early BPB - Late BPB, higher = better long-range use)
    _draw_panel(
        c2,
        (rx2, by2, rx2 + pw2, by2 + ph2),
        title="D. Long-Range Context Gain (Early − Late BPB; Higher = Better)",
        xlabel="Corpus Processed (MB)",
        ylabel="Δ BPB Gain",
        series=[
            {
                "x": vmb,
                "y": [r["context_gain_bpb"] for r in a["val_logs"][1:]],
                "color": a["color"],
                "width": 2.6,
                "markers": True,
                "label": f"{a['short']} Overall ({a['val_logs'][-1]['context_gain_bpb']:+.3f})",
            }
            for a in (a2, a3)
        ],
        legend_pos="br",
    )

    d2_png = out_dir / "horizon_domains.png"
    d2_svg = out_dir / "horizon_domains.svg"
    c2.save(d2_png, d2_svg)
    return d1_png, d1_svg, d2_png, d2_svg


def main() -> None:
    parser = argparse.ArgumentParser(description="Long-horizon 2-stage vs 3-stage BitLoom decision A/B.")
    parser.add_argument("--corpus-dir", type=str, default="runs/corpora/bitloom_mix_v1")
    parser.add_argument("--out-dir", type=str, default="runs/bitloom_2v3_horizon")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--val-seqs-per-domain", type=int, default=24)
    parser.add_argument("--num-loops", type=int, default=4)
    parser.add_argument("--gen-bytes", type=int, default=256)
    parser.add_argument("--replot-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"

    if args.replot_only and metrics_path.exists():
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    else:
        manifest = json.loads((Path(args.corpus_dir) / "manifest.json").read_text(encoding="utf-8"))
        val_slices = _load_val_slices(manifest, seq_len=args.seq_len, seqs_per_domain=args.val_seqs_per_domain)
        train_files = manifest["train_files"]

        arms = [
            run_arm(
                spec,
                train_files,
                val_slices,
                out_dir,
                steps=args.steps,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                eval_every=args.eval_every,
                num_loops=args.num_loops,
                gen_bytes=args.gen_bytes,
            )
            for spec in arm_specs()
        ]
        payload = {
            "corpus_dir": args.corpus_dir,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "eval_every": args.eval_every,
            "val_seqs_per_domain": args.val_seqs_per_domain,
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
