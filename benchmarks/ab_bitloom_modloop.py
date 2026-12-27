"""Controlled 4-arm A/B for BitLoom MoD-Loop & AttnRes liveness (#4).

Compares four arms on the 8.19 MB multi-domain Text/Math/Code corpus
(1,000 steps x B=8x1024, 6-layer inner core: 1 prelude + 4 recurrent + 1 coda,
RFMoE-Zipf E=8 + #1/#2 Engram + MTP-3):
  1. baseline_kimi_r4   : attn_res_mode="kimi",     old w_down 1.0x init, R=4
  2. kimi_wdown001_r4   : attn_res_mode="kimi",     new w_down 0.01x init, R=4
  3. sandwich_w001_r4   : attn_res_mode="sandwich", new w_down 0.01x init, R=4
  4. sandwich_w001_r1   : attn_res_mode="sandwich", new w_down 0.01x init, R=1

For each arm measures Val BPB (T/M/C), eval-time R=1..4 BPB curve,
blk.0 (prelude) / blk.1..4 (recurrent) / blk.5 (coda) ablation deltas,
loop 0..3 stream cosine, steady training KB/s, peak GiB, and streaming decode B/s.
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
from benchmarks.long_horizon_2v3 import evaluate_domains_detailed
from benchmarks.train_multidomain_curve import _load_val_slices
from hnet.mlx_generate import generate
from hnet.mlx_main import bitloom_config, build_bitloom, main_config_for
from hnet.mlx_train import HNetTrainingConfig, MLXHNetTrainer


def _count_params(model) -> int:
    return int(sum(v.size for _, v in tree_flatten(model.trainable_parameters())))


def _eval_bpb_on_slices(model, val_slices: dict[str, list[mx.array]], *, num_loops: int | None = None) -> tuple[float, dict[str, float]]:
    model.eval()
    inner = model.inner_main_network
    orig_loops = int(inner.main_config.num_loops)
    if num_loops is not None:
        object.__setattr__(inner.main_config, "num_loops", int(num_loops))
    try:
        doms: dict[str, float] = {}
        for dom in ("text", "math", "code"):
            ce_sum, n_tok = 0.0, 0
            for xb in val_slices[dom]:
                out = model(xb, use_static_capacity=False, num_loops=num_loops)
                ce_sum += float(
                    mx.sum(nn.losses.cross_entropy(out.logits[:, :-1].astype(mx.float32), xb[:, 1:], reduction="none")).item()
                )
                n_tok += int(xb[:, 1:].size)
            doms[dom] = (ce_sum / max(n_tok, 1)) / math.log(2.0)
        return float(np.mean(list(doms.values()))), doms
    finally:
        object.__setattr__(inner.main_config, "num_loops", orig_loops)


def _ablate_blocks(model, val_slices: dict[str, list[mx.array]]) -> dict[str, float]:
    model.eval()
    bb = model.inner_main_network.backbone
    orig_rbs = bb._run_block_stack

    def run(skip_first: int | None) -> float:
        def spy_rbs(blocks, x, *a, **k):
            if skip_first is not None and blocks and blocks[0] is bb.blocks[skip_first]:
                return x
            return orig_rbs(blocks, x, *a, **k)

        bb._run_block_stack = spy_rbs
        try:
            ov, _ = _eval_bpb_on_slices(model, val_slices)
            return ov
        finally:
            bb._run_block_stack = orig_rbs

    full = run(None)
    return {
        "full_bpb": full,
        "delta_zero_prelude": run(0) - full,
        "delta_zero_recurrent": run(1) - full,
        "delta_zero_coda": run(5) - full,
    }


def _measure_loop_cosines(model, xb: mx.array) -> list[float]:
    model.eval()
    bb = model.inner_main_network.backbone
    if bb.config.num_recurrent_layers == 0 or bb.config.num_loops <= 1:
        return []
    cap = {}
    orig_hs = bb.hidden_states

    def spy_hs(*a, **k):
        cap["x"] = k["inputs_embeds"]
        cap["seg"] = k["segment_ids"]
        return orig_hs(*a, **k)

    bb.hidden_states = spy_hs
    _ = model(xb, use_static_capacity=False)
    bb.hidden_states = orig_hs

    x = bb.subln(cap["x"])
    x = bb._run_block_stack(bb.blocks[:1], x, None, cap["seg"], True, False, None, persist_memory=False)
    streams = bb.loop_hc.expand(x)
    fold0 = None
    cosines: list[float] = []
    for r in range(bb.config.num_loops):
        xin, post, res = bb.loop_hc.project_in(streams)
        x_rec = bb._run_block_stack(
            bb.blocks[1:5], xin, None, cap["seg"], r == bb.config.num_loops - 1, False, None, persist_memory=False
        )
        out = x_rec + bb.loop_hc.loop_embed.weight[r].astype(x_rec.dtype)
        streams = bb.loop_hc.write_back(streams, out, post, res)
        folded = bb.loop_hc.fold(streams)
        if r == 0:
            fold0 = folded
        else:
            f0 = fold0.astype(mx.float32)
            fr = folded.astype(mx.float32)
            c = float(
                mx.mean(
                    mx.sum(fr * f0, axis=-1)
                    / (mx.sqrt(mx.sum(fr * fr, axis=-1) * mx.sum(f0 * f0, axis=-1)) + 1e-8)
                ).item()
            )
            cosines.append(c)
    return cosines


def _bench_decode(model, val_slices: dict[str, list[mx.array]], *, max_new: int = 160) -> float:
    model.eval()
    prompts = {dom: val_slices[dom][0][0:1, :128] for dom in ("text", "math", "code")}
    generate(
        model,
        prompts["text"][:, :64],
        max_new_bytes=16,
        eos_id=-1,
        pin_weights=True,
        packed_outer=False,
        compile_decode=True,
        speculative=False,
    )
    speeds = []
    for p in prompts.values():
        t0 = time.perf_counter()
        toks, st = generate(
            model,
            p,
            max_new_bytes=max_new,
            eos_id=-1,
            pin_weights=True,
            packed_outer=False,
            compile_decode=True,
            speculative=False,
        )
        mx.eval(toks)
        speeds.append(st.bytes_generated / max(time.perf_counter() - t0, 1e-9))
    return float(np.mean(speeds))


def _run_arm(
    name: str,
    *,
    attn_res_mode: str,
    wdown_scale: float,
    num_loops: int,
    train_files: list[str],
    val_slices: dict[str, list[mx.array]],
    steps: int,
    batch_size: int,
    seq_len: int,
    seed: int,
) -> dict:
    print(
        f"\n================ ARM: {name} (attn_res={attn_res_mode}, w_down={wdown_scale}x, R={num_loops}) ================",
        flush=True,
    )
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
        mixer="mamba3",
        mamba_d_state=32,
        mamba_head_dim=32,
        mamba_chunk_size=64,
        n_layers_main=6,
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
        num_loops=num_loops,
        block_size=1,
        path_window_size=128,
        attn_res_mode=attn_res_mode,
        ffn_subln=True,
        use_rfmoe=True,
        rfmoe_num_experts=8,
        rfmoe_expert_dim=256,
        rfmoe_rank=16,
        rfmoe_theta=0.01,
        rfmoe_backend="metal",
        rfmoe_norm_scores=True,
    )
    use_mod = num_loops > 1
    model = build_bitloom(
        cfg,
        main_cfg,
        span_conditioning=True,
        adaptive_looping=use_mod,
        identity_path_gate=use_mod,
        hard_concrete_gate=use_mod,
        mod_loop_capacity=0.5 if use_mod else None,
        hidden_loop_gate=use_mod,
    )
    # Restore legacy 1.0x w_down scale when testing baseline arm.
    if abs(wdown_scale - 0.01) > 1e-9:
        factor = wdown_scale / 0.01
        for blk in model.inner_main_network.backbone.blocks:
            if blk.moe is not None:
                for exp in blk.moe.experts:
                    exp.w_down.weight = exp.w_down.weight * factor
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
            mod_ratio_loss_weight=0.03 if use_mod else 0.0,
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
    eval_points = {500, steps}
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
                f"[{name:<18} {step_num:4d}/{steps}] ({step_num*bps_step/1e6:5.2f} MB, {wall:5.1f}s) | "
                f"tr_bpb={row['ce_loss']/math.log(2.0):.3f} comp={row['compression_ratio']:.1f}x "
                f"gate={row.get('loop_gate_mean', 0.0):.2f} gn={row['grad_norm']:.2f} "
                f"rf_d={row['rfmoe_density']:.3f} | {bps/1e3:.1f} KB/s",
                flush=True,
            )
        if step_num in eval_points:
            v = evaluate_domains_detailed(model, val_slices)
            d = v["domains"]
            val_logs.append(
                {
                    "step": step_num,
                    "overall_bpb": v["overall_bpb"],
                    "text_bpb": d["text"]["bpb"],
                    "math_bpb": d["math"]["bpb"],
                    "code_bpb": d["code"]["bpb"],
                    "comp": v["overall_total_comp"],
                }
            )
            print(
                f"  >>> [{name:<18}] EVAL @{step_num:4d}: VAL={v['overall_bpb']:.3f} "
                f"(T={d['text']['bpb']:.3f} M={d['math']['bpb']:.3f} C={d['code']['bpb']:.3f}) | "
                f"comp={v['overall_total_comp']:.2f}x",
                flush=True,
            )

    steady_bps = float(np.median(step_bps[30:])) if len(step_bps) > 30 else float(np.median(step_bps))
    peak_gib = mx.get_peak_memory() / (1024**3)

    # Diagnostic probes on the trained arm
    loop_curve: dict[int, float] = {}
    if num_loops > 1:
        for r in (1, 2, 3, 4):
            ov, _ = _eval_bpb_on_slices(model, val_slices, num_loops=r)
            loop_curve[r] = ov
    else:
        ov, _ = _eval_bpb_on_slices(model, val_slices, num_loops=1)
        loop_curve[1] = ov

    abl = _ablate_blocks(model, val_slices)
    cosines = _measure_loop_cosines(model, val_slices["text"][0])
    van_bps = _bench_decode(model, val_slices, max_new=160)

    print(
        f"[{name:<18} PROBE] R-curve={ {k: round(v, 4) for k, v in loop_curve.items()} } | "
        f"abl(pre={abl['delta_zero_prelude']:+.4f}, rec={abl['delta_zero_recurrent']:+.4f}, coda={abl['delta_zero_coda']:+.4f}) | "
        f"cos={[round(c, 4) for c in cosines]} | train={steady_bps/1e3:.1f} KB/s | dec={van_bps:.0f} B/s",
        flush=True,
    )
    del trainer, model
    mx.clear_cache()
    return {
        "name": name,
        "attn_res_mode": attn_res_mode,
        "wdown_scale": wdown_scale,
        "num_loops": num_loops,
        "params": n_params,
        "wall_s": wall,
        "steady_kbps": steady_bps / 1e3,
        "peak_gib": peak_gib,
        "final_val": val_logs[-1],
        "val_logs": val_logs,
        "loop_curve": {str(k): v for k, v in loop_curve.items()},
        "ablation": abl,
        "loop_cosines": cosines,
        "vanilla_bps": van_bps,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", type=Path, default=Path("runs/corpora/bitloom_mix_v1"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/bitloom_modloop_ab"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    train_files = [s["train_path"] for s in manifest["sources"]]
    val_slices = _load_val_slices(manifest, seq_len=args.seq_len, seqs_per_domain=16)

    arms = [
        ("baseline_kimi_r4", "kimi", 1.0, 4),
        ("kimi_wdown001_r4", "kimi", 0.01, 4),
        ("sandwich_w001_r4", "sandwich", 0.01, 4),
        ("sandwich_w001_r1", "sandwich", 0.01, 1),
    ]
    results = []
    for name, mode, wscale, loops in arms:
        results.append(
            _run_arm(
                name,
                attn_res_mode=mode,
                wdown_scale=wscale,
                num_loops=loops,
                train_files=train_files,
                val_slices=val_slices,
                steps=args.steps,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                seed=args.seed,
            )
        )

    out_json = args.out_dir / "results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json}", flush=True)


if __name__ == "__main__":
    main()
