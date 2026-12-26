"""Phase 4 Extensible RFMoE Experiment on trained BitLoom-RFMoE-Engram-MTP3.

Compares two continual-extension strategies on the frozen 2.10 GB base checkpoint
(``E=8 -> 10``, appending ``+2`` self-gating experts per RFMoE layer, base 100% frozen):
- **Arm A (Pure New-Domain):** Train appended experts on 100% French Wikipedia, then raise
  their bias into the cold tier.
- **Arm B (Contrastive Replay, Base Still 100% Frozen):** Train appended experts on 85%
  French + 15% Old (Text/Math/Code) so negative-domain CE gradients explicitly teach
  ``a_gate`` NOT to fire on old domains while specializing on French, then sweep cold bias.

Measures:
1. Exact ``0.0`` cold-append output perturbation and ``0`` mutated base parameters.
2. French Val BPB gain vs Old-domain (Text/Math/Code) retention across cold-bias shifts.
3. Appended-expert niche selectivity ratio (``fire_french / fire_old``).
4. Extended ``E=10`` checkpoint save/reload parity + 4-panel Phase 4 dashboard.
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
from benchmarks.train_multidomain_curve import DualCanvas, _draw_panel, _load_val_slices
from hnet.mlx_main import append_bitloom_rfmoe_experts
from hnet.mlx_train import HNetTrainingConfig, MLXHNetTrainer, load_hnet_model

_TRANSIENT_SUFFIXES = (
    "usage_ema",
    "last_usage",
    "last_fire_rate",
    "last_gate",
    "last_gate_mask",
    "last_density",
    "last_score_mean",
    "memory_m",
    "memory_z",
    "memory_valid",
    "memory_initialized",
)


class MixedByteCorpus:
    """Weighted mix of two ByteCorpora matching ByteCorpus's ``len()`` / ``batch()`` API."""

    def __init__(self, primary: ByteCorpus, replay: ByteCorpus, *, replay_frac: float = 0.15) -> None:
        self.primary = primary
        self.replay = replay
        self.replay_frac = float(replay_frac)
        self.seq_len = primary.seq_len
        self.offset = primary.offset
        self._rng = np.random.default_rng(12345)

    def __len__(self) -> int:
        return len(self.primary)

    def batch(self, indices: np.ndarray | list[int]) -> dict[str, np.ndarray]:
        idx_arr = np.asarray(indices, dtype=np.int64)
        n = int(idx_arr.size)
        n_rep = int(round(n * self.replay_frac))
        if n_rep <= 0:
            return self.primary.batch(idx_arr)
        n_pri = n - n_rep
        pri_b = self.primary.batch(idx_arr[:n_pri])
        rep_idx = self._rng.integers(0, len(self.replay), size=n_rep, dtype=np.int64)
        rep_b = self.replay.batch(rep_idx)
        return {
            "tokens": np.concatenate([pri_b["tokens"], rep_b["tokens"]], axis=0),
            "mask": np.concatenate([pri_b["mask"], rep_b["mask"]], axis=0),
        }


def _ensure_french_corpus(out_dir: Path, *, train_mb: float = 16.0, val_mb: float = 2.0) -> tuple[Path, Path]:
    train_path = out_dir / "train_wikipedia_fr.txt"
    val_path = out_dir / "val_wikipedia_fr.txt"
    if train_path.is_file() and val_path.is_file() and train_path.stat().st_size >= int(train_mb * 1024 * 1024 * 0.95):
        print(f"[corpus] Using cached French Wikipedia in {out_dir}", flush=True)
        return train_path, val_path

    from datasets import load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    val_target = int(val_mb * 1024 * 1024)
    train_target = int(train_mb * 1024 * 1024)
    t0 = time.perf_counter()
    ds = load_dataset("wikimedia/wikipedia", "20231101.fr", split="train", streaming=True)
    vb = tb = vd = td = 0
    with val_path.open("wb") as vf, train_path.open("wb") as tf:
        for row in ds:
            raw = row.get("text")
            if not isinstance(raw, str):
                continue
            text = raw.strip()
            if len(text) < 128:
                continue
            if len(text) > 65536:
                text = text[:65536]
            enc = text.encode("utf-8", errors="ignore") + b"\n\n"
            if vb < val_target:
                vf.write(enc)
                vb += len(enc)
                vd += 1
            elif tb < train_target:
                tf.write(enc)
                tb += len(enc)
                td += 1
            else:
                break
    print(
        f"[corpus] Downloaded French Wikipedia in {time.perf_counter()-t0:.1f}s: "
        f"train={tb/1e6:.2f} MB ({td:,} docs), val={vb/1e6:.2f} MB ({vd:,} docs)",
        flush=True,
    )
    return train_path, val_path


def _load_french_val_slices(val_path: Path, *, seq_len: int = 1024, seqs: int = 24, offset: int = 4) -> list[mx.array]:
    raw = val_path.read_bytes()
    batches: list[mx.array] = []
    stride = max(seq_len, (len(raw) - seq_len) // max(seqs, 1))
    rows = []
    for i in range(seqs):
        start = i * stride
        chunk = raw[start : start + seq_len]
        if len(chunk) < seq_len:
            break
        rows.append([offset + b for b in chunk])
        if len(rows) == 4:
            batches.append(mx.array(rows, dtype=mx.int32))
            rows = []
    if rows:
        batches.append(mx.array(rows, dtype=mx.int32))
    return batches


def _eval_domains_and_new_fire(
    model,
    domain_batches: dict[str, list[mx.array]],
    *,
    base_num_experts: int,
) -> dict:
    moes = [blk.moe for blk in model.inner_main_network.backbone.blocks if blk.moe is not None]
    prev_modes = [m.training for m in moes]
    try:
        model.eval()
        for m in moes:
            m.train()
        res: dict[str, dict] = {}
        for dom, batches in domain_batches.items():
            ce_sum = 0.0
            n_tok = 0
            base_fire_acc = 0.0
            new_fire_acc = 0.0
            new_gate_acc = 0.0
            tot_dens_acc = 0.0
            for xb in batches:
                out = model(xb, use_static_capacity=False)
                ce_sum += float(
                    mx.sum(nn.losses.cross_entropy(out.logits[:, :-1].astype(mx.float32), xb[:, 1:], reduction="none")).item()
                )
                n_tok += int(xb[:, 1:].size)
                mx.eval(
                    *[m.last_fire_rate for m in moes],
                    *[m.last_usage for m in moes],
                    *[m.last_density for m in moes],
                )
                bf = [float(mx.mean(m.last_fire_rate[:base_num_experts]).item()) for m in moes]
                nf = [
                    float(mx.mean(m.last_fire_rate[base_num_experts:]).item())
                    if len(m.experts) > base_num_experts
                    else 0.0
                    for m in moes
                ]
                ng = [
                    float(mx.mean(m.last_usage[base_num_experts:]).item())
                    if len(m.experts) > base_num_experts
                    else 0.0
                    for m in moes
                ]
                base_fire_acc += float(np.mean(bf))
                new_fire_acc += float(np.mean(nf))
                new_gate_acc += float(np.mean(ng))
                tot_dens_acc += float(np.mean([float(m.last_density.item()) for m in moes]))
            nb = max(len(batches), 1)
            res[dom] = {
                "bpb": (ce_sum / max(n_tok, 1)) / math.log(2.0),
                "base_fire": base_fire_acc / nb,
                "new_fire": new_fire_acc / nb,
                "new_gate_mean": new_gate_acc / nb,
                "total_density": tot_dens_acc / nb,
            }
        old_bpb = float(np.mean([res[d]["bpb"] for d in ("text", "math", "code")]))
        old_new_fire = float(np.mean([res[d]["new_fire"] for d in ("text", "math", "code")]))
        fr_new_fire = res["french"]["new_fire"]
        return {
            "old_overall_bpb": old_bpb,
            "french_bpb": res["french"]["bpb"],
            "old_new_expert_fire": old_new_fire,
            "french_new_expert_fire": fr_new_fire,
            "selectivity_ratio": fr_new_fire / max(old_new_fire, 1e-6),
            "domains": res,
        }
    finally:
        for m, pm in zip(moes, prev_modes):
            m.train(pm)


def _run_arm(
    name: str,
    *,
    ckpt_path: str,
    corpus,
    val_slices: dict[str, list[mx.array]],
    base_eval: dict,
    append_count: int,
    steps: int,
    batch_size: int,
    lr: float,
    diversity_coef: float,
    seed: int,
    save_ckpt_dir: Path | None = None,
) -> dict:
    print(f"\n================ ARM: {name} ================", flush=True)
    model = load_hnet_model(ckpt_path, dtype=mx.bfloat16)
    base_e = int(model.inner_main_network.main_config.rfmoe_num_experts)

    probe_x = val_slices["text"][0][0:1, :256]
    model.eval()
    probe_before = model(probe_x, use_static_capacity=False).logits
    mx.eval(probe_before)
    base_weights_before = {
        k: mx.array(v)
        for k, v in tree_flatten(model.parameters())
        if not k.endswith(_TRANSIENT_SUFFIXES)
    }

    mx.random.seed(seed)
    added = append_bitloom_rfmoe_experts(model, count=append_count, bias=1e4, freeze_existing=True)
    ext_e = int(model.inner_main_network.main_config.rfmoe_num_experts)
    model.eval()
    probe_cold = model(probe_x, use_static_capacity=False).logits
    mx.eval(probe_cold)
    cold_diff = float(mx.max(mx.abs(probe_before.astype(mx.float32) - probe_cold.astype(mx.float32))).item())
    n_train = int(sum(v.size for _, v in tree_flatten(model.trainable_parameters())))
    n_total = int(sum(v.size for _, v in tree_flatten(model.parameters())))
    print(
        f"[{name}] E={base_e}->{ext_e} | cold_diff={cold_diff:.1e} | "
        f"trainable={n_train/1e6:.2f}M/{n_total/1e6:.2f}M",
        flush=True,
    )
    assert cold_diff == 0.0

    # Initialize appended biases near moderate activation (1.5) so a_gate can easily push
    # negative-domain norms below threshold while keeping positive-domain norms above.
    init_bias = 1.5 if "contrastive" in name.lower() else 0.0
    for exp in added:
        exp.bias = mx.array([init_bias], dtype=mx.float32)
    mx.eval(*[exp.bias for exp in added])

    model.train()
    trainer = MLXHNetTrainer(
        model,
        corpus,
        HNetTrainingConfig(
            steps=steps,
            batch_size=batch_size,
            learning_rate=lr,
            fallback_learning_rate=lr * 0.5,
            weight_decay=0.02,
            warmup_steps=min(60, steps // 8),
            grad_clip=1.0,
            mud_eight_bit=True,
            mud_max_row_rms=0.5,
            compile_step=True,
            seed=seed,
            mod_ratio_loss_weight=0.0,
            ratio_loss_weight=0.0,
            mtp_loss_coef=0.0,
            rfmoe_bias_controller=False,
            rfmoe_density_lambda_init=0.0,
            rfmoe_locality_coef=0.0,
            rfmoe_diversity_coef=diversity_coef,
        ),
    )

    eval_steps = set(range(max(100, steps // 4), steps + 1, max(100, steps // 4))) | {steps}
    curve = [
        {"step": 0, "mb_seen": 0.0, "old_overall_bpb": base_eval["old_overall_bpb"], "french_bpb": base_eval["french_bpb"]}
    ]
    bps_step = batch_size * corpus.seq_len
    t0 = time.perf_counter()
    for s in range(steps):
        row = trainer.step(s)
        step_num = s + 1
        if step_num % 100 == 0 or step_num == 1:
            print(
                f"[{name} step {step_num:4d}/{steps}] ({step_num*bps_step/1e6:5.2f} MB, {time.perf_counter()-t0:5.1f}s) | "
                f"tr_bpb={row['ce_loss']/math.log(2.0):.3f} div={row['rfmoe_diversity']:.4f} gn={row['grad_norm']:.2f}",
                flush=True,
            )
        if step_num in eval_steps:
            ev = _eval_domains_and_new_fire(model, val_slices, base_num_experts=base_e)
            model.train()
            curve.append(
                {
                    "step": step_num,
                    "mb_seen": step_num * bps_step / 1e6,
                    "old_overall_bpb": ev["old_overall_bpb"],
                    "french_bpb": ev["french_bpb"],
                    "old_new_expert_fire": ev["old_new_expert_fire"],
                    "french_new_expert_fire": ev["french_new_expert_fire"],
                }
            )
            print(
                f"  >>> [{name}] step {step_num:4d} | French={ev['french_bpb']:.3f} "
                f"({ev['french_bpb']-base_eval['french_bpb']:+.3f}) | "
                f"Old={ev['old_overall_bpb']:.3f} ({ev['old_overall_bpb']-base_eval['old_overall_bpb']:+.4f}) | "
                f"new_fire(fr/old)={ev['french_new_expert_fire']:.3f}/{ev['old_new_expert_fire']:.3f} "
                f"(sel {ev['selectivity_ratio']:.2f}x)",
                flush=True,
            )

    after_params = dict(tree_flatten(model.parameters()))
    base_mutated = sum(
        1 for k, old_v in base_weights_before.items() if not bool(mx.array_equal(old_v, after_params[k]).item())
    )
    print(f"[{name}] Mutated frozen base parameters: {base_mutated} / {len(base_weights_before)}", flush=True)
    assert base_mutated == 0, f"{base_mutated} frozen base parameters mutated!"

    # Cold-tier bias shift sweep on ONLY the appended experts
    learned_b = [float(exp.bias.astype(mx.float32).item()) for exp in added]
    delta_biases = [0.0, 0.5, 1.0, 2.0, 3.0, 4.5, 6.0, 8.0, 11.0, 15.0, 25.0]
    sweep = []
    for db in delta_biases:
        for exp, b0 in zip(added, learned_b):
            exp.bias = mx.array([b0 + db], dtype=mx.float32)
        mx.eval(*[exp.bias for exp in added])
        ev = _eval_domains_and_new_fire(model, val_slices, base_num_experts=base_e)
        row = {
            "delta_bias": db,
            "old_overall_bpb": ev["old_overall_bpb"],
            "old_delta_bpb": ev["old_overall_bpb"] - base_eval["old_overall_bpb"],
            "french_bpb": ev["french_bpb"],
            "french_gain_bpb": base_eval["french_bpb"] - ev["french_bpb"],
            "old_new_expert_fire": ev["old_new_expert_fire"],
            "french_new_expert_fire": ev["french_new_expert_fire"],
            "selectivity_ratio": ev["selectivity_ratio"],
            "domains": {k: round(v["bpb"], 4) for k, v in ev["domains"].items()},
        }
        sweep.append(row)
        print(
            f"[{name} db={db:4.1f}] French={row['french_bpb']:.3f} (gain {row['french_gain_bpb']:+.3f}) | "
            f"Old={row['old_overall_bpb']:.3f} (delta {row['old_delta_bpb']:+.4f}) | "
            f"fire(fr/old)={row['french_new_expert_fire']:.3f}/{row['old_new_expert_fire']:.3f} "
            f"(sel {row['selectivity_ratio']:.2f}x)",
            flush=True,
        )

    safe_pts = [r for r in sweep if r["old_delta_bpb"] <= 0.005]
    best_op = max(safe_pts, key=lambda r: r["french_gain_bpb"]) if safe_pts else min(sweep, key=lambda r: r["old_delta_bpb"])

    reload_diff = None
    saved_path = None
    if save_ckpt_dir is not None:
        for exp, b0 in zip(added, learned_b):
            exp.bias = mx.array([b0 + best_op["delta_bias"]], dtype=mx.float32)
        mx.eval(*[exp.bias for exp in added])
        saved_path = str(trainer.save(save_ckpt_dir))
        reloaded = load_hnet_model(save_ckpt_dir, dtype=mx.bfloat16)
        assert reloaded.inner_main_network.main_config.rfmoe_num_experts == ext_e
        model.eval()
        reloaded.eval()
        ya = model(probe_x, use_static_capacity=False).logits
        yb = reloaded(probe_x, use_static_capacity=False).logits
        mx.eval(ya, yb)
        reload_diff = float(mx.max(mx.abs(ya.astype(mx.float32) - yb.astype(mx.float32))).item())
        print(f"[{name}] Saved {saved_path} (E={ext_e}), reload_max_diff={reload_diff:.1e}", flush=True)

    return {
        "name": name,
        "base_experts": base_e,
        "extended_experts": ext_e,
        "trainable_params": n_train,
        "total_params": n_total,
        "cold_append_max_diff": cold_diff,
        "base_mutated_params": base_mutated,
        "learned_new_biases": [round(b, 4) for b in learned_b],
        "train_eval_curve": curve,
        "cold_bias_sweep": sweep,
        "best_operating_point": best_op,
        "saved_checkpoint": saved_path,
        "reload_max_diff": reload_diff,
    }


def _render_dashboard(payload: dict, out_dir: Path) -> tuple[Path, Path]:
    c = DualCanvas(1480, 920)
    base = payload["base_eval"]
    arm_a = payload["arms"]["pure_new"]
    arm_b = payload["arms"]["contrastive_replay"]
    op_a = arm_a["best_operating_point"]
    op_b = arm_b["best_operating_point"]
    c.text(
        28,
        36,
        f"BitLoom Phase 4: Extensible RFMoE Cold-Expert Append (E=8 -> 10, Base 100% Frozen)",
        size=18,
        color="#f8fafc",
        bold=True,
    )
    c.text(
        28,
        58,
        f"Base: Old={base['old_overall_bpb']:.3f}, Fr={base['french_bpb']:.3f} | "
        f"Pure-New best: Fr {op_a['french_gain_bpb']:+.3f} (Old {op_a['old_delta_bpb']:+.4f}) | "
        f"Contrastive best: Fr {op_b['french_gain_bpb']:+.3f} (Old {op_b['old_delta_bpb']:+.4f})",
        size=13,
        color="#94a3b8",
    )

    pw, ph = 690, 375
    xs = [28, 762]
    ys = [84, 496]

    # Panel 1: French Val BPB vs Cold-Bias Shift (Arm A vs Arm B)
    dbs = [r["delta_bias"] for r in arm_a["cold_bias_sweep"]]
    _draw_panel(
        c,
        (xs[0], ys[0], xs[0] + pw, ys[0] + ph),
        title="1. New-Domain (French) Val BPB vs Cold-Bias Shift",
        xlabel="Appended-Expert Bias Shift (delta_b)",
        ylabel="French Val BPB",
        series=[
            {"x": dbs, "y": [r["french_bpb"] for r in arm_a["cold_bias_sweep"]], "color": "#f59e0b", "width": 2.4, "label": "Arm A: 100% French"},
            {"x": dbs, "y": [r["french_bpb"] for r in arm_b["cold_bias_sweep"]], "color": "#10b981", "width": 2.6, "label": "Arm B: 85% Fr + 15% Replay"},
        ],
        y_bounds=(
            min(min(r["french_bpb"] for r in arm_a["cold_bias_sweep"]), min(r["french_bpb"] for r in arm_b["cold_bias_sweep"])) - 0.02,
            base["french_bpb"] + 0.03,
        ),
        hlines=[(base["french_bpb"], "#64748b", f"base {base['french_bpb']:.3f}")],
        legend_pos="br",
    )

    # Panel 2: Old-Domain (Text/Math/Code) Val BPB vs Cold-Bias Shift
    _draw_panel(
        c,
        (xs[1], ys[0], xs[1] + pw, ys[0] + ph),
        title="2. Old-Domain (Text/Math/Code) Retention vs Cold-Bias Shift",
        xlabel="Appended-Expert Bias Shift (delta_b)",
        ylabel="Old-Domain Val BPB",
        series=[
            {"x": dbs, "y": [r["old_overall_bpb"] for r in arm_a["cold_bias_sweep"]], "color": "#f59e0b", "width": 2.4, "label": "Arm A: 100% French"},
            {"x": dbs, "y": [r["old_overall_bpb"] for r in arm_b["cold_bias_sweep"]], "color": "#10b981", "width": 2.6, "label": "Arm B: 85% Fr + 15% Replay"},
        ],
        y_bounds=(
            base["old_overall_bpb"] - 0.01,
            max(max(r["old_overall_bpb"] for r in arm_a["cold_bias_sweep"]), max(r["old_overall_bpb"] for r in arm_b["cold_bias_sweep"])) + 0.02,
        ),
        hlines=[(base["old_overall_bpb"], "#64748b", f"base {base['old_overall_bpb']:.3f}")],
        legend_pos="tr",
    )

    # Panel 3: Appended-Expert Niche Firing (Arm B Contrastive: French vs Old)
    _draw_panel(
        c,
        (xs[0], ys[1], xs[0] + pw, ys[1] + ph),
        title="3. Contrastive Self-Gating: Appended-Expert Fire Rate (New vs Old)",
        xlabel="Appended-Expert Bias Shift (delta_b)",
        ylabel="Mean Fire Rate (New Experts)",
        series=[
            {"x": dbs, "y": [r["french_new_expert_fire"] for r in arm_b["cold_bias_sweep"]], "color": "#10b981", "width": 2.6, "label": "Arm B fire on French (new)"},
            {"x": dbs, "y": [r["old_new_expert_fire"] for r in arm_b["cold_bias_sweep"]], "color": "#f43f5e", "width": 2.4, "label": "Arm B fire on T/M/C (old)"},
            {"x": dbs, "y": [r["old_new_expert_fire"] for r in arm_a["cold_bias_sweep"]], "color": "#f59e0b", "width": 1.8, "label": "Arm A fire on T/M/C (old)"},
        ],
        y_bounds=(0.0, 1.05),
        legend_pos="tr",
    )

    # Panel 4: Retention-Adaptation Pareto (Old Delta vs French Gain)
    _draw_panel(
        c,
        (xs[1], ys[1], xs[1] + pw, ys[1] + ph),
        title="4. Retention-Adaptation Pareto: French Gain vs Old-Domain Drift",
        xlabel="Old-Domain Val BPB Drift (0.000 = zero forgetting)",
        ylabel="French Val BPB Improvement (higher = better)",
        series=[
            {
                "x": [r["old_delta_bpb"] for r in arm_a["cold_bias_sweep"]],
                "y": [r["french_gain_bpb"] for r in arm_a["cold_bias_sweep"]],
                "color": "#f59e0b",
                "width": 2.4,
                "label": "Arm A: 100% French",
            },
            {
                "x": [r["old_delta_bpb"] for r in arm_b["cold_bias_sweep"]],
                "y": [r["french_gain_bpb"] for r in arm_b["cold_bias_sweep"]],
                "color": "#10b981",
                "width": 2.6,
                "label": "Arm B: 85% Fr + 15% Replay",
            },
        ],
        y_bounds=(
            -0.01,
            max(
                max(r["french_gain_bpb"] for r in arm_a["cold_bias_sweep"]),
                max(r["french_gain_bpb"] for r in arm_b["cold_bias_sweep"]),
                0.05,
            )
            * 1.15,
        ),
        legend_pos="br",
    )

    png_path = out_dir / "phase4_extensible_dashboard.png"
    svg_path = out_dir / "phase4_extensible_dashboard.svg"
    c.save(png_path, svg_path)
    return png_path, svg_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4 Extensible RFMoE cold-expert append experiment.")
    parser.add_argument("--ckpt", type=str, default="runs/bitloom_rfmoe_engram_2gb/ckpt_best")
    parser.add_argument("--base-corpus-dir", type=str, default="runs/corpora/bitloom_mix_v2_2gb")
    parser.add_argument("--new-corpus-dir", type=str, default="runs/corpora/bitloom_ext_french")
    parser.add_argument("--out-dir", type=str, default="runs/bitloom_rfmoe_engram_2gb")
    parser.add_argument("--append-count", type=int, default=2)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--diversity-coef", type=float, default=0.05)
    parser.add_argument("--replay-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fr_train, fr_val = _ensure_french_corpus(Path(args.new_corpus_dir), train_mb=16.0, val_mb=2.0)

    manifest = json.loads((Path(args.base_corpus_dir) / "manifest.json").read_text(encoding="utf-8"))
    val_slices = _load_val_slices(manifest, seq_len=args.seq_len, seqs_per_domain=24)

    print(f"=== Evaluating base checkpoint {args.ckpt} ===", flush=True)
    base_model = load_hnet_model(args.ckpt, dtype=mx.bfloat16)
    base_e = int(base_model.inner_main_network.main_config.rfmoe_num_experts)
    offset = int(base_model.config.offset)
    val_slices["french"] = _load_french_val_slices(fr_val, seq_len=args.seq_len, seqs=24, offset=offset)
    base_eval = _eval_domains_and_new_fire(base_model, val_slices, base_num_experts=base_e)
    print(
        f"[base E={base_e}] Old={base_eval['old_overall_bpb']:.3f} "
        f"(T={base_eval['domains']['text']['bpb']:.3f} M={base_eval['domains']['math']['bpb']:.3f} "
        f"C={base_eval['domains']['code']['bpb']:.3f}) | French={base_eval['french_bpb']:.3f}",
        flush=True,
    )
    del base_model
    mx.clear_cache()

    fr_corpus = ByteCorpus([fr_train], seq_len=args.seq_len, offset=offset)
    old_corpus = ByteCorpus(manifest["train_files"], seq_len=args.seq_len, offset=offset)
    mix_corpus = MixedByteCorpus(fr_corpus, old_corpus, replay_frac=args.replay_frac)

    arm_a = _run_arm(
        "pure_new",
        ckpt_path=args.ckpt,
        corpus=fr_corpus,
        val_slices=val_slices,
        base_eval=base_eval,
        append_count=args.append_count,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        diversity_coef=args.diversity_coef,
        seed=args.seed,
        save_ckpt_dir=None,
    )
    arm_b = _run_arm(
        "contrastive_replay",
        ckpt_path=args.ckpt,
        corpus=mix_corpus,
        val_slices=val_slices,
        base_eval=base_eval,
        append_count=args.append_count,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        diversity_coef=args.diversity_coef,
        seed=args.seed,
        save_ckpt_dir=out_dir / "ckpt_ext_french_e10",
    )

    payload = {
        "checkpoint": args.ckpt,
        "base_eval": base_eval,
        "arms": {"pure_new": arm_a, "contrastive_replay": arm_b},
    }
    json_path = out_dir / "phase4_extensible.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    png_path, _ = _render_dashboard(payload, out_dir)
    print(f"\nSaved Phase 4 results -> {json_path}, {png_path}", flush=True)


if __name__ == "__main__":
    main()
