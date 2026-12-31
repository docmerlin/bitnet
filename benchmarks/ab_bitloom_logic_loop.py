"""Controlled 5-arm A/B testing BitLoom recurrent looping on NC^1 logic tasks.

Benchmarks BitLoom's looped `MLXBitNet` core (PaTH-FoX + HyperConnections
`loop_hc` + Cautious MUD, 4-layer core: 1 prelude + 2 recurrent + 1 coda ->
R=1 is 4 effective layers, R=4 is 10 effective layers) across three zero-CoT
logic tasks where effective circuit depth directly governs solvability:

  1. bool_tree  (2-way, chance 50.0%): NC^1-complete nested boolean logic tree
     evaluation (`&`, `|`, `^`, `!&`, `!|`, `!^`), ID depths 1..5, OOD 6..7.
  2. arith_tree (7-way, chance 14.3%): nested modular arithmetic expression
     trees mod 7 (`+`, `-`, `*`), ID depths 1..4, OOD 5..6.
     (bool_tree + arith_tree share a unified parenthesis-tree grammar & model.)
  3. d4_group   (8-way, chance 12.5%): non-abelian dihedral group D_4 word
     composition over lengths 1..16 (ID) and 20, 24 (OOD).

Compares five parameter-matched arms:
  1. r1_flat         : sandwich AttnRes, R=1 (4 effective layers, no looping)
  2. r4_dense_kimi   : kimi AttnRes,     R=4, dense (tests kimi loop collapse)
  3. r4_dense_sand   : sandwich AttnRes, R=4, dense (pure recurrent depth)
  4. r4_mod_sand     : sandwich AttnRes, R=4, MoD-Loop 50% sparse gating
  5. r4_deepsup_sand : sandwich AttnRes, R=4, dense + deep supervision r=1..4

Measures exact per-depth ID & OOD accuracy, eval-time loop scaling R=1..8,
loop stream cosines, and training speed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, os.getcwd())

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from hnet.mlx_train import clip_gradients
from mlx_model import MLXBitNet, MLXBitNetConfig
from mlx_optim import CMUD

# ---------------------------------------------------------------------------
# Benchmark 1: Unified Logic & Modular Arithmetic Expression Trees
# Vocab (size 24):
#   0=PAD, 1..7=digits 0..6 (bool uses 1="0", 2="1"),
#   8="(", 9=")", 10="&", 11="|", 12="^", 13="!",
#   14="+", 15="-", 16="*", 17="=BOOL", 18="=MOD7"
# Targets: class 0..1 for bool_tree, class 0..6 for arith_tree (logits[..., :7])
# ---------------------------------------------------------------------------
_T_PAD = 0
_T_LP, _T_RP = 8, 9
_T_AND, _T_OR, _T_XOR, _T_NOT = 10, 11, 12, 13
_T_ADD, _T_SUB, _T_MUL = 14, 15, 16
_T_EQ_BOOL, _T_EQ_MOD7 = 17, 18

BOOL_TRAIN_DEPTHS = (1, 2, 3, 4, 5)
BOOL_EVAL_DEPTHS = (1, 2, 3, 4, 5, 6, 7)      # 6, 7 = OOD
ARITH_TRAIN_DEPTHS = (1, 2, 3, 4)
ARITH_EVAL_DEPTHS = (1, 2, 3, 4, 5, 6)        # 5, 6 = OOD


def _gen_bool_tree(rng: random.Random, depth: int) -> tuple[list[int], int]:
    if depth == 0:
        v = rng.randint(0, 1)
        return [1 + v], v
    op = rng.choice(("&", "|", "^", "!&", "!|", "!^"))
    if depth == 1:
        lt, lv = _gen_bool_tree(rng, 0)
        rt, rv = _gen_bool_tree(rng, 0)
    else:
        d1 = depth - 1
        d2 = rng.randint(0, depth - 1)
        if rng.random() < 0.5:
            d1, d2 = d2, d1
        lt, lv = _gen_bool_tree(rng, d1)
        rt, rv = _gen_bool_tree(rng, d2)
    if op == "&":
        return [_T_LP, *lt, _T_AND, *rt, _T_RP], lv & rv
    if op == "|":
        return [_T_LP, *lt, _T_OR, *rt, _T_RP], lv | rv
    if op == "^":
        return [_T_LP, *lt, _T_XOR, *rt, _T_RP], lv ^ rv
    if op == "!&":
        return [_T_NOT, _T_LP, *lt, _T_AND, *rt, _T_RP], 1 - (lv & rv)
    if op == "!|":
        return [_T_NOT, _T_LP, *lt, _T_OR, *rt, _T_RP], 1 - (lv | rv)
    return [_T_NOT, _T_LP, *lt, _T_XOR, *rt, _T_RP], 1 - (lv ^ rv)


def _gen_arith_tree(rng: random.Random, depth: int) -> tuple[list[int], int]:
    if depth == 0:
        v = rng.randrange(7)
        return [1 + v], v
    op = rng.choice(("+", "-", "*"))
    if depth == 1:
        lt, lv = _gen_arith_tree(rng, 0)
        rt, rv = _gen_arith_tree(rng, 0)
    else:
        d1 = depth - 1
        d2 = rng.randint(0, depth - 1)
        if rng.random() < 0.5:
            d1, d2 = d2, d1
        lt, lv = _gen_arith_tree(rng, d1)
        rt, rv = _gen_arith_tree(rng, d2)
    if op == "+":
        return [_T_LP, *lt, _T_ADD, *rt, _T_RP], (lv + rv) % 7
    if op == "-":
        return [_T_LP, *lt, _T_SUB, *rt, _T_RP], (lv - rv) % 7
    return [_T_LP, *lt, _T_MUL, *rt, _T_RP], (lv * rv) % 7


def sample_tree_batch(
    rng: random.Random,
    batch_size: int,
    *,
    kind: str = "mixed",
    depths: tuple[int, ...] | None = None,
    max_len: int = 64,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    toks = np.full((batch_size, max_len), _T_PAD, dtype=np.int32)
    pos = np.zeros((batch_size,), dtype=np.int32)
    ans = np.zeros((batch_size,), dtype=np.int32)
    is_bool = np.zeros((batch_size,), dtype=np.bool_)
    for b in range(batch_size):
        use_bool = (kind == "bool") or (kind == "mixed" and (b % 2 == 0))
        is_bool[b] = use_bool
        d_choices = depths if depths is not None else (BOOL_TRAIN_DEPTHS if use_bool else ARITH_TRAIN_DEPTHS)
        for _ in range(64):
            d = rng.choice(d_choices)
            if use_bool:
                seq, v = _gen_bool_tree(rng, d)
                seq = [*seq, _T_EQ_BOOL]
            else:
                seq, v = _gen_arith_tree(rng, d)
                seq = [*seq, _T_EQ_MOD7]
            if len(seq) <= max_len:
                break
        else:
            seq = seq[: max_len - 1] + ([_T_EQ_BOOL] if use_bool else [_T_EQ_MOD7])
        toks[b, : len(seq)] = seq
        pos[b] = len(seq) - 1
        ans[b] = v
    return mx.array(toks), mx.array(pos), mx.array(ans), mx.array(is_bool)


# ---------------------------------------------------------------------------
# Benchmark 2: Non-Abelian Dihedral Group D_4 State Machine (8 elements)
# Elements: (rot in 0..3, flip in 0..1) -> id = rot + 4*flip
# Multiplication: (r1, f1) * (r2, f2) = ((r1 + (-1)^f1 * r2) % 4, f1 ^ f2)
# ---------------------------------------------------------------------------
def _build_d4() -> np.ndarray:
    mul = np.zeros((8, 8), dtype=np.int32)
    for r1 in range(4):
        for f1 in range(2):
            i = r1 + 4 * f1
            for r2 in range(4):
                for f2 in range(2):
                    j = r2 + 4 * f2
                    r = (r1 + (r2 if f1 == 0 else -r2)) % 4
                    f = f1 ^ f2
                    mul[i, j] = r + 4 * f
    return mul


D4_MUL = _build_d4()


def sample_d4_batch(rng: random.Random, batch_size: int, seq_len: int) -> tuple[mx.array, mx.array]:
    g = np.array([[rng.randrange(8) for _ in range(seq_len)] for _ in range(batch_size)], dtype=np.int32)
    y = np.zeros((batch_size, seq_len), dtype=np.int32)
    for b in range(batch_size):
        cur = int(g[b, 0])
        y[b, 0] = cur
        for t in range(1, seq_len):
            cur = int(D4_MUL[cur, int(g[b, t])])
            y[b, t] = cur
    return mx.array(g), mx.array(y)


# ---------------------------------------------------------------------------
# MoD-Loop wrapper & Deep-Supervision forward helpers on MLXBitNet
# ---------------------------------------------------------------------------
class _MoDLoopGate(nn.Module):
    """Per-token hidden loop gate (matching BitLoom's hidden_loop_gate)."""

    def __init__(self, hidden_size: int, num_loops: int, *, temp: float = 0.5) -> None:
        super().__init__()
        self.num_loops = int(num_loops)
        self.temp = float(temp)
        extra = max(self.num_loops - 1, 1)
        self.proj = nn.Linear(hidden_size, extra, bias=True)
        self.proj.weight = mx.zeros((extra, hidden_size), dtype=mx.float32)
        self.proj.bias = mx.zeros((extra,), dtype=mx.float32)

    def __call__(self, h0: mx.array, *, num_loops: int | None = None) -> tuple[mx.array, mx.array]:
        loops = self.num_loops if num_loops is None else int(num_loops)
        b, l, _ = h0.shape
        ones = mx.ones((b, l, 1), dtype=mx.float32)
        if loops <= 1:
            return ones, ones
        logits = self.proj(h0.astype(self.proj.weight.dtype)).astype(mx.float32)
        extra_needed = loops - 1
        if logits.shape[-1] < extra_needed:
            pad = mx.broadcast_to(logits[:, :, -1:], (b, l, extra_needed - logits.shape[-1]))
            logits = mx.concatenate([logits, pad], axis=-1)
        else:
            logits = logits[:, :, :extra_needed]
        soft = mx.sigmoid(logits / self.temp)
        hard = (soft >= 0.5).astype(mx.float32)
        ste = hard + (soft - mx.stop_gradient(soft))
        return mx.concatenate([ones, ste], axis=-1), mx.concatenate([ones, soft], axis=-1)


class _LoopedLogicModel(nn.Module):
    """Thin container pairing MLXBitNet with an optional MoD-Loop gate."""

    def __init__(self, config: MLXBitNetConfig, *, use_mod: bool = False) -> None:
        super().__init__()
        self.backbone = MLXBitNet(config)
        self.use_mod = bool(use_mod and config.num_loops > 1)
        self.mod_gate = _MoDLoopGate(config.hidden_size, config.num_loops) if self.use_mod else None

    def forward_logits(
        self,
        tokens: mx.array,
        *,
        num_loops: int | None = None,
        mod_aux_out: dict | None = None,
        static_mod: bool = True,
    ) -> mx.array:
        bb = self.backbone
        if self.use_mod and self.mod_gate is not None:
            loops = bb.config.num_loops if num_loops is None else int(num_loops)
            h = bb.hidden_states(
                tokens,
                num_loops=loops,
                loop_gate_fn=lambda h0: self.mod_gate(h0, num_loops=loops),
                identity_path_gate=True,
                mod_loop_capacity=0.5,
                mod_loop_threshold=0.5,
                mod_static_capacity=static_mod,
                mod_capacity_align=8,
                mod_aux_out=mod_aux_out,
            )
            return bb.lm_head(h)
        if num_loops is not None and num_loops != bb.config.num_loops:
            h = bb.hidden_states(tokens, num_loops=num_loops)
            return bb.lm_head(h)
        return bb(tokens)

    def forward_all_loops(self, tokens: mx.array) -> list[mx.array]:
        """Return per-loop logits `[logits_r0, ..., logits_r{R-1}]` for deep supervision."""
        bb = self.backbone
        x = bb.subln(bb.embedding(tokens))
        n_pre = bb.config.num_prelude_layers
        n_rec = bb.config.num_recurrent_layers
        x = bb._run_block_stack(bb.blocks[:n_pre], x, tokens, None, True, False, None, persist_memory=False)
        streams = bb.loop_hc.expand(x)
        all_logits: list[mx.array] = []
        loops = bb.config.num_loops
        coda_blocks = bb.blocks[n_pre + n_rec :]
        for r in range(loops):
            xin, post, res = bb.loop_hc.project_in(streams)
            x_rec = bb._run_block_stack(
                bb.blocks[n_pre : n_pre + n_rec],
                xin,
                tokens,
                None,
                r == loops - 1,
                False,
                None,
                persist_memory=False,
            )
            out = x_rec + bb.loop_hc.loop_embed.weight[min(r, 63)].astype(x_rec.dtype)
            streams = bb.loop_hc.write_back(streams, out, post, res)
            h = bb.loop_hc.fold(streams)
            h = bb._run_block_stack(coda_blocks, h, tokens, None, True, False, None, persist_memory=False)
            h = bb.norm(h)
            all_logits.append(bb.lm_head(h))
        return all_logits


def _measure_cosines(model: _LoopedLogicModel, sample_tokens: mx.array) -> list[float]:
    bb = model.backbone
    if bb.config.num_loops <= 1 or bb.config.num_recurrent_layers == 0:
        return []
    model.eval()
    x = bb.subln(bb.embedding(sample_tokens))
    n_pre = bb.config.num_prelude_layers
    n_rec = bb.config.num_recurrent_layers
    x = bb._run_block_stack(bb.blocks[:n_pre], x, sample_tokens, None, True, False, None, persist_memory=False)
    streams = bb.loop_hc.expand(x)
    fold0 = None
    cosines: list[float] = []
    for r in range(bb.config.num_loops):
        xin, post, res = bb.loop_hc.project_in(streams)
        x_rec = bb._run_block_stack(
            bb.blocks[n_pre : n_pre + n_rec],
            xin,
            sample_tokens,
            None,
            r == bb.config.num_loops - 1,
            False,
            None,
            persist_memory=False,
        )
        out = x_rec + bb.loop_hc.loop_embed.weight[min(r, 63)].astype(x_rec.dtype)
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


def _count_params(model: nn.Module) -> int:
    return int(sum(v.size for _, v in tree_flatten(model.trainable_parameters())))


def _cosine_lrs(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return float(step + 1) / max(warmup, 1)
    prog = float(step - warmup) / max(total - warmup, 1)
    return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))


# ---------------------------------------------------------------------------
# Benchmark Runners
# ---------------------------------------------------------------------------
def run_trees_arm(
    arm: str,
    *,
    num_loops: int,
    attn_res_mode: str,
    use_mod: bool,
    deep_sup: bool,
    steps: int,
    batch_size: int,
    max_len: int,
    eval_sets: dict[str, dict[int, tuple[mx.array, mx.array, mx.array]]],
    seed: int,
) -> dict:
    mx.random.seed(seed)
    mx.reset_peak_memory()
    cfg = MLXBitNetConfig(
        vocab_size=24,
        hidden_size=128,
        num_attention_heads=4,
        intermediate_size=320,
        num_prelude_layers=1,
        num_recurrent_layers=2,
        num_coda_layers=1,
        num_loops=num_loops,
        block_size=1,
        path_window_size=max_len,
        attn_res_mode=attn_res_mode,
        ffn_subln=True,
        use_engram=False,
        mtp_depth=0,
    )
    model = _LoopedLogicModel(cfg, use_mod=use_mod)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    n_params = _count_params(model)

    peak_lr = 3.0e-3
    warmup = min(120, max(40, steps // 15))
    opt = CMUD(
        mud_learning_rate=peak_lr,
        fallback_learning_rate=1.0e-3,
        weight_decay=0.01,
        mud_eight_bit=True,
        mud_momentum_start=0.85,
        mud_max_row_rms=0.5,
    )
    opt.init(model.trainable_parameters())
    row_idx = mx.arange(batch_size, dtype=mx.int32)
    ds_weights = (0.15, 0.25, 0.40, 1.00)

    def _ce_for_logits(logits: mx.array, pos: mx.array, tgt: mx.array, is_bool: mx.array) -> mx.array:
        al = logits[row_idx, pos, :7].astype(mx.float32)
        # Mask logits 2..6 to -1e9 on bool examples so bool loss is exact 2-way CE.
        col_mask = (mx.arange(7, dtype=mx.int32)[None, :] >= 2) & is_bool[:, None]
        al = mx.where(col_mask, mx.array(-1e9, dtype=mx.float32), al)
        return mx.mean(nn.losses.cross_entropy(al, tgt, reduction="none"))

    def loss_fn(toks: mx.array, pos: mx.array, tgt: mx.array, is_bool: mx.array):
        if deep_sup and num_loops > 1:
            all_lg = model.forward_all_loops(toks)
            total_ce = mx.array(0.0, dtype=mx.float32)
            w_sum = 0.0
            for r, lg in enumerate(all_lg):
                w = ds_weights[min(r, len(ds_weights) - 1)]
                total_ce = total_ce + w * _ce_for_logits(lg, pos, tgt, is_bool)
                w_sum += w
            final_ce = _ce_for_logits(all_lg[-1], pos, tgt, is_bool)
            return total_ce / w_sum, final_ce
        mod_aux: dict = {}
        lg = model.forward_logits(toks, mod_aux_out=mod_aux if use_mod else None, static_mod=True)
        ce = _ce_for_logits(lg, pos, tgt, is_bool)
        loss = ce
        if use_mod and "ratio_loss" in mod_aux:
            loss = loss + 0.03 * mod_aux["ratio_loss"]
        return loss, ce

    vg = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt.state]

    def _raw_step(toks, pos, tgt, is_bool, lrs, mom):
        (loss, ce), grads = vg(toks, pos, tgt, is_bool)
        grads, gn = clip_gradients(grads, 1.0)
        opt.set_lr_multiplier(lrs)
        opt.set_mud_momentum(mom)
        opt.update(model, grads)
        return loss, ce, gn

    step_fn = mx.compile(_raw_step, inputs=state, outputs=state)

    def _eval(loops_override: int | None = None) -> dict:
        model.eval()
        out_ev: dict[str, dict[str, float]] = {"bool": {}, "arith": {}}
        for kind, n_cls in (("bool", 2), ("arith", 7)):
            for d, (ex, ep, ey) in eval_sets[kind].items():
                erow = mx.arange(ex.shape[0], dtype=mx.int32)
                lg = model.forward_logits(ex, num_loops=loops_override, static_mod=False)
                al = lg[erow, ep, :n_cls].astype(mx.float32)
                acc = float(mx.mean((mx.argmax(al, axis=-1) == ey).astype(mx.float32)).item())
                out_ev[kind][str(d)] = acc
        model.train()
        b_id = float(np.mean([out_ev["bool"][str(d)] for d in BOOL_TRAIN_DEPTHS]))
        b_ood = float(np.mean([out_ev["bool"][str(d)] for d in (6, 7)]))
        a_id = float(np.mean([out_ev["arith"][str(d)] for d in ARITH_TRAIN_DEPTHS]))
        a_ood = float(np.mean([out_ev["arith"][str(d)] for d in (5, 6)]))
        return {
            "bool_id": b_id,
            "bool_ood": b_ood,
            "arith_id": a_id,
            "arith_ood": a_ood,
            "overall_id": 0.5 * (b_id + a_id),
            "overall_ood": 0.5 * (b_ood + a_ood),
            "per_depth": out_ev,
        }

    rng = random.Random(seed)
    t0 = time.perf_counter()
    step_dts: list[float] = []
    checkpoints = {steps // 2, steps}
    final_ev = None
    for s in range(steps):
        ts = time.perf_counter()
        toks, pos, tgt, is_bool = sample_tree_batch(rng, batch_size, kind="mixed", max_len=max_len)
        lrs = _cosine_lrs(s, steps, warmup)
        mom = opt.momentum_at(s, warmup)
        loss, ce, gn = step_fn(
            toks, pos, tgt, is_bool, mx.array(lrs, mx.float32), mx.array(mom, mx.float32)
        )
        mx.eval(loss, ce, gn, state)
        step_dts.append(time.perf_counter() - ts)
        if (s + 1) in checkpoints:
            ev = _eval()
            final_ev = ev
            print(
                f"  [trees/{arm:<16} @{s+1:4d}] ({time.perf_counter()-t0:5.1f}s) "
                f"ce={float(ce.item()):.3f} | "
                f"Bool ID={ev['bool_id']*100:5.1f}% OOD={ev['bool_ood']*100:5.1f}% | "
                f"Arith ID={ev['arith_id']*100:5.1f}% OOD={ev['arith_ood']*100:5.1f}%",
                flush=True,
            )

    probe_rs = (1, 2, 3, 4, 6, 8) if num_loops > 1 else (1,)
    loop_curve = {}
    for r in probe_rs:
        ev_r = _eval(loops_override=r)
        loop_curve[str(r)] = {
            "bool_id": ev_r["bool_id"],
            "bool_ood": ev_r["bool_ood"],
            "arith_id": ev_r["arith_id"],
            "arith_ood": ev_r["arith_ood"],
            "overall_id": ev_r["overall_id"],
            "overall_ood": ev_r["overall_ood"],
        }
    cosines = _measure_cosines(model, eval_sets["arith"][4][0][:16])
    steady_sps = 1.0 / float(np.median(step_dts[30:])) if len(step_dts) > 30 else 1.0 / float(np.median(step_dts))
    peak_gib = mx.get_peak_memory() / (1024**3)

    assert final_ev is not None
    print(
        f"    -> Bool  depths: { {d: round(v*100, 1) for d, v in final_ev['per_depth']['bool'].items()} }\n"
        f"    -> Arith depths: { {d: round(v*100, 1) for d, v in final_ev['per_depth']['arith'].items()} }\n"
        f"    -> R-curve ID  : { {r: round(v['overall_id']*100, 1) for r, v in loop_curve.items()} } | "
        f"OOD: { {r: round(v['overall_ood']*100, 1) for r, v in loop_curve.items()} } | "
        f"cos={[round(c, 4) for c in cosines]} | {steady_sps:.1f} st/s",
        flush=True,
    )
    del opt, model
    mx.clear_cache()
    return {
        "arm": arm,
        "params": n_params,
        "wall_s": time.perf_counter() - t0,
        "steady_sps": steady_sps,
        "peak_gib": peak_gib,
        "final": final_ev,
        "loop_curve": loop_curve,
        "cosines": cosines,
    }


def run_d4_arm(
    arm: str,
    *,
    num_loops: int,
    attn_res_mode: str,
    use_mod: bool,
    deep_sup: bool,
    steps: int,
    batch_size: int,
    eval_x: mx.array,
    eval_y: mx.array,
    seed: int,
) -> dict:
    mx.random.seed(seed)
    mx.reset_peak_memory()
    cfg = MLXBitNetConfig(
        vocab_size=16,
        hidden_size=128,
        num_attention_heads=4,
        intermediate_size=320,
        num_prelude_layers=1,
        num_recurrent_layers=2,
        num_coda_layers=1,
        num_loops=num_loops,
        block_size=1,
        path_window_size=32,
        attn_res_mode=attn_res_mode,
        ffn_subln=True,
        use_engram=False,
        mtp_depth=0,
    )
    model = _LoopedLogicModel(cfg, use_mod=use_mod)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())

    peak_lr = 3.0e-3
    warmup = min(80, max(20, steps // 12))
    opt = CMUD(
        mud_learning_rate=peak_lr,
        fallback_learning_rate=1.0e-3,
        weight_decay=0.01,
        mud_eight_bit=True,
        mud_momentum_start=0.85,
        mud_max_row_rms=0.5,
    )
    opt.init(model.trainable_parameters())
    ds_weights = (0.15, 0.25, 0.40, 1.00)

    def loss_fn(x: mx.array, y: mx.array):
        if deep_sup and num_loops > 1:
            all_lg = model.forward_all_loops(x)
            total = mx.array(0.0, dtype=mx.float32)
            w_sum = 0.0
            for r, lg in enumerate(all_lg):
                w = ds_weights[min(r, len(ds_weights) - 1)]
                total = total + w * mx.mean(nn.losses.cross_entropy(lg[:, :, :8].astype(mx.float32), y, reduction="none"))
                w_sum += w
            final_ce = mx.mean(nn.losses.cross_entropy(all_lg[-1][:, :, :8].astype(mx.float32), y, reduction="none"))
            return total / w_sum, final_ce
        mod_aux: dict = {}
        lg = model.forward_logits(x, mod_aux_out=mod_aux if use_mod else None, static_mod=True)
        ce = mx.mean(nn.losses.cross_entropy(lg[:, :, :8].astype(mx.float32), y, reduction="none"))
        loss = ce
        if use_mod and "ratio_loss" in mod_aux:
            loss = loss + 0.03 * mod_aux["ratio_loss"]
        return loss, ce

    vg = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt.state]

    def _raw_step(x, y, lrs, mom):
        (loss, ce), grads = vg(x, y)
        grads, gn = clip_gradients(grads, 1.0)
        opt.set_lr_multiplier(lrs)
        opt.set_mud_momentum(mom)
        opt.update(model, grads)
        return loss, ce, gn

    step_fn = mx.compile(_raw_step, inputs=state, outputs=state)

    def _eval(loops_override: int | None = None) -> dict:
        model.eval()
        lg = model.forward_logits(eval_x, num_loops=loops_override, static_mod=False)[:, :, :8].astype(mx.float32)
        preds = mx.argmax(lg, axis=-1)
        per_len = {
            str(t): float(mx.mean((preds[:, t - 1] == eval_y[:, t - 1]).astype(mx.float32)).item())
            for t in (2, 4, 8, 12, 16, 20, 24)
        }
        model.train()
        id_acc = float(np.mean([per_len[str(t)] for t in (2, 4, 8, 12, 16)]))
        ood_acc = float(np.mean([per_len[str(t)] for t in (20, 24)]))
        return {"id_acc": id_acc, "ood_acc": ood_acc, "per_len": per_len}

    rng = random.Random(seed + 77)
    t0 = time.perf_counter()
    for s in range(steps):
        x, y = sample_d4_batch(rng, batch_size, seq_len=16)
        lrs = _cosine_lrs(s, steps, warmup)
        mom = opt.momentum_at(s, warmup)
        loss, ce, gn = step_fn(x, y, mx.array(lrs, mx.float32), mx.array(mom, mx.float32))
        mx.eval(loss, ce, gn, state)

    final_ev = _eval()
    probe_rs = (1, 2, 3, 4, 6, 8) if num_loops > 1 else (1,)
    loop_curve = {str(r): _eval(loops_override=r) for r in probe_rs}
    cosines = _measure_cosines(model, eval_x[:16, :16])
    print(
        f"  [d4/{arm:<16} @{steps:4d}] ({time.perf_counter()-t0:4.1f}s) "
        f"ID={final_ev['id_acc']*100:5.1f}% OOD={final_ev['ood_acc']*100:5.1f}% | "
        f"lens={ {k: round(v*100, 1) for k, v in final_ev['per_len'].items()} } | "
        f"R-ID={ {r: round(v['id_acc']*100, 1) for r, v in loop_curve.items()} } | "
        f"cos={[round(c, 4) for c in cosines]}",
        flush=True,
    )
    del opt, model
    mx.clear_cache()
    return {
        "arm": arm,
        "wall_s": time.perf_counter() - t0,
        "final": final_ev,
        "loop_curve": {r: {"id_acc": v["id_acc"], "ood_acc": v["ood_acc"]} for r, v in loop_curve.items()},
        "cosines": cosines,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tree-steps", type=int, default=1600)
    ap.add_argument("--d4-steps", type=int, default=700)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=Path("runs/bitloom_logic_loop_ab"))
    ap.add_argument("--tree-arms", nargs="*", default=None)
    ap.add_argument("--d4-arms", nargs="*", default=None)
    ap.add_argument(
        "--arms",
        nargs="+",
        default=["r1_flat", "r4_dense_kimi", "r4_dense_sand", "r4_mod_sand", "r4_deepsup_sand"],
    )
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tree_arms = args.arms if args.tree_arms is None else args.tree_arms
    d4_arms = args.arms if args.d4_arms is None else args.d4_arms

    arm_specs = {
        "r1_flat": dict(num_loops=1, attn_res_mode="sandwich", use_mod=False, deep_sup=False),
        "r4_dense_kimi": dict(num_loops=4, attn_res_mode="kimi", use_mod=False, deep_sup=False),
        "r4_dense_sand": dict(num_loops=4, attn_res_mode="sandwich", use_mod=False, deep_sup=False),
        "r4_mod_sand": dict(num_loops=4, attn_res_mode="sandwich", use_mod=True, deep_sup=False),
        "r4_deepsup_sand": dict(num_loops=4, attn_res_mode="sandwich", use_mod=False, deep_sup=True),
    }

    erng = random.Random(99991)
    tree_eval = {
        "bool": {d: sample_tree_batch(erng, 192, kind="bool", depths=(d,), max_len=args.max_len)[:3] for d in BOOL_EVAL_DEPTHS},
        "arith": {d: sample_tree_batch(erng, 192, kind="arith", depths=(d,), max_len=args.max_len)[:3] for d in ARITH_EVAL_DEPTHS},
    }
    d4_eval_x, d4_eval_y = sample_d4_batch(erng, 256, seq_len=24)

    tree_results = []
    if tree_arms:
        print("================ BENCHMARK 1: NC^1 LOGIC & MOD-7 TREES ================", flush=True)
        for arm in tree_arms:
            tree_results.append(
                run_trees_arm(
                    arm,
                    **arm_specs[arm],
                    steps=args.tree_steps,
                    batch_size=args.batch_size,
                    max_len=args.max_len,
                    eval_sets=tree_eval,
                    seed=args.seed,
                )
            )

    d4_results = []
    if d4_arms:
        print("\n================ BENCHMARK 2: NON-ABELIAN D_4 GROUP LOGIC ================", flush=True)
        for arm in d4_arms:
            d4_results.append(
                run_d4_arm(
                    arm,
                    **arm_specs[arm],
                    steps=args.d4_steps,
                    batch_size=args.batch_size,
                    eval_x=d4_eval_x,
                    eval_y=d4_eval_y,
                    seed=args.seed,
                )
            )

    payload = {"trees": tree_results, "d4": d4_results}
    out_json = args.out_dir / "results.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if tree_results and d4_results and len(tree_results) == len(d4_results):
        print("\n================ FINAL LOOPING-ON-LOGIC SUMMARY ================", flush=True)
        print(
            f"{'Arm':<16} {'BoolID':>7} {'BoolOOD':>8} {'ArithID':>8} {'ArithOOD':>9} "
            f"{'D4_ID':>7} {'D4_OOD':>7} {'Tree R1->R4->R8 (ID%)':<22}",
            flush=True,
        )
        print("-" * 92, flush=True)
        for tr, d4 in zip(tree_results, d4_results):
            ft = tr["final"]
            fd = d4["final"]
            lc = tr["loop_curve"]
            if "4" in lc:
                rc = f"{lc['1']['overall_id']*100:4.1f}->{lc['4']['overall_id']*100:4.1f}->{lc['8']['overall_id']*100:4.1f}"
            else:
                rc = f"{lc['1']['overall_id']*100:4.1f} (flat)"
            print(
                f"{tr['arm']:<16} {ft['bool_id']*100:6.1f}% {ft['bool_ood']*100:7.1f}% "
                f"{ft['arith_id']*100:7.1f}% {ft['arith_ood']*100:8.1f}% "
                f"{fd['id_acc']*100:6.1f}% {fd['ood_acc']*100:6.1f}% {rc:<22}",
                flush=True,
            )
    print(f"\nSaved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
