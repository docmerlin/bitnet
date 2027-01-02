"""Multi-domain BitLoom training curve & per-MB telemetry dashboard (Text + Math + Code).

Trains Dense #2 Identity-PaTH (R=4) vs MoD-Loop #4 (R=4, cap=0.5, hidden_loop_gate=True)
on ``runs/corpora/bitloom_mix_v1/``, evaluates disjoint held-out validation per domain
(Text, Math, Code) every N steps, saves raw JSON telemetry, and renders both vector SVG
and 2x-supersampled high-DPI PNG multi-panel dashboards indexed by MB of corpus processed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from xml.sax.saxutils import escape

sys.path.insert(0, os.getcwd())

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hnet.data import ByteCorpus
from hnet.config import TernaryHNetConfig
from hnet.mlx_main import build_bitloom, main_config_for
from hnet.mlx_train import HNetTrainingConfig, MLXHNetTrainer


# ---------------------------------------------------------------------------
# Evaluation helpers (disjoint per-domain Val BPB, compression, loop depth)
# ---------------------------------------------------------------------------

def _load_val_slices(
    manifest: dict,
    seq_len: int,
    seqs_per_domain: int = 12,
    doc_sep: bytes | None = None,
) -> dict[str, list[mx.array]]:
    by_domain: dict[str, list[Path]] = {"text": [], "math": [], "code": []}
    for src in manifest["sources"]:
        by_domain[src["domain"]].append(Path(src["val_path"]))

    if doc_sep is None and manifest.get("doc_sep_hex"):
        doc_sep = bytes.fromhex(str(manifest["doc_sep_hex"]))
    eval_bs = 1 if seq_len >= 16384 else (2 if seq_len >= 8192 else 4)

    slices: dict[str, list[mx.array]] = {}
    for domain, paths in by_domain.items():
        corpus = ByteCorpus(paths, seq_len=seq_len, offset=4, doc_sep=doc_sep)
        total = len(corpus)
        step = max(1, total // max(seqs_per_domain, 1))
        idxs = [min(i * step, total - 1) for i in range(min(seqs_per_domain, total))]
        batch = corpus.batch(idxs)["tokens"]
        batches = []
        for s in range(0, len(idxs), eval_bs):
            batches.append(mx.array(batch[s : s + eval_bs], dtype=mx.int32))
        slices[domain] = batches
    return slices


def _measure_loop_depth_on_batch(model, tokens: mx.array) -> float:
    """Measure exact average executed loop depth per chunk on a batch."""
    inner = model.inner_main_network
    num_loops = inner.main_config.num_loops
    if num_loops <= 1 or inner.loop_gate_proj is None:
        return float(num_loops)

    embeds = model.embed_bytes(tokens, None)
    stage = model.backbone
    enc = stage.encoder(embeds, attention_mask=None)
    routing = stage.router(enc, attention_mask=None)
    chunked = stage.chunker(enc, routing.boundary_mask, routing.boundary_prob, capacity=None)
    inner_in = stage._pad_to_inner(chunked.chunk_hidden)

    conditioned, lg, _, lg_fn, _ = inner._prepare_synergies(
        inner_in,
        chunk_probs=chunked.chunk_probs,
        prev_spans=chunked.prev_spans,
        mask=chunked.chunk_mask,
        num_loops=None,
    )
    if lg_fn is not None:
        bb = inner.backbone
        seg = mx.where(
            chunked.chunk_mask,
            mx.zeros(chunked.chunk_mask.shape, dtype=mx.int32),
            mx.ones(chunked.chunk_mask.shape, dtype=mx.int32),
        )
        x = bb.subln(conditioned)
        pre_end = bb.config.num_prelude_layers
        rec_end = pre_end + bb.config.num_recurrent_layers
        x = bb._run_block_stack(bb.blocks[:pre_end], x, None, seg, True, False, None)
        streams = bb.loop_hc.expand(x)
        x0, post, res = bb.loop_hc.project_in(streams)
        x0 = bb._run_block_stack(bb.blocks[pre_end:rec_end], x0, None, seg, False, False, None)
        out0 = x0 + bb.loop_hc.loop_embed.weight[0].astype(x0.dtype)
        streams = bb.loop_hc.write_back(streams, out0, post, res)
        gate_res = lg_fn(bb.loop_hc.fold(streams))
        lg = gate_res[0] if isinstance(gate_res, tuple) else gate_res

    thresh = inner._effective_skip_threshold()
    if thresh <= 0.0:
        # Dense arm: report expected continuous loop depth 1 + sum_{r>=1} g_r
        valid = chunked.chunk_mask.astype(mx.float32)
        depth_per_chunk = 1.0 + mx.sum(lg[:, :, 1:], axis=-1)
        avg = mx.sum(depth_per_chunk * valid) / mx.maximum(mx.sum(valid), mx.array(1.0, dtype=mx.float32))
        mx.eval(avg)
        return float(avg.item())

    # Sparse MoD arm: count exact monotonic executed loops per valid chunk
    valid = chunked.chunk_mask
    alive = valid
    total_loops = valid.astype(mx.float32)
    for r in range(1, num_loops):
        alive = alive & (lg[:, :, r] >= thresh)
        total_loops = total_loops + alive.astype(mx.float32)
    avg = mx.sum(total_loops) / mx.maximum(mx.sum(valid.astype(mx.float32)), mx.array(1.0, dtype=mx.float32))
    mx.eval(avg)
    return float(avg.item())


def evaluate_domains(model, val_slices: dict[str, list[mx.array]]) -> dict:
    domain_stats: dict[str, dict[str, float]] = {}
    all_nll = 0.0
    all_toks = 0
    for domain, batches in val_slices.items():
        dom_nll = 0.0
        dom_toks = 0
        comps: list[float] = []
        depths: list[float] = []
        for batch in batches:
            out = model(batch, use_static_capacity=False)
            logits = out.logits[:, :-1].astype(mx.float32)
            targets = batch[:, 1:]
            loss = nn.losses.cross_entropy(logits, targets, reduction="sum")
            comp = out.stage_metrics[0].compression_ratio
            mx.eval(loss, comp)
            dom_nll += float(loss.item())
            dom_toks += int(targets.size)
            comps.append(float(comp.item()))
            depths.append(_measure_loop_depth_on_batch(model, batch))
        ce = dom_nll / max(dom_toks, 1)
        domain_stats[domain] = {
            "ce": ce,
            "bpb": ce / math.log(2.0),
            "comp": float(np.mean(comps)),
            "avg_depth": float(np.mean(depths)),
        }
        all_nll += dom_nll
        all_toks += dom_toks

    overall_ce = all_nll / max(all_toks, 1)
    return {
        "overall_ce": overall_ce,
        "overall_bpb": overall_ce / math.log(2.0),
        "domains": domain_stats,
    }


# ---------------------------------------------------------------------------
# Training runner
# ---------------------------------------------------------------------------

def run_arm(
    name: str,
    train_files: list[str],
    val_slices: dict[str, list[mx.array]],
    *,
    steps: int,
    batch_size: int,
    seq_len: int,
    eval_every: int,
    num_loops: int,
    bitloom_kwargs: dict,
) -> dict:
    cfg = TernaryHNetConfig(
        stage_dims=(128, 256),
        encoder_layers=(2,),
        decoder_layers=(2,),
        target_ratios=(4.0,),
        mixer="mamba3",
        mamba_d_state=16,
        mamba_expand=2,
        mamba_head_dim=32,
        mamba_chunk_size=32,
        n_layers_main=4,
        n_heads_main=4,
        ffn_multiplier_main=2.5,
        capacity_factor=1.5,
        capacity_align=8,
    )
    main_cfg = main_config_for(cfg, num_loops=num_loops, block_size=1, path_window_size=256)

    mx.random.seed(42)
    mx.reset_peak_memory()
    model = build_bitloom(cfg, main_cfg, **bitloom_kwargs)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())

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

    # Step 0 (0.00 MB) baseline validation
    val0 = evaluate_domains(model, val_slices)
    val_logs.append({"step": 0, "mb_seen": 0.0, "wall_s": 0.0, **val0})
    print(
        f"[{name}] step 0/{steps} (0.00 MB) | val_bpb={val0['overall_bpb']:.3f} "
        f"(text={val0['domains']['text']['bpb']:.3f}, math={val0['domains']['math']['bpb']:.3f}, "
        f"code={val0['domains']['code']['bpb']:.3f})",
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
            "compression_ratio": row["compression_ratio"],
            "boundary_fraction": row["boundary_fraction"],
            "overflow_fraction": row["overflow_fraction"],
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
            print(
                f"[{name}] step {s+1:4d}/{steps} ({mb_seen:4.2f} MB, {train_wall:5.1f}s) | "
                f"tr_bpb={entry['train_bpb']:.3f} val_bpb={v['overall_bpb']:.3f} "
                f"(T={d['text']['bpb']:.3f} M={d['math']['bpb']:.3f} C={d['code']['bpb']:.3f}) | "
                f"comp={entry['compression_ratio']:.2f}x gate={entry['loop_gate_mean']:.3f} "
                f"mod_ovf={entry['mod_overflow_fraction']*100:.1f}% | "
                f"depth(T/M/C)={d['text']['avg_depth']:.2f}/{d['math']['avg_depth']:.2f}/{d['code']['avg_depth']:.2f} | "
                f"{bps/1e3:.1f} KB/s",
                flush=True,
            )

    steady_bps = float(np.median([r["bytes_per_second"] for r in step_logs[min(25, len(step_logs) - 1) :]]))
    peak_gib = mx.get_peak_memory() / (1024**3)
    return {
        "name": name,
        "num_loops": num_loops,
        "steps": steps,
        "mb_total": steps * bytes_per_step / 1e6,
        "train_wall_s": train_wall,
        "steady_bps": steady_bps,
        "peak_gib": peak_gib,
        "step_logs": step_logs,
        "val_logs": val_logs,
    }


# ---------------------------------------------------------------------------
# Dual Vector SVG + 2x-Supersampled High-DPI PNG Chart Engine (no matplotlib)
# ---------------------------------------------------------------------------

def _ema(values: list[float], alpha: float = 0.12) -> list[float]:
    if not values:
        return []
    out = [values[0]]
    for v in values[1:]:
        out.append(alpha * v + (1.0 - alpha) * out[-1])
    return out


def _nice_bounds(vals: list[float], pad_frac: float = 0.08, force_zero_min: bool = False) -> tuple[float, float]:
    clean = [v for v in vals if math.isfinite(v)]
    if not clean:
        return 0.0, 1.0
    lo, hi = min(clean), max(clean)
    if force_zero_min:
        lo = min(0.0, lo)
    span = hi - lo
    if span < 1e-6:
        span = max(abs(hi) * 0.2, 0.5)
    lo_p = lo if force_zero_min and lo == 0.0 else lo - span * pad_frac
    hi_p = hi + span * pad_frac
    return lo_p, hi_p


class DualCanvas:
    """Draws simultaneously to a vector SVG and a 2x-supersampled antialiased PNG."""

    def __init__(self, width: int, height: int, bg: str = "#0f172a") -> None:
        self.w = width
        self.h = height
        self.s = 2  # 2x supersampling for crisp lines & text
        self.bg = bg
        self.img = Image.new("RGB", (width * self.s, height * self.s), bg)
        self.draw = ImageDraw.Draw(self.img)
        self.svg: list[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" style="background:{bg};font-family:Helvetica,Arial,sans-serif;">'
        ]
        self._fonts: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}

    def _font(self, size: int, mono: bool = False) -> ImageFont.FreeTypeFont:
        key = (size, mono)
        if key not in self._fonts:
            path = "/System/Library/Fonts/Menlo.ttc" if mono else "/System/Library/Fonts/Helvetica.ttc"
            try:
                self._fonts[key] = ImageFont.truetype(path, size * self.s)
            except Exception:
                self._fonts[key] = ImageFont.load_default()
        return self._fonts[key]

    def rect(self, x0, y0, x1, y1, *, fill=None, outline=None, width=1, radius=0):
        s = self.s
        if radius > 0:
            self.draw.rounded_rectangle(
                [x0 * s, y0 * s, x1 * s, y1 * s],
                radius=radius * s,
                fill=fill,
                outline=outline,
                width=max(1, int(width * s)),
            )
        else:
            self.draw.rectangle(
                [x0 * s, y0 * s, x1 * s, y1 * s],
                fill=fill,
                outline=outline,
                width=max(1, int(width * s)),
            )
        f_attr = fill if fill else "none"
        s_attr = outline if outline else "none"
        rx = f' rx="{radius}"' if radius > 0 else ""
        self.svg.append(
            f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{x1-x0:.1f}" height="{y1-y0:.1f}"{rx} '
            f'fill="{f_attr}" stroke="{s_attr}" stroke-width="{width}"/>'
        )

    def line(self, x0, y0, x1, y1, *, color="#334155", width=1.0, dashed=False):
        s = self.s
        if dashed:
            # Draw simple dashed segments on PIL
            dx, dy = x1 - x0, y1 - y0
            dist = math.hypot(dx, dy)
            if dist > 0:
                step = 8.0
                n = int(dist / step)
                for i in range(0, n, 2):
                    t0 = i / max(n, 1)
                    t1 = min(1.0, (i + 1) / max(n, 1))
                    self.draw.line(
                        [(x0 + dx * t0) * s, (y0 + dy * t0) * s, (x0 + dx * t1) * s, (y0 + dy * t1) * s],
                        fill=color,
                        width=max(1, int(round(width * s))),
                    )
        else:
            self.draw.line(
                [x0 * s, y0 * s, x1 * s, y1 * s],
                fill=color,
                width=max(1, int(round(width * s))),
            )
        da = ' stroke-dasharray="5,4"' if dashed else ""
        self.svg.append(
            f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" '
            f'stroke="{color}" stroke-width="{width}"{da}/>'
        )

    def polyline(self, pts: list[tuple[float, float]], *, color="#38bdf8", width=2.2, dashed=False, opacity=1.0):
        if len(pts) < 2:
            return
        s = self.s
        if dashed:
            for i in range(len(pts) - 1):
                if i % 2 == 0:
                    self.draw.line(
                        [pts[i][0] * s, pts[i][1] * s, pts[i + 1][0] * s, pts[i + 1][1] * s],
                        fill=color,
                        width=max(1, int(round(width * s))),
                    )
        else:
            scaled = [(x * s, y * s) for x, y in pts]
            self.draw.line(scaled, fill=color, width=max(1, int(round(width * s))), joint="curve")
        pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        da = ' stroke-dasharray="6,4"' if dashed else ""
        op = f' stroke-opacity="{opacity:.2f}"' if opacity < 1.0 else ""
        self.svg.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="{width}" '
            f'stroke-linecap="round" stroke-linejoin="round"{da}{op} points="{pstr}"/>'
        )

    def circle(self, cx, cy, r, *, fill="#38bdf8", outline=None):
        s = self.s
        self.draw.ellipse(
            [(cx - r) * s, (cy - r) * s, (cx + r) * s, (cy + r) * s],
            fill=fill,
            outline=outline,
            width=max(1, s) if outline else 0,
        )
        s_attr = f' stroke="{outline}" stroke-width="1.2"' if outline else ""
        self.svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}"{s_attr}/>')

    def text(self, x, y, content: str, *, size=12, color="#e2e8f0", anchor="start", bold=False, mono=False):
        s = self.s
        font = self._font(size, mono=mono)
        bbox = self.draw.textbbox((0, 0), content, font=font)
        tw = (bbox[2] - bbox[0]) / s
        th = (bbox[3] - bbox[1]) / s
        tx = x
        if anchor == "middle":
            tx = x - tw / 2.0
        elif anchor == "end":
            tx = x - tw
        ty = y - th * 0.85
        self.draw.text((tx * s, ty * s), content, fill=color, font=font)
        fw = ' font-weight="700"' if bold else ""
        ff = ' font-family="Menlo,monospace"' if mono else ""
        self.svg.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}"{fw}{ff}>{escape(content)}</text>'
        )

    def save(self, png_path: Path, svg_path: Path) -> None:
        final = self.img.resize((self.w, self.h), Image.Resampling.LANCZOS)
        final.save(png_path, format="PNG", optimize=True)
        svg_path.write_text("\n".join(self.svg) + "\n</svg>\n", encoding="utf-8")


def _draw_panel(
    canvas: DualCanvas,
    box: tuple[int, int, int, int],
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    series: list[dict],
    y_bounds: tuple[float, float] | None = None,
    force_zero_y: bool = False,
    hlines: list[tuple[float, str, str]] | None = None,
    y_fmt: str = "{:.2f}",
    x_fmt: str = "{:.1f}",
    legend_pos: str = "tr",
) -> None:
    x0, y0, x1, y1 = box
    canvas.rect(x0, y0, x1, y1, fill="#1e293b", outline="#334155", width=1.2, radius=10)
    canvas.text(x0 + 18, y0 + 28, title, size=15, color="#f8fafc", bold=True)

    # Plot area margins
    px0, py0 = x0 + 66, y0 + 48
    px1, py1 = x1 - 22, y1 - 46
    pw, ph = max(px1 - px0, 1), max(py1 - py0, 1)

    all_x = [x for s in series for x in s["x"] if math.isfinite(x)]
    all_y = [y for s in series for y in s["y"] if math.isfinite(y)]
    if hlines:
        all_y.extend(v for v, _, _ in hlines)
    xmin, xmax = (min(all_x), max(all_x)) if all_x else (0.0, 1.0)
    if xmax <= xmin:
        xmax = xmin + 1.0
    ymin, ymax = y_bounds if y_bounds is not None else _nice_bounds(all_y, force_zero_min=force_zero_y)
    if ymax <= ymin:
        ymax = ymin + 1.0

    def map_x(v: float) -> float:
        return px0 + (v - xmin) / (xmax - xmin) * pw

    def map_y(v: float) -> float:
        clamped = min(max(v, ymin), ymax)
        return py1 - (clamped - ymin) / (ymax - ymin) * ph

    # Grid & ticks (5 y ticks, 5 x ticks)
    for i in range(5):
        frac = i / 4.0
        yv = ymin + frac * (ymax - ymin)
        yy = map_y(yv)
        canvas.line(px0, yy, px1, yy, color="#334155", width=0.8)
        canvas.text(px0 - 8, yy + 4, y_fmt.format(yv), size=11, color="#94a3b8", anchor="end", mono=True)
    for i in range(5):
        frac = i / 4.0
        xv = xmin + frac * (xmax - xmin)
        xx = map_x(xv)
        canvas.line(xx, py0, xx, py1, color="#293548", width=0.7)
        canvas.text(xx, py1 + 17, x_fmt.format(xv), size=11, color="#94a3b8", anchor="middle", mono=True)

    # Axes border
    canvas.line(px0, py1, px1, py1, color="#64748b", width=1.2)
    canvas.line(px0, py0, px0, py1, color="#64748b", width=1.2)
    canvas.text((px0 + px1) / 2.0, y1 - 10, xlabel, size=11, color="#cbd5e1", anchor="middle")
    canvas.text(x0 + 14, py0 - 8, ylabel, size=10, color="#94a3b8", anchor="start")

    if hlines:
        for hv, hcol, hlbl in hlines:
            hy = map_y(hv)
            canvas.line(px0, hy, px1, hy, color=hcol, width=1.2, dashed=True)
            canvas.text(px1 - 4, hy - 4, hlbl, size=10, color=hcol, anchor="end")

    # Series
    for s in series:
        pts = [(map_x(x), map_y(y)) for x, y in zip(s["x"], s["y"]) if math.isfinite(x) and math.isfinite(y)]
        canvas.polyline(
            pts,
            color=s["color"],
            width=s.get("width", 2.2),
            dashed=s.get("dashed", False),
            opacity=s.get("opacity", 1.0),
        )
        if s.get("markers", False):
            for px, py in pts:
                canvas.circle(px, py, 3.3, fill=s["color"], outline="#0f172a")

    # Compact legend with clean dark backdrop pill
    leg_items = [s for s in series if s.get("label")]
    if leg_items:
        max_chars = max(len(s["label"]) for s in leg_items)
        leg_w = max_chars * 6.8 + 38
        leg_h = len(leg_items) * 16 + 10
        if legend_pos == "br":
            bx1, by1 = px1 - 6, py1 - 6
            bx0, by0 = bx1 - leg_w, by1 - leg_h
        elif legend_pos == "bl":
            bx0, by1 = px0 + 8, py1 - 6
            bx1, by0 = bx0 + leg_w, by1 - leg_h
        else:  # "tr"
            bx1, by0 = px1 - 6, py0 + 6
            bx0, by1 = bx1 - leg_w, by0 + leg_h
        canvas.rect(bx0, by0, bx1, by1, fill="#0f172a", outline="#334155", width=0.9, radius=6)
        ly = by0 + 16
        for s in leg_items:
            lbl = s["label"]
            canvas.line(bx0 + 8, ly - 4, bx0 + 24, ly - 4, color=s["color"], width=2.5, dashed=s.get("dashed", False))
            canvas.text(bx0 + 30, ly, lbl, size=11, color="#e2e8f0", anchor="start")
            ly += 16


def render_dashboards(data: dict, out_dir: Path) -> tuple[Path, Path, Path, Path]:
    dense = data["arms"][0]
    mod = data["arms"][1]

    d_mb = [r["mb_seen"] for r in dense["step_logs"]]
    m_mb = [r["mb_seen"] for r in mod["step_logs"]]
    d_vmb = [r["mb_seen"] for r in dense["val_logs"]]
    m_vmb = [r["mb_seen"] for r in mod["val_logs"]]

    # ------------------------------------------------------------------
    # Dashboard 1: 6-panel core training & efficiency curves vs MB seen
    # ------------------------------------------------------------------
    c1 = DualCanvas(1560, 960)
    c1.text(
        28,
        36,
        f"BitLoom Multi-Domain Training Curves per MB  (262 MB Text/Math/Code, R=4, B={data['batch_size']}x{data['seq_len']}, BF16, M1 Max)",
        size=20,
        color="#f8fafc",
        bold=True,
    )
    c1.text(
        28,
        58,
        f"Dense #2 R=4: {dense['steady_bps']/1e3:.1f} KB/s, {dense['train_wall_s']:.1f}s, {dense['peak_gib']:.2f} GiB, final val={dense['val_logs'][-1]['overall_bpb']:.3f} bpb   |   "
        f"MoD-Loop #4 (cap=0.5, h0): {mod['steady_bps']/1e3:.1f} KB/s (+{(mod['steady_bps']/dense['steady_bps']-1)*100:.0f}%), "
        f"{mod['train_wall_s']:.1f}s, {mod['peak_gib']:.2f} GiB, final val={mod['val_logs'][-1]['overall_bpb']:.3f} bpb",
        size=13,
        color="#94a3b8",
    )

    pw, ph, gap = 492, 410, 18
    top_y, bot_y = 76, 76 + ph + gap
    xs = [24, 24 + pw + gap, 24 + 2 * (pw + gap)]

    # Panel 1: Train BPB (EMA) & Disjoint Val BPB vs MB (zoomed post-warmup to 2.0-5.2 bpb)
    _draw_panel(
        c1,
        (xs[0], top_y, xs[0] + pw, top_y + ph),
        title="1. Train & Disjoint Val BPB vs MB Processed",
        xlabel="Corpus Processed (MB)",
        ylabel="Bits / Byte",
        series=[
            {"x": d_mb[25:], "y": _ema([r["train_bpb"] for r in dense["step_logs"]])[25:], "color": "#60a5fa", "width": 1.6, "dashed": True, "label": "Dense R=4 Train"},
            {"x": m_mb[25:], "y": _ema([r["train_bpb"] for r in mod["step_logs"]])[25:], "color": "#34d399", "width": 1.6, "dashed": True, "label": "MoD R=4 Train"},
            {"x": d_vmb[1:], "y": [r["overall_bpb"] for r in dense["val_logs"][1:]], "color": "#3b82f6", "width": 2.6, "markers": True, "label": "Dense R=4 Val"},
            {"x": m_vmb[1:], "y": [r["overall_bpb"] for r in mod["val_logs"][1:]], "color": "#10b981", "width": 2.6, "markers": True, "label": "MoD R=4 Val"},
        ],
        y_bounds=(2.1, 4.8),
    )

    # Panel 2: Overall Val BPB vs Wall-Clock Seconds (Compute Efficiency)
    _draw_panel(
        c1,
        (xs[1], top_y, xs[1] + pw, top_y + ph),
        title="2. Disjoint Val BPB vs Wall-Clock Time",
        xlabel="Training Wall Time (seconds)",
        ylabel="Val BPB",
        series=[
            {"x": [r["wall_s"] for r in dense["val_logs"][1:]], "y": [r["overall_bpb"] for r in dense["val_logs"][1:]], "color": "#3b82f6", "width": 2.6, "markers": True, "label": "Dense R=4"},
            {"x": [r["wall_s"] for r in mod["val_logs"][1:]], "y": [r["overall_bpb"] for r in mod["val_logs"][1:]], "color": "#10b981", "width": 2.6, "markers": True, "label": "MoD-Loop R=4"},
        ],
        x_fmt="{:.0f}s",
    )

    # Panel 3: H-Net Dynamic Compression Ratio vs MB (clipped to steady-state 2.0-5.5x)
    _draw_panel(
        c1,
        (xs[2], top_y, xs[2] + pw, top_y + ph),
        title="3. H-Net Dynamic Compression (Bytes / Chunk)",
        xlabel="Corpus Processed (MB)",
        ylabel="Bytes / Chunk",
        series=[
            {"x": d_mb[60:], "y": _ema([min(r["compression_ratio"], 6.0) for r in dense["step_logs"]], 0.12)[60:], "color": "#3b82f6", "width": 2.2, "label": "Dense R=4 Comp"},
            {"x": m_mb[60:], "y": _ema([min(r["compression_ratio"], 6.0) for r in mod["step_logs"]], 0.12)[60:], "color": "#10b981", "width": 2.2, "label": "MoD R=4 Comp"},
        ],
        y_bounds=(2.5, 5.2),
        hlines=[(4.0, "#f59e0b", "target 4.0x")],
        y_fmt="{:.2f}x",
        legend_pos="br",
    )

    # Panel 4: MoD-Loop Gate & Overflow (%) vs MB
    _draw_panel(
        c1,
        (xs[0], bot_y, xs[0] + pw, bot_y + ph),
        title="4. Loop Gate Mean & MoD Overflow vs MB",
        xlabel="Corpus Processed (MB)",
        ylabel="Fraction",
        series=[
            {"x": d_mb, "y": _ema([r["loop_gate_mean"] for r in dense["step_logs"]], 0.15), "color": "#3b82f6", "width": 2.2, "label": "Dense Gate Mean"},
            {"x": m_mb, "y": _ema([r["loop_gate_mean"] for r in mod["step_logs"]], 0.15), "color": "#10b981", "width": 2.2, "label": "MoD Gate Mean"},
            {"x": m_mb, "y": _ema([r["mod_overflow_fraction"] for r in mod["step_logs"]], 0.15), "color": "#f43f5e", "width": 2.0, "dashed": True, "label": "MoD Overflow"},
            {"x": m_mb, "y": _ema([r["overflow_fraction"] for r in mod["step_logs"]], 0.15), "color": "#f59e0b", "width": 1.6, "dashed": True, "label": "Outer Chunk Ovf"},
        ],
        y_bounds=(0.0, 1.0),
        hlines=[(0.5, "#64748b", "cap 0.50")],
    )

    # Panel 5: Training Throughput (KB/s) vs MB
    _draw_panel(
        c1,
        (xs[1], bot_y, xs[1] + pw, bot_y + ph),
        title="5. Sustained Training Throughput vs MB",
        xlabel="Corpus Processed (MB)",
        ylabel="KB / sec",
        series=[
            {"x": d_mb[5:], "y": _ema([r["bytes_per_second"] / 1e3 for r in dense["step_logs"][5:]], 0.12), "color": "#3b82f6", "width": 2.4, "label": f"Dense ({dense['steady_bps']/1e3:.1f} KB/s)"},
            {"x": m_mb[5:], "y": _ema([r["bytes_per_second"] / 1e3 for r in mod["step_logs"][5:]], 0.12), "color": "#10b981", "width": 2.4, "label": f"MoD-Loop ({mod['steady_bps']/1e3:.1f} KB/s)"},
        ],
        y_bounds=(0.0, 34.0),
        y_fmt="{:.1f}",
        legend_pos="br",
    )

    # Panel 6: Gradient Norm (smoothed) & Ratio Loss vs MB
    _draw_panel(
        c1,
        (xs[2], bot_y, xs[2] + pw, bot_y + ph),
        title="6. Gradient Norm & H-Net Ratio Loss vs MB",
        xlabel="Corpus Processed (MB)",
        ylabel="Value",
        series=[
            {"x": d_mb, "y": _ema([r["grad_norm"] for r in dense["step_logs"]], 0.10), "color": "#3b82f6", "width": 2.0, "label": "Dense Grad Norm"},
            {"x": m_mb, "y": _ema([r["grad_norm"] for r in mod["step_logs"]], 0.10), "color": "#10b981", "width": 2.0, "label": "MoD Grad Norm"},
            {"x": m_mb, "y": _ema([r["ratio_loss"] for r in mod["step_logs"]], 0.10), "color": "#a855f7", "width": 1.8, "dashed": True, "label": "H-Net Ratio Loss"},
            {"x": m_mb, "y": _ema([r["mod_ratio_loss"] for r in mod["step_logs"]], 0.10), "color": "#f59e0b", "width": 1.8, "dashed": True, "label": "MoD Ratio Loss"},
        ],
        force_zero_y=True,
    )

    d1_png = out_dir / "dashboard_per_mb.png"
    d1_svg = out_dir / "dashboard_per_mb.svg"
    c1.save(d1_png, d1_svg)

    # ------------------------------------------------------------------
    # Dashboard 2: 4-panel Per-Domain Breakdown (Text vs Math vs Code)
    # ------------------------------------------------------------------
    c2 = DualCanvas(1440, 900)
    c2.text(
        28,
        36,
        "BitLoom Per-Domain Breakdown vs MB Processed  (English Text vs Math vs Code)",
        size=20,
        color="#f8fafc",
        bold=True,
    )
    c2.text(
        28,
        58,
        "Disjoint validation: Text (FineWeb-Edu + Wiki + Cosmopedia)  |  Math (FineMath-3+)  |  Code (CodeParrot + OpenCoder)",
        size=13,
        color="#94a3b8",
    )

    pw2, ph2, gap2 = 684, 385, 22
    ty2, by2 = 76, 76 + ph2 + gap2
    lx2, rx2 = 24, 24 + pw2 + gap2

    dom_colors = {"text": "#38bdf8", "math": "#f59e0b", "code": "#a855f7"}

    # Panel A: Per-Domain Val BPB (MoD solid vs Dense dashed)
    _draw_panel(
        c2,
        (lx2, ty2, lx2 + pw2, ty2 + ph2),
        title="A. Disjoint Val BPB by Domain (Solid=MoD R=4, Dashed=Dense R=4)",
        xlabel="Corpus Processed (MB)",
        ylabel="Val BPB",
        series=[
            {"x": m_vmb[1:], "y": [r["domains"]["text"]["bpb"] for r in mod["val_logs"][1:]], "color": dom_colors["text"], "width": 2.6, "markers": True, "label": "Text (MoD)"},
            {"x": d_vmb[1:], "y": [r["domains"]["text"]["bpb"] for r in dense["val_logs"][1:]], "color": dom_colors["text"], "width": 1.6, "dashed": True, "label": "Text (Dense)"},
            {"x": m_vmb[1:], "y": [r["domains"]["math"]["bpb"] for r in mod["val_logs"][1:]], "color": dom_colors["math"], "width": 2.6, "markers": True, "label": "Math (MoD)"},
            {"x": d_vmb[1:], "y": [r["domains"]["math"]["bpb"] for r in dense["val_logs"][1:]], "color": dom_colors["math"], "width": 1.6, "dashed": True, "label": "Math (Dense)"},
            {"x": m_vmb[1:], "y": [r["domains"]["code"]["bpb"] for r in mod["val_logs"][1:]], "color": dom_colors["code"], "width": 2.6, "markers": True, "label": "Code (MoD)"},
            {"x": d_vmb[1:], "y": [r["domains"]["code"]["bpb"] for r in dense["val_logs"][1:]], "color": dom_colors["code"], "width": 1.6, "dashed": True, "label": "Code (Dense)"},
        ],
    )

    # Panel B: Per-Domain Average Executed Loop Depth (MoD-Loop R=4)
    _draw_panel(
        c2,
        (rx2, ty2, rx2 + pw2, ty2 + ph2),
        title="B. Executed Loop Depth by Domain (MoD-Loop R=4, max=4.0)",
        xlabel="Corpus Processed (MB)",
        ylabel="Avg Loops / Chunk",
        series=[
            {"x": m_vmb, "y": [r["domains"]["text"]["avg_depth"] for r in mod["val_logs"]], "color": dom_colors["text"], "width": 2.6, "markers": True, "label": "Text Depth"},
            {"x": m_vmb, "y": [r["domains"]["math"]["avg_depth"] for r in mod["val_logs"]], "color": dom_colors["math"], "width": 2.6, "markers": True, "label": "Math Depth"},
            {"x": m_vmb, "y": [r["domains"]["code"]["avg_depth"] for r in mod["val_logs"]], "color": dom_colors["code"], "width": 2.6, "markers": True, "label": "Code Depth"},
        ],
        y_bounds=(1.0, 4.0),
        hlines=[(1.875, "#64748b", "pyramid 1+0.5+0.25+0.125")],
    )

    # Panel C: Per-Domain Dynamic Compression Ratio (MoD-Loop R=4)
    _draw_panel(
        c2,
        (lx2, by2, lx2 + pw2, by2 + ph2),
        title="C. Dynamic Chunk Compression by Domain (Bytes / Chunk)",
        xlabel="Corpus Processed (MB)",
        ylabel="Bytes / Chunk",
        series=[
            {"x": m_vmb, "y": [r["domains"]["text"]["comp"] for r in mod["val_logs"]], "color": dom_colors["text"], "width": 2.6, "markers": True, "label": "Text (MoD)"},
            {"x": m_vmb, "y": [r["domains"]["math"]["comp"] for r in mod["val_logs"]], "color": dom_colors["math"], "width": 2.6, "markers": True, "label": "Math (MoD)"},
            {"x": m_vmb, "y": [r["domains"]["code"]["comp"] for r in mod["val_logs"]], "color": dom_colors["code"], "width": 2.6, "markers": True, "label": "Code (MoD)"},
        ],
        y_bounds=(1.8, 4.9),
        hlines=[(4.0, "#64748b", "target 4.0x")],
        y_fmt="{:.2f}x",
        legend_pos="br",
    )

    # Panel D: Val BPB Delta (MoD - Dense, negative = MoD better!) by Domain
    _draw_panel(
        c2,
        (rx2, by2, rx2 + pw2, by2 + ph2),
        title="D. Val BPB Delta (MoD − Dense; < 0 means MoD beats Dense)",
        xlabel="Corpus Processed (MB)",
        ylabel="Δ BPB",
        series=[
            {
                "x": m_vmb[1:],
                "y": [m["overall_bpb"] - d["overall_bpb"] for m, d in zip(mod["val_logs"][1:], dense["val_logs"][1:])],
                "color": "#10b981",
                "width": 2.8,
                "markers": True,
                "label": "Overall Δ",
            },
            {
                "x": m_vmb[1:],
                "y": [m["domains"]["text"]["bpb"] - d["domains"]["text"]["bpb"] for m, d in zip(mod["val_logs"][1:], dense["val_logs"][1:])],
                "color": dom_colors["text"],
                "width": 2.0,
                "label": "Text Δ",
            },
            {
                "x": m_vmb[1:],
                "y": [m["domains"]["math"]["bpb"] - d["domains"]["math"]["bpb"] for m, d in zip(mod["val_logs"][1:], dense["val_logs"][1:])],
                "color": dom_colors["math"],
                "width": 2.0,
                "label": "Math Δ",
            },
            {
                "x": m_vmb[1:],
                "y": [m["domains"]["code"]["bpb"] - d["domains"]["code"]["bpb"] for m, d in zip(mod["val_logs"][1:], dense["val_logs"][1:])],
                "color": dom_colors["code"],
                "width": 2.0,
                "label": "Code Δ",
            },
        ],
        hlines=[(0.0, "#e2e8f0", "parity (0.0)")],
        y_fmt="{:+.3f}",
        legend_pos="bl",
    )

    d2_png = out_dir / "domain_breakdown_per_mb.png"
    d2_svg = out_dir / "domain_breakdown_per_mb.svg"
    c2.save(d2_png, d2_svg)
    return d1_png, d1_svg, d2_png, d2_svg


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BitLoom on multi-domain corpus and plot per-MB graphs.")
    parser.add_argument("--corpus-dir", type=str, default="runs/corpora/bitloom_mix_v1")
    parser.add_argument("--out-dir", type=str, default="runs/bitloom_multidomain_run")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--eval-every", type=int, default=100)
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
                "Dense #2 Identity-PaTH (R=4)",
                train_files,
                val_slices,
                steps=args.steps,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                eval_every=args.eval_every,
                num_loops=4,
                bitloom_kwargs=dict(
                    span_conditioning=True,
                    adaptive_looping=True,
                    identity_path_gate=True,
                    hard_concrete_gate=True,
                ),
            ),
            run_arm(
                "MoD-Loop #4 (R=4, cap=0.5, h0-gate)",
                train_files,
                val_slices,
                steps=args.steps,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                eval_every=args.eval_every,
                num_loops=4,
                bitloom_kwargs=dict(
                    span_conditioning=True,
                    adaptive_looping=True,
                    identity_path_gate=True,
                    hard_concrete_gate=True,
                    mod_loop_capacity=0.5,
                    hidden_loop_gate=True,
                ),
            ),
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

    d1_png, d1_svg, d2_png, d2_svg = render_dashboards(payload, out_dir)
    print(f"\nSaved metrics -> {metrics_path}", flush=True)
    print(f"Saved graphs  -> {d1_png}, {d1_svg}", flush=True)
    print(f"Saved domains -> {d2_png}, {d2_svg}", flush=True)


if __name__ == "__main__":
    main()
