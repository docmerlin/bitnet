"""Offline BPE teacher top-K extraction + Byte-Trie projection for BitLoom distillation.

Runs with the mlx-lm Python environment (e.g. ``/Users/landivar/.local/share/uv/tools/mlx-lm/bin/python``)
against any local or HuggingFace MLX teacher model (default: locally cached
``prism-ml/Ternary-Bonsai-8B-mlx-2bit``) and saves a compact projected byte-level
``.npz`` shard readable by :class:`hnet.distill.DistillByteCorpus`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, os.getcwd())

import mlx.core as mx
from mlx_lm import load
import numpy as np

from hnet.distill import build_byte_vocab, project_bpe_topk_to_bytes, save_distill_shard

DEFAULT_TEACHER = (
    "/Users/landivar/.cache/huggingface/hub/"
    "models--prism-ml--Ternary-Bonsai-8B-mlx-2bit/snapshots/"
    "9260b24298e4211e804663e9f519962cf59f34be"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache Byte-Trie teacher soft targets for BitLoom.")
    parser.add_argument("--teacher", type=str, default=DEFAULT_TEACHER)
    parser.add_argument("--corpus-dir", type=str, default="runs/corpora/bitloom_mix_v1")
    parser.add_argument("--out", type=str, default="runs/bitloom_distill_ab/teacher_shard.npz")
    parser.add_argument("--bytes-per-domain", type=int, default=90000, help="Raw UTF-8 bytes per domain (T/M/C)")
    parser.add_argument("--chunk-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--max-byte-targets", type=int, default=16)
    args = parser.parse_args()

    manifest = json.loads((Path(args.corpus_dir) / "manifest.json").read_text(encoding="utf-8"))
    train_files = manifest["train_files"]

    t0 = time.perf_counter()
    model, tok = load(args.teacher)
    # Handle mlx_lm TokenizerWrapper vs raw HF tokenizer
    hf_tok = getattr(tok, "_tokenizer", tok)
    vocab_bytes = build_byte_vocab(hf_tok, vocab_size=max(tok.vocab_size, 152000))
    print(f"Loaded teacher in {time.perf_counter() - t0:.2f}s (vocab={len(vocab_bytes)})", flush=True)

    # Read equal byte slices from each training domain file (Text / Math / Code)
    windows: list[list[int]] = []
    W = args.chunk_tokens
    for fpath in train_files:
        raw_txt = Path(fpath).read_bytes()[: args.bytes_per_domain].decode("utf-8", errors="ignore")
        ids = tok.encode(raw_txt)
        for start in range(0, len(ids) - W, W):
            windows.append(ids[start : start + W + 1])

    # Interleave domain windows so consecutive chunks cover all 3 domains evenly
    n_win = len(windows)
    total_toks = n_win * W
    print(f"Prepared {n_win} windows x {W} tokens = {total_toks:,} teacher tokens", flush=True)

    all_raw: list[np.ndarray] = []
    all_ids: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    total_bytes = 0
    covered_bytes = 0
    gt_hits = 0
    tot_t = 0
    mass_acc = 0.0
    ent_acc = 0.0

    t_start = time.perf_counter()
    K = args.topk
    for b_start in range(0, n_win, args.batch_size):
        batch_w = windows[b_start : b_start + args.batch_size]
        x = mx.array([w[:-1] for w in batch_w], dtype=mx.int32)
        logits = model(x)  # [B, W, V]
        # Compute exact full-vocab logsumexp + top-K indices & logits on GPU
        lse = mx.logsumexp(logits.astype(mx.float32), axis=-1)  # [B, W]
        tk_idx = mx.argpartition(-logits, kth=K - 1, axis=-1)[..., :K]
        tk_val = mx.take_along_axis(logits, tk_idx, axis=-1).astype(mx.float32)
        mx.eval(lse, tk_idx, tk_val)

        lse_np = np.asarray(lse)
        tk_idx_np = np.asarray(tk_idx, dtype=np.int32)
        tk_val_np = np.asarray(tk_val, dtype=np.float32)

        for bi, w in enumerate(batch_w):
            # Prepend first token's raw bytes with zero teacher probs (no context before pos 0)
            b0 = vocab_bytes[w[0]] if 0 <= w[0] < len(vocab_bytes) else b""
            if b0:
                m0 = len(b0)
                all_raw.append(np.frombuffer(b0, dtype=np.uint8))
                all_ids.append(np.zeros((m0, args.max_byte_targets), dtype=np.uint8))
                all_probs.append(np.zeros((m0, args.max_byte_targets), dtype=np.float16))
            rb, tids, tprobs, st = project_bpe_topk_to_bytes(
                w[1:],
                tk_idx_np[bi],
                tk_val_np[bi],
                lse_np[bi],
                vocab_bytes,
                max_byte_targets=args.max_byte_targets,
            )
            all_raw.append(rb)
            all_ids.append(tids)
            all_probs.append(tprobs)
            total_bytes += st.total_bytes
            covered_bytes += st.covered_bytes
            gt_hits += st.gt_in_topk_tokens
            tot_t += st.total_tokens
            mass_acc += st.mean_topk_mass * st.total_tokens
            ent_acc += st.mean_byte_entropy_bits * st.covered_bytes

        done = min(b_start + args.batch_size, n_win)
        if done % (args.batch_size * 10) == 0 or done == n_win:
            el = time.perf_counter() - t_start
            tps = (done * W) / max(el, 1e-9)
            print(
                f"  [{done:3d}/{n_win}] {done * W:,} toks ({total_bytes/1e3:.1f} KB) | "
                f"{tps:.0f} tok/s | top{K}_hit={gt_hits/max(tot_t,1)*100:.1f}% "
                f"mass={mass_acc/max(tot_t,1)*100:.1f}% byte_cov={covered_bytes/max(total_bytes,1)*100:.1f}% "
                f"H_byte={ent_acc/max(covered_bytes,1):.2f} bpb",
                flush=True,
            )

    raw_cat = np.concatenate(all_raw, axis=0)
    ids_cat = np.concatenate(all_ids, axis=0)
    probs_cat = np.concatenate(all_probs, axis=0)
    out_path = save_distill_shard(args.out, raw_cat, ids_cat, probs_cat)
    meta = {
        "teacher": args.teacher,
        "total_tokens": tot_t,
        "total_bytes": int(raw_cat.shape[0]),
        "topk": K,
        "max_byte_targets": args.max_byte_targets,
        "token_topk_hit_rate": gt_hits / max(tot_t, 1),
        "mean_topk_mass": mass_acc / max(tot_t, 1),
        "byte_coverage": covered_bytes / max(total_bytes, 1),
        "teacher_byte_entropy_bpb": ent_acc / max(covered_bytes, 1),
        "wall_s": time.perf_counter() - t_start,
    }
    meta_path = out_path.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Saved shard -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) | meta -> {meta_path}", flush=True)


if __name__ == "__main__":
    main()
