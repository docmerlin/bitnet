"""Offline BPE/SentencePiece/Tekken teacher top-K extraction + Byte-Trie projection.

Runs with the mlx-lm Python environment (e.g. ``/Users/landivar/.local/share/uv/tools/mlx-lm/bin/python``)
against any local or HuggingFace MLX teacher model (default: locally cached
``prism-ml/Ternary-Bonsai-8B-mlx-2bit``) and saves a compact raw-byte-aligned
``.npz`` shard readable by :class:`hnet.distill.DistillByteCorpus`.

Because corpus slicing is anchored on canonical UTF-8 byte windows
(:func:`hnet.distill.slice_utf8_windows` + :func:`hnet.distill.align_projected_bytes_to_target`),
shards extracted from teachers with completely different tokenizers (e.g.
OLMo-3 100K + Mistral Tekken 131K + GLM-4.5 151K SP + Gemma 4 262K SP) share
bit-for-bit identical ``raw_bytes`` and can be ensembled directly with
``--merge-shards``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, os.getcwd())

import numpy as np

from hnet.distill import (
    align_projected_bytes_to_target,
    build_byte_vocab,
    merge_distill_shards,
    project_bpe_topk_to_bytes,
    save_distill_mmap,
    save_distill_shard,
    slice_utf8_windows,
)

DEFAULT_TEACHER = (
    "/Users/landivar/.cache/huggingface/hub/"
    "models--prism-ml--Ternary-Bonsai-8B-mlx-2bit/snapshots/"
    "9260b24298e4211e804663e9f519962cf59f34be"
)


def _encode_no_special(tokenizer, text: str) -> list[int]:
    try:
        return list(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:
        return list(tokenizer.encode(text))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cache raw-byte-aligned Byte-Trie teacher soft targets (or merge shards) for BitLoom."
    )
    parser.add_argument("--teacher", type=str, default=DEFAULT_TEACHER)
    parser.add_argument("--corpus-dir", type=str, default="runs/corpora/bitloom_mix_v1")
    parser.add_argument("--out", type=str, default="runs/bitloom_distill_ab/teacher_shard.npz")
    parser.add_argument("--bytes-per-domain", type=int, default=90000, help="Raw UTF-8 bytes per domain (T/M/C)")
    parser.add_argument("--window-bytes", type=int, default=1024, help="Canonical UTF-8 target bytes per window")
    parser.add_argument("--context-bytes", type=int, default=256, help="Left-context UTF-8 bytes prepended per window")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--max-byte-targets", type=int, default=8)
    parser.add_argument("--tokenizer-style", type=str, default="auto", choices=["auto", "byte_level", "sentencepiece", "raw"])
    parser.add_argument("--no-quantize-uint8", action="store_true", help="Save float16 probs instead of uint8")
    parser.add_argument("--mmap", action="store_true", help="Save zero-copy mmap .npy directory instead of .npz")
    parser.add_argument(
        "--merge-shards",
        type=str,
        nargs="+",
        default=None,
        help="Skip extraction and ensemble these byte-aligned .npz or mmap shards into --out",
    )
    parser.add_argument(
        "--weights",
        type=float,
        nargs="+",
        default=None,
        help="Optional teacher weights for --merge-shards",
    )
    args = parser.parse_args()

    if args.merge_shards:
        t0 = time.perf_counter()
        out_path = merge_distill_shards(
            args.merge_shards,
            args.out,
            weights=args.weights,
            max_byte_targets=args.max_byte_targets,
            quantize_uint8=not args.no_quantize_uint8,
            mmap_out=args.mmap,
        )
        size_mb = (
            sum(p.stat().st_size for p in out_path.iterdir() if p.is_file()) / 1e6
            if out_path.is_dir()
            else out_path.stat().st_size / 1e6
        )
        print(
            f"Merged {len(args.merge_shards)} shards -> {out_path} "
            f"({size_mb:.2f} MB) in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )
        return

    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.utils import _download, load_model, load_tokenizer

    manifest = json.loads((Path(args.corpus_dir) / "manifest.json").read_text(encoding="utf-8"))
    train_files = manifest["train_files"]

    t0 = time.perf_counter()
    try:
        model, tok = load(args.teacher)
    except ValueError as exc:
        if "parameters not in model" not in str(exc):
            raise
        # Some shared-KV checkpoints (e.g. Gemma-4 E4B/E2B) include unused k/v projections
        # on shared-KV layers; reload with strict=False after verifying no weights are missing.
        print(f"Strict load reported extra unused checkpoint keys; reloading with strict=False", flush=True)
        model_path = _download(args.teacher)
        model, _ = load_model(model_path, strict=False)
        tok = load_tokenizer(model_path)
    hf_tok = getattr(tok, "_tokenizer", tok)
    raw_v = len(hf_tok.get_vocab()) if hasattr(hf_tok, "get_vocab") else int(getattr(tok, "vocab_size", 0))
    vocab_bytes = build_byte_vocab(hf_tok, vocab_size=raw_v, style=args.tokenizer_style)
    bos_id = getattr(hf_tok, "bos_token_id", None)
    if bos_id is None:
        bos_id = getattr(tok, "bos_token_id", None)
    print(
        f"Loaded teacher in {time.perf_counter() - t0:.2f}s (vocab={len(vocab_bytes)}, bos={bos_id})",
        flush=True,
    )

    # Slice every domain into canonical UTF-8 byte windows so heterogeneous tokenizers
    # produce bit-for-bit identical raw_bytes arrays.
    window_specs: list[tuple[bytes, list[int]]] = []
    for fpath in train_files:
        raw_slice = Path(fpath).read_bytes()[: args.bytes_per_domain]
        for prefix_b, target_b in slice_utf8_windows(
            raw_slice,
            window_bytes=args.window_bytes,
            context_bytes=args.context_bytes,
        ):
            full_text = (prefix_b + target_b).decode("utf-8")
            ids = _encode_no_special(hf_tok, full_text)
            if bos_id is not None and (not ids or ids[0] != bos_id):
                ids = [int(bos_id)] + ids
            window_specs.append((target_b, ids))

    n_win = len(window_specs)
    total_toks_planned = sum(max(len(ids) - 1, 0) for _, ids in window_specs)
    print(
        f"Prepared {n_win} canonical UTF-8 windows ({args.window_bytes}B + {args.context_bytes}B ctx) "
        f"= {total_toks_planned:,} teacher tokens",
        flush=True,
    )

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
    pad_id = int(bos_id) if bos_id is not None else 0

    for b_start in range(0, n_win, args.batch_size):
        batch_specs = window_specs[b_start : b_start + args.batch_size]
        in_seqs = [ids[:-1] for _, ids in batch_specs]
        max_len = max((len(s) for s in in_seqs), default=0)
        if max_len == 0:
            for target_b, _ in batch_specs:
                m = len(target_b)
                all_raw.append(np.frombuffer(target_b, dtype=np.uint8).copy())
                all_ids.append(np.zeros((m, args.max_byte_targets), dtype=np.uint8))
                all_probs.append(np.zeros((m, args.max_byte_targets), dtype=np.float16))
                total_bytes += m
            continue

        padded = [s + [pad_id] * (max_len - len(s)) for s in in_seqs]
        x = mx.array(padded, dtype=mx.int32)
        logits = model(x)  # [B, max_len, V]
        lse = mx.logsumexp(logits.astype(mx.float32), axis=-1)
        tk_idx = mx.argpartition(-logits, kth=K - 1, axis=-1)[..., :K]
        tk_val = mx.take_along_axis(logits, tk_idx, axis=-1).astype(mx.float32)
        mx.eval(lse, tk_idx, tk_val)

        lse_np = np.asarray(lse)
        tk_idx_np = np.asarray(tk_idx, dtype=np.int32)
        tk_val_np = np.asarray(tk_val, dtype=np.float32)

        for bi, (target_b, ids) in enumerate(batch_specs):
            seq_len = max(len(ids) - 1, 0)
            if seq_len == 0:
                m = len(target_b)
                all_raw.append(np.frombuffer(target_b, dtype=np.uint8).copy())
                all_ids.append(np.zeros((m, args.max_byte_targets), dtype=np.uint8))
                all_probs.append(np.zeros((m, args.max_byte_targets), dtype=np.float16))
                total_bytes += m
                continue

            proj_raw, proj_ids, proj_probs, st = project_bpe_topk_to_bytes(
                ids[1:],
                tk_idx_np[bi, :seq_len],
                tk_val_np[bi, :seq_len],
                lse_np[bi, :seq_len],
                vocab_bytes,
                max_byte_targets=args.max_byte_targets,
            )
            rb, tids, tprobs, cov_b = align_projected_bytes_to_target(
                target_b, proj_raw, proj_ids, proj_probs
            )
            all_raw.append(rb)
            all_ids.append(tids)
            all_probs.append(tprobs)
            total_bytes += len(target_b)
            covered_bytes += cov_b
            gt_hits += st.gt_in_topk_tokens
            tot_t += st.total_tokens
            mass_acc += st.mean_topk_mass * st.total_tokens
            ent_acc += st.mean_byte_entropy_bits * st.covered_bytes

        done = min(b_start + args.batch_size, n_win)
        if done % (args.batch_size * 10) == 0 or done == n_win:
            el = time.perf_counter() - t_start
            tps = tot_t / max(el, 1e-9)
            print(
                f"  [{done:3d}/{n_win}] {tot_t:,} toks ({total_bytes/1e3:.1f} KB) | "
                f"{tps:.0f} tok/s | top{K}_hit={gt_hits/max(tot_t,1)*100:.1f}% "
                f"mass={mass_acc/max(tot_t,1)*100:.1f}% byte_cov={covered_bytes/max(total_bytes,1)*100:.1f}% "
                f"H_byte={ent_acc/max(covered_bytes,1):.2f} bpb",
                flush=True,
            )

    raw_cat = np.concatenate(all_raw, axis=0)
    ids_cat = np.concatenate(all_ids, axis=0)
    probs_cat = np.concatenate(all_probs, axis=0)
    if args.mmap:
        out_path = save_distill_mmap(
            args.out,
            raw_cat,
            ids_cat,
            probs_cat,
            quantize_uint8=not args.no_quantize_uint8,
        )
        size_mb = sum(p.stat().st_size for p in out_path.iterdir() if p.is_file()) / 1e6
        meta_path = out_path / "extract_meta.json"
    else:
        out_path = save_distill_shard(
            args.out,
            raw_cat,
            ids_cat,
            probs_cat,
            quantize_uint8=not args.no_quantize_uint8,
        )
        size_mb = out_path.stat().st_size / 1e6
        meta_path = out_path.with_suffix(".json")
    meta = {
        "teacher": args.teacher,
        "tokenizer_style": args.tokenizer_style,
        "window_bytes": args.window_bytes,
        "context_bytes": args.context_bytes,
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
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Saved shard -> {out_path} ({size_mb:.2f} MB) | meta -> {meta_path}", flush=True)


if __name__ == "__main__":
    main()
