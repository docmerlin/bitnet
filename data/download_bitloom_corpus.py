"""Download a balanced multi-domain byte corpus (English prose, Wikipedia, textbooks, math, code).

Streams non-gated HuggingFace Parquet datasets directly into raw UTF-8 files
under ``runs/corpora/<name>/`` with strictly disjoint validation and training
splits per domain, ready for :class:`hnet.data.ByteCorpus` and
``hnet/mlx_train.py --corpus ...``.

Example:
    ./bin/python data/download_bitloom_corpus.py --out-dir runs/corpora/bitloom_mix_v1 --scale 1.0
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import sys
import time

from datasets import load_dataset


@dataclass(frozen=True)
class SourceSpec:
    name: str
    domain: str
    hf_path: str
    hf_config: str | None
    text_field: str
    train_mb: float
    val_mb: float
    min_chars: int = 128
    max_chars: int = 65536


DEFAULT_SOURCES: tuple[SourceSpec, ...] = (
    SourceSpec(
        name="fineweb_edu",
        domain="text",
        hf_path="HuggingFaceFW/fineweb-edu",
        hf_config="sample-10BT",
        text_field="text",
        train_mb=80.0,
        val_mb=2.0,
    ),
    SourceSpec(
        name="wikipedia_en",
        domain="text",
        hf_path="wikimedia/wikipedia",
        hf_config="20231101.en",
        text_field="text",
        train_mb=40.0,
        val_mb=2.0,
    ),
    SourceSpec(
        name="cosmopedia_v2",
        domain="text",
        hf_path="HuggingFaceTB/smollm-corpus",
        hf_config="cosmopedia-v2",
        text_field="text",
        train_mb=30.0,
        val_mb=2.0,
    ),
    SourceSpec(
        name="finemath_3plus",
        domain="math",
        hf_path="HuggingFaceTB/finemath",
        hf_config="finemath-3plus",
        text_field="text",
        train_mb=50.0,
        val_mb=2.0,
    ),
    SourceSpec(
        name="codeparrot_clean",
        domain="code",
        hf_path="codeparrot/codeparrot-clean",
        hf_config=None,
        text_field="content",
        train_mb=25.0,
        val_mb=1.0,
    ),
    SourceSpec(
        name="opc_code_web",
        domain="code",
        hf_path="OpenCoder-LLM/opc-fineweb-code-corpus",
        hf_config=None,
        text_field="text",
        train_mb=25.0,
        val_mb=1.0,
    ),
)

_DOC_SEP = b"\n\n"


def _stream_source(
    spec: SourceSpec,
    *,
    out_dir: Path,
    scale: float,
    val_scale: float,
    min_chars: int | None = None,
    max_chars: int | None = None,
    doc_sep: bytes = _DOC_SEP,
) -> dict:
    val_target = int(spec.val_mb * val_scale * 1024 * 1024)
    train_target = int(spec.train_mb * scale * 1024 * 1024)
    eff_min_chars = spec.min_chars if min_chars is None else int(min_chars)
    eff_max_chars = spec.max_chars if max_chars is None else int(max_chars)
    val_path = out_dir / f"val_{spec.name}.txt"
    train_path = out_dir / f"train_{spec.name}.txt"

    t0 = time.perf_counter()
    ds = load_dataset(spec.hf_path, spec.hf_config, split="train", streaming=True)

    val_bytes = 0
    val_docs = 0
    train_bytes = 0
    train_docs = 0
    skipped = 0

    with val_path.open("wb") as vf, train_path.open("wb") as tf:
        for row in ds:
            raw = row.get(spec.text_field)
            if not isinstance(raw, str):
                skipped += 1
                continue
            text = raw.strip()
            if len(text) < eff_min_chars:
                skipped += 1
                continue
            if len(text) > eff_max_chars:
                text = text[:eff_max_chars]
            encoded = text.encode("utf-8", errors="ignore")
            if doc_sep == b"\x00":
                encoded = encoded.replace(b"\x00", b" ")
            encoded = encoded + doc_sep

            # Disjoint split: first val_target bytes go strictly to val, rest to train.
            if val_bytes < val_target:
                vf.write(encoded)
                val_bytes += len(encoded)
                val_docs += 1
            elif train_bytes < train_target:
                tf.write(encoded)
                train_bytes += len(encoded)
                train_docs += 1
            else:
                break

    elapsed = time.perf_counter() - t0
    info = {
        **asdict(spec),
        "val_path": str(val_path),
        "train_path": str(train_path),
        "val_bytes": val_bytes,
        "val_docs": val_docs,
        "train_bytes": train_bytes,
        "train_docs": train_docs,
        "skipped_docs": skipped,
        "elapsed_s": round(elapsed, 2),
    }
    print(
        f"[ok] {spec.name:<18} ({spec.domain:<4}) | "
        f"train={train_bytes / 1e6:6.2f} MB ({train_docs:,} docs) | "
        f"val={val_bytes / 1e6:4.2f} MB ({val_docs:,} docs) | "
        f"{elapsed:5.1f}s",
        flush=True,
    )
    return info


def _stream_source_task(task: tuple[SourceSpec, str, float, float, int | None, int | None, bytes]) -> dict:
    spec, out_dir_str, scale, val_scale, min_chars, max_chars, doc_sep = task
    return _stream_source(
        spec,
        out_dir=Path(out_dir_str),
        scale=scale,
        val_scale=val_scale,
        min_chars=min_chars,
        max_chars=max_chars,
        doc_sep=doc_sep,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download multi-domain text/math/code byte corpus.")
    parser.add_argument("--out-dir", type=str, default="runs/corpora/bitloom_mix_v1")
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Multiplier on default train sizes (1.0 = ~250 MB train, 4.0 = ~1 GB train)",
    )
    parser.add_argument(
        "--val-scale",
        type=float,
        default=1.0,
        help="Multiplier on default validation sizes (1.0 = ~10 MB val)",
    )
    parser.add_argument(
        "--long-context",
        action="store_true",
        help="Filter for long single documents (min_chars=16384, max_chars=262144, null doc separator for ByteCorpus)",
    )
    parser.add_argument("--min-chars", type=int, default=None, help="Minimum document length in characters")
    parser.add_argument("--max-chars", type=int, default=None, help="Maximum document length in characters")
    parser.add_argument("--doc-sep-null", action="store_true", help="Separate documents with NUL (0x00) for single-document ByteCorpus windowing")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel download worker processes (1..len(DEFAULT_SOURCES))",
    )
    args = parser.parse_args()
    min_chars = args.min_chars if args.min_chars is not None else (16384 if args.long_context else None)
    max_chars = args.max_chars if args.max_chars is not None else (262144 if args.long_context else None)
    doc_sep = b"\x00" if (args.doc_sep_null or args.long_context) else _DOC_SEP

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    workers = max(1, min(int(args.workers), len(DEFAULT_SOURCES)))
    if workers > 1:
        tasks = [
            (spec, str(out_dir), args.scale, args.val_scale, min_chars, max_chars, doc_sep)
            for spec in DEFAULT_SOURCES
        ]
        pool = ProcessPoolExecutor(max_workers=workers)
        records = list(pool.map(_stream_source_task, tasks))
        pool.shutdown(wait=False, cancel_futures=True)
    else:
        records = [
            _stream_source(
                spec,
                out_dir=out_dir,
                scale=args.scale,
                val_scale=args.val_scale,
                min_chars=min_chars,
                max_chars=max_chars,
                doc_sep=doc_sep,
            )
            for spec in DEFAULT_SOURCES
        ]

    total_train = sum(r["train_bytes"] for r in records)
    total_val = sum(r["val_bytes"] for r in records)
    by_domain: dict[str, int] = {}
    for r in records:
        by_domain[r["domain"]] = by_domain.get(r["domain"], 0) + r["train_bytes"]

    manifest = {
        "out_dir": str(out_dir),
        "scale": args.scale,
        "val_scale": args.val_scale,
        "min_chars": min_chars,
        "max_chars": max_chars,
        "doc_sep_hex": doc_sep.hex() if len(doc_sep) == 1 else None,
        "total_train_bytes": total_train,
        "total_val_bytes": total_val,
        "train_domain_shares": {
            k: round(v / max(total_train, 1), 4) for k, v in sorted(by_domain.items())
        },
        "train_files": [r["train_path"] for r in records],
        "val_files": [r["val_path"] for r in records],
        "sources": records,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nDone in {manifest['elapsed_s']:.1f}s -> {out_dir}\n"
        f"  Train: {total_train / 1e6:.2f} MB | Val: {total_val / 1e6:.2f} MB\n"
        f"  Domain mix: {manifest['train_domain_shares']}\n"
        f"  Manifest: {manifest_path}",
        flush=True,
    )
    sys.stdout.flush()
    sys.stderr.flush()
    # Avoid lingering HuggingFace streaming aiohttp background threads on exit.
    os._exit(0)


if __name__ == "__main__":
    main()
