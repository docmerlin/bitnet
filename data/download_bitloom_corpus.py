"""Download a balanced multi-domain byte corpus (English prose, Wikipedia, textbooks, math, code).

Streams non-gated HuggingFace Parquet datasets directly into raw UTF-8 files
under ``runs/corpora/<name>/`` with strictly disjoint validation and training
splits per domain, ready for :class:`blt.mlx_data.ByteCorpus` and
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
) -> dict:
    val_target = int(spec.val_mb * val_scale * 1024 * 1024)
    train_target = int(spec.train_mb * scale * 1024 * 1024)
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
            if len(text) < spec.min_chars:
                skipped += 1
                continue
            if len(text) > spec.max_chars:
                text = text[: spec.max_chars]
            encoded = text.encode("utf-8", errors="ignore") + _DOC_SEP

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


def _stream_source_task(task: tuple[SourceSpec, str, float, float]) -> dict:
    spec, out_dir_str, scale, val_scale = task
    return _stream_source(spec, out_dir=Path(out_dir_str), scale=scale, val_scale=val_scale)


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
        "--workers",
        type=int,
        default=1,
        help="Number of parallel download worker processes (1..len(DEFAULT_SOURCES))",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    workers = max(1, min(int(args.workers), len(DEFAULT_SOURCES)))
    if workers > 1:
        tasks = [(spec, str(out_dir), args.scale, args.val_scale) for spec in DEFAULT_SOURCES]
        pool = ProcessPoolExecutor(max_workers=workers)
        records = list(pool.map(_stream_source_task, tasks))
        pool.shutdown(wait=False, cancel_futures=True)
    else:
        records = [
            _stream_source(spec, out_dir=out_dir, scale=args.scale, val_scale=args.val_scale)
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
