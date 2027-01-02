"""Raw byte corpora for from-scratch H-Net / BitLoom training.

Files are memory-mapped and chunked on the fly rather than loaded, so a corpus
larger than RAM costs nothing extra. Sequences never straddle a file boundary:
the tail of each file that will not fill a whole sequence is dropped, because a
sequence spanning two unrelated documents teaches a transition that does not
exist.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class ByteCorpus:
    """Fixed-length byte sequences drawn from one or more files.

    Bytes map to token ids by adding ``offset`` (4 in the byte vocabulary, which
    reserves 0-3 for BOE/BOS/EOS/BPE). Special tokens are the caller's business:
    a corpus is raw content, and wrapping documents is a decision about the data,
    not about the loader.
    """

    def __init__(
        self,
        paths: str | Path | list[str | Path],
        *,
        seq_len: int,
        offset: int = 4,
        stride: int | None = None,
        doc_sep: bytes | None = None,
    ) -> None:
        if seq_len <= 1:
            raise ValueError("seq_len must exceed 1 -- a sequence needs at least one target")
        if isinstance(paths, (str, Path)):
            paths = [paths]
        if not paths:
            raise ValueError("ByteCorpus needs at least one file")
        if doc_sep is not None and len(doc_sep) != 1:
            raise ValueError(f"doc_sep must be a single byte (e.g. b'\\x00'), got {doc_sep!r}")

        self.seq_len = seq_len
        self.offset = offset
        self.doc_sep = doc_sep
        # Non-overlapping by default. A shorter stride multiplies the number of
        # sequences without adding information, so it is opt-in.
        self.stride = seq_len if stride is None else stride
        if self.stride <= 0:
            raise ValueError("stride must be positive")

        self._files: list[np.memmap] = []
        span_file_ids: list[int] = []
        span_offsets: list[int] = []
        counts: list[int] = []
        sep_byte = doc_sep[0] if doc_sep is not None else None
        for path in paths:
            path = Path(path)
            if not path.is_file():
                raise FileNotFoundError(f"corpus file not found: {path}")
            if path.stat().st_size < seq_len:
                continue  # too short (or empty) to yield even one sequence
            data = np.memmap(path, dtype=np.uint8, mode="r")
            file_idx = len(self._files)
            if sep_byte is None:
                nseq = (data.size - seq_len) // self.stride + 1
                self._files.append(data)
                span_file_ids.append(file_idx)
                span_offsets.append(0)
                counts.append(int(nseq))
            else:
                # Split on single-byte document boundaries and keep only documents
                # with length >= seq_len so long-context windows stay single-document.
                seps = np.flatnonzero(data == sep_byte)
                doc_starts = np.empty(seps.size + 1, dtype=np.int64)
                doc_ends = np.empty(seps.size + 1, dtype=np.int64)
                doc_starts[0] = 0
                if seps.size > 0:
                    doc_ends[:-1] = seps
                    doc_starts[1:] = seps + 1
                doc_ends[-1] = data.size
                lengths = doc_ends - doc_starts
                valid = lengths >= seq_len
                if not np.any(valid):
                    continue
                self._files.append(data)
                v_starts = doc_starts[valid]
                v_counts = (lengths[valid] - seq_len) // self.stride + 1
                span_file_ids.extend([file_idx] * int(v_starts.size))
                span_offsets.extend(v_starts.tolist())
                counts.extend(v_counts.tolist())

        if not self._files:
            raise ValueError(f"no file or document in the corpus holds {seq_len} bytes")

        self._span_file_ids = np.asarray(span_file_ids, dtype=np.int64)
        self._span_offsets = np.asarray(span_offsets, dtype=np.int64)
        self._counts = np.asarray(counts, dtype=np.int64)
        self._cumulative = np.cumsum(self._counts, dtype=np.int64)

    def __len__(self) -> int:
        return int(self._cumulative[-1])

    @property
    def total_bytes(self) -> int:
        return int(sum(data.size for data in self._files))

    def batch(self, indices: np.ndarray | list[int]) -> dict[str, np.ndarray]:
        """Materialise one batch of byte token ids and valid masks."""
        indices = np.asarray(indices, dtype=np.int64)
        tokens = np.empty((indices.size, self.seq_len), dtype=np.int32)
        if indices.size == 0:
            return {"tokens": tokens, "mask": np.ones_like(tokens, dtype=bool)}
        span_ids = np.searchsorted(self._cumulative, indices, side="right")
        prev = np.where(span_ids > 0, self._cumulative[span_ids - 1], 0)
        file_ids = self._span_file_ids[span_ids]
        starts = self._span_offsets[span_ids] + (indices - prev) * self.stride
        for row, (file_id, start) in enumerate(zip(file_ids.tolist(), starts.tolist())):
            data = self._files[file_id]
            tokens[row] = data[start : start + self.seq_len].astype(np.int32) + self.offset
        return {"tokens": tokens, "mask": np.ones_like(tokens, dtype=bool)}


def write_byte_corpus(path: str | Path, text: str | bytes) -> Path:
    """Write raw bytes to ``path``. Convenience for tests and small corpora."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8") if isinstance(text, str) else text)
    return path
