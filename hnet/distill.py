"""Byte-Trie KL Distillation: project BPE teacher logits onto exact 256-way byte distributions.

Bridges any BPE-tokenized open teacher (Qwen, Llama, DeepSeek, Gemma, etc.) to
BitLoom's raw byte-level output head without vocabulary mismatch:

1. Offline teacher extraction saves compact top-K BPE ``(token_id, logit)`` +
   full-vocab ``logsumexp`` per token position.
2. :func:`project_bpe_topk_to_bytes` marginalizes each token's top-K BPE
   distribution into exact per-byte conditional soft targets
   ``P_T(b_j | b_0..b_{j-1})`` by filtering candidates matching the observed
   ground-truth byte prefix and summing probabilities grouped by ``w[j]``.
3. :func:`soft_byte_kl_loss` computes an ``mx.compile``-friendly blended
   ``(1 - alpha) * hard_ce + alpha * soft_ce`` over sparse top-K_b byte
   targets (automatically falling back to pure hard CE where teacher prefix
   mass is zero).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import difflib
import json
from pathlib import Path
import re
from typing import Sequence
import zipfile

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def _gpt2_unicode_to_bytes() -> dict[str, int]:
    """Invert the standard GPT-2 / Qwen / Llama-3 byte-level BPE unicode map."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_SP_BYTE_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


def _inspect_decoder_config(tokenizer) -> tuple[bool, bool, str | None]:
    """Inspect a HuggingFace fast tokenizer's decoder pipeline if available.

    Returns ``(is_byte_level, has_byte_fallback, metaspace_char)``.
    """
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or not hasattr(backend, "to_str"):
        return False, False, None
    try:
        spec = json.loads(backend.to_str())
    except Exception:
        return False, False, None

    is_byte_level = False
    has_byte_fallback = False
    metaspace_char: str | None = None

    def _walk(node) -> None:
        nonlocal is_byte_level, has_byte_fallback, metaspace_char
        if not isinstance(node, dict):
            return
        kind = node.get("type")
        if kind == "ByteLevel":
            is_byte_level = True
        elif kind == "ByteFallback":
            has_byte_fallback = True
        elif kind == "Metaspace":
            rep = node.get("replacement")
            metaspace_char = rep if isinstance(rep, str) and len(rep) == 1 else "\u2581"
        elif kind == "Replace":
            pat = node.get("pattern")
            content = node.get("content")
            if isinstance(pat, dict) and pat.get("String") == "\u2581" and content == " ":
                metaspace_char = "\u2581"
        for child in node.get("decoders", ()) or ():
            _walk(child)

    _walk(spec.get("decoder"))
    return is_byte_level, has_byte_fallback, metaspace_char


def build_byte_vocab(
    tokenizer,
    vocab_size: int | None = None,
    *,
    style: str = "auto",
) -> list[bytes]:
    """Return a list mapping each token id ``0..V-1`` to its exact raw UTF-8 ``bytes``.

    Supports heterogeneous tokenizer families cleanly:
    - Byte-level BPE (GPT-2/4, Qwen3/3.5, OLMo-3, DeepSeek-V3, Llama-3, Marin,
      Granite-4, Ling-2.0, Nemotron-3, StarCoder2, Mistral Tekken HF-fast).
    - SentencePiece / Metaspace + ``<0xHH>`` byte fallback (Gemma 3/4, GLM-4.5,
      Mixtral/Mistral v1–v3).
    - Raw UTF-8 / tiktoken fallback decoders.
    """
    if style not in ("auto", "byte_level", "sentencepiece", "raw"):
        raise ValueError(f"Unknown tokenizer style: {style!r}")

    u2b = _gpt2_unicode_to_bytes()
    raw_vocab: dict[str, int] = tokenizer.get_vocab()
    max_id = max(raw_vocab.values()) if raw_vocab else 0
    size = max(max_id + 1, int(vocab_size or 0))
    id_to_tok: list[str | None] = [None] * size
    for tok_str, tid in raw_vocab.items():
        if 0 <= tid < size:
            id_to_tok[tid] = tok_str

    if style == "byte_level":
        is_byte_level, has_byte_fallback, metaspace_char = True, False, None
    elif style == "sentencepiece":
        is_byte_level, has_byte_fallback, metaspace_char = False, True, "\u2581"
    elif style == "raw":
        is_byte_level, has_byte_fallback, metaspace_char = False, False, None
    else:
        is_byte_level, has_byte_fallback, metaspace_char = _inspect_decoder_config(tokenizer)
        if not (is_byte_level or has_byte_fallback or metaspace_char):
            # Heuristic detection for slow/custom/mock tokenizers without backend_tokenizer.
            has_byte_fallback = "<0x0A>" in raw_vocab or "<0x00>" in raw_vocab or any(
                _SP_BYTE_RE.fullmatch(s) for s in raw_vocab if len(s) == 6 and s.startswith("<0x")
            )
            if any("\u2581" in s for s in raw_vocab):
                metaspace_char = "\u2581"
            if not has_byte_fallback and metaspace_char is None:
                # GPT-2 byte-level BPE maps space 0x20 -> 'Ġ' (U+0120) and '\n' -> 'Ċ' (U+010A).
                if any(("\u0120" in s or "\u010a" in s) for s in raw_vocab):
                    is_byte_level = True

    special_ids = set(getattr(tokenizer, "all_special_ids", ()) or ())
    out: list[bytes] = [b""] * size
    for tid, tok_str in enumerate(id_to_tok):
        if tok_str is None or tid in special_ids:
            out[tid] = b""
            continue
        # 1. SentencePiece <0xHH> single-byte fallback tokens MUST be handled before
        #    GPT-2 u2b lookup because '<', '0', 'x', hex digits, '>' are all ASCII in u2b.
        if has_byte_fallback and len(tok_str) == 6 and tok_str.startswith("<0x"):
            m = _SP_BYTE_RE.fullmatch(tok_str)
            if m is not None:
                out[tid] = bytes([int(m.group(1), 16)])
                continue
        # 2. Byte-level BPE (GPT-2 unicode-to-byte map).
        if is_byte_level and all(ch in u2b for ch in tok_str):
            out[tid] = bytes(u2b[ch] for ch in tok_str)
            continue
        # 3. SentencePiece Metaspace ('▁' -> ' ' without HF single-token space stripping).
        if metaspace_char is not None:
            out[tid] = tok_str.replace(metaspace_char, " ").encode("utf-8")
            continue
        # 4. Raw / Tekken / custom fallback.
        try:
            decoded = tokenizer.decode(
                [tid],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            out[tid] = decoded.encode("utf-8")
        except TypeError:
            try:
                out[tid] = tokenizer.decode([tid], skip_special_tokens=True).encode("utf-8")
            except Exception:
                out[tid] = tok_str.encode("utf-8", errors="ignore")
        except Exception:
            out[tid] = tok_str.encode("utf-8", errors="ignore")
    return out


def slice_utf8_windows(
    raw_data: bytes,
    *,
    window_bytes: int,
    context_bytes: int = 0,
) -> list[tuple[bytes, bytes]]:
    """Split raw bytes into canonical UTF-8 ``(prefix_bytes, target_bytes)`` windows.

    Every teacher encoding the same corpus produces identical concatenated
    ``target_bytes`` regardless of tokenizer vocabulary or merge rules, making
    heterogeneous shards directly compatible with :func:`merge_distill_shards`.
    """
    if window_bytes < 1:
        raise ValueError(f"window_bytes must be >= 1, got {window_bytes}")
    if context_bytes < 0:
        raise ValueError(f"context_bytes must be >= 0, got {context_bytes}")

    canonical = raw_data.decode("utf-8", errors="ignore").encode("utf-8")
    n = len(canonical)
    windows: list[tuple[bytes, bytes]] = []
    start = 0
    while start < n:
        end = min(start + window_bytes, n)
        if end < n:
            # Never split a multi-byte UTF-8 codepoint across windows.
            orig_end = end
            while end > start and (canonical[end] & 0xC0) == 0x80:
                end -= 1
            if end == start:
                # Single codepoint wider than window_bytes: advance to end of codepoint.
                end = orig_end
                while end < n and (canonical[end] & 0xC0) == 0x80:
                    end += 1
        ctx_start = max(0, start - context_bytes)
        while ctx_start < start and (canonical[ctx_start] & 0xC0) == 0x80:
            ctx_start += 1
        windows.append((canonical[ctx_start:start], canonical[start:end]))
        start = end
    return windows


def align_projected_bytes_to_target(
    target_bytes: bytes,
    proj_raw: np.ndarray,
    proj_ids: np.ndarray,
    proj_probs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Align a teacher's projected byte targets onto an exact canonical ``target_bytes`` span.

    Handles:
    - Left-context prefix stripping (``proj_raw`` ends with ``target_bytes``).
    - SentencePiece ``add_dummy_prefix=True`` leading spaces (also ends with ``target_bytes``).
    - First-window cases where token 0 consumed leading bytes of ``target_bytes``.
    - Rare Unicode normalization differences (e.g. SentencePiece NFKC) via exact
      matching-block copy, falling back to zero-prob hard CE only on modified bytes.

    Returns ``(raw_u8, aligned_ids, aligned_probs, covered_bytes)`` where ``raw_u8``
    always matches ``target_bytes`` byte-for-byte.
    """
    m = len(target_bytes)
    k_bytes = int(proj_ids.shape[1]) if proj_ids.ndim == 2 else 1
    raw_u8 = np.frombuffer(target_bytes, dtype=np.uint8).copy()
    out_ids = np.zeros((m, k_bytes), dtype=np.uint8)
    out_probs = np.zeros((m, k_bytes), dtype=np.float16)
    if m == 0 or proj_raw.size == 0:
        return raw_u8, out_ids, out_probs, 0

    proj_b = np.asarray(proj_raw, dtype=np.uint8).tobytes()
    n_proj = len(proj_b)
    if n_proj >= m and proj_b.endswith(target_bytes):
        off = n_proj - m
        out_ids[:] = proj_ids[off:]
        out_probs[:] = proj_probs[off:]
    elif n_proj < m and target_bytes.endswith(proj_b):
        off = m - n_proj
        out_ids[off:] = proj_ids
        out_probs[off:] = proj_probs
    else:
        # Rare tokenizer normalization difference: match on tail window to avoid
        # aligning against repeated prefix text.
        tail_off = max(0, n_proj - m - 32)
        matcher = difflib.SequenceMatcher(None, target_bytes, proj_b[tail_off:], autojunk=False)
        for i_tgt, i_src, size in matcher.get_matching_blocks():
            if size > 0:
                src = tail_off + i_src
                out_ids[i_tgt : i_tgt + size] = proj_ids[src : src + size]
                out_probs[i_tgt : i_tgt + size] = proj_probs[src : src + size]

    covered = int(np.sum(np.sum(out_probs.astype(np.float32), axis=-1) > 0.5))
    return raw_u8, out_ids, out_probs, covered


@dataclass
class ByteProjectionStats:
    total_tokens: int
    total_bytes: int
    covered_bytes: int
    gt_in_topk_tokens: int
    mean_topk_mass: float
    mean_byte_entropy_bits: float

    @property
    def byte_coverage(self) -> float:
        return self.covered_bytes / max(self.total_bytes, 1)

    @property
    def token_topk_hit_rate(self) -> float:
        return self.gt_in_topk_tokens / max(self.total_tokens, 1)


def project_bpe_topk_to_bytes(
    target_token_ids: Sequence[int] | np.ndarray,
    topk_ids: np.ndarray,
    topk_logits: np.ndarray,
    logsumexp: np.ndarray,
    vocab_bytes: Sequence[bytes],
    *,
    max_byte_targets: int = 16,
    temperature: float = 1.0,
    min_surviving_mass: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, ByteProjectionStats]:
    """Project BPE top-K teacher logits into sparse per-byte conditional distributions.

    Parameters
    ----------
    target_token_ids:
        Ground-truth next BPE token ids ``[T]`` predicted at each teacher step.
    topk_ids:
        ``[T, K]`` int32 candidate BPE token ids at each step.
    topk_logits:
        ``[T, K]`` float32/float16 teacher logits for ``topk_ids``.
    logsumexp:
        ``[T]`` float32 full-vocabulary ``logsumexp(logits / temperature)`` at each step
        (when ``temperature == 1.0``, simply ``logsumexp(logits)``).
    vocab_bytes:
        Mapping ``token_id -> bytes`` from :func:`build_byte_vocab`.
    max_byte_targets:
        Maximum sparse next-byte targets retained per byte position (default: 16).
    temperature:
        Softmax temperature applied to teacher logits (default: 1.0).
    min_surviving_mass:
        Minimum total probability mass of prefix-matching candidates required to
        emit a soft byte target; below this threshold the byte falls back to hard CE.

    Returns
    -------
    raw_bytes:
        ``[L]`` uint8 ground-truth byte stream corresponding to ``target_token_ids``.
    byte_target_ids:
        ``[L, max_byte_targets]`` uint8 candidate byte values ``0..255``.
    byte_target_probs:
        ``[L, max_byte_targets]`` float16 conditional probabilities (sum to 1.0 on
        covered bytes, 0.0 on uncovered fallback bytes).
    stats:
        :class:`ByteProjectionStats` coverage and entropy diagnostics.
    """
    if max_byte_targets < 1 or max_byte_targets > 256:
        raise ValueError(f"max_byte_targets must be in 1..256, got {max_byte_targets}")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")

    t_ids = np.asarray(target_token_ids, dtype=np.int64)
    tk_ids = np.asarray(topk_ids, dtype=np.int64)
    tk_logits = np.asarray(topk_logits, dtype=np.float64)
    lse = np.asarray(logsumexp, dtype=np.float64)
    num_tokens = len(t_ids)
    if tk_ids.shape[0] != num_tokens or tk_logits.shape != tk_ids.shape or lse.shape != (num_tokens,):
        raise ValueError("Mismatched shapes between target_token_ids, topk_ids, topk_logits, and logsumexp")

    # Pre-resolve token byte lengths to allocate exact output buffers once.
    gt_bytes_list = [vocab_bytes[int(tid)] if 0 <= int(tid) < len(vocab_bytes) else b"" for tid in t_ids]
    total_bytes = sum(len(b) for b in gt_bytes_list)

    raw_bytes = np.empty((total_bytes,), dtype=np.uint8)
    out_ids = np.zeros((total_bytes, max_byte_targets), dtype=np.uint8)
    out_probs = np.zeros((total_bytes, max_byte_targets), dtype=np.float16)

    v_len = len(vocab_bytes)
    inv_t = 1.0 / float(temperature)
    pos = 0
    covered_bytes = 0
    gt_hits = 0
    mass_sum = 0.0
    entropy_sum = 0.0

    for i in range(num_tokens):
        gt_b = gt_bytes_list[i]
        m = len(gt_b)
        if m == 0:
            continue
        raw_bytes[pos : pos + m] = np.frombuffer(gt_b, dtype=np.uint8)

        row_ids = tk_ids[i]
        if int(t_ids[i]) in row_ids:
            gt_hits += 1

        # Exact probabilities under the teacher's full vocabulary normalization.
        if temperature == 1.0:
            probs = np.exp(np.clip(tk_logits[i] - lse[i], -80.0, 0.0))
        else:
            scaled = tk_logits[i] * inv_t
            # Renormalize within top-K if temperature != 1 (or caller passed scaled lse).
            s_max = float(np.max(scaled))
            exps = np.exp(scaled - s_max)
            probs = exps / max(float(np.sum(exps)), 1e-30)
        mass_sum += float(np.sum(probs))

        # Active candidates: list of (token_bytes, prob) matching prefix gt_b[:j].
        active: list[tuple[bytes, float]] = []
        for k_idx in range(row_ids.shape[0]):
            cid = int(row_ids[k_idx])
            p = float(probs[k_idx])
            if p <= 0.0 or cid < 0 or cid >= v_len:
                continue
            cb = vocab_bytes[cid]
            if cb:
                active.append((cb, p))

        for j in range(m):
            # Sum probability mass grouped by candidate byte cb[j] across active tokens
            # whose length > j.
            buckets: dict[int, float] = {}
            total_p = 0.0
            for cb, p in active:
                if len(cb) > j:
                    b_val = cb[j]
                    buckets[b_val] = buckets.get(b_val, 0.0) + p
                    total_p += p

            if total_p >= min_surviving_mass and buckets:
                items = sorted(buckets.items(), key=lambda kv: kv[1], reverse=True)[:max_byte_targets]
                kept_mass = sum(p for _, p in items)
                if kept_mass > 0.0:
                    inv_kept = 1.0 / kept_mass
                    ent = 0.0
                    for slot, (b_val, p) in enumerate(items):
                        pn = p * inv_kept
                        out_ids[pos + j, slot] = b_val
                        out_probs[pos + j, slot] = np.float16(pn)
                        if pn > 1e-12:
                            ent -= pn * np.log2(pn)
                    # Normalize float16 sum cleanly so probabilities don't drift.
                    covered_bytes += 1
                    entropy_sum += ent

            # Advance prefix filter to gt_b[: j + 1] for byte j + 1.
            if j + 1 < m and active:
                gt_byte = gt_b[j]
                active = [(cb, p) for cb, p in active if len(cb) > j + 1 and cb[j] == gt_byte]

        pos += m

    stats = ByteProjectionStats(
        total_tokens=num_tokens,
        total_bytes=total_bytes,
        covered_bytes=covered_bytes,
        gt_in_topk_tokens=gt_hits,
        mean_topk_mass=mass_sum / max(num_tokens, 1),
        mean_byte_entropy_bits=entropy_sum / max(covered_bytes, 1),
    )
    return raw_bytes, out_ids, out_probs, stats


def save_distill_shard(
    path: str | Path,
    raw_bytes: np.ndarray,
    byte_target_ids: np.ndarray,
    byte_target_probs: np.ndarray,
    *,
    doc_starts: np.ndarray | None = None,
    quantize_uint8: bool = False,
    compressed: bool = True,
) -> Path:
    """Save projected byte-level soft teacher targets into an ``.npz`` shard.

    When ``quantize_uint8=True``, stores probabilities as ``uint8`` in ``0..255``
    (paired with ``compressed=True`` / deflate) for ~4x smaller disk footprint.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    probs = np.asarray(byte_target_probs, dtype=np.float32)
    payload: dict[str, np.ndarray] = {
        "raw_bytes": np.asarray(raw_bytes, dtype=np.uint8),
        "target_ids": np.asarray(byte_target_ids, dtype=np.uint8),
    }
    if quantize_uint8:
        payload["target_probs_u8"] = np.clip(np.rint(probs * 255.0), 0.0, 255.0).astype(np.uint8)
    else:
        payload["target_probs"] = probs.astype(np.float16)
    if doc_starts is not None:
        payload["doc_starts"] = np.asarray(doc_starts, dtype=np.int64)
    saver = np.savez_compressed if compressed else np.savez
    saver(str(out), **payload)
    return out


def save_distill_mmap(
    dir_path: str | Path,
    raw_bytes: np.ndarray,
    byte_target_ids: np.ndarray,
    byte_target_probs: np.ndarray,
    *,
    quantize_uint8: bool = True,
) -> Path:
    """Save projected byte-level targets as zero-copy ``mmap``-able ``.npy`` files in ``dir_path``.

    Unlike compressed ``.npz``, an ``mmap`` directory lets :class:`DistillByteCorpus`
    random-access tens of gigabytes of teacher targets with near-zero resident RAM.
    """
    out = Path(dir_path)
    out.mkdir(parents=True, exist_ok=True)
    raw = np.asarray(raw_bytes, dtype=np.uint8)
    ids = np.asarray(byte_target_ids, dtype=np.uint8)
    probs = np.asarray(byte_target_probs, dtype=np.float32)
    np.save(out / "raw_bytes.npy", raw)
    np.save(out / "target_ids.npy", ids)
    if quantize_uint8:
        probs_u8 = np.clip(np.rint(probs * 255.0), 0.0, 255.0).astype(np.uint8)
        np.save(out / "target_probs_u8.npy", probs_u8)
        stale = out / "target_probs.npy"
        if stale.exists():
            stale.unlink()
    else:
        np.save(out / "target_probs.npy", probs.astype(np.float16))
        stale = out / "target_probs_u8.npy"
        if stale.exists():
            stale.unlink()
    meta = {
        "total_bytes": int(raw.shape[0]),
        "k_bytes": int(ids.shape[1]),
        "quantize_uint8": bool(quantize_uint8),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return out


def _is_mmap_shard_dir(path: Path) -> bool:
    return path.is_dir() and (path / "raw_bytes.npy").is_file() and (path / "target_ids.npy").is_file()


def _read_npy_shape_from_npz(path: Path, member: str) -> tuple[int, ...]:
    """Read an array's shape from a ``.npz`` member header without decompressing its payload."""
    try:
        with zipfile.ZipFile(path, "r") as zf:
            with zf.open(member) as fp:
                version = np.lib.format.read_magic(fp)
                if version == (1, 0):
                    shape, _, _ = np.lib.format.read_array_header_1_0(fp)
                elif version == (2, 0):
                    shape, _, _ = np.lib.format.read_array_header_2_0(fp)
                else:
                    shape, _, _ = np.lib.format._read_array_header(fp, version)
                return tuple(int(x) for x in shape)
    except Exception:
        with np.load(str(path)) as data:
            key = member[:-4] if member.endswith(".npy") else member
            return tuple(int(x) for x in data[key].shape)


def _load_shard_arrays(path: Path, *, mmap_mode: str | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Load ``(raw_bytes, target_ids, target_probs_raw, is_u8)`` from a ``.npz`` or mmap dir."""
    if _is_mmap_shard_dir(path):
        mode = "r" if mmap_mode is None else mmap_mode
        raw = np.load(str(path / "raw_bytes.npy"), mmap_mode=mode)
        ids = np.load(str(path / "target_ids.npy"), mmap_mode=mode)
        u8_path = path / "target_probs_u8.npy"
        if u8_path.is_file():
            return raw, ids, np.load(str(u8_path), mmap_mode=mode), True
        return raw, ids, np.load(str(path / "target_probs.npy"), mmap_mode=mode), False
    with np.load(str(path)) as data:
        raw = np.asarray(data["raw_bytes"], dtype=np.uint8)
        ids = np.asarray(data["target_ids"], dtype=np.uint8)
        if "target_probs_u8" in data:
            return raw, ids, np.asarray(data["target_probs_u8"], dtype=np.uint8), True
        return raw, ids, np.asarray(data["target_probs"], dtype=np.float16), False


def _resolve_shard_paths(shard_paths: str | Path | Sequence[str | Path]) -> list[Path]:
    """Expand a single file, mmap dir, directory of shards, or sequence of shard paths."""
    if isinstance(shard_paths, (str, Path)):
        raw_items: list[Path] = [Path(shard_paths)]
    else:
        raw_items = [Path(p) for p in shard_paths]
    if not raw_items:
        raise ValueError("DistillByteCorpus requires at least one shard path")

    resolved: list[Path] = []
    for item in raw_items:
        if _is_mmap_shard_dir(item):
            resolved.append(item)
        elif item.is_dir():
            children = sorted(
                p for p in item.iterdir()
                if (p.is_file() and p.suffix == ".npz") or _is_mmap_shard_dir(p)
            )
            if not children:
                raise ValueError(f"No .npz or mmap distill shards found in directory: {item}")
            resolved.extend(children)
        elif item.is_file():
            resolved.append(item)
        else:
            raise FileNotFoundError(f"Distill shard path does not exist: {item}")
    return resolved


def merge_distill_shards(
    shard_paths: Sequence[str | Path],
    out_path: str | Path,
    *,
    weights: Sequence[float] | None = None,
    max_byte_targets: int = 8,
    quantize_uint8: bool = True,
    compressed: bool = True,
    mmap_out: bool = False,
) -> Path:
    """Ensemble multiple Byte-Trie teacher shards over identical ``raw_bytes``.

    Teachers may use completely different BPE/SentencePiece/Tekken tokenizers:
    because each shard lives in the universal 256-byte space, weighted probability
    averaging fills each teacher's mid-token entropy blind spots with the others'
    fresh token-boundary distributions. If a teacher has zero coverage on byte ``i``,
    remaining covered teachers automatically renormalize to 1.0.
    """
    if not shard_paths:
        raise ValueError("merge_distill_shards requires at least one shard")
    loaded = [_load_shard_arrays(Path(p)) for p in shard_paths]
    raw_ref = np.asarray(loaded[0][0], dtype=np.uint8)
    for idx, (rb_raw, _, _, _) in enumerate(loaded[1:], start=1):
        rb = np.asarray(rb_raw, dtype=np.uint8)
        if rb.shape != raw_ref.shape or not np.array_equal(rb, raw_ref):
            raise ValueError(f"Shard {idx} raw_bytes do not match shard 0")
    w = [1.0 / len(loaded)] * len(loaded) if weights is None else [float(x) for x in weights]
    if len(w) != len(loaded) or any(x < 0.0 for x in w) or sum(w) <= 0.0:
        raise ValueError("weights must match shard_paths with positive sum")

    id_arrs = [np.asarray(ids, dtype=np.uint8) for _, ids, _, _ in loaded]
    prob_arrs = [
        (np.asarray(p, dtype=np.float32) / 255.0) if is_u8 else np.asarray(p, dtype=np.float32)
        for _, _, p, is_u8 in loaded
    ]
    n_bytes = int(raw_ref.shape[0])
    out_ids = np.zeros((n_bytes, max_byte_targets), dtype=np.uint8)
    out_probs = np.zeros((n_bytes, max_byte_targets), dtype=np.float32)

    for pos in range(n_bytes):
        buckets: dict[int, float] = {}
        w_sum = 0.0
        for s_idx in range(len(loaded)):
            row_p = prob_arrs[s_idx][pos]
            row_sum = float(np.sum(row_p))
            if row_sum <= 1e-6:
                continue
            scale = w[s_idx] / row_sum
            w_sum += w[s_idx]
            row_id = id_arrs[s_idx][pos]
            for k in range(row_p.shape[0]):
                p = float(row_p[k])
                if p > 0.0:
                    b_val = int(row_id[k])
                    buckets[b_val] = buckets.get(b_val, 0.0) + p * scale
        if w_sum > 0.0 and buckets:
            items = sorted(buckets.items(), key=lambda kv: kv[1], reverse=True)[:max_byte_targets]
            kept = sum(p for _, p in items)
            if kept > 0.0:
                inv = 1.0 / kept
                for slot, (b_val, p) in enumerate(items):
                    out_ids[pos, slot] = b_val
                    out_probs[pos, slot] = p * inv

    if mmap_out:
        return save_distill_mmap(
            out_path,
            raw_ref,
            out_ids,
            out_probs,
            quantize_uint8=quantize_uint8,
        )
    return save_distill_shard(
        out_path,
        raw_ref,
        out_ids,
        out_probs,
        quantize_uint8=quantize_uint8,
        compressed=compressed,
    )


class DistillByteCorpus:
    """Windowed byte corpus paired with pre-projected sparse teacher byte distributions.

    Accepts a single ``.npz`` shard, a zero-copy ``mmap`` shard directory
    (:func:`save_distill_mmap`), a directory containing multiple ``.npz`` / ``mmap``
    shards, or an explicit list of shard paths. Supports bounded LRU caching for
    multi-GB ``.npz`` folders and zero-copy random access for ``mmap`` shards.

    Supports both standalone ``sample_batch(batch_size, rng)`` (``seq_len + 1`` layout)
    and ``ByteCorpus``-compatible ``batch(indices)`` (``seq_len`` layout aligned with
    ``shifted_labels`` in :class:`hnet.mlx_train.MLXHNetTrainer`).
    """

    def __init__(
        self,
        shard_path: str | Path | Sequence[str | Path],
        *,
        seq_len: int,
        offset: int = 4,
        max_loaded_shards: int = 4,
    ) -> None:
        self.seq_len = int(seq_len)
        self.offset = int(offset)
        self.max_loaded_shards = max(1, int(max_loaded_shards))
        self.shard_paths = _resolve_shard_paths(shard_path)

        self._shard_is_mmap: list[bool] = []
        self._shard_bytes: list[int] = []
        self._mmap_handles: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, bool]] = {}
        self._npz_cache: OrderedDict[int, tuple[np.ndarray, np.ndarray, np.ndarray, bool]] = OrderedDict()

        k_ref: int | None = None
        valid_counts: list[int] = []
        for idx, p in enumerate(self.shard_paths):
            is_mmap = _is_mmap_shard_dir(p)
            self._shard_is_mmap.append(is_mmap)
            if is_mmap:
                arrs = _load_shard_arrays(p, mmap_mode="r")
                self._mmap_handles[idx] = arrs
                n_bytes = int(arrs[0].shape[0])
                k_cur = int(arrs[1].shape[1])
            else:
                raw_shape = _read_npy_shape_from_npz(p, "raw_bytes.npy")
                ids_shape = _read_npy_shape_from_npz(p, "target_ids.npy")
                n_bytes = int(raw_shape[0])
                k_cur = int(ids_shape[1])
            if k_ref is None:
                k_ref = k_cur
            elif k_cur != k_ref:
                raise ValueError(f"Shard {p} has k_bytes={k_cur}, expected {k_ref}")
            if n_bytes < self.seq_len + 1:
                raise ValueError(
                    f"Distill shard {p} has only {n_bytes} bytes, need at least {self.seq_len + 1}"
                )
            self._shard_bytes.append(n_bytes)
            valid_counts.append(n_bytes - self.seq_len)

        assert k_ref is not None
        self.k_bytes = int(k_ref)
        self.total_bytes = int(sum(self._shard_bytes))
        self._valid_counts = np.asarray(valid_counts, dtype=np.int64)
        self._cum_valid = np.cumsum(self._valid_counts, dtype=np.int64)
        self._total_valid = int(self._cum_valid[-1])
        self._max_start = self._total_valid - 1

    @property
    def num_shards(self) -> int:
        return len(self.shard_paths)

    def _get_shard(self, shard_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        if self._shard_is_mmap[shard_idx]:
            return self._mmap_handles[shard_idx]
        cached = self._npz_cache.get(shard_idx)
        if cached is not None:
            self._npz_cache.move_to_end(shard_idx)
            return cached
        arrs = _load_shard_arrays(self.shard_paths[shard_idx])
        self._npz_cache[shard_idx] = arrs
        if len(self._npz_cache) > self.max_loaded_shards:
            self._npz_cache.popitem(last=False)
        return arrs

    def _locate(self, global_idx: int) -> tuple[int, int]:
        g = int(global_idx)
        if g < 0 or g >= self._total_valid:
            raise IndexError(f"Window index {g} out of range [0, {self._total_valid})")
        shard_idx = int(np.searchsorted(self._cum_valid, g, side="right"))
        base = int(self._cum_valid[shard_idx - 1]) if shard_idx > 0 else 0
        return shard_idx, g - base

    @property
    def raw_bytes(self) -> np.ndarray:
        """Direct access to single-shard ``raw_bytes`` (backwards-compatible)."""
        if len(self.shard_paths) != 1:
            raise AttributeError("raw_bytes property is only defined for single-shard DistillByteCorpus")
        return self._get_shard(0)[0]

    @property
    def target_ids(self) -> np.ndarray:
        """Direct access to single-shard ``target_ids`` (backwards-compatible)."""
        if len(self.shard_paths) != 1:
            raise AttributeError("target_ids property is only defined for single-shard DistillByteCorpus")
        return self._get_shard(0)[1]

    @property
    def target_probs(self) -> np.ndarray:
        """Direct access to single-shard ``target_probs`` as float16 (backwards-compatible)."""
        if len(self.shard_paths) != 1:
            raise AttributeError("target_probs property is only defined for single-shard DistillByteCorpus")
        _, _, probs, is_u8 = self._get_shard(0)
        return (np.asarray(probs, dtype=np.float32) / 255.0).astype(np.float16) if is_u8 else probs

    def __len__(self) -> int:
        return self._total_valid

    def batch(self, indices: np.ndarray | Sequence[int]) -> dict[str, np.ndarray]:
        """ByteCorpus-compatible batch aligned with ``shifted_labels(tokens, mask)``."""
        starts = np.asarray(indices, dtype=np.int64)
        bsz = int(starts.shape[0])
        L = self.seq_len
        toks = np.empty((bsz, L), dtype=np.int32)
        t_ids = np.full((bsz, L, self.k_bytes), self.offset, dtype=np.int32)
        t_probs = np.zeros((bsz, L, self.k_bytes), dtype=np.float32)
        for b, s in enumerate(starts):
            sh_idx, s_i = self._locate(int(s))
            raw, ids, probs, is_u8 = self._get_shard(sh_idx)
            toks[b] = np.asarray(raw[s_i : s_i + L], dtype=np.int32) + self.offset
            # Logit at position t predicts tokens[:, t + 1] == raw[s_i + t + 1].
            t_ids[b, :-1] = np.asarray(ids[s_i + 1 : s_i + L], dtype=np.int32) + self.offset
            p_slice = np.asarray(probs[s_i + 1 : s_i + L], dtype=np.float32)
            t_probs[b, :-1] = (p_slice * (1.0 / 255.0)) if is_u8 else p_slice
        mask = np.ones((bsz, L), dtype=np.bool_)
        return {
            "tokens": toks,
            "mask": mask,
            "teacher_ids": t_ids,
            "teacher_probs": t_probs,
        }

    def sample_batch(self, batch_size: int, rng: np.random.Generator) -> dict[str, mx.array]:
        starts = rng.integers(0, self._total_valid, size=batch_size)
        L = self.seq_len
        toks = np.empty((batch_size, L + 1), dtype=np.int32)
        t_ids = np.empty((batch_size, L, self.k_bytes), dtype=np.int32)
        t_probs = np.empty((batch_size, L, self.k_bytes), dtype=np.float32)
        for b, s in enumerate(starts):
            sh_idx, s_i = self._locate(int(s))
            raw, ids, probs, is_u8 = self._get_shard(sh_idx)
            toks[b] = np.asarray(raw[s_i : s_i + L + 1], dtype=np.int32) + self.offset
            # Predicting byte at index s_i + 1 + t uses teacher target at index s_i + 1 + t.
            t_ids[b] = np.asarray(ids[s_i + 1 : s_i + L + 1], dtype=np.int32) + self.offset
            p_slice = np.asarray(probs[s_i + 1 : s_i + L + 1], dtype=np.float32)
            t_probs[b] = (p_slice * (1.0 / 255.0)) if is_u8 else p_slice
        mask = np.ones((batch_size, L + 1), dtype=np.bool_)
        return {
            "tokens": mx.array(toks, dtype=mx.int32),
            "mask": mx.array(mask, dtype=mx.bool_),
            "teacher_ids": mx.array(t_ids, dtype=mx.int32),
            "teacher_probs": mx.array(t_probs, dtype=mx.float32),
        }


def soft_byte_kl_loss(
    logits: mx.array,
    hard_targets: mx.array,
    teacher_ids: mx.array,
    teacher_probs: mx.array,
    *,
    loss_mask: mx.array | None = None,
    alpha: float = 0.7,
    temperature: float = 1.0,
) -> tuple[mx.array, mx.array, mx.array]:
    """Blended hard byte CE + sparse Byte-Trie teacher soft CE (KL up to constant H(P_T)).

    Returns ``(blended_loss, hard_ce_mean, soft_ce_mean)`` in float32.
    Automatically falls back to pure hard CE on any byte where ``sum(teacher_probs) == 0``.
    """
    logits_f = logits.astype(mx.float32)
    hard_ce = nn.losses.cross_entropy(logits_f, hard_targets, reduction="none")

    if alpha <= 0.0:
        if loss_mask is not None:
            m = loss_mask.astype(mx.float32)
            denom = mx.maximum(mx.sum(m), 1.0)
            h_mean = mx.sum(hard_ce * m) / denom
        else:
            h_mean = mx.mean(hard_ce)
        return h_mean, h_mean, mx.array(0.0, dtype=mx.float32)

    if temperature != 1.0:
        scaled_logits = logits_f * (1.0 / float(temperature))
        log_p = scaled_logits - mx.logsumexp(scaled_logits, axis=-1, keepdims=True)
        temp_scale = float(temperature) * float(temperature)
    else:
        log_p = logits_f - mx.logsumexp(logits_f, axis=-1, keepdims=True)
        temp_scale = 1.0

    # Normalize float16-rounded teacher_probs safely; uncovered positions have sum == 0.
    prob_sum = mx.sum(teacher_probs, axis=-1, keepdims=True)
    has_soft = (prob_sum[..., 0] > 0.5).astype(mx.float32)
    norm_probs = teacher_probs / mx.maximum(prob_sum, 1e-8)
    if temperature != 1.0:
        # Power-soften sparse teacher probabilities P_T^(1/T) to match student logits / T.
        safe_p = mx.where(norm_probs > 0.0, mx.maximum(norm_probs, 1e-8), 0.0)
        softened = mx.where(norm_probs > 0.0, mx.power(safe_p, 1.0 / float(temperature)), 0.0)
        norm_probs = softened / mx.maximum(mx.sum(softened, axis=-1, keepdims=True), 1e-8)

    gathered_log_p = mx.take_along_axis(log_p, teacher_ids, axis=-1)
    soft_ce = -mx.sum(norm_probs * gathered_log_p, axis=-1) * temp_scale

    eff_alpha = float(alpha) * has_soft
    blended = (1.0 - eff_alpha) * hard_ce + eff_alpha * soft_ce

    if loss_mask is not None:
        m = loss_mask.astype(mx.float32)
        denom = mx.maximum(mx.sum(m), 1.0)
        soft_denom = mx.maximum(mx.sum(m * has_soft), 1.0)
        return (
            mx.sum(blended * m) / denom,
            mx.sum(hard_ce * m) / denom,
            mx.sum(soft_ce * m * has_soft) / soft_denom,
        )
    soft_denom = mx.maximum(mx.sum(has_soft), 1.0)
    return (
        mx.mean(blended),
        mx.mean(hard_ce),
        mx.sum(soft_ce * has_soft) / soft_denom,
    )
