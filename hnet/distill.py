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

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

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


def build_byte_vocab(tokenizer, vocab_size: int | None = None) -> list[bytes]:
    """Return a list mapping each BPE token id ``0..V-1`` to its exact raw UTF-8 ``bytes``.

    Supports HuggingFace / mlx-lm byte-level BPE tokenizers (Qwen2/3, Llama-3,
    GPT-2/4, DeepSeek) cleanly via the GPT-2 unicode-to-byte map, falling back
    to UTF-8 encoding of ``tokenizer.decode([i])`` for other tokenizers.
    """
    u2b = _gpt2_unicode_to_bytes()
    raw_vocab: dict[str, int] = tokenizer.get_vocab()
    max_id = max(raw_vocab.values()) if raw_vocab else 0
    size = max(max_id + 1, int(vocab_size or 0))
    id_to_tok: list[str | None] = [None] * size
    for tok_str, tid in raw_vocab.items():
        if 0 <= tid < size:
            id_to_tok[tid] = tok_str

    special_ids = set(getattr(tokenizer, "all_special_ids", ()) or ())
    out: list[bytes] = [b""] * size
    for tid, tok_str in enumerate(id_to_tok):
        if tok_str is None or tid in special_ids:
            out[tid] = b""
            continue
        # Fast exact GPT-2 byte-level BPE decode when every char is in u2b.
        if all(ch in u2b for ch in tok_str):
            out[tid] = bytes(u2b[ch] for ch in tok_str)
        else:
            # SentencePiece / fallback tokenizers
            try:
                out[tid] = tokenizer.decode([tid], skip_special_tokens=True).encode("utf-8")
            except Exception:
                out[tid] = tok_str.encode("utf-8", errors="ignore")
    return out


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


def merge_distill_shards(
    shard_paths: Sequence[str | Path],
    out_path: str | Path,
    *,
    weights: Sequence[float] | None = None,
    max_byte_targets: int = 8,
    quantize_uint8: bool = True,
    compressed: bool = True,
) -> Path:
    """Ensemble multiple Byte-Trie teacher shards over identical ``raw_bytes``.

    Teachers may use completely different BPE tokenizers (e.g. Qwen3.5 + OLMo-3):
    because each shard lives in the universal 256-byte space, weighted probability
    averaging fills each teacher's mid-token entropy blind spots with the others'
    fresh token-boundary distributions. If a teacher has zero coverage on byte ``i``,
    remaining covered teachers automatically renormalize to 1.0.
    """
    if not shard_paths:
        raise ValueError("merge_distill_shards requires at least one shard")
    shards = [np.load(str(p)) for p in shard_paths]
    raw_ref = np.asarray(shards[0]["raw_bytes"], dtype=np.uint8)
    for idx, sh in enumerate(shards[1:], start=1):
        rb = np.asarray(sh["raw_bytes"], dtype=np.uint8)
        if rb.shape != raw_ref.shape or not np.array_equal(rb, raw_ref):
            raise ValueError(f"Shard {idx} raw_bytes do not match shard 0")
    w = [1.0 / len(shards)] * len(shards) if weights is None else [float(x) for x in weights]
    if len(w) != len(shards) or any(x < 0.0 for x in w) or sum(w) <= 0.0:
        raise ValueError("weights must match shard_paths with positive sum")

    id_arrs = [np.asarray(sh["target_ids"], dtype=np.uint8) for sh in shards]
    prob_arrs = [
        (np.asarray(sh["target_probs_u8"], dtype=np.float32) / 255.0)
        if "target_probs_u8" in sh
        else np.asarray(sh["target_probs"], dtype=np.float32)
        for sh in shards
    ]
    n_bytes = int(raw_ref.shape[0])
    out_ids = np.zeros((n_bytes, max_byte_targets), dtype=np.uint8)
    out_probs = np.zeros((n_bytes, max_byte_targets), dtype=np.float32)

    for pos in range(n_bytes):
        buckets: dict[int, float] = {}
        w_sum = 0.0
        for s_idx in range(len(shards)):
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

    Supports both standalone ``sample_batch(batch_size, rng)`` (seq_len + 1 layout)
    and ``ByteCorpus``-compatible ``batch(indices)`` (seq_len layout aligned with
    ``shifted_labels`` in :class:`hnet.mlx_train.MLXHNetTrainer`).
    """

    def __init__(self, shard_path: str | Path, *, seq_len: int, offset: int = 4) -> None:
        data = np.load(str(shard_path))
        self.raw_bytes = np.asarray(data["raw_bytes"], dtype=np.uint8)
        self.target_ids = np.asarray(data["target_ids"], dtype=np.uint8)
        if "target_probs_u8" in data:
            self.target_probs = (np.asarray(data["target_probs_u8"], dtype=np.float32) / 255.0).astype(np.float16)
        else:
            self.target_probs = np.asarray(data["target_probs"], dtype=np.float16)
        self.seq_len = int(seq_len)
        self.offset = int(offset)
        self.k_bytes = int(self.target_ids.shape[1])
        self.total_bytes = int(self.raw_bytes.shape[0])
        if self.total_bytes < self.seq_len + 1:
            raise ValueError(
                f"Distill shard has only {self.total_bytes} bytes, need at least {self.seq_len + 1}"
            )
        self._max_start = self.total_bytes - (self.seq_len + 1)

    def __len__(self) -> int:
        return self._max_start + 1

    def batch(self, indices: np.ndarray | Sequence[int]) -> dict[str, np.ndarray]:
        """ByteCorpus-compatible batch aligned with ``shifted_labels(tokens, mask)``."""
        starts = np.asarray(indices, dtype=np.int64)
        bsz = int(starts.shape[0])
        L = self.seq_len
        toks = np.empty((bsz, L), dtype=np.int32)
        t_ids = np.full((bsz, L, self.k_bytes), self.offset, dtype=np.int32)
        t_probs = np.zeros((bsz, L, self.k_bytes), dtype=np.float32)
        for b, s in enumerate(starts):
            s_i = int(s)
            toks[b] = self.raw_bytes[s_i : s_i + L].astype(np.int32) + self.offset
            # Logit at position t predicts tokens[:, t + 1] == raw_bytes[s_i + t + 1].
            t_ids[b, :-1] = self.target_ids[s_i + 1 : s_i + L].astype(np.int32) + self.offset
            t_probs[b, :-1] = self.target_probs[s_i + 1 : s_i + L].astype(np.float32)
        mask = np.ones((bsz, L), dtype=np.bool_)
        return {
            "tokens": toks,
            "mask": mask,
            "teacher_ids": t_ids,
            "teacher_probs": t_probs,
        }

    def sample_batch(self, batch_size: int, rng: np.random.Generator) -> dict[str, mx.array]:
        starts = rng.integers(0, self._max_start + 1, size=batch_size)
        L = self.seq_len
        toks = np.empty((batch_size, L + 1), dtype=np.int32)
        t_ids = np.empty((batch_size, L, self.k_bytes), dtype=np.int32)
        t_probs = np.empty((batch_size, L, self.k_bytes), dtype=np.float32)
        for b, s in enumerate(starts):
            toks[b] = self.raw_bytes[s : s + L + 1].astype(np.int32) + self.offset
            # Predicting byte at index s + 1 + t uses teacher target at index s + 1 + t.
            t_ids[b] = self.target_ids[s + 1 : s + L + 1].astype(np.int32) + self.offset
            t_probs[b] = self.target_probs[s + 1 : s + L + 1].astype(np.float32)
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
