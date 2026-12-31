"""Unit tests for Byte-Trie BPE-to-byte KL distillation (hnet.distill)."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from hnet.distill import (
    DistillByteCorpus,
    align_projected_bytes_to_target,
    build_byte_vocab,
    merge_distill_shards,
    project_bpe_topk_to_bytes,
    save_distill_mmap,
    save_distill_shard,
    slice_utf8_windows,
    soft_byte_kl_loss,
)
from hnet.config import TernaryHNetConfig
from hnet.mlx_model import MLXTernaryHNetModel
from hnet.mlx_train import HNetTrainingConfig, MLXHNetTrainer, _build_cli_parser


def test_project_bpe_topk_to_bytes_exact_prefix_marginalization() -> None:
    """Verify exact conditional probabilities across multi-byte tokens, prefix drops, and fallback."""
    # Mini BPE vocab:
    # 0: b"cat"   (p = 0.5)
    # 1: b"car"   (p = 0.3)
    # 2: b"ca"    (p = 0.1) -> strict prefix of "cat", must drop at j=2!
    # 3: b"dog"   (p = 0.1) -> drops after j=0 when gt starts with 'c'
    # 4: b"xyz"   (not in top-K -> tests uncovered fallback)
    vocab = [b"cat", b"car", b"ca", b"dog", b"xyz"]

    # Step 0: ground truth = token 0 ("cat"), top-4 = [0, 1, 2, 3] with probs [0.5, 0.3, 0.1, 0.1]
    # Step 1: ground truth = token 4 ("xyz"), top-4 = [0, 1, 2, 3] -> j=0 has mass on 'c','d';
    #         j=1 has NO matching prefix 'x' -> must fall back (probs all 0.0)!
    probs_row = np.array([0.5, 0.3, 0.1, 0.1], dtype=np.float64)
    logits_row = np.log(probs_row)
    topk_ids = np.array([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=np.int32)
    topk_logits = np.stack([logits_row, logits_row], axis=0)
    lse = np.array([0.0, 0.0], dtype=np.float64)

    raw_bytes, ids, probs, stats = project_bpe_topk_to_bytes(
        [0, 4], topk_ids, topk_logits, lse, vocab, max_byte_targets=4
    )
    assert raw_bytes.tobytes() == b"catxyz"
    assert stats.total_tokens == 2
    assert stats.gt_in_topk_tokens == 1
    assert stats.total_bytes == 6

    # Byte 0 ('c' of "cat"): 'c' gets 0.5 + 0.3 + 0.1 = 0.9, 'd' gets 0.1
    d0 = {int(ids[0, k]): float(probs[0, k]) for k in range(4) if probs[0, k] > 0}
    assert d0[ord("c")] == pytest.approx(0.9, abs=2e-3)
    assert d0[ord("d")] == pytest.approx(0.1, abs=2e-3)

    # Byte 1 ('a' of "cat"): only 'c'-prefixed tokens survive ("cat","car","ca"), all have 'a' -> 1.0
    d1 = {int(ids[1, k]): float(probs[1, k]) for k in range(4) if probs[1, k] > 0}
    assert d1 == {ord("a"): pytest.approx(1.0, abs=2e-3)}

    # Byte 2 ('t' of "cat"): "ca" has len 2 <= 2 so it drops; "cat"(0.5) vs "car"(0.3) -> 5/8 vs 3/8
    d2 = {int(ids[2, k]): float(probs[2, k]) for k in range(4) if probs[2, k] > 0}
    assert d2[ord("t")] == pytest.approx(0.625, abs=2e-3)
    assert d2[ord("r")] == pytest.approx(0.375, abs=2e-3)

    # Byte 3 ('x' of "xyz"): still sees 'c'(0.9) and 'd'(0.1) at j=0
    assert float(np.sum(probs[3])) == pytest.approx(1.0, abs=3e-3)
    # Byte 4 & 5 ('y', 'z' of "xyz"): no top-K candidate starts with 'x' -> uncovered fallback (sum == 0)
    assert float(np.sum(probs[4])) == 0.0
    assert float(np.sum(probs[5])) == 0.0
    assert stats.covered_bytes == 4


def test_soft_byte_kl_loss_minimum_fallback_and_shard_roundtrip(tmp_path) -> None:
    """soft_byte_kl_loss minimizes at exact teacher distribution and falls back cleanly on zero mass."""
    V = 260
    offset = 4
    # Position 0: soft target 0.75 on byte 65 ('A'), 0.25 on byte 66 ('B')
    # Position 1: uncovered (probs all 0) -> must equal hard CE on target byte 67 ('C')
    t_ids = mx.array([[[65 + offset, 66 + offset], [offset, offset]]], dtype=mx.int32)
    t_probs = mx.array([[[0.75, 0.25], [0.0, 0.0]]], dtype=mx.float32)
    hard_targets = mx.array([[65 + offset, 67 + offset]], dtype=mx.int32)

    # Construct logits matching the exact teacher distribution at pos 0 and peaking at 67 at pos 1
    logits_np = np.full((1, 2, V), -20.0, dtype=np.float32)
    logits_np[0, 0, 65 + offset] = np.log(0.75)
    logits_np[0, 0, 66 + offset] = np.log(0.25)
    logits_np[0, 1, 67 + offset] = 0.0
    logits = mx.array(logits_np)

    blended, hard_ce, soft_ce = soft_byte_kl_loss(
        logits, hard_targets, t_ids, t_probs, alpha=0.8
    )
    mx.eval(blended, hard_ce, soft_ce)
    expected_h_t = -(0.75 * np.log(0.75) + 0.25 * np.log(0.25))
    assert float(soft_ce.item()) == pytest.approx(expected_h_t, abs=1e-4)

    # Perturbing pos 0 away from teacher distribution must strictly increase soft_ce.
    logits_bad_np = logits_np.copy()
    logits_bad_np[0, 0, 65 + offset] = np.log(0.5)
    logits_bad_np[0, 0, 66 + offset] = np.log(0.5)
    _, _, soft_ce_bad = soft_byte_kl_loss(
        mx.array(logits_bad_np), hard_targets, t_ids, t_probs, alpha=0.8
    )
    mx.eval(soft_ce_bad)
    assert float(soft_ce_bad.item()) > float(soft_ce.item()) + 0.05

    # Verify shard save + DistillByteCorpus alignment (tokens[:, 1:] matches raw_bytes[s+1:s+L+1])
    raw = np.arange(64, 64 + 40, dtype=np.uint8)
    s_ids = np.zeros((40, 2), dtype=np.uint8)
    s_ids[:, 0] = raw
    s_probs = np.zeros((40, 2), dtype=np.float16)
    s_probs[:, 0] = 1.0
    shard = save_distill_shard(tmp_path / "shard.npz", raw, s_ids, s_probs)
    corpus = DistillByteCorpus(shard, seq_len=16, offset=offset)
    batch = corpus.sample_batch(3, np.random.default_rng(0))
    # Since s_ids[:, 0] == raw_bytes, teacher_ids[:, :, 0] must exactly equal tokens[:, 1:]!
    assert mx.array_equal(batch["teacher_ids"][:, :, 0], batch["tokens"][:, 1:]).item()


def test_uint8_compressed_shard_and_merge_distill_shards(tmp_path) -> None:
    """Verify uint8+deflate roundtrip and multi-teacher byte-space ensembling with fallback."""
    raw = np.array([ord("a"), ord("b"), ord("c"), ord("d")], dtype=np.uint8)

    # Teacher 1: covers pos 0 (0.8 'a', 0.2 'x'), pos 1 (1.0 'b'), uncovered at pos 2, covers pos 3
    ids1 = np.array([[ord("a"), ord("x")], [ord("b"), 0], [0, 0], [ord("d"), 0]], dtype=np.uint8)
    probs1 = np.array([[0.8, 0.2], [1.0, 0.0], [0.0, 0.0], [1.0, 0.0]], dtype=np.float32)

    # Teacher 2: covers pos 0 (0.4 'a', 0.6 'y'), uncovered at pos 1, covers pos 2 (0.7 'c', 0.3 'z'), uncovered at pos 3
    ids2 = np.array([[ord("a"), ord("y")], [0, 0], [ord("c"), ord("z")], [0, 0]], dtype=np.uint8)
    probs2 = np.array([[0.4, 0.6], [0.0, 0.0], [0.7, 0.3], [0.0, 0.0]], dtype=np.float32)

    p1 = save_distill_shard(tmp_path / "t1.npz", raw, ids1, probs1, quantize_uint8=True, compressed=True)
    p2 = save_distill_shard(tmp_path / "t2.npz", raw, ids2, probs2, quantize_uint8=True, compressed=True)
    merged_p = merge_distill_shards([p1, p2], tmp_path / "merged.npz", weights=[0.5, 0.5], max_byte_targets=4)

    data = np.load(str(merged_p))
    assert "target_probs_u8" in data
    m_ids = data["target_ids"]
    m_probs = data["target_probs_u8"].astype(np.float32) / 255.0

    # Pos 0: 0.5*(0.8 'a' + 0.2 'x') + 0.5*(0.4 'a' + 0.6 'y') = 0.6 'a', 0.3 'y', 0.1 'x'
    d0 = {int(m_ids[0, k]): float(m_probs[0, k]) for k in range(4) if m_probs[0, k] > 0}
    assert d0[ord("a")] == pytest.approx(0.6, abs=1e-2)
    assert d0[ord("y")] == pytest.approx(0.3, abs=1e-2)
    assert d0[ord("x")] == pytest.approx(0.1, abs=1e-2)

    # Pos 1: only teacher 1 covered -> renormalizes to 1.0 'b'
    d1 = {int(m_ids[1, k]): float(m_probs[1, k]) for k in range(4) if m_probs[1, k] > 0}
    assert d1 == {ord("b"): pytest.approx(1.0, abs=1e-2)}

    # Pos 2: only teacher 2 covered -> renormalizes to 0.7 'c', 0.3 'z'
    d2 = {int(m_ids[2, k]): float(m_probs[2, k]) for k in range(4) if m_probs[2, k] > 0}
    assert d2[ord("c")] == pytest.approx(0.7, abs=1e-2)
    assert d2[ord("z")] == pytest.approx(0.3, abs=1e-2)

    # Verify ByteCorpus-compatible .batch(indices) alignment
    raw_long = np.arange(32, 32 + 48, dtype=np.uint8)
    ids_long = np.zeros((48, 2), dtype=np.uint8)
    ids_long[:, 0] = raw_long
    probs_long = np.zeros((48, 2), dtype=np.float32)
    probs_long[:, 0] = 1.0
    p_long = save_distill_shard(tmp_path / "long_u8.npz", raw_long, ids_long, probs_long, quantize_uint8=True)
    corpus = DistillByteCorpus(p_long, seq_len=16, offset=4)
    b = corpus.batch(np.array([0, 5], dtype=np.int64))
    assert b["tokens"].shape == (2, 16)
    assert b["teacher_ids"].shape == (2, 16, 2)
    assert b["teacher_probs"].shape == (2, 16, 2)
    # Position t predicts tokens[:, t + 1]
    assert np.array_equal(b["teacher_ids"][:, :-1, 0], b["tokens"][:, 1:])
    assert float(np.sum(b["teacher_probs"][:, -1])) == 0.0


def test_mlx_hnet_trainer_compiled_distill_step_and_cli(tmp_path) -> None:
    """Verify MLXHNetTrainer compiles and trains cleanly with DistillByteCorpus and grad accum."""
    rng = np.random.default_rng(7)
    n_bytes = 256
    raw = rng.integers(32, 126, size=n_bytes, dtype=np.uint8)
    s_ids = np.zeros((n_bytes, 4), dtype=np.uint8)
    s_ids[:, 0] = raw
    s_ids[:, 1] = np.roll(raw, 1)
    s_probs = np.zeros((n_bytes, 4), dtype=np.float32)
    s_probs[:, 0] = 0.8
    s_probs[:, 1] = 0.2
    shard = save_distill_shard(tmp_path / "train_shard.npz", raw, s_ids, s_probs, quantize_uint8=True)

    corpus = DistillByteCorpus(shard, seq_len=32, offset=4)
    cfg = TernaryHNetConfig(
        stage_dims=(32, 64),
        encoder_layers=(1,),
        decoder_layers=(1,),
        n_layers_main=1,
        mixer="mamba3",
    )
    model = MLXTernaryHNetModel(cfg)
    tcfg = HNetTrainingConfig(
        steps=2,
        batch_size=2,
        learning_rate=1e-3,
        warmup_steps=1,
        grad_accumulation_steps=2,
        compile_step=True,
        distill_alpha=0.8,
        distill_temperature=1.0,
    )
    trainer = MLXHNetTrainer(model, corpus, tcfg)
    metrics = trainer.step(0)
    metrics2 = trainer.step(1)
    assert np.isfinite(metrics["loss"])
    assert np.isfinite(metrics["ce_loss"])
    assert np.isfinite(metrics2["loss"])
    assert metrics["loss"] > 0.0

    # Verify CLI argument parsing (without requiring --corpus when --distill-shard is set)
    parser = _build_cli_parser()
    args = parser.parse_args(
        ["--distill-shard", str(shard), "--distill-alpha", "0.75", "--distill-temperature", "1.2"]
    )
    assert args.distill_shard == [str(shard)]
    assert args.distill_alpha == pytest.approx(0.75)
    assert args.distill_temperature == pytest.approx(1.2)


def test_build_byte_vocab_heterogeneous_tokenizers() -> None:
    """build_byte_vocab must accurately decode ByteLevel BPE, SentencePiece <0xHH>/▁, and raw tokenizers."""
    import json

    class _MockBackend:
        def __init__(self, spec: dict) -> None:
            self._spec = spec

        def to_str(self) -> str:
            return json.dumps(self._spec)

    class _MockTok:
        def __init__(self, vocab: dict[str, int], *, special_ids=(), backend=None, decode_map=None) -> None:
            self._vocab = vocab
            self.all_special_ids = list(special_ids)
            self.backend_tokenizer = backend
            self._decode_map = decode_map or {}

        def get_vocab(self) -> dict[str, int]:
            return self._vocab

        def decode(self, ids, skip_special_tokens=True, clean_up_tokenization_spaces=False) -> str:
            return "".join(self._decode_map.get(i, "") for i in ids if not (skip_special_tokens and i in self.all_special_ids))

    # 1. GPT-2 / Qwen / OLMo ByteLevel BPE
    bpe_tok = _MockTok(
        {"<bos>": 0, "\u0120hello": 1, "\u010a": 2, "world": 3},
        special_ids=[0],
        backend=_MockBackend({"decoder": {"type": "ByteLevel"}}),
    )
    bpe_vb = build_byte_vocab(bpe_tok)
    assert bpe_vb == [b"", b" hello", b"\n", b"world"]

    # 2. Gemma 4 / GLM SentencePiece with Metaspace '▁' and <0xHH> byte fallback
    # Crucially, '<0x0A>' must map to b'\n' and '<0xE2>' to b'\xe2', NOT literal ASCII bytes.
    sp_tok = _MockTok(
        {"<bos>": 0, "\u2581the": 1, "<0x0A>": 2, "<0xE2>": 3, "<0x80>": 4, "<0x99>": 5, "cat": 6},
        special_ids=[0],
        backend=_MockBackend(
            {
                "decoder": {
                    "type": "Sequence",
                    "decoders": [
                        {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
                        {"type": "ByteFallback"},
                        {"type": "Fuse"},
                    ],
                }
            }
        ),
    )
    sp_vb = build_byte_vocab(sp_tok)
    assert sp_vb[0] == b""
    assert sp_vb[1] == b" the"
    assert sp_vb[2] == b"\n"
    assert sp_vb[3] + sp_vb[4] + sp_vb[5] == "\u2019".encode("utf-8")
    assert sp_vb[6] == b"cat"

    # Also verify heuristic auto-detection when backend_tokenizer is absent (slow SentencePiece tokenizer)
    sp_slow = _MockTok(sp_tok._vocab, special_ids=[0], backend=None)
    assert build_byte_vocab(sp_slow) == sp_vb

    # 3. Raw / Tekken fallback tokenizer preserving leading spaces
    raw_tok = _MockTok(
        {"<bos>": 0, " leading": 1, "abc": 2},
        special_ids=[0],
        decode_map={1: " leading", 2: "abc"},
    )
    assert build_byte_vocab(raw_tok) == [b"", b" leading", b"abc"]


def test_slice_utf8_windows_and_heterogeneous_alignment_merge(tmp_path) -> None:
    """Verify UTF-8 boundary preservation, SentencePiece dummy-prefix/NFKC alignment, and cross-dict merge."""
    text = "Hello café world — testing naïve multi-byte UTF-8 alignment across dictionaries!\n"
    raw = text.encode("utf-8")
    wins = slice_utf8_windows(raw, window_bytes=16, context_bytes=8)
    # Every window & prefix must be valid UTF-8 and targets must reconstruct raw byte-for-byte.
    for prefix, target in wins:
        prefix.decode("utf-8")
        target.decode("utf-8")
    assert b"".join(t for _, t in wins) == raw
    assert wins[0][0] == b""
    assert wins[1][0] != b""

    # Case 1 & 2: SentencePiece add_dummy_prefix adds leading space before prefix+target;
    # exact suffix match recovers exact target_bytes with full coverage.
    target = b"cat dog"
    proj_raw = np.frombuffer(b" prefix cat dog", dtype=np.uint8)
    proj_ids = np.zeros((len(proj_raw), 2), dtype=np.uint8)
    proj_ids[:, 0] = proj_raw
    proj_probs = np.zeros((len(proj_raw), 2), dtype=np.float16)
    proj_probs[:, 0] = 1.0
    rb, ids, probs, cov = align_projected_bytes_to_target(target, proj_raw, proj_ids, proj_probs)
    assert rb.tobytes() == target
    assert cov == len(target)
    assert ids[:, 0].tobytes() == target

    # Case 3: First window without BOS where token 0 ate b"cat" -> left-pad uncovered prefix cleanly.
    proj_short = np.frombuffer(b" dog", dtype=np.uint8)
    short_ids = np.zeros((len(proj_short), 2), dtype=np.uint8)
    short_ids[:, 0] = proj_short
    short_probs = np.zeros((len(proj_short), 2), dtype=np.float16)
    short_probs[:, 0] = 1.0
    rb_s, ids_s, probs_s, cov_s = align_projected_bytes_to_target(target, proj_short, short_ids, short_probs)
    assert rb_s.tobytes() == target
    assert cov_s == 4
    assert float(np.sum(probs_s[:3])) == 0.0
    assert ids_s[3:, 0].tobytes() == b" dog"

    # Case 4: NFKC normalization mismatch ('ﬁ' -> 'fi') keeps surrounding bytes aligned without shifting.
    target_nfkc = "a \ufb01le ok".encode("utf-8")
    proj_nfkc = np.frombuffer(b"a file ok", dtype=np.uint8)
    nfkc_ids = np.zeros((len(proj_nfkc), 2), dtype=np.uint8)
    nfkc_ids[:, 0] = proj_nfkc
    nfkc_probs = np.zeros((len(proj_nfkc), 2), dtype=np.float16)
    nfkc_probs[:, 0] = 1.0
    rb_n, ids_n, probs_n, cov_n = align_projected_bytes_to_target(target_nfkc, proj_nfkc, nfkc_ids, nfkc_probs)
    assert rb_n.tobytes() == target_nfkc
    # 'a ' (2 bytes) + 'le ok' (5 bytes) = 7 exact matching bytes aligned; ligature bytes stay 0.0
    assert cov_n == 7
    assert ids_n[:2, 0].tobytes() == b"a "
    assert float(np.sum(probs_n[2:5])) == 0.0
    assert ids_n[5:, 0].tobytes() == b"le ok"

    # End-to-end heterogeneous 2-teacher shard merge with staggered token boundaries:
    # Teacher A tokenizes "foobar" as ["foo", "bar"] (uncovered on "bar" mid-bytes if gt misses top-K)
    # Teacher B tokenizes "foobar" as ["fo", "ob", "ar"] (SentencePiece dummy prefix " fo" + "ob" + "ar")
    target_ens = b"foobar"
    vb_a = [b"", b"foo", b"bar", b"bux"]
    raw_a, ids_a, probs_a, _ = project_bpe_topk_to_bytes(
        [1, 2],
        np.array([[1, 3], [3, 1]], dtype=np.int32),  # misses "bar" at token 1 -> 'r' uncovered!
        np.array([[0.0, -2.0], [0.0, -2.0]], dtype=np.float64),
        np.array([np.log(1 + np.exp(-2.0))] * 2, dtype=np.float64),
        vb_a,
        max_byte_targets=4,
    )
    rb_a, tids_a, tprobs_a, cov_a = align_projected_bytes_to_target(target_ens, raw_a, ids_a, probs_a)
    assert cov_a == 5  # byte 5 ('r') uncovered because no top-K token matches prefix 'ba'

    vb_b = [b"", b" fo", b"ob", b"ar", b"ax"]
    raw_b, ids_b, probs_b, _ = project_bpe_topk_to_bytes(
        [1, 2, 3],
        np.array([[1, 2], [2, 3], [3, 4]], dtype=np.int32),  # fresh boundary at "ar" covers 'r'!
        np.array([[0.0, -2.0], [0.0, -2.0], [0.0, -1.0]], dtype=np.float64),
        np.array([np.log(1 + np.exp(-2.0)), np.log(1 + np.exp(-2.0)), np.log(1 + np.exp(-1.0))], dtype=np.float64),
        vb_b,
        max_byte_targets=4,
    )
    rb_b, tids_b, tprobs_b, cov_b = align_projected_bytes_to_target(target_ens, raw_b, ids_b, probs_b)
    assert rb_a.tobytes() == rb_b.tobytes() == target_ens
    assert cov_b == 6

    p_a = save_distill_shard(tmp_path / "a.npz", rb_a, tids_a, tprobs_a, quantize_uint8=True)
    p_b = save_distill_shard(tmp_path / "b.npz", rb_b, tids_b, tprobs_b, quantize_uint8=True)
    merged = merge_distill_shards([p_a, p_b], tmp_path / "ab.npz", weights=[0.5, 0.5], max_byte_targets=4)
    m_data = np.load(str(merged))
    assert m_data["raw_bytes"].tobytes() == target_ens
    # Byte 5 ('r' vs 'x') is filled cleanly by Teacher B's fresh boundary!
    m_probs = m_data["target_probs_u8"].astype(np.float32) / 255.0
    assert (np.sum(m_probs, axis=-1) > 0.9).all()
    d5 = {int(m_data["target_ids"][5, k]): float(m_probs[5, k]) for k in range(4) if m_probs[5, k] > 0}
    assert ord("r") in d5 and ord("x") in d5


def test_multishard_and_mmap_distill_byte_corpus(tmp_path) -> None:
    """Verify multi-.npz directory LRU rotation and zero-copy mmap shard directory support."""
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()

    # Shard 0: bytes 40..87 (48 bytes), Shard 1: bytes 100..163 (64 bytes), Shard 2 (mmap): bytes 170..225 (56 bytes)
    specs = [
        ("00_s0.npz", np.arange(40, 88, dtype=np.uint8), False),
        ("01_s1.npz", np.arange(100, 164, dtype=np.uint8), False),
        ("02_s2_mmap", np.arange(170, 226, dtype=np.uint8), True),
    ]
    for name, raw, is_mmap in specs:
        ids = np.zeros((len(raw), 2), dtype=np.uint8)
        ids[:, 0] = raw
        probs = np.zeros((len(raw), 2), dtype=np.float32)
        probs[:, 0] = 1.0
        if is_mmap:
            save_distill_mmap(shard_dir / name, raw, ids, probs, quantize_uint8=True)
        else:
            save_distill_shard(shard_dir / name, raw, ids, probs, quantize_uint8=True)

    L = 16
    corpus = DistillByteCorpus(shard_dir, seq_len=L, offset=4, max_loaded_shards=1)
    assert corpus.num_shards == 3
    assert corpus.total_bytes == 48 + 64 + 56
    # Valid window counts never cross shard boundaries: (48-16) + (64-16) + (56-16) = 32 + 48 + 40 = 120
    assert len(corpus) == (48 - L) + (64 - L) + (56 - L)

    # Pull indices hitting all 3 shards including boundary starts and last valid starts.
    idxs = np.array([0, 31, 32, 79, 80, 119], dtype=np.int64)
    b = corpus.batch(idxs)
    assert b["tokens"].shape == (6, L)
    # Every window's next-byte teacher_id[:, :-1, 0] must exactly match tokens[:, 1:] (no cross-shard stitching!)
    assert np.array_equal(b["teacher_ids"][:, :-1, 0], b["tokens"][:, 1:])
    assert int(b["tokens"][0, 0]) == 40 + 4
    assert int(b["tokens"][2, 0]) == 100 + 4
    assert int(b["tokens"][4, 0]) == 170 + 4
    # LRU cache respected max_loaded_shards=1 for .npz shards while mmap stays zero-copy
    assert len(corpus._npz_cache) <= 1

    sb = corpus.sample_batch(8, np.random.default_rng(42))
    assert mx.array_equal(sb["teacher_ids"][:, :, 0], sb["tokens"][:, 1:]).item()

    # Also verify merge_distill_shards(..., mmap_out=True) roundtrips into DistillByteCorpus
    merged_mmap = merge_distill_shards(
        [shard_dir / "00_s0.npz", shard_dir / "00_s0.npz"],
        tmp_path / "merged_mmap",
        mmap_out=True,
    )
    mc = DistillByteCorpus(merged_mmap, seq_len=L, offset=4)
    assert mc.total_bytes == 48
    assert mc.num_shards == 1
    assert np.array_equal(mc.raw_bytes, np.arange(40, 88, dtype=np.uint8))
