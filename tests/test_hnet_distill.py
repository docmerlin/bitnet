"""Unit tests for Byte-Trie BPE-to-byte KL distillation (hnet.distill)."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from hnet.distill import (
    DistillByteCorpus,
    merge_distill_shards,
    project_bpe_topk_to_bytes,
    save_distill_shard,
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
    assert args.distill_shard == str(shard)
    assert args.distill_alpha == pytest.approx(0.75)
    assert args.distill_temperature == pytest.approx(1.2)
