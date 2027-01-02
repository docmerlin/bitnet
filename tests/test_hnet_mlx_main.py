"""Tests for plugging MLXBitNet into H-Net as the innermost main network."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from hnet.data import ByteCorpus, write_byte_corpus
from hnet.config import TernaryHNetConfig
from hnet.mlx_generate import generate
from hnet.mlx_main import MLXBitNetMainNetwork, bitloom_config, build_bitloom, build_hnet_bitnet, main_config_for
from hnet.mlx_model import MLXTernaryHNetModel
from hnet.mlx_train import (
    HNetCMUD,
    HNetTrainingConfig,
    MLXHNetTrainer,
    _build_cli_parser,
    _resolve_cli_configs,
    load_hnet_model,
)
from mlx.utils import tree_flatten
from mlx_model import MLXBitNet, MLXBitNetConfig


def _hnet_cfg(**overrides) -> TernaryHNetConfig:
    base = dict(
        stage_dims=(32, 64),
        encoder_layers=(2,),
        decoder_layers=(2,),
        target_ratios=(4.0,),
        mixer="mamba3",
        mamba_d_state=8,
        mamba_expand=2,
        mamba_head_dim=16,
        mamba_chunk_size=16,
        n_layers_main=3,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
        capacity_factor=1.5,
        capacity_align=8,
    )
    base.update(overrides)
    return TernaryHNetConfig(**base)


def _tokens(batch: int = 2, seq: int = 48, seed: int = 0) -> mx.array:
    rng = np.random.default_rng(seed)
    return mx.array(rng.integers(4, 260, size=(batch, seq)).astype(np.int32))


def test_mlxbitnet_streaming_embeddings_matches_token_path() -> None:
    cfg = MLXBitNetConfig(
        hidden_size=64,
        num_attention_heads=4,
        intermediate_size=128,
        vocab_size=260,
        num_prelude_layers=1,
        num_recurrent_layers=1,
        num_coda_layers=1,
        num_loops=2,
        use_engram=False,
        block_size=1,
        path_window_size=32,
    )
    mx.random.seed(0)
    model = MLXBitNet(cfg)
    mx.eval(model.parameters())

    ids = _tokens(1, 10, seed=3)
    embeds = model.embedding(ids)
    mx.eval(embeds)

    cache_tok = model.new_inference_cache()
    cache_emb = model.new_inference_cache()
    pre_tok = model.prefill(ids[:, :6], cache_tok)
    pre_emb = model.prefill(None, cache_emb, inputs_embeds=embeds[:, :6])
    mx.eval(pre_tok, pre_emb)
    assert float(mx.max(mx.abs(pre_tok - pre_emb)).item()) == 0.0

    for t in range(6, 10):
        st_tok = model.inference_step(ids[:, t : t + 1], cache_tok)
        st_emb = model.inference_step(None, cache_emb, inputs_embeds=embeds[:, t : t + 1])
        mx.eval(st_tok, st_emb)
        assert float(mx.max(mx.abs(st_tok - st_emb)).item()) == 0.0


def test_mlxbitnet_streaming_embeddings_refuses_engram() -> None:
    cfg = MLXBitNetConfig(
        hidden_size=64,
        num_attention_heads=4,
        intermediate_size=128,
        vocab_size=260,
        num_prelude_layers=1,
        num_recurrent_layers=0,
        num_coda_layers=0,
        num_loops=1,
        use_engram=True,
        engram_layer_ids=(0,),
        block_size=1,
    )
    model = MLXBitNet(cfg)
    cache = model.new_inference_cache()
    with pytest.raises(ValueError, match="Engram hashes token n-grams"):
        model.prefill(None, cache, inputs_embeds=mx.zeros((1, 4, 64)))
    with pytest.raises(ValueError, match="Engram hashes token n-grams"):
        model.inference_step(None, cache, inputs_embeds=mx.zeros((1, 1, 64)))


def test_main_network_validation() -> None:
    cfg = _hnet_cfg()
    with pytest.raises(ValueError, match="!= H-Net main_dim"):
        MLXBitNetMainNetwork(cfg, main_config_for(cfg, hidden_size=128))
    with pytest.raises(ValueError, match="requires block_size=1"):
        MLXBitNetMainNetwork(cfg, main_config_for(cfg, block_size=2))
    with pytest.raises(ValueError, match="Engram needs token ids"):
        MLXBitNetMainNetwork(cfg, main_config_for(cfg, use_engram=True, engram_layer_ids=(0,)))
    with pytest.raises(ValueError, match="chunk latents have no discrete future-token targets"):
        MLXBitNetMainNetwork(cfg, main_config_for(cfg, mtp_depth=2))


def test_padding_isolation_with_block_size_one() -> None:
    """Trailing static-capacity pad chunks must not perturb real chunks."""
    cfg = _hnet_cfg()
    mx.random.seed(4)
    main = MLXBitNetMainNetwork(cfg, main_config_for(cfg, block_size=1, path_window_size=64))
    mx.eval(main.parameters())

    real = mx.random.normal((1, 10, 64))
    pad = mx.zeros((1, 6, 64))
    padded = mx.concatenate([real, pad], axis=1)
    mask = mx.array([[True] * 10 + [False] * 6])

    out_clean = main(real, attention_mask=mx.ones((1, 10), dtype=mx.bool_))
    out_padded = main(padded, attention_mask=mask)
    mx.eval(out_clean, out_padded)

    max_diff = float(mx.max(mx.abs(out_clean - out_padded[:, :10])).item())
    pad_norm = float(mx.max(mx.abs(out_padded[:, 10:])).item())
    assert max_diff < 1e-4, f"padded chunks perturbed real chunks: {max_diff}"
    assert pad_norm == 0.0


@pytest.mark.parametrize("stages", [1, 2, 3])
@pytest.mark.parametrize("num_loops", [1, 2])
def test_hnet_bitnet_forward_and_causality(stages: int, num_loops: int) -> None:
    if stages == 1:
        cfg = _hnet_cfg()
    elif stages == 2:
        cfg = _hnet_cfg(
            stage_dims=(32, 48, 64),
            encoder_layers=(1, 1),
            decoder_layers=(1, 1),
            target_ratios=(2.0, 2.0),
            mamba_head_dim=16,
        )
    else:
        cfg = _hnet_cfg(
            stage_dims=(32, 40, 48, 64),
            encoder_layers=(1, 1, 1),
            decoder_layers=(1, 1, 1),
            target_ratios=(2.0, 2.0, 2.0),
            mamba_head_dim=16,
            capacity_factor=1.2,
        )
    mx.random.seed(11)
    main_cfg = main_config_for(cfg, num_loops=num_loops, path_window_size=64)
    model = build_hnet_bitnet(cfg, main_cfg)
    mx.eval(model.parameters())

    x = _tokens(1, 32, seed=5)
    x_mut = mx.concatenate([x[:, :16], mx.full((1, 16), 99, dtype=mx.int32)], axis=1)

    out1 = model(x, use_static_capacity=False)
    out2 = model(x_mut, use_static_capacity=False)
    mx.eval(out1.logits, out2.logits)

    assert out1.logits.shape == (1, 32, cfg.vocab_size)
    max_prefix_diff = float(mx.max(mx.abs(out1.logits[:, :16] - out2.logits[:, :16])).item())
    assert max_prefix_diff < 1e-4, f"causality violated: {max_prefix_diff}"


@pytest.mark.parametrize("stages", [1, 2, 3])
def test_hnet_bitnet_streaming_generate_matches_naive(stages: int) -> None:
    if stages == 1:
        cfg = _hnet_cfg()
    elif stages == 2:
        cfg = _hnet_cfg(
            stage_dims=(32, 48, 64),
            encoder_layers=(1, 1),
            decoder_layers=(1, 1),
            target_ratios=(2.0, 2.0),
            mamba_head_dim=16,
        )
    else:
        cfg = _hnet_cfg(
            stage_dims=(32, 40, 48, 64),
            encoder_layers=(1, 1, 1),
            decoder_layers=(1, 1, 1),
            target_ratios=(2.0, 2.0, 2.0),
            mamba_head_dim=16,
            capacity_factor=1.2,
        )
    mx.random.seed(17)
    model = build_hnet_bitnet(cfg, main_config_for(cfg, num_loops=2, path_window_size=64))
    mx.eval(model.parameters())

    prompt = _tokens(1, 12, seed=9)
    n_new = 10
    streamed, stats = generate(model, prompt, max_new_bytes=n_new, eos_id=-1)
    mx.eval(streamed)
    assert stats.bytes_generated == n_new

    # Naive full-prefix greedy decoding reference
    seq = prompt
    for _ in range(n_new):
        out = model(seq, use_static_capacity=False)
        nxt = mx.argmax(out.logits[:, -1:], axis=-1).astype(mx.int32)
        seq = mx.concatenate([seq, nxt], axis=1)
        mx.eval(seq)

    assert streamed[0].tolist() == seq[0].tolist()


def test_hnet_bitnet_compiled_training_and_checkpoint_roundtrip(tmp_path) -> None:
    cfg = _hnet_cfg(capacity_factor=1.5, capacity_align=8)
    mx.random.seed(23)
    main_cfg = main_config_for(cfg, num_loops=2, path_window_size=64)
    model = build_hnet_bitnet(cfg, main_cfg)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())

    corpus_path = write_byte_corpus(
        tmp_path / "tiny.bin",
        b"Dynamic chunking wraps MLXBitNet cleanly with compiled CMUD updates.\n" * 64,
    )
    corpus = ByteCorpus(corpus_path, seq_len=48, offset=cfg.offset)
    trainer = MLXHNetTrainer(
        model,
        corpus,
        HNetTrainingConfig(
            steps=6,
            batch_size=2,
            learning_rate=2e-3,
            fallback_learning_rate=5e-4,
            warmup_steps=1,
            compile_step=True,
            log_every=100,
            seed=0,
        ),
    )
    history = trainer.train(log_fn=lambda *_: None)
    assert len(history) == 6
    assert all(np.isfinite(row["loss"]) for row in history)

    ckpt_dir = trainer.save(tmp_path / "ckpt")
    assert (ckpt_dir / "main_config.json").exists()

    reloaded = load_hnet_model(ckpt_dir, dtype=mx.bfloat16)
    assert isinstance(reloaded.inner_main_network, MLXBitNetMainNetwork)
    assert reloaded.inner_main_network.main_config.num_loops == 2

    probe = _tokens(1, 32, seed=42)
    out_orig = model(probe, use_static_capacity=False)
    out_load = reloaded(probe, use_static_capacity=False)
    mx.eval(out_orig.logits, out_load.logits)
    assert float(mx.max(mx.abs(out_orig.logits - out_load.logits)).item()) == 0.0
    assert reloaded.inner_main_network.span_conditioning is True
    assert reloaded.inner_main_network.adaptive_looping is True
    assert reloaded.inner_main_network.identity_path_gate is True
    assert reloaded.inner_main_network.hard_concrete_gate is True


def test_dead_embedding_and_lm_head_are_frozen_and_cmud_routes_synergies() -> None:
    cfg = _hnet_cfg()
    main_cfg = main_config_for(
        cfg,
        vocab_size=4096,
        tie_word_embeddings=False,
        num_loops=2,
        path_window_size=64,
    )
    model = build_bitloom(cfg, main_cfg, span_conditioning=True, adaptive_looping=True)
    trainable = dict(tree_flatten(model.trainable_parameters()))
    assert not any(k.endswith("backbone.embedding.weight") for k in trainable)
    assert not any(k.endswith("backbone.lm_head.weight") for k in trainable)

    for key, arr in trainable.items():
        if key.endswith(
            (
                ".loop_hc.w_pre.weight",
                ".loop_hc.w_post.weight",
                ".loop_hc.w_res.weight",
                ".span_cond_in.weight",
                ".span_cond_out.weight",
                ".loop_gate_proj.weight",
            )
        ):
            assert not HNetCMUD._is_mud_parameter(key, arr), f"{key} should not be MUD-whitened"


def test_bitloom_synergies_active_streaming_parity_and_gradients() -> None:
    """With non-zero span_cond_out and adaptive_looping, streaming matches naive decode and gradients flow."""
    import mlx.nn as nn

    cfg = _hnet_cfg()
    mx.random.seed(31)
    main_cfg = main_config_for(cfg, num_loops=3, path_window_size=64)
    model = build_bitloom(cfg, main_cfg, span_conditioning=True, adaptive_looping=True)
    # Give span_cond_out non-zero weights so conditioning is genuinely active!
    inner = model.inner_main_network
    inner.span_cond_out.weight = mx.random.normal(inner.span_cond_out.weight.shape) * 0.1
    mx.eval(model.parameters())

    prompt = _tokens(1, 14, seed=13)
    n_new = 10
    streamed, stats = generate(model, prompt, max_new_bytes=n_new, eos_id=-1)
    mx.eval(streamed)
    assert stats.bytes_generated == n_new

    seq = prompt
    for _ in range(n_new):
        out = model(seq, use_static_capacity=False)
        nxt = mx.argmax(out.logits[:, -1:], axis=-1).astype(mx.int32)
        seq = mx.concatenate([seq, nxt], axis=1)
        mx.eval(seq)
    assert streamed[0].tolist() == seq[0].tolist()

    # Verify gradients reach span_cond_out, loop_gate_proj, and router q_proj
    x = _tokens(2, 32, seed=7)

    def loss_fn(m):
        out = m(x, use_static_capacity=True)
        ce = nn.losses.cross_entropy(out.logits[:, :-1].astype(mx.float32), x[:, 1:], reduction="mean")
        return ce + 0.01 * out.loop_gate_mean

    _, grads = nn.value_and_grad(model, loss_fn)(model)
    flat_g = dict(tree_flatten(grads))
    mx.eval(*flat_g.values())
    for suffix in (".span_cond_out.weight", ".loop_gate_proj.weight", ".router.q_proj.weight"):
        matches = [v for k, v in flat_g.items() if k.endswith(suffix)]
        assert matches, f"missing gradient for {suffix}"
        assert float(mx.max(mx.abs(matches[0])).item()) > 0.0, f"zero grad for {suffix}"


def test_bitloom_curriculum_capacity_anneal_and_8bit_mud(tmp_path) -> None:
    cfg = _hnet_cfg(capacity_factor=1.5, capacity_align=8)
    mx.random.seed(5)
    main_cfg = main_config_for(cfg, num_loops=2, path_window_size=64)
    model = build_bitloom(
        cfg,
        main_cfg,
        checkpoint_activations="recurrent",
        span_conditioning=True,
        adaptive_looping=True,
    )
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())

    corpus_path = write_byte_corpus(
        tmp_path / "bitloom.bin",
        b"BitLoom combines H-Net dynamic chunking with looped MLXBitNet recurrence.\n" * 64,
    )
    corpus = ByteCorpus(corpus_path, seq_len=48, offset=cfg.offset)
    trainer = MLXHNetTrainer(
        model,
        corpus,
        HNetTrainingConfig(
            steps=8,
            batch_size=2,
            learning_rate=2e-3,
            fallback_learning_rate=5e-4,
            warmup_steps=2,
            mud_eight_bit=True,
            mud_momentum_warmup=3,
            clion_interval=2,
            loop_gate_coef=0.01,
            min_loops=1,
            loop_curriculum_ratio=0.5,
            capacity_anneal_factor=1.15,
            capacity_anneal_after=0.5,
            compile_step=True,
            log_every=100,
            seed=0,
        ),
    )
    history = trainer.train(log_fn=lambda *_: None)
    assert len(history) == 8
    assert all(np.isfinite(row["loss"]) for row in history)
    assert history[0]["active_loops"] == 1.0
    assert history[-1]["active_loops"] == 2.0
    assert 0.0 < history[-1]["loop_gate_mean"] <= 1.0
    # P2: momentum warmup actually starts below 0.95 and ramps up to 0.95.
    assert history[0]["mud_momentum"] < 0.90
    assert history[0]["mud_momentum"] == pytest.approx(0.85 + (0.95 - 0.85) / 3.0, abs=1e-5)
    assert history[-1]["mud_momentum"] == pytest.approx(0.95, abs=1e-5)


def test_capacity_overflow_metrics_and_overflow_aware_anneal(tmp_path) -> None:
    from hnet.mlx_layers import MLXChunkLayer

    chunker = MLXChunkLayer()
    hidden = mx.zeros((1, 10, 8))
    # 6 requested boundaries packed into cap=4 -> 2/6 = 1/3 overflow
    b_mask = mx.array([[True, True, False, True, True, False, True, True, False, False]])
    b_prob = mx.where(b_mask, 0.9, 0.1)
    out = chunker(hidden, b_mask, b_prob, capacity=4)
    mx.eval(out.overflow_fraction, out.max_boundary_count)
    assert float(out.overflow_fraction.item()) == pytest.approx(2.0 / 6.0, abs=1e-5)
    assert int(out.max_boundary_count.item()) == 6

    # Overflow-aware trainer guard must refuse annealing when recent boundary peaks exceed annealed cap
    cfg = _hnet_cfg(capacity_factor=1.5, capacity_align=8)
    model = build_bitloom(cfg, main_config_for(cfg, num_loops=2, path_window_size=64))
    corpus_path = write_byte_corpus(tmp_path / "ovf.bin", b"overflow guard test corpus\n" * 64)
    corpus = ByteCorpus(corpus_path, seq_len=48, offset=cfg.offset)
    trainer = MLXHNetTrainer(
        model,
        corpus,
        HNetTrainingConfig(
            steps=10,
            batch_size=2,
            compile_step=True,
            capacity_anneal_factor=1.1,
            capacity_anneal_after=0.2,
            grad_accumulation_steps=2,
            loop_gate_coef=0.01,
            loop_gate_warmup_steps=4,
            log_every=100,
        ),
    )
    assert trainer.loop_gate_coef_at(0) == 0.0
    assert trainer.loop_gate_coef_at(2) == pytest.approx(0.005, abs=1e-6)
    assert trainer.loop_gate_coef_at(4) == pytest.approx(0.01, abs=1e-6)

    # Inject high observed boundary count -> anneal refused
    trainer._recent_max_boundaries.append(40)
    assert trainer.active_capacity_factor_at(5) is None
    # Once counts fit inside annealed cap (16) and overflow is 0 -> anneal allowed
    trainer._recent_max_boundaries.clear()
    trainer._recent_max_boundaries.append(10)
    trainer._recent_overflows.clear()
    trainer._recent_overflows.append(0.0)
    assert trainer.active_capacity_factor_at(5) == pytest.approx(1.1)

    # Also verify grad_accumulation_steps=2 executes cleanly with single-step eval
    row = trainer.step(0)
    assert np.isfinite(row["loss"])
    assert "overflow_fraction" in row


def test_long_sequence_streaming_parity_fp32_and_bf16() -> None:
    """Long 256-byte teacher-forced prefill+step must match batched forward in FP32 and BF16."""
    cfg = _hnet_cfg(mamba_chunk_size=32)
    seq = _tokens(1, 256, seed=77)

    # 1. Exact FP32 parity across all 256 bytes (zero boundary flips).
    mx.random.seed(19)
    main_cfg = main_config_for(cfg, num_loops=2, path_window_size=256)
    model_f32 = build_bitloom(cfg, main_cfg, span_conditioning=True, adaptive_looping=True)
    model_f32.inner_main_network.span_cond_out.weight = (
        mx.random.normal(model_f32.inner_main_network.span_cond_out.weight.shape) * 0.05
    )
    mx.eval(model_f32.parameters())

    full_f32 = model_f32(seq, use_static_capacity=False)
    pre_f32, cache_f32 = model_f32.prefill(seq[:, :64])
    steps_f32 = [pre_f32]
    for t in range(64, seq.shape[1]):
        lg, cache_f32 = model_f32.step(seq[:, t : t + 1], cache_f32)
        steps_f32.append(lg)
    stream_f32 = mx.concatenate(steps_f32, axis=1)
    mx.eval(full_f32.logits, stream_f32)
    f32_diff = float(mx.max(mx.abs(full_f32.logits - stream_f32)).item())
    assert f32_diff < 1e-4, f"FP32 long-sequence streaming drift: {f32_diff}"

    # 2. BF16 parity: FP32 SSD + FP32 EMA keeps router probs within <1e-2 across all 256 bytes
    # and logits within BF16 rounding tolerance up to any knife-edge |p - 0.5| < 1e-2 tie.
    mx.random.seed(29)
    model_bf16 = build_bitloom(cfg, main_cfg, span_conditioning=True, adaptive_looping=True)
    model_bf16.inner_main_network.span_cond_out.weight = (
        mx.random.normal(model_bf16.inner_main_network.span_cond_out.weight.shape) * 0.05
    )
    model_bf16.set_dtype(mx.bfloat16)
    mx.eval(model_bf16.parameters())

    full_bf16 = model_bf16(seq, use_static_capacity=False)
    pre_bf16, cache_bf16 = model_bf16.prefill(seq[:, :64])
    steps_bf16 = [pre_bf16]
    for t in range(64, seq.shape[1]):
        lg, cache_bf16 = model_bf16.step(seq[:, t : t + 1], cache_bf16)
        steps_bf16.append(lg)
    stream_bf16 = mx.concatenate(steps_bf16, axis=1)
    mx.eval(full_bf16.logits, stream_bf16, full_bf16.stage_metrics[0].boundary_prob)

    # Check BF16 parity across the streamed suffix up to any knife-edge |p - 0.5| < 0.005 tie.
    probs = np.asarray(full_bf16.stage_metrics[0].boundary_prob[0])
    suffix_ties = [i for i in range(64, seq.shape[1]) if abs(float(probs[i]) - 0.5) < 0.005]
    safe_end = suffix_ties[0] if suffix_ties else seq.shape[1]
    assert safe_end >= 100
    bf16_diff = float(
        mx.max(
            mx.abs(
                full_bf16.logits[:, :safe_end].astype(mx.float32)
                - stream_bf16[:, :safe_end].astype(mx.float32)
            )
        ).item()
    )
    assert bf16_diff < 0.08, f"BF16 streaming drift before knife-edge pos {safe_end}: {bf16_diff}"


def test_ce_only_loop_gate_gradients_nonzero() -> None:
    import mlx.nn as nn

    cfg = _hnet_cfg()
    mx.random.seed(12)
    model = build_bitloom(
        cfg,
        main_config_for(cfg, num_loops=2, path_window_size=64),
        span_conditioning=True,
        adaptive_looping=True,
    )
    mx.eval(model.parameters())
    x = _tokens(2, 32, seed=8)

    def ce_only_loss(m):
        out = m(x, use_static_capacity=True)
        return nn.losses.cross_entropy(out.logits[:, :-1].astype(mx.float32), x[:, 1:], reduction="mean")

    _, grads = nn.value_and_grad(model, ce_only_loss)(model)
    flat_g = dict(tree_flatten(grads))
    mx.eval(*flat_g.values())
    gate_w = [v for k, v in flat_g.items() if k.endswith(".loop_gate_proj.weight")][0]
    assert float(mx.max(mx.abs(gate_w)).item()) > 0.0


@pytest.mark.parametrize("stages", [1, 2])
def test_compiled_decode_matches_eager_bit_for_bit(stages: int) -> None:
    if stages == 1:
        cfg = _hnet_cfg()
    else:
        cfg = _hnet_cfg(
            stage_dims=(32, 48, 64),
            encoder_layers=(1, 1),
            decoder_layers=(1, 1),
            target_ratios=(2.0, 2.0),
            mamba_head_dim=16,
        )
    mx.random.seed(51)
    model = build_bitloom(
        cfg,
        main_config_for(cfg, num_loops=2, path_window_size=64),
        span_conditioning=True,
        adaptive_looping=True,
    )
    model.inner_main_network.span_cond_out.weight = (
        mx.random.normal(model.inner_main_network.span_cond_out.weight.shape) * 0.05
    )
    mx.eval(model.parameters())

    prompt = _tokens(1, 12, seed=21)
    eager_toks, eager_st = generate(
        model, prompt, max_new_bytes=16, eos_id=-1, compile_decode=False, speculative=False
    )
    comp_toks, comp_st = generate(
        model, prompt, max_new_bytes=16, eos_id=-1, compile_decode=True, speculative=False
    )
    mx.eval(eager_toks, comp_toks)
    assert comp_toks[0].tolist() == eager_toks[0].tolist()
    assert comp_st.main_steps == eager_st.main_steps
    # Compiled decode must cleanly disable after generate() returns
    assert model._compiled_decode is False
    assert model.inner_main_network.backbone._compiled_embed_inference_step is None


def test_byte_level_mtp_speculative_generate_matches_greedy_exact(tmp_path) -> None:
    cfg = _hnet_cfg(mtp_depth=3, capacity_factor=1.5, capacity_align=8)
    mx.random.seed(61)
    model = build_bitloom(
        cfg,
        main_config_for(cfg, num_loops=2, path_window_size=64),
        span_conditioning=True,
        adaptive_looping=True,
    )
    mx.eval(model.parameters())

    # Train briefly on a short repeating pattern so MTP heads achieve high draft acceptance!
    corpus_path = write_byte_corpus(
        tmp_path / "rep.bin",
        b"bitloom " * 128,
    )
    corpus = ByteCorpus(corpus_path, seq_len=48, offset=cfg.offset)
    trainer = MLXHNetTrainer(
        model,
        corpus,
        HNetTrainingConfig(
            steps=60,
            batch_size=4,
            learning_rate=6e-3,
            fallback_learning_rate=2e-3,
            warmup_steps=5,
            mtp_loss_coef=1.0,
            compile_step=True,
            log_every=100,
            seed=0,
        ),
    )
    trainer.train(log_fn=lambda *_: None)

    prompt_bytes = [cfg.byte_to_token_id(b) for b in b"bitloom bit"]
    prompt = mx.array([prompt_bytes], dtype=mx.int32)

    ref_toks, ref_st = generate(
        model, prompt, max_new_bytes=20, eos_id=-1, compile_decode=True, speculative=False
    )
    spec_toks, spec_st = generate(
        model, prompt, max_new_bytes=20, eos_id=-1, compile_decode=True, speculative=True
    )
    mx.eval(ref_toks, spec_toks)
    assert spec_toks[0].tolist() == ref_toks[0].tolist()
    assert spec_st.bytes_generated == 20
    assert spec_st.verify_passes > 0
    assert spec_st.accepted_drafts > 0


def test_capacity_buckets_select_tightest_safe_bucket(tmp_path) -> None:
    cfg = _hnet_cfg(capacity_factor=1.5, capacity_align=8)
    model = build_bitloom(cfg, main_config_for(cfg, num_loops=2, path_window_size=64))
    corpus_path = write_byte_corpus(tmp_path / "buckets.bin", b"capacity bucketing test\n" * 64)
    corpus = ByteCorpus(corpus_path, seq_len=64, offset=cfg.offset)
    trainer = MLXHNetTrainer(
        model,
        corpus,
        HNetTrainingConfig(
            steps=10,
            batch_size=2,
            compile_step=True,
            capacity_buckets=(1.0, 1.5, 2.0),
            capacity_anneal_after=0.2,
            log_every=100,
        ),
    )
    # Warmup (< 20%) uses largest bucket
    assert trainer.active_capacity_factor_at(0) == 2.0
    # After warmup with peak 14 (<= cap(1.0)=24) -> picks smallest bucket 1.0
    trainer._recent_max_boundaries.append(14)
    trainer._recent_overflows.append(0.0)
    assert trainer.active_capacity_factor_at(5) == 1.0
    # If peak grows to 26 (> 24, <= cap(1.5)=32) -> picks middle bucket 1.5
    trainer._recent_max_boundaries.append(26)
    assert trainer.active_capacity_factor_at(5) == 1.5
    # If overflow spikes -> immediately jumps back to largest bucket 2.0
    trainer._recent_overflows.append(0.10)
    assert trainer.active_capacity_factor_at(5) == 2.0


def test_packed_ternary_outer_mamba3_pinning_parity_and_memory() -> None:
    from hnet.mlx_blocks import MLXHBitLinear

    cfg = _hnet_cfg(stage_dims=(64, 128), mamba_head_dim=32, n_heads_main=4)
    mx.random.seed(71)
    model = build_bitloom(cfg, main_config_for(cfg, num_loops=2, path_window_size=64))
    mx.eval(model.parameters())

    prompt = _tokens(1, 12, seed=33)
    # Dense pin reference
    model.pin_inference_weights(prefer_packed=False)
    dense_bytes = sum(
        m._pinned_weight.nbytes
        for _, m in model.named_modules()
        if isinstance(m, MLXHBitLinear) and m._pinned_weight is not None
    )
    lg_dense, cache_dense = model.prefill(prompt)
    lg_step_d, _ = model.step(prompt[:, -1:], cache_dense)
    mx.eval(lg_dense, lg_step_d)
    model.clear_pinned_inference_weights()

    # Packed 2-bit pin
    model.pin_inference_weights(prefer_packed=True)
    packed_modules = [
        m for _, m in model.named_modules()
        if isinstance(m, MLXHBitLinear) and m._pinned_packed is not None
    ]
    assert len(packed_modules) > 0
    assert all(m._pinned_weight is None for m in packed_modules)
    packed_bytes = sum(m._pinned_packed[0].nbytes + m._pinned_packed[1].nbytes for m in packed_modules)
    assert packed_bytes * 5 < dense_bytes  # >5x smaller weight footprint

    lg_packed, cache_packed = model.prefill(prompt)
    lg_step_p, _ = model.step(prompt[:, -1:], cache_packed)
    mx.eval(lg_packed, lg_step_p)
    model.clear_pinned_inference_weights()
    assert all(m._pinned_packed is None for m in packed_modules)

    assert float(mx.max(mx.abs(lg_dense - lg_packed)).item()) < 1e-4
    assert float(mx.max(mx.abs(lg_step_d - lg_step_p)).item()) < 1e-4


def test_hard_loop_skipping_is_cache_consistent_between_prefill_and_step() -> None:
    """prefill(full) must match prefill(prefix) + step(suffix) even with sparse per-loop caches."""
    cfg = _hnet_cfg()
    mx.random.seed(83)
    main_cfg = main_config_for(cfg, num_loops=3, path_window_size=64)
    main_net = MLXBitNetMainNetwork(
        cfg,
        main_cfg,
        span_conditioning=True,
        adaptive_looping=True,
        loop_skip_threshold=0.86,
    )
    # Give gate distinct spread around 0.86 so some chunks take 1, 2, or 3 loops.
    main_net.loop_gate_proj.weight = mx.array([[0.2, 2.0], [-0.1, 2.5]], dtype=mx.float32)
    main_net.loop_gate_proj.bias = mx.array([1.0, 0.4], dtype=mx.float32)
    mx.eval(main_net.parameters())

    chunks = mx.random.normal((1, 10, 64))
    probs = mx.array([[1.0, 0.52, 0.95, 0.55, 0.88, 0.51, 0.97, 0.53, 0.91, 0.60]], dtype=mx.float32)
    spans = mx.array([[0, 3, 5, 2, 4, 1, 6, 2, 4, 3]], dtype=mx.int32)

    out_full, cache_full = main_net.prefill(chunks, chunk_probs=probs, prev_spans=spans)
    mx.eval(out_full)

    split = 4
    out_pre, cache_inc = main_net.prefill(
        chunks[:, :split], chunk_probs=probs[:, :split], prev_spans=spans[:, :split]
    )
    outs = [out_pre]
    main_net.last_executed_loops = 0
    main_net.last_skipped_loops = 0
    for t in range(split, chunks.shape[1]):
        y_t, cache_inc = main_net.step(
            chunks[:, t : t + 1],
            cache_inc,
            chunk_probs=probs[:, t : t + 1],
            prev_spans=spans[:, t : t + 1],
        )
        outs.append(y_t)
    out_stream = mx.concatenate(outs, axis=1)
    mx.eval(out_stream)

    assert main_net.last_skipped_loops > 0
    assert main_net.last_executed_loops > 0
    # Verify per-loop open_len actually differs across loops (proving sparse cache semantics!)
    n_pre = main_cfg.num_prelude_layers
    n_rec = main_cfg.num_recurrent_layers
    loop0_len = cache_inc.layers[n_pre].attention.open_len
    loop2_len = cache_inc.layers[n_pre + 2 * n_rec].attention.open_len
    assert loop0_len == 10
    assert loop2_len < loop0_len
    assert loop2_len == cache_full.layers[n_pre + 2 * n_rec].attention.open_len

    max_diff = float(mx.max(mx.abs(out_full - out_stream)).item())
    assert max_diff < 1e-4, f"Hard loop skipping prefill vs step mismatch: {max_diff}"


def test_generate_with_loop_skip_threshold_reports_skipped_loops() -> None:
    cfg = _hnet_cfg()
    mx.random.seed(91)
    model = build_bitloom(
        cfg,
        main_config_for(cfg, num_loops=3, path_window_size=64),
        span_conditioning=True,
        adaptive_looping=True,
    )
    # Lower router k_proj slightly so boundaries fire reliably during generation
    model.backbone.router.k_proj.weight = -model.backbone.router.k_proj.weight
    mx.eval(model.parameters())

    prompt = _tokens(1, 8, seed=11)
    toks, st = generate(
        model, prompt, max_new_bytes=12, eos_id=-1, compile_decode=True, speculative=False, loop_skip_threshold=0.99
    )
    mx.eval(toks)
    assert st.main_steps > 0
    assert st.skipped_loops > 0
    assert st.executed_loops == st.main_steps
    # Original threshold (0.0) restored after generate()
    assert model.inner_main_network.loop_skip_threshold == 0.0


def test_identity_path_gate_exact_zero_matches_hard_skip() -> None:
    """#2: Dense training with exact g=0 matches sparse hard-skip prefill & step to <1e-4."""
    cfg = _hnet_cfg()
    main_cfg = main_config_for(cfg, num_loops=3, path_window_size=64)

    def _build(identity: bool, threshold: float) -> MLXBitNetMainNetwork:
        mx.random.seed(101)
        net = MLXBitNetMainNetwork(
            cfg,
            main_cfg,
            span_conditioning=True,
            adaptive_looping=True,
            loop_skip_threshold=threshold,
            identity_path_gate=identity,
            hard_concrete_gate=True,
        )
        # Sharp slope on surprise so low-surprise chunks clip to exact 0.0,
        # mid-surprise chunks take loop 1 only (loop 2 == exact 0.0),
        # and high-surprise chunks take all 3 loops (including soft gates in [0.6, 1.0]).
        net.loop_gate_proj.weight = mx.array([[0.0, 10.0], [0.0, 12.0]], dtype=mx.float32)
        net.loop_gate_proj.bias = mx.array([-3.0, -9.0], dtype=mx.float32)
        # Activate attention gates & output projections (initialized small for depth stability)
        # so PaTH state divergence is strongly exercised.
        for blk in net.backbone.blocks:
            if blk.attn_gate is not None:
                blk.attn_gate = mx.array([1.0], dtype=mx.float32)
            if blk.attn is not None:
                blk.attn.out.weight = blk.attn.out.weight * 50.0
        mx.eval(net.parameters())
        return net

    mx.random.seed(7)
    chunks = mx.random.normal((1, 10, 64))
    probs = mx.array([[0.95, 0.52, 0.72, 0.51, 0.98, 0.50, 0.70, 0.53, 0.92, 0.74]], dtype=mx.float32)
    spans = mx.array([[0, 2, 4, 1, 5, 2, 3, 1, 6, 3]], dtype=mx.int32)

    net_id_dense = _build(identity=True, threshold=0.0)
    _, gate, _ = net_id_dense._apply_synergies(
        chunks, chunk_probs=probs, prev_spans=spans, mask=None, num_loops=3
    )
    mx.eval(gate)
    g1 = gate[0, :, 1].tolist()
    g2 = gate[0, :, 2].tolist()
    # Verify test actually exercises exact zeros, soft active gates, and monotonic 1/2/3-loop tiers.
    assert any(v == 0.0 for v in g1)
    assert any(0.5 < v <= 1.0 for v in g1)
    assert any(v1 > 0.5 and v2 == 0.0 for v1, v2 in zip(g1, g2))
    assert any(v2 > 0.5 for v2 in g2)
    assert all(v2 <= v1 + 1e-6 for v1, v2 in zip(g1, g2))

    # 1. Dense training forward (all 10 chunks run through every loop)
    out_dense = net_id_dense(chunks, chunk_probs=probs, prev_spans=spans)

    # 2. Sparse prefill with hard skipping (g == 0 chunks physically omitted from loop caches)
    net_id_sparse = _build(identity=True, threshold=0.5)
    out_sparse_pre, cache_sparse = net_id_sparse.prefill(chunks, chunk_probs=probs, prev_spans=spans)

    # 3. Sparse streaming prefill(prefix) + step(suffix)
    net_id_stream = _build(identity=True, threshold=0.5)
    split = 4
    pre_part, cache_inc = net_id_stream.prefill(
        chunks[:, :split], chunk_probs=probs[:, :split], prev_spans=spans[:, :split]
    )
    step_parts = [pre_part]
    for t in range(split, chunks.shape[1]):
        y_t, cache_inc = net_id_stream.step(
            chunks[:, t : t + 1],
            cache_inc,
            chunk_probs=probs[:, t : t + 1],
            prev_spans=spans[:, t : t + 1],
        )
        step_parts.append(y_t)
    out_sparse_stream = mx.concatenate(step_parts, axis=1)
    mx.eval(out_dense, out_sparse_pre, out_sparse_stream)

    diff_pre = float(mx.max(mx.abs(out_dense - out_sparse_pre)).item())
    diff_stream = float(mx.max(mx.abs(out_dense - out_sparse_stream)).item())
    assert diff_pre < 1e-4, f"Identity-PaTH dense vs sparse prefill mismatch: {diff_pre}"
    assert diff_stream < 1e-4, f"Identity-PaTH dense vs sparse stream mismatch: {diff_stream}"

    # Verify the caches actually omitted the skipped chunks!
    n_pre = main_cfg.num_prelude_layers
    n_rec = main_cfg.num_recurrent_layers
    assert cache_sparse.layers[n_pre].attention.open_len == 10
    assert cache_sparse.layers[n_pre + n_rec].attention.open_len < 10
    assert cache_sparse.layers[n_pre + 2 * n_rec].attention.open_len < cache_sparse.layers[n_pre + n_rec].attention.open_len

    # Contrast: without identity_path_gate, dense vs hard-skip diverges noticeably on PaTH state.
    net_old_dense = _build(identity=False, threshold=0.0)
    net_old_sparse = _build(identity=False, threshold=0.5)
    old_dense = net_old_dense(chunks, chunk_probs=probs, prev_spans=spans)
    old_sparse, _ = net_old_sparse.prefill(chunks, chunk_probs=probs, prev_spans=spans)
    mx.eval(old_dense, old_sparse)
    old_diff = float(mx.max(mx.abs(old_dense - old_sparse)).item())
    assert old_diff > 1e-3, f"expected noticeable mismatch without identity_path_gate, got {old_diff}"


def test_identity_path_gate_infini_zero_write_and_finite_grads() -> None:
    """All-zero Infini window writes nothing, and gradients stay finite with exact-zero gates."""
    import mlx.nn as nn

    cfg = _hnet_cfg()
    main_cfg = main_config_for(cfg, num_loops=2, path_window_size=4)

    mx.random.seed(109)
    net_dense = MLXBitNetMainNetwork(
        cfg,
        main_cfg,
        checkpoint_activations="recurrent",
        span_conditioning=True,
        adaptive_looping=True,
        loop_skip_threshold=0.0,
        identity_path_gate=True,
        hard_concrete_gate=True,
    )
    net_dense.loop_gate_proj.weight = mx.array([[0.0, 10.0]], dtype=mx.float32)
    net_dense.loop_gate_proj.bias = mx.array([-4.0], dtype=mx.float32)
    for blk in net_dense.backbone.blocks:
        if blk.attn_gate is not None:
            blk.attn_gate = mx.array([1.0], dtype=mx.float32)
    mx.eval(net_dense.parameters())

    mx.random.seed(109)
    net_sparse = MLXBitNetMainNetwork(
        cfg,
        main_cfg,
        span_conditioning=True,
        adaptive_looping=True,
        loop_skip_threshold=0.5,
        identity_path_gate=True,
        hard_concrete_gate=True,
    )
    net_sparse.loop_gate_proj.weight = mx.array([[0.0, 10.0]], dtype=mx.float32)
    net_sparse.loop_gate_proj.bias = mx.array([-4.0], dtype=mx.float32)
    for blk in net_sparse.backbone.blocks:
        if blk.attn_gate is not None:
            blk.attn_gate = mx.array([1.0], dtype=mx.float32)
    mx.eval(net_sparse.parameters())

    # First window (4 chunks) all hit exact 0.0; second window (4 chunks) has soft+1.0 active gates.
    mx.random.seed(15)
    chunks = mx.random.normal((1, 8, 64))
    probs = mx.array([[0.50, 0.51, 0.52, 0.50, 0.72, 0.95, 0.75, 0.98]], dtype=mx.float32)
    spans = mx.array([[0, 2, 3, 2, 4, 5, 3, 6]], dtype=mx.int32)

    out_dense = net_dense(chunks, chunk_probs=probs, prev_spans=spans)
    out_sparse, _ = net_sparse.prefill(chunks, chunk_probs=probs, prev_spans=spans)
    # Also verify soft-mode (threshold=0.0) prefill + step matches dense forward!
    out_soft_pre, cache_soft = net_dense.prefill(chunks[:, :3], chunk_probs=probs[:, :3], prev_spans=spans[:, :3])
    soft_steps = [out_soft_pre]
    for t in range(3, 8):
        yt, cache_soft = net_dense.step(
            chunks[:, t : t + 1], cache_soft, chunk_probs=probs[:, t : t + 1], prev_spans=spans[:, t : t + 1]
        )
        soft_steps.append(yt)
    out_soft_stream = mx.concatenate(soft_steps, axis=1)
    mx.eval(out_dense, out_sparse, out_soft_stream)

    assert float(mx.max(mx.abs(out_dense - out_sparse)).item()) < 1e-4
    assert float(mx.max(mx.abs(out_dense - out_soft_stream)).item()) < 1e-4

    # Gradients through checkpointed recurrent blocks must be finite (no softmax NaN on g=0 rows)
    # and non-zero on loop_gate_proj (via the unclipped 0.72/0.75 chunks).
    def loss_fn(m):
        y = m(chunks, chunk_probs=probs, prev_spans=spans)
        return mx.mean(y * y)

    _, grads = nn.value_and_grad(net_dense, loss_fn)(net_dense)
    flat_g = dict(tree_flatten(grads))
    mx.eval(*flat_g.values())
    for k, g in flat_g.items():
        assert bool(mx.all(mx.isfinite(g)).item()), f"non-finite grad in {k}"
    assert float(mx.max(mx.abs(flat_g["loop_gate_proj.weight"])).item()) > 0.0
    assert float(mx.max(mx.abs(flat_g["loop_gate_proj.bias"])).item()) > 0.0


@pytest.mark.parametrize("identity_path_gate", [True, False])
def test_mod_loop_exact_train_prefill_step_parity_across_windows(identity_path_gate: bool) -> None:
    """#4: Sparse MoD-Loop training matches prefill & step to <1e-4 even across Infini window flushes."""
    cfg = _hnet_cfg()
    main_cfg = main_config_for(cfg, num_loops=3, path_window_size=4)

    def _build() -> MLXBitNetMainNetwork:
        mx.random.seed(137)
        net = MLXBitNetMainNetwork(
            cfg,
            main_cfg,
            span_conditioning=True,
            adaptive_looping=True,
            identity_path_gate=identity_path_gate,
            hard_concrete_gate=True,
            mod_loop_capacity=0.5,
            mod_loop_threshold=0.5,
            hidden_loop_gate=True,
        )
        net.loop_gate_proj.weight = mx.array([[0.0, 2.5], [0.0, 3.0]], dtype=mx.float32)
        net.loop_gate_proj.bias = mx.array([-1.0, -1.5], dtype=mx.float32)
        net.loop_hidden_gate.weight = mx.random.normal(net.loop_hidden_gate.weight.shape) * 0.6
        for blk in net.backbone.blocks:
            if blk.attn_gate is not None:
                blk.attn_gate = mx.array([1.0], dtype=mx.float32)
            if blk.attn is not None:
                blk.attn.out.weight = blk.attn.out.weight * 30.0
        mx.eval(net.parameters())
        return net

    mx.random.seed(19)
    chunks = mx.random.normal((1, 12, 64))
    probs = mx.array([[0.95, 0.52, 0.85, 0.51, 0.92, 0.54, 0.88, 0.50, 0.96, 0.55, 0.90, 0.53]], dtype=mx.float32)
    spans = mx.array([[0, 2, 4, 1, 5, 2, 3, 1, 6, 3, 4, 2]], dtype=mx.int32)

    net_train = _build()
    out_train, gate_mean, mod_ratio, mod_ovf = net_train(
        chunks, chunk_probs=probs, prev_spans=spans, use_static_capacity=False, return_mod_aux=True
    )

    net_pre = _build()
    out_pre, _ = net_pre.prefill(chunks, chunk_probs=probs, prev_spans=spans)

    net_stream = _build()
    split = 5
    pre_part, cache_inc = net_stream.prefill(
        chunks[:, :split], chunk_probs=probs[:, :split], prev_spans=spans[:, :split]
    )
    parts = [pre_part]
    net_stream.last_executed_loops = 0
    net_stream.last_skipped_loops = 0
    for t in range(split, chunks.shape[1]):
        yt, cache_inc = net_stream.step(
            chunks[:, t : t + 1],
            cache_inc,
            chunk_probs=probs[:, t : t + 1],
            prev_spans=spans[:, t : t + 1],
        )
        parts.append(yt)
    out_stream = mx.concatenate(parts, axis=1)
    mx.eval(out_train, out_pre, out_stream, gate_mean, mod_ratio, mod_ovf)

    assert net_stream.last_skipped_loops > 0
    assert net_stream.last_executed_loops > 0
    assert float(mod_ovf.item()) == 0.0
    assert np.isfinite(float(mod_ratio.item()))
    assert float(mx.max(mx.abs(out_train - out_pre)).item()) < 1e-4
    assert float(mx.max(mx.abs(out_train - out_stream)).item()) < 1e-4


def test_mod_loop_causality_cmud_routing_and_gradients() -> None:
    """#4: MoD-Loop + hidden_loop_gate is strictly causal, CMUD-safe, and differentiates cleanly."""
    import mlx.nn as nn

    cfg = _hnet_cfg()
    mx.random.seed(43)
    main_cfg = main_config_for(cfg, num_loops=3, path_window_size=64)
    model = build_bitloom(
        cfg,
        main_cfg,
        checkpoint_activations="recurrent",
        span_conditioning=True,
        adaptive_looping=True,
        mod_loop_capacity=0.5,
        mod_loop_threshold=0.5,
        hidden_loop_gate=True,
    )
    inner = model.inner_main_network
    inner.loop_hidden_gate.weight = mx.random.normal(inner.loop_hidden_gate.weight.shape) * 0.5
    mx.eval(model.parameters())

    trainable = dict(tree_flatten(model.trainable_parameters()))
    h_keys = [k for k in trainable if k.endswith(".loop_hidden_gate.weight")]
    assert h_keys and not HNetCMUD._is_mud_parameter(h_keys[0], trainable[h_keys[0]])

    # Strict causality for both static-capacity (compiled training) and dynamic packing
    x = _tokens(1, 32, seed=29)
    x_mut = mx.concatenate([x[:, :16], mx.full((1, 16), 99, dtype=mx.int32)], axis=1)
    for use_static in (True, False):
        o1 = model(x, use_static_capacity=use_static)
        o2 = model(x_mut, use_static_capacity=use_static)
        mx.eval(o1.logits, o2.logits)
        diff = float(mx.max(mx.abs(o1.logits[:, :16] - o2.logits[:, :16])).item())
        assert diff < 1e-4, f"MoD-Loop causality violated (static={use_static}): {diff}"

    # Gradients through static-capacity MoD packing + mod_ratio_loss + checkpointed recurrent blocks
    xb = _tokens(2, 48, seed=11)

    def loss_fn(m):
        out = m(xb, use_static_capacity=True)
        ce = nn.losses.cross_entropy(out.logits[:, :-1].astype(mx.float32), xb[:, 1:], reduction="mean")
        return ce + 0.03 * out.mod_ratio_loss

    _, grads = nn.value_and_grad(model, loss_fn)(model)
    flat_g = dict(tree_flatten(grads))
    mx.eval(*flat_g.values())
    for k, g in flat_g.items():
        assert bool(mx.all(mx.isfinite(g)).item()), f"non-finite grad in {k}"
    for suffix in (".loop_hidden_gate.weight", ".loop_gate_proj.weight", ".loop_gate_proj.bias"):
        matches = [v for k, v in flat_g.items() if k.endswith(suffix)]
        assert matches and float(mx.max(mx.abs(matches[0])).item()) > 0.0, f"zero grad for {suffix}"


def test_mod_loop_compiled_training_checkpoint_and_streaming_generate(tmp_path) -> None:
    """#4: Compiled training, checkpoint round-trip, and greedy streaming match naive full-prefix."""
    cfg = _hnet_cfg(capacity_factor=1.5, capacity_align=8)
    mx.random.seed(67)
    main_cfg = main_config_for(cfg, num_loops=3, path_window_size=64)
    model = build_bitloom(
        cfg,
        main_cfg,
        span_conditioning=True,
        adaptive_looping=True,
        mod_loop_capacity=0.5,
        mod_loop_threshold=0.5,
        hidden_loop_gate=True,
    )
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())

    corpus_path = write_byte_corpus(
        tmp_path / "mod_bitloom.bin",
        b"Nested MoD-Loop packs active chunks cleanly across training and streaming.\n" * 64,
    )
    corpus = ByteCorpus(corpus_path, seq_len=48, offset=cfg.offset)
    trainer = MLXHNetTrainer(
        model,
        corpus,
        HNetTrainingConfig(
            steps=8,
            batch_size=2,
            learning_rate=1e-3,
            fallback_learning_rate=5e-4,
            warmup_steps=1,
            mod_ratio_loss_weight=0.03,
            compile_step=True,
            log_every=100,
            seed=0,
        ),
    )
    history = trainer.train(log_fn=lambda *_: None)
    assert len(history) == 8
    assert all(np.isfinite(row["loss"]) for row in history)
    assert all(np.isfinite(row["mod_ratio_loss"]) for row in history)

    ckpt_dir = trainer.save(tmp_path / "mod_ckpt")
    reloaded = load_hnet_model(ckpt_dir, dtype=mx.float32)
    assert reloaded.inner_main_network.mod_loop_capacity == pytest.approx(0.5)
    assert reloaded.inner_main_network.hidden_loop_gate is True

    # Ensure boundaries fire deterministically on the 8-step model (independent of LR/SR trajectory)
    reloaded.backbone.router.k_proj.weight = -reloaded.backbone.router.k_proj.weight
    mx.eval(reloaded.backbone.router.k_proj.weight)
    # Streaming generate (automatic MoD hard-skip) must match naive full-prefix decode bit-for-bit!
    prompt = _tokens(1, 12, seed=45)
    streamed, stats = generate(reloaded, prompt, max_new_bytes=10, eos_id=-1)
    mx.eval(streamed)
    assert stats.bytes_generated == 10
    assert stats.main_steps > 0
    assert stats.skipped_loops > 0

    seq = prompt
    for _ in range(10):
        out = reloaded(seq, use_static_capacity=False)
        nxt = mx.argmax(out.logits[:, -1:], axis=-1).astype(mx.int32)
        seq = mx.concatenate([seq, nxt], axis=1)
        mx.eval(seq)
    assert streamed[0].tolist() == seq[0].tolist()


@pytest.mark.parametrize("compiled", [False, True])
def test_checkpointed_vs_ordinary_gradients_match_identity_path_and_mod(compiled: bool) -> None:
    """P1 #1: Checkpointed backward must replay pointwise path_conv identically to eager."""
    import mlx.nn as nn

    cfg = _hnet_cfg()
    main_cfg = main_config_for(cfg, num_loops=3, path_window_size=64)

    def _build(ckpt):
        mx.random.seed(211)
        net = MLXBitNetMainNetwork(
            cfg,
            main_cfg,
            checkpoint_activations=ckpt,
            span_conditioning=True,
            adaptive_looping=True,
            identity_path_gate=True,
            hard_concrete_gate=True,
            mod_loop_capacity=0.5,
            mod_loop_threshold=0.5,
            hidden_loop_gate=True,
        )
        net.loop_hidden_gate.weight = mx.random.normal(net.loop_hidden_gate.weight.shape) * 0.4
        for blk in net.backbone.blocks:
            if blk.attn_gate is not None:
                blk.attn_gate = mx.array([1.0], dtype=mx.float32)
            if blk.attn is not None:
                blk.attn.out.weight = blk.attn.out.weight * 20.0
        mx.eval(net.parameters())
        return net

    net_plain = _build(False)
    net_ckpt = _build("recurrent")
    mx.random.seed(33)
    chunks = mx.random.normal((2, 16, 64))
    probs = mx.random.uniform(0.5, 1.0, (2, 16)).astype(mx.float32)
    spans = mx.full((2, 16), 3, dtype=mx.int32)
    probe = mx.random.normal(chunks.shape)
    mx.eval(chunks, probs, spans, probe)

    def make_step(m):
        def loss_fn(model, x, p, s):
            y, _, mod_r, _ = model(x, chunk_probs=p, prev_spans=s, use_static_capacity=True, return_mod_aux=True)
            # Nonuniform cotangent avoids RMSNorm constant-norm gradient cancellation.
            return mx.sum(y * probe) + 0.03 * mod_r

        vg = nn.value_and_grad(m, loss_fn)
        if compiled:
            return mx.compile(lambda x, p, s: vg(m, x, p, s), inputs=[m.state], outputs=[m.state])
        return lambda x, p, s: vg(m, x, p, s)

    (l1, g1) = make_step(net_plain)(chunks, probs, spans)
    (l2, g2) = make_step(net_ckpt)(chunks, probs, spans)
    f1 = dict(tree_flatten(g1))
    f2 = dict(tree_flatten(g2))
    mx.eval(l1, l2, *f1.values(), *f2.values())

    assert abs(float(l1.item()) - float(l2.item())) < 1e-5
    for k in f1:
        diff = float(mx.max(mx.abs(f1[k] - f2[k])).item())
        assert diff < 1e-4, f"checkpointed grad mismatch on {k} (compiled={compiled}): {diff}"


def test_mod_loop_forced_overflow_maintains_effective_nesting() -> None:
    """P1 #2: Chunks dropped by loop-1 capacity must not re-enter loop 2."""
    cfg = _hnet_cfg()
    main_cfg = main_config_for(cfg, num_loops=3, path_window_size=64)
    mx.random.seed(223)
    backbone = MLXBitNet(main_cfg)
    mx.eval(backbone.parameters())

    chunks = mx.random.normal((1, 12, 64))
    # All 12 chunks request loop 1; only chunks 6..11 request loop 2.
    # With cap=0.5, align=1 -> loop 1 executes chunks 0..5 only; loop 2 must execute 0 chunks.
    g0 = mx.ones((1, 12, 1), dtype=mx.float32)
    g1 = mx.full((1, 12, 1), 0.9, dtype=mx.float32)
    g2 = mx.array([[[0.0]] * 6 + [[0.9]] * 6], dtype=mx.float32)
    loop_gate = mx.concatenate([g0, g1, g2], axis=-1)

    aux: dict[str, mx.array] = {}
    out = backbone.hidden_states(
        inputs_embeds=chunks,
        num_loops=3,
        loop_gate=loop_gate,
        identity_path_gate=True,
        mod_loop_capacity=0.5,
        mod_loop_threshold=0.5,
        mod_static_capacity=True,
        mod_capacity_align=1,
        mod_aux_out=aux,
    )
    eff1, eff2 = aux["effective_masks"]
    mx.eval(out, eff1, eff2)
    e1 = eff1[0].tolist()
    e2 = eff2[0].tolist()
    assert sum(e1) == 6
    assert all((not a2) or a1 for a1, a2 in zip(e1, e2)), f"overflowed chunk re-entered loop 2: {e1} -> {e2}"
    assert sum(e2) == 0


def test_infini_zero_gated_doc_isolation_and_multidoc_mod_guard() -> None:
    """P1 #3: Zero-gated new doc must reset Infini bank, and multi-doc MoD must fail loudly."""
    cfg = _hnet_cfg()
    main_cfg = main_config_for(cfg, num_loops=2, path_window_size=4)
    mx.random.seed(229)
    backbone = MLXBitNet(main_cfg)
    for blk in backbone.blocks:
        if blk.attn_gate is not None:
            blk.attn_gate = mx.array([1.0], dtype=mx.float32)
        if blk.attn is not None:
            blk.attn.out.weight = blk.attn.out.weight * 30.0
    mx.eval(backbone.parameters())

    # 3 windows of width 4: window 0 = doc A (active), window 1 = doc B (all g=0), window 2 = doc B (active).
    seg = mx.array([[0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=mx.int32)
    g0 = mx.ones((1, 12, 1), dtype=mx.float32)
    g1 = mx.array([[[1.0]] * 4 + [[0.0]] * 4 + [[1.0]] * 4], dtype=mx.float32)
    gate = mx.concatenate([g0, g1], axis=-1)

    doc_b = mx.random.normal((1, 8, 64))
    x1 = mx.concatenate([mx.random.normal((1, 4, 64)), doc_b], axis=1)
    x2 = mx.concatenate([mx.random.normal((1, 4, 64)) * 5.0, doc_b], axis=1)

    y1 = backbone.hidden_states(inputs_embeds=x1, segment_ids=seg, loop_gate=gate, identity_path_gate=True)
    y2 = backbone.hidden_states(inputs_embeds=x2, segment_ids=seg, loop_gate=gate, identity_path_gate=True)
    mx.eval(y1, y2)
    doc_b_diff = float(mx.max(mx.abs(y1[:, 4:] - y2[:, 4:])).item())
    assert doc_b_diff < 1e-5, f"Doc A Infini memory leaked into Doc B: {doc_b_diff}"

    # Multi-doc segment_ids under MoD packing must fail loudly unless single-doc is guaranteed.
    with pytest.raises(ValueError, match="multi-document packed segment_ids"):
        backbone.hidden_states(
            inputs_embeds=x1,
            segment_ids=seg,
            loop_gate=gate,
            mod_loop_capacity=0.5,
        )


def test_batched_hard_skip_rejected_and_dense_batched_inference_matches_rows() -> None:
    """P1 #4: B>1 hard-skip must raise; B>1 dense prefill+step must match per-row execution."""
    cfg = _hnet_cfg()
    main_cfg = main_config_for(cfg, num_loops=2, path_window_size=64)
    mx.random.seed(233)
    net_skip = MLXBitNetMainNetwork(
        cfg, main_cfg, mod_loop_capacity=0.5, hidden_loop_gate=True
    )
    chunks2 = mx.random.normal((2, 6, 64))
    probs2 = mx.full((2, 6), 0.8, dtype=mx.float32)
    spans2 = mx.full((2, 6), 3, dtype=mx.int32)
    with pytest.raises(ValueError, match="only supports batch_size=1"):
        net_skip.prefill(chunks2, chunk_probs=probs2, prev_spans=spans2)

    # Direct backbone rejection must happen BEFORE prelude runs so the cache stays untouched.
    bb = net_skip.backbone
    gate2 = mx.ones((2, 6, 2), dtype=mx.float32)
    c_untouched = bb.new_inference_cache(batch_size=2, num_loops=2)
    with pytest.raises(ValueError, match="only supports batch_size=1"):
        bb.prefill(None, c_untouched, inputs_embeds=chunks2, loop_gate=gate2, loop_skip_threshold=0.5)
    assert c_untouched.position == 0
    assert all(layer.attention.open_len == 0 for layer in c_untouched.layers)

    c_untouched_step = bb.new_inference_cache(batch_size=2, num_loops=2)
    with pytest.raises(ValueError, match="only supports batch_size=1"):
        bb.inference_step(
            None, c_untouched_step, inputs_embeds=chunks2[:, :1], loop_gate=gate2[:, :1], loop_skip_threshold=0.5
        )
    assert c_untouched_step.position == 0
    assert all(layer.attention.open_len == 0 for layer in c_untouched_step.layers)

    mx.random.seed(233)
    net_dense = MLXBitNetMainNetwork(cfg, main_cfg, loop_skip_threshold=0.0)
    mx.eval(net_dense.parameters())
    y_batched, c_batched = net_dense.prefill(chunks2[:, :4], chunk_probs=probs2[:, :4], prev_spans=spans2[:, :4])
    s_batched, _ = net_dense.step(chunks2[:, 4:5], c_batched, chunk_probs=probs2[:, 4:5], prev_spans=spans2[:, 4:5])
    for row in range(2):
        yr, cr = net_dense.prefill(
            chunks2[row : row + 1, :4], chunk_probs=probs2[row : row + 1, :4], prev_spans=spans2[row : row + 1, :4]
        )
        sr, _ = net_dense.step(
            chunks2[row : row + 1, 4:5], cr, chunk_probs=probs2[row : row + 1, 4:5], prev_spans=spans2[row : row + 1, 4:5]
        )
        mx.eval(y_batched, s_batched, yr, sr)
        assert float(mx.max(mx.abs(y_batched[row : row + 1] - yr)).item()) < 1e-4
        assert float(mx.max(mx.abs(s_batched[row : row + 1] - sr)).item()) < 1e-4


def test_mod_loop_with_topk_blocks_stays_causal() -> None:
    """P1 #5: use_topk_blocks=True must not leak future routing/padding across prelude, loops, or coda."""
    cfg = _hnet_cfg()
    main_cfg = main_config_for(
        cfg, num_loops=2, path_window_size=2, use_topk_blocks=True, topk_block_size=2, topk_blocks=1
    )
    mx.random.seed(241)
    net = MLXBitNetMainNetwork(
        cfg, main_cfg, mod_loop_capacity=0.5, mod_loop_threshold=0.5, mod_capacity_align=1
    )
    net.loop_gate_proj.weight = mx.array([[0.0, 10.0]], dtype=mx.float32)
    net.loop_gate_proj.bias = mx.array([-3.0], dtype=mx.float32)
    for blk in net.backbone.blocks:
        if blk.attn_gate is not None:
            blk.attn_gate = mx.array([1.0], dtype=mx.float32)
        if blk.attn is not None:
            blk.attn.out.weight = blk.attn.out.weight * 30.0
    mx.eval(net.parameters())

    # 12 chunks at cap=0.5 -> 6 packed slots across 3 width-2 PaTH windows (triggers top-k if unguarded).
    chunks = mx.random.normal((1, 12, 64))
    p1 = mx.array([[0.95, 0.95, 0.95, 0.95, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50]], dtype=mx.float32)
    p2 = mx.array([[0.95, 0.95, 0.95, 0.95, 0.50, 0.95, 0.95, 0.50, 0.50, 0.50, 0.50, 0.50]], dtype=mx.float32)
    y1 = net(chunks, chunk_probs=p1, use_static_capacity=True)
    y2 = net(chunks, chunk_probs=p2, use_static_capacity=True)
    mx.eval(y1, y2)
    assert float(mx.max(mx.abs(y1[:, :5] - y2[:, :5])).item()) < 1e-5

    # End-to-end build_bitloom() suffix mutation: identical first 28 bytes must stay identical
    # even when the last 20 bytes produce different static-capacity chunk counts.
    mx.random.seed(247)
    model = build_bitloom(
        cfg, main_cfg, mod_loop_capacity=0.5, mod_loop_threshold=0.5, hidden_loop_gate=True
    )
    for blk in model.inner_main_network.backbone.blocks:
        if blk.attn_gate is not None:
            blk.attn_gate = mx.array([1.0], dtype=mx.float32)
        if blk.attn is not None:
            blk.attn.out.weight = blk.attn.out.weight * 30.0
    mx.eval(model.parameters())
    x1 = _tokens(1, 48, seed=71)
    x2 = mx.concatenate([x1[:, :28], mx.full((1, 20), 42, dtype=mx.int32)], axis=1)
    o1 = model(x1, use_static_capacity=True)
    o2 = model(x2, use_static_capacity=True)
    mx.eval(o1.logits, o2.logits)
    assert float(mx.max(mx.abs(o1.logits[:, :28] - o2.logits[:, :28])).item()) < 1e-4


def test_mod_loop_capacity_one_and_saturated_gate_recovery() -> None:
    """P2 #6 & #7: capacity=1.0 never truncates or blows up loss; saturated gates still recover."""
    import mlx.nn as nn

    cfg = _hnet_cfg()
    main_cfg = main_config_for(cfg, num_loops=3, path_window_size=64)
    mx.random.seed(251)
    net_full = MLXBitNetMainNetwork(cfg, main_cfg, mod_loop_capacity=1.0, mod_loop_threshold=0.5)
    net_full.loop_gate_proj.bias = mx.array([-5.0, -5.0], dtype=mx.float32)
    mx.eval(net_full.parameters())
    chunks = mx.random.normal((1, 16, 64))
    probs = mx.full((1, 16), 0.5, dtype=mx.float32)
    _, _, mod_r, mod_ovf = net_full(chunks, chunk_probs=probs, use_static_capacity=True, return_mod_aux=True)
    mx.eval(mod_r, mod_ovf)
    assert float(mod_r.item()) == 0.0
    assert float(mod_ovf.item()) == 0.0

    # Saturated hard-concrete biases (-5.0 = exact 0.0, +5.0 = exact 1.0) must retain
    # non-zero recovery gradients with the right sign on BOTH loop 1 and loop 2.
    for bias_val, expected_sign in ((-5.0, -1.0), (5.0, 1.0)):
        mx.random.seed(257)
        net = MLXBitNetMainNetwork(
            cfg, main_cfg, hard_concrete_gate=True, mod_loop_capacity=0.5, mod_loop_threshold=0.5
        )
        net.loop_gate_proj.weight = mx.zeros((2, 2), dtype=mx.float32)
        net.loop_gate_proj.bias = mx.array([bias_val, bias_val], dtype=mx.float32)
        mx.eval(net.parameters())

        def ratio_only(m):
            _, _, r_loss, _ = m(chunks, chunk_probs=probs, use_static_capacity=True, return_mod_aux=True)
            return r_loss

        _, grads = nn.value_and_grad(net, ratio_only)(net)
        gb = grads["loop_gate_proj"]["bias"]
        mx.eval(gb)
        vals = gb.tolist()
        assert all(v * expected_sign > 0.0 for v in vals), f"saturated bias={bias_val} lost recovery grad: {vals}"


def test_mod_loop_multi_flush_final_loop_and_mixed_empty_batch() -> None:
    """P2 #12: Multiple final-loop Infini flushes match train/prefill/step; empty batch row isolates."""
    cfg = _hnet_cfg()
    main_cfg = main_config_for(cfg, num_loops=3, path_window_size=4)
    mx.random.seed(263)
    net = MLXBitNetMainNetwork(
        cfg,
        main_cfg,
        span_conditioning=True,
        adaptive_looping=True,
        identity_path_gate=True,
        mod_loop_capacity=0.5,
        mod_loop_threshold=0.5,
        hidden_loop_gate=True,
    )
    net.loop_gate_proj.weight = mx.array([[0.0, 8.0], [0.0, 8.0]], dtype=mx.float32)
    net.loop_gate_proj.bias = mx.array([-3.0, -3.0], dtype=mx.float32)
    net.loop_hidden_gate.weight = mx.random.normal(net.loop_hidden_gate.weight.shape) * 0.2
    for blk in net.backbone.blocks:
        if blk.attn_gate is not None:
            blk.attn_gate = mx.array([1.0], dtype=mx.float32)
        if blk.attn is not None:
            blk.attn.out.weight = blk.attn.out.weight * 25.0
    mx.eval(net.parameters())

    # 24 chunks with 12 active survivors -> 3 full width-4 Infini flushes in the final loop.
    chunks = mx.random.normal((1, 24, 64))
    probs = mx.array([[0.95 if i % 2 == 0 else 0.50 for i in range(24)]], dtype=mx.float32)
    spans = mx.full((1, 24), 3, dtype=mx.int32)

    y_train = net(chunks, chunk_probs=probs, prev_spans=spans, use_static_capacity=False)
    y_pre, _ = net.prefill(chunks, chunk_probs=probs, prev_spans=spans)
    y_p, cache = net.prefill(chunks[:, :10], chunk_probs=probs[:, :10], prev_spans=spans[:, :10])
    steps = [y_p]
    for t in range(10, 24):
        yt, cache = net.step(
            chunks[:, t : t + 1], cache, chunk_probs=probs[:, t : t + 1], prev_spans=spans[:, t : t + 1]
        )
        steps.append(yt)
    y_stream = mx.concatenate(steps, axis=1)
    mx.eval(y_train, y_pre, y_stream)
    assert float(mx.max(mx.abs(y_train - y_pre)).item()) < 1e-4
    assert float(mx.max(mx.abs(y_train - y_stream)).item()) < 1e-4

    # Mixed batch where row 0 has active chunks and row 1 has zero active chunks.
    c_mix = mx.concatenate([chunks[:, :12], mx.random.normal((1, 12, 64))], axis=0)
    p_mix = mx.concatenate([probs[:, :12], mx.full((1, 12), 0.50, dtype=mx.float32)], axis=0)
    s_mix = mx.full((2, 12), 3, dtype=mx.int32)
    y_mix = net(c_mix, chunk_probs=p_mix, prev_spans=s_mix, use_static_capacity=True)
    y_r0 = net(c_mix[0:1], chunk_probs=p_mix[0:1], prev_spans=s_mix[0:1], use_static_capacity=True)
    y_r1 = net(c_mix[1:2], chunk_probs=p_mix[1:2], prev_spans=s_mix[1:2], use_static_capacity=True)
    mx.eval(y_mix, y_r0, y_r1)
    assert float(mx.max(mx.abs(y_mix[0:1] - y_r0)).item()) < 1e-5
    assert float(mx.max(mx.abs(y_mix[1:2] - y_r1)).item()) < 1e-5


def test_single_loop_compiled_decode_invoked_and_no_leaked_pins() -> None:
    """P2 #10 & #11: num_loops=1 uses compiled decode, and pin_weights=False leaves zero pins."""
    from mlx_model import MLXHBitLinear

    cfg = _hnet_cfg()
    mx.random.seed(271)
    model = build_bitloom(
        cfg,
        main_config_for(cfg, num_loops=1, path_window_size=64),
        identity_path_gate=True,
    )
    model.backbone.router.k_proj.weight = -model.backbone.router.k_proj.weight
    mx.eval(model.parameters())

    # 1. Verify num_loops=1 actually invokes _compiled_embed_inference_step!
    assert model.inner_main_network.enable_compiled_decode() is True
    backbone = model.inner_main_network.backbone
    orig_compiled = backbone._compiled_embed_inference_step
    calls = [0]

    def _spy(*args, **kwargs):
        calls[0] += 1
        return orig_compiled(*args, **kwargs)

    backbone._compiled_embed_inference_step = _spy
    c_in = mx.random.normal((1, 4, 64))
    _, cache = model.inner_main_network.prefill(c_in[:, :3])
    y_step, _ = model.inner_main_network.step(c_in[:, 3:4], cache)
    mx.eval(y_step)
    model.inner_main_network.disable_compiled_decode()
    assert calls[0] == 1, f"expected compiled embed step to be invoked for num_loops=1, got {calls[0]}"

    # 2. generate(pin_weights=False, compile_decode=True) must not leave stale pinned backbone linears.
    prompt = _tokens(1, 8, seed=19)
    toks, _ = generate(model, prompt, max_new_bytes=6, eos_id=-1, pin_weights=False, compile_decode=True)
    mx.eval(toks)
    pinned_after = [
        k
        for k, m in backbone.named_modules()
        if isinstance(m, MLXHBitLinear) and (m._pinned_dense is not None or m._pinned_packed is not None)
    ]
    assert pinned_after == [], f"leaked pinned backbone layers after generate(): {len(pinned_after)}"

    # 3. Compiled token decode after a gated prefill must preserve cached key_gate and match eager.
    tok_cfg = main_config_for(cfg, num_loops=2, path_window_size=4)
    mx.random.seed(277)
    bb_eager = MLXBitNet(tok_cfg)
    mx.random.seed(277)
    bb_comp = MLXBitNet(tok_cfg)
    for bb_m in (bb_eager, bb_comp):
        for blk in bb_m.blocks:
            if blk.attn_gate is not None:
                blk.attn_gate = mx.array([1.0], dtype=mx.float32)
            if blk.attn is not None:
                blk.attn.out.weight = blk.attn.out.weight * 30.0
        mx.eval(bb_m.parameters())
    bb_comp.enable_compiled_inference()
    pre_toks = mx.array([[10, 20]], dtype=mx.int32)
    pre_gate = mx.array([[[1.0, 0.0], [1.0, 0.7]]], dtype=mx.float32)
    ce = bb_eager.new_inference_cache()
    cc = bb_comp.new_inference_cache()
    bb_eager.prefill(pre_toks, ce, loop_gate=pre_gate, identity_path_gate=True)
    bb_comp.prefill(pre_toks, cc, loop_gate=pre_gate, identity_path_gate=True)
    for nxt_id in (30, 40, 50):
        step_tok = mx.array([[nxt_id]], dtype=mx.int32)
        ye = bb_eager.inference_step(step_tok, ce, identity_path_gate=True)
        yc = bb_comp.inference_step(step_tok, cc, identity_path_gate=True)
        mx.eval(ye, yc)
        assert float(mx.max(mx.abs(ye - yc)).item()) < 1e-4
    bb_comp.disable_compiled_inference()


def test_bitloom_default_is_three_stage_mod_loop() -> None:
    """BitLoom default preset & zero-arg builder use 3-stage H-Net + 4-loop MoD-Loop."""
    cfg3 = bitloom_config()
    assert cfg3.num_stages == 3
    assert cfg3.stage_dims == (256, 256, 512, 512)
    assert cfg3.encoder_layers == (3, 1, 1)
    assert cfg3.decoder_layers == (1, 1, 1)
    assert cfg3.target_ratios == (2.5, 2.5, 2.5)
    assert cfg3.capacity_factor == pytest.approx(1.2)
    assert cfg3.capacity_align == 8
    assert cfg3.router_calibrated is True
    assert cfg3.dechunk_offset_conditioning is True
    assert cfg3.byte_ngram_embeddings is True
    assert cfg3.core_engram is True
    assert cfg3.mtp_depth == 4
    assert cfg3.mtp_mode == "sequential"

    # Power-of-2 stage width scaling helper (<= 2:1 jumps, Hadamard ON everywhere).
    from hnet.mlx_main import bitloom_stage_dims

    assert bitloom_stage_dims(512, num_stages=3) == (256, 256, 512, 512)
    assert bitloom_stage_dims(1024, num_stages=3) == (512, 512, 1024, 1024)
    assert bitloom_stage_dims(2048, num_stages=3) == (1024, 1024, 2048, 2048)
    assert bitloom_stage_dims(4096, num_stages=3) == (1024, 2048, 2048, 4096)
    assert bitloom_stage_dims(4096, num_stages=2) == (1024, 2048, 4096)
    assert bitloom_stage_dims(4096, num_stages=1) == (2048, 4096)
    cfg_1024 = bitloom_config(d_main=1024)
    assert cfg_1024.stage_dims == (512, 512, 1024, 1024)
    assert cfg_1024.n_heads_main == 16
    assert cfg_1024.byte_ngram_vocab_size == 262139
    assert cfg_1024.core_engram_vocab_size == 131071
    assert cfg3.byte_ngram_vocab_size == 38543
    assert cfg3.core_engram_vocab_size == 24781
    assert cfg3.core_engram_head_dim == 32
    with pytest.raises(ValueError, match="power of 2"):
        bitloom_stage_dims(768)

    cfg2 = bitloom_config(num_stages=2)
    assert cfg2.num_stages == 2
    assert cfg2.stage_dims == (256, 512, 512)
    assert cfg2.target_ratios == (3.0, 3.0)
    assert cfg2.capacity_factor == pytest.approx(1.25)

    cfg1 = bitloom_config(num_stages=1)
    assert cfg1.num_stages == 1
    assert cfg1.stage_dims == (256, 512)
    assert cfg1.target_ratios == (4.5,)

    with pytest.raises(ValueError, match="num_stages must be one of"):
        bitloom_config(num_stages=4)

    # Zero-arg build_bitloom() creates the canonical 3-stage 4-loop MoD-Loop stack.
    model = build_bitloom()
    assert model.config.num_stages == 3
    inner = model.inner_main_network
    assert inner.main_config.num_loops == 4
    assert inner.mod_loop_capacity == pytest.approx(0.5)
    assert inner.hidden_loop_gate is True

    # Explicit overrides on default builder must be respected.
    dense_model = build_bitloom(mod_loop_capacity=None, hidden_loop_gate=False)
    assert dense_model.config.num_stages == 3
    assert dense_model.inner_main_network.mod_loop_capacity is None
    assert dense_model.inner_main_network.hidden_loop_gate is False


def test_three_stage_bitloom_compiled_train_and_reload(tmp_path) -> None:
    """3-stage BitLoom with MoD-Loop compiles, logs cumulative compression, and reloads."""
    cfg = bitloom_config(
        num_stages=3,
        stage_dims=(32, 40, 48, 64),
        encoder_layers=(1, 1, 1),
        decoder_layers=(1, 1, 1),
        target_ratios=(2.0, 2.0, 2.0),
        mamba_d_state=8,
        mamba_head_dim=16,
        mamba_chunk_size=16,
        n_layers_main=3,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
    )
    main_cfg = main_config_for(cfg, num_loops=3, path_window_size=64)
    mx.random.seed(311)
    model = build_bitloom(
        cfg,
        main_cfg,
        mod_loop_capacity=0.5,
        hidden_loop_gate=True,
    )
    mx.eval(model.parameters())

    raw = (b"def fibonacci(n):\n    return n if n < 2 else fibonacci(n-1) + fibonacci(n-2)\n" * 64)
    corpus_path = write_byte_corpus(tmp_path / "code.txt", raw)
    corpus = ByteCorpus([corpus_path], seq_len=128, offset=cfg.offset)
    trainer = MLXHNetTrainer(
        model,
        corpus,
        HNetTrainingConfig(
            steps=3,
            batch_size=2,
            compile_step=True,
            seed=7,
            log_every=10,
        ),
    )
    history = trainer.train(log_fn=lambda _: None)
    assert len(history) == 3
    for row in history:
        assert np.isfinite(row["loss"])
        assert np.isfinite(row["ce_loss"])
        # Cumulative 3-stage compression should exceed single-stage baseline (~2x).
        assert row["compression_ratio"] > 2.0

    ckpt = trainer.save(tmp_path / "ckpt_3s")
    reloaded = load_hnet_model(ckpt, dtype=mx.float32)
    assert reloaded.config.num_stages == 3
    assert reloaded.inner_main_network.mod_loop_capacity == pytest.approx(0.5)
    assert reloaded.inner_main_network.hidden_loop_gate is True

    probe = _tokens(1, 64, seed=13)
    y1 = model(probe, use_static_capacity=False).logits
    y2 = reloaded(probe, use_static_capacity=False).logits
    mx.eval(y1, y2)
    assert float(mx.max(mx.abs(y1 - y2)).item()) < 1e-4


def test_hnet_train_cli_defaults_bitnet_vs_transformer() -> None:
    """CLI defaults --main-backend bitnet to 3-stage + MoD-Loop while preserving transformer 1-stage."""
    parser = _build_cli_parser()

    args_bitnet = parser.parse_args(["--corpus", "dummy.txt", "--main-backend", "bitnet"])
    cfg_b, seq_b, opts_b = _resolve_cli_configs(args_bitnet)
    assert cfg_b.num_stages == 3
    assert cfg_b.target_ratios == (2.5, 2.5, 2.5)
    assert cfg_b.capacity_factor == pytest.approx(1.2)
    assert seq_b == 1024
    assert opts_b == {
        "bitnet_loops": 4,
        "mod_loop_capacity": 0.5,
        "loop_skip_threshold": 0.0,
        "hidden_loop_gate": True,
        "mod_ratio_loss_weight": 0.03,
        "loop_gate_coef": 0.0,
        "ffn_subln": True,
        "mud_max_row_rms": 0.5,
        "rfmoe_backend": "auto",
        "grad_accumulation_steps": 4,
    }

    args_2s = parser.parse_args([
        "--corpus",
        "dummy.txt",
        "--main-backend",
        "bitnet",
        "--bitloom-stages",
        "2",
        "--no-mod-loop",
        "--grad-accumulation-steps",
        "2",
    ])
    cfg_2, seq_2, opts_2 = _resolve_cli_configs(args_2s)
    assert cfg_2.num_stages == 2
    assert cfg_2.target_ratios == (3.0, 3.0)
    assert cfg_2.capacity_factor == pytest.approx(1.25)
    assert seq_2 == 1024
    assert opts_2 == {
        "bitnet_loops": 4,
        "mod_loop_capacity": None,
        "loop_skip_threshold": 0.0,
        "hidden_loop_gate": False,
        "mod_ratio_loss_weight": 0.03,
        "loop_gate_coef": 0.0,
        "ffn_subln": True,
        "mud_max_row_rms": 0.5,
        "rfmoe_backend": "auto",
        "grad_accumulation_steps": 2,
    }

    args_xfmr = parser.parse_args(["--corpus", "dummy.txt", "--main-backend", "transformer"])
    cfg_x, seq_x, opts_x = _resolve_cli_configs(args_xfmr)
    assert cfg_x.num_stages == 1
    assert cfg_x.target_ratios == (4.5,)
    assert cfg_x.capacity_factor == pytest.approx(1.5)
    assert seq_x == 512
    assert opts_x == {
        "bitnet_loops": 1,
        "mod_loop_capacity": None,
        "loop_skip_threshold": 0.0,
        "hidden_loop_gate": False,
        "mod_ratio_loss_weight": 0.03,
        "loop_gate_coef": 0.0,
        "ffn_subln": False,
        "mud_max_row_rms": None,
        "rfmoe_backend": "auto",
        "grad_accumulation_steps": 1,
    }

    with pytest.raises(ValueError, match="grad-accumulation-steps"):
        _resolve_cli_configs(
            parser.parse_args(["--corpus", "dummy.txt", "--main-backend", "bitnet", "--grad-accum", "0"])
        )


def test_calibrated_router_and_dechunk_offset_causality_and_streaming_parity(tmp_path) -> None:
    """Calibrated router + dechunk offset FiLM + MTP-3 on 3-stage preserve causality,
    exact compiled/speculative streaming parity, C-Lion routing, and checkpoint reload."""
    cfg = bitloom_config(
        num_stages=3,
        stage_dims=(32, 40, 48, 64),
        encoder_layers=(1, 1, 1),
        decoder_layers=(1, 1, 1),
        target_ratios=(2.0, 2.0, 2.0),
        mamba_d_state=8,
        mamba_head_dim=16,
        mamba_chunk_size=16,
        n_layers_main=3,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
        router_calibrated=True,
        dechunk_offset_conditioning=True,
        dechunk_max_offset=16,
        mtp_depth=3,
    )
    main_cfg = main_config_for(cfg, num_loops=2, path_window_size=64)
    mx.random.seed(401)
    model = build_bitloom(cfg, main_cfg, mod_loop_capacity=None, hidden_loop_gate=False)
    # Perturb router calibration & dechunk offset FiLM away from zero/identity
    # so every new path actively contributes to logits.
    node = model.backbone
    s_idx = 0
    while hasattr(node, "router"):
        node.router.logit_bias = mx.array([0.25 - 0.1 * s_idx], dtype=mx.float32)
        node.router.log_scale = mx.array([0.4 + 0.2 * s_idx], dtype=mx.float32)
        node.dechunker.offset_scale = mx.random.normal(node.dechunker.offset_scale.shape) * 0.15
        node.dechunker.offset_shift = mx.random.normal(node.dechunker.offset_shift.shape) * 0.15
        node = node.main_network
        s_idx += 1
    mx.eval(model.parameters())

    # 1. HNetCMUD must route router calibration & dechunk offset params to fallback C-Lion.
    for path, param in tree_flatten(model.trainable_parameters()):
        if any(
            path.endswith(suf)
            for suf in (".logit_bias", ".log_scale", ".offset_scale", ".offset_shift")
        ):
            assert HNetCMUD._is_mud_parameter(path, param) is False, f"{path} routed to MUD"

    # 2. Strict causality check across all 3 calibrated/offset stages.
    x = _tokens(1, 40, seed=21)
    x_mut = mx.concatenate([x[:, :20], mx.full((1, 20), 77, dtype=mx.int32)], axis=1)
    y1 = model(x, use_static_capacity=False).logits
    y2 = model(x_mut, use_static_capacity=False).logits
    mx.eval(y1, y2)
    assert float(mx.max(mx.abs(y1[:, :20] - y2[:, :20])).item()) < 1e-4

    # 3. Exact greedy streaming parity: naive == eager == compiled == compiled+MTP-3 speculative.
    prompt = _tokens(1, 14, seed=23)
    n_new = 12
    seq = prompt
    for _ in range(n_new):
        out = model(seq, use_static_capacity=False)
        nxt = mx.argmax(out.logits[:, -1:], axis=-1).astype(mx.int32)
        seq = mx.concatenate([seq, nxt], axis=1)
        mx.eval(seq)
    expected = seq[0].tolist()

    for compile_dec, spec in [(False, False), (True, False), (True, True)]:
        gen, stats = generate(
            model,
            prompt,
            max_new_bytes=n_new,
            eos_id=-1,
            compile_decode=compile_dec,
            speculative=spec,
        )
        mx.eval(gen)
        assert stats.bytes_generated == n_new
        assert gen[0].tolist() == expected, (
            f"parity mismatch for compile={compile_dec}, speculative={spec}"
        )

    # 4. Compiled training step with MTP-3 + checkpoint save/reload roundtrip.
    raw = (b"def solve(x):\n    return x * x + 2 * x + 1\n" * 64)
    corpus_path = write_byte_corpus(tmp_path / "mtp3.txt", raw)
    corpus = ByteCorpus([corpus_path], seq_len=128, offset=cfg.offset)
    trainer = MLXHNetTrainer(
        model,
        corpus,
        HNetTrainingConfig(
            steps=2,
            batch_size=2,
            compile_step=True,
            mtp_loss_coef=0.3,
            seed=9,
            log_every=10,
        ),
    )
    hist = trainer.train(log_fn=lambda _: None)
    assert all(np.isfinite(r["loss"]) for r in hist)
    ckpt = trainer.save(tmp_path / "ckpt_cal_off")
    reloaded = load_hnet_model(ckpt, dtype=mx.float32)
    assert reloaded.config.router_calibrated is True
    assert reloaded.config.dechunk_offset_conditioning is True
    assert reloaded.config.mtp_depth == 3
    p1 = model(prompt, use_static_capacity=False).logits
    p2 = reloaded(prompt, use_static_capacity=False).logits
    mx.eval(p1, p2)
    assert float(mx.max(mx.abs(p1 - p2)).item()) < 1e-4


def test_ffn_subln_per_tensor_scale_and_mud_max_row_rms(tmp_path) -> None:
    """Verify #1 (ffn_subln + fused M=1 decode parity), #2 (per_tensor_weight_scale),
    and #3 (MUD max_row_rms ceiling with cautious_weight_decay preserved)."""
    from mlx_optim import MUD

    # 1. MUD max_row_rms: leaves healthy rows untouched and caps runaway rows, while
    # keeping cautious_weight_decay=True enabled.
    opt = MUD(
        learning_rate=1e-2,
        weight_decay=0.05,
        cautious_weight_decay=True,
        max_row_rms=0.25,
    )
    w = mx.concatenate([mx.full((2, 64), 0.05), mx.full((2, 64), 2.0)], axis=0)
    g = -mx.ones_like(w) * 0.1  # pushes outward so cautious decay stays 0
    state: dict = {}
    opt.init_single(w, state)
    w_next = opt.apply_single(g, w, state)
    mx.eval(w_next)
    row_rms = mx.sqrt(mx.mean(w_next.astype(mx.float32) ** 2, axis=-1))
    mx.eval(row_rms)
    assert float(row_rms[0].item()) < 0.25  # healthy row untouched by cap
    assert float(mx.max(row_rms).item()) <= 0.25 + 1e-3  # runaway row capped cleanly

    # 2. ffn_subln=True: fused M=1 decode (_norm_mlp) matches dense _dense_mlp,
    # and 3-stage BitLoom streaming generate() matches naive reference.
    cfg = bitloom_config(
        num_stages=3,
        stage_dims=(32, 40, 48, 64),
        encoder_layers=(1, 1, 1),
        decoder_layers=(1, 1, 1),
        target_ratios=(2.0, 2.0, 2.0),
        mamba_d_state=8,
        mamba_head_dim=16,
        mamba_chunk_size=16,
        n_layers_main=3,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
    )
    main_cfg = main_config_for(cfg, num_loops=2, path_window_size=64, ffn_subln=True)
    mx.random.seed(501)
    model = build_bitloom(cfg, main_cfg, mod_loop_capacity=None, hidden_loop_gate=False)
    for blk in model.inner_main_network.backbone.blocks:
        if blk.ffn_subln is not None:
            blk.ffn_subln.weight = mx.random.uniform(0.7, 1.3, shape=blk.ffn_subln.weight.shape)
    mx.eval(model.parameters())

    # Direct fused M=1 decode parity check on block 0 when packed!
    blk0 = model.inner_main_network.backbone.blocks[0]
    x_m1 = mx.random.normal((1, 1, 64))
    y_dense = blk0._mlp(blk0._mlp_norm(x_m1, None), False)
    blk0.eval()
    for lin in (blk0.up, blk0.mid, blk0.down):
        lin.pin_inference_weight(mx.float32, prefer_packed=True)
    y_fused = blk0._norm_mlp(x_m1, None, False)
    mx.eval(y_dense, y_fused)
    assert float(mx.max(mx.abs(y_dense - y_fused)).item()) < 1e-3
    for lin in (blk0.up, blk0.mid, blk0.down):
        lin.clear_pinned_inference_weight()
    blk0.train()

    prompt = _tokens(1, 14, seed=31)
    gen, stats = generate(model, prompt, max_new_bytes=8, eos_id=-1, compile_decode=True)
    seq = prompt
    for _ in range(8):
        nxt = mx.argmax(model(seq, use_static_capacity=False).logits[:, -1:], axis=-1).astype(mx.int32)
        seq = mx.concatenate([seq, nxt], axis=1)
        mx.eval(seq)
    mx.eval(gen)
    assert stats.bytes_generated == 8
    assert gen[0].tolist() == seq[0].tolist()

    # 3. per_tensor_weight_scale=True: global shared scale + streaming parity + reload.
    cfg_pt = bitloom_config(
        num_stages=3,
        stage_dims=(32, 40, 48, 64),
        encoder_layers=(1, 1, 1),
        decoder_layers=(1, 1, 1),
        target_ratios=(2.0, 2.0, 2.0),
        mamba_d_state=8,
        mamba_head_dim=16,
        mamba_chunk_size=16,
        n_layers_main=3,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
        per_tensor_weight_scale=True,
    )
    main_cfg_pt = main_config_for(
        cfg_pt, num_loops=2, path_window_size=64, ffn_subln=True, per_tensor_weight_scale=True
    )
    mx.random.seed(502)
    m_pt = build_bitloom(cfg_pt, main_cfg_pt, mod_loop_capacity=None, hidden_loop_gate=False)
    mx.eval(m_pt.parameters())
    w_eff = m_pt.inner_main_network.backbone.blocks[0].up.effective_weight(mx.float32)
    nz_vals = mx.abs(w_eff)
    mx.eval(nz_vals)
    # All non-zero quantized entries must share ONE exact scalar magnitude.
    nz_np = np.asarray(nz_vals)
    nz_pos = nz_np[nz_np > 1e-6]
    assert np.allclose(nz_pos, nz_pos[0], atol=1e-5)

    gen_pt, _ = generate(m_pt, prompt, max_new_bytes=6, eos_id=-1, compile_decode=True)
    seq_pt = prompt
    for _ in range(6):
        nxt = mx.argmax(m_pt(seq_pt, use_static_capacity=False).logits[:, -1:], axis=-1).astype(mx.int32)
        seq_pt = mx.concatenate([seq_pt, nxt], axis=1)
        mx.eval(seq_pt)
    mx.eval(gen_pt)
    assert gen_pt[0].tolist() == seq_pt[0].tolist()

    raw = (b"alpha beta gamma delta epsilon zeta eta theta\n" * 64)
    cpath = write_byte_corpus(tmp_path / "pt.txt", raw)
    tr = MLXHNetTrainer(
        m_pt,
        ByteCorpus([cpath], seq_len=128, offset=cfg_pt.offset),
        HNetTrainingConfig(steps=2, batch_size=2, mud_max_row_rms=0.25, compile_step=True, seed=5),
    )
    hist = tr.train(log_fn=lambda _: None)
    assert all(np.isfinite(r["loss"]) for r in hist)
    ckpt = tr.save(tmp_path / "ckpt_pt")
    reloaded = load_hnet_model(ckpt, dtype=mx.float32)
    assert reloaded.inner_main_network.main_config.ffn_subln is True
    assert reloaded.inner_main_network.main_config.per_tensor_weight_scale is True
    assert reloaded.config.per_tensor_weight_scale is True


def test_bitloom_rfmoe_compiled_aux_losses_checkpoint_and_streaming(tmp_path) -> None:
    """Compiled 3-stage MoD-Loop BitLoom + Metal RFMoE: aux losses, adaptive density
    controller, flat->skew curriculum, checkpoint roundtrip, and streaming parity."""
    cfg = bitloom_config(
        num_stages=3,
        stage_dims=(32, 40, 48, 64),
        encoder_layers=(1, 1, 1),
        decoder_layers=(1, 1, 1),
        target_ratios=(2.0, 2.0, 2.0),
        capacity_factor=1.5,
        capacity_align=8,
        mamba_d_state=8,
        mamba_head_dim=16,
        mamba_chunk_size=16,
        n_layers_main=3,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
    )
    main_cfg = main_config_for(
        cfg,
        num_loops=3,
        path_window_size=64,
        use_rfmoe=True,
        rfmoe_num_experts=4,
        rfmoe_expert_dim=32,
        rfmoe_rank=16,
        rfmoe_theta=0.01,
        rfmoe_backend="metal",
    )
    mx.random.seed(607)
    model = build_bitloom(
        cfg,
        main_cfg,
        mod_loop_capacity=0.5,
        mod_loop_threshold=0.5,
        hidden_loop_gate=True,
    )
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())

    raw = b"def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n" * 64
    cpath = write_byte_corpus(tmp_path / "rfmoe.txt", raw)
    corpus = ByteCorpus([cpath], seq_len=128, offset=cfg.offset)
    tcfg = HNetTrainingConfig(
        steps=6,
        batch_size=2,
        learning_rate=2e-3,
        fallback_learning_rate=5e-4,
        warmup_steps=1,
        mud_max_row_rms=0.5,
        rfmoe_density_target=0.25,
        rfmoe_density_eta=0.1,
        rfmoe_density_lambda_init=1e-3,
        rfmoe_bias_controller=False,
        rfmoe_locality_coef=0.05,
        rfmoe_diversity_coef=0.05,
        rfmoe_zipf_s=1.0,
        rfmoe_uniform_alpha=0.1,
        rfmoe_curriculum_ratio=0.5,
        compile_step=True,
        log_every=100,
        seed=7,
    )
    trainer = MLXHNetTrainer(model, corpus, tcfg)
    assert trainer._use_rfmoe is True

    # Flat -> skew curriculum check
    s0, a0 = trainer.rfmoe_schedule_at(0)
    s_mid, a_mid = trainer.rfmoe_schedule_at(3)
    s_end, a_end = trainer.rfmoe_schedule_at(5)
    assert s0 == pytest.approx(0.0) and a0 == pytest.approx(1.0)
    assert s_mid == pytest.approx(1.0) and a_mid == pytest.approx(0.1)
    assert s_end == pytest.approx(1.0) and a_end == pytest.approx(0.1)

    logs: list[str] = []
    hist = trainer.train(log_fn=logs.append)
    assert len(hist) == 6
    for row in hist:
        assert np.isfinite(row["loss"])
        assert np.isfinite(row["ce_loss"])
        assert 0.0 <= row["rfmoe_density"] <= 1.0
        assert np.isfinite(row["rfmoe_locality"]) and row["rfmoe_locality"] >= -1e-5
        assert np.isfinite(row["rfmoe_diversity"]) and row["rfmoe_diversity"] >= -1e-5
        assert row["rfmoe_lambda"] > 0.0
    assert any("rf_d=" in line and "lam=" in line for line in logs)

    # Adaptive controller must move lambda in the expected direction on step 0
    if hist[0]["rfmoe_density"] > tcfg.rfmoe_density_target:
        assert hist[0]["rfmoe_lambda"] > tcfg.rfmoe_density_lambda_init
    elif hist[0]["rfmoe_density"] < tcfg.rfmoe_density_target:
        assert hist[0]["rfmoe_lambda"] < tcfg.rfmoe_density_lambda_init

    # usage_ema updated away from uniform init
    ema0 = model.inner_main_network.backbone.blocks[0].moe.usage_ema
    mx.eval(ema0)
    assert float(mx.max(mx.abs(ema0.astype(mx.float32) - 0.25)).item()) > 1e-5

    # Checkpoint save must strip transient RFMoE buffers while preserving usage_ema
    ckpt_dir = trainer.save(tmp_path / "rfmoe_ckpt")
    saved_keys = set(mx.load(str(ckpt_dir / "model.safetensors")).keys())
    assert not any(
        k.endswith((".last_gate", ".last_gate_mask", ".last_usage", ".last_fire_rate", ".last_density", ".last_score_mean"))
        for k in saved_keys
    )
    assert any(k.endswith(".usage_ema") for k in saved_keys)

    reloaded = load_hnet_model(ckpt_dir, dtype=mx.float32)
    assert reloaded.inner_main_network.main_config.use_rfmoe is True
    assert reloaded.inner_main_network.main_config.rfmoe_num_experts == 4
    model.set_dtype(mx.float32)
    mx.eval(model.parameters(), reloaded.parameters())

    probe = _tokens(1, 24, seed=19)
    model.eval()
    reloaded.eval()
    out_orig = model(probe, use_static_capacity=False).logits
    out_load = reloaded(probe, use_static_capacity=False).logits
    mx.eval(out_orig, out_load)
    assert float(mx.max(mx.abs(out_orig - out_load)).item()) < 1e-4

    # Streaming generate() must match naive full-prefix decode bit-for-bit
    prompt = _tokens(1, 14, seed=43)
    streamed, stats = generate(reloaded, prompt, max_new_bytes=8, eos_id=-1, compile_decode=True)
    seq = prompt
    for _ in range(8):
        nxt = mx.argmax(reloaded(seq, use_static_capacity=False).logits[:, -1:], axis=-1).astype(mx.int32)
        seq = mx.concatenate([seq, nxt], axis=1)
        mx.eval(seq)
    mx.eval(streamed)
    assert stats.bytes_generated == 8
    assert streamed[0].tolist() == seq[0].tolist()


def test_bitloom_rfmoe_cli_flag_resolution() -> None:
    """CLI resolves RFMoE backend to metal when compiled and passes through all knobs."""
    from hnet.mlx_train import _build_cli_parser, _resolve_cli_configs

    parser = _build_cli_parser()
    args_compiled = parser.parse_args(
        [
            "--corpus", "dummy.bin",
            "--main-backend", "bitnet",
            "--bitnet-rfmoe",
            "--rfmoe-num-experts", "6",
            "--rfmoe-expert-dim", "128",
            "--rfmoe-rank", "24",
            "--rfmoe-theta", "0.02",
            "--rfmoe-density-target", "0.3",
            "--rfmoe-density-eta", "0.02",
            "--rfmoe-locality-coef", "0.05",
            "--rfmoe-diversity-coef", "0.02",
            "--rfmoe-curriculum-ratio", "0.4",
        ]
    )
    _, _, opts_c = _resolve_cli_configs(args_compiled)
    assert opts_c["rfmoe_backend"] == "metal"
    assert args_compiled.rfmoe_num_experts == 6
    assert args_compiled.rfmoe_expert_dim == 128
    assert args_compiled.rfmoe_rank == 24
    assert args_compiled.rfmoe_theta == pytest.approx(0.02)
    assert args_compiled.rfmoe_density_target == pytest.approx(0.3)
    assert args_compiled.rfmoe_locality_coef == pytest.approx(0.05)
    assert args_compiled.rfmoe_diversity_coef == pytest.approx(0.02)
    assert args_compiled.rfmoe_curriculum_ratio == pytest.approx(0.4)

    args_eager = parser.parse_args(
        ["--corpus", "dummy.bin", "--main-backend", "bitnet", "--bitnet-rfmoe", "--no-compile"]
    )
    _, _, opts_e = _resolve_cli_configs(args_eager)
    assert opts_e["rfmoe_backend"] == "auto"


def test_bitloom_rfmoe_bias_controller_revives_dead_experts_and_mod_stats(tmp_path) -> None:
    """Option A: aux-loss-free bias controller revives dead experts, unit-RMS scoring
    is invariant to mlp_norm scaling, and MoD-Loop preserves multi-loop stats."""
    from mlx_model import MLXBitNet

    # 1. Staircase target rates: strictly monotone, exact mean == density_target, live cold tail
    rates = MLXBitNet._rfmoe_staircase_target_rates(8, 0.25, use_zipf=True, s=1.0, alpha=0.1)
    assert rates.shape == (8,)
    assert float(np.mean(rates)) == pytest.approx(0.25, abs=1e-5)
    assert all(rates[i] >= rates[i + 1] for i in range(7))
    assert float(rates[-1]) > 0.05

    # High skew still water-fills cleanly to exact density_target without exceeding max_rate
    rates_skew = MLXBitNet._rfmoe_staircase_target_rates(8, 0.4, use_zipf=True, s=3.0, alpha=0.05, max_rate=0.95)
    assert float(np.mean(rates_skew)) == pytest.approx(0.4, abs=1e-5)
    assert float(np.max(rates_skew)) <= 0.95 + 1e-6

    cfg = bitloom_config(
        num_stages=3,
        stage_dims=(32, 40, 48, 64),
        encoder_layers=(1, 1, 1),
        decoder_layers=(1, 1, 1),
        target_ratios=(2.0, 2.0, 2.0),
        capacity_factor=1.5,
        capacity_align=8,
        mamba_d_state=8,
        mamba_head_dim=16,
        mamba_chunk_size=16,
        n_layers_main=3,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
    )
    main_cfg = main_config_for(
        cfg,
        num_loops=3,
        path_window_size=64,
        use_rfmoe=True,
        rfmoe_num_experts=4,
        rfmoe_expert_dim=32,
        rfmoe_rank=16,
        rfmoe_theta=0.01,
        rfmoe_backend="metal",
    )
    assert main_cfg.rfmoe_norm_scores is True

    mx.random.seed(709)
    model = build_bitloom(
        cfg,
        main_cfg,
        mod_loop_capacity=0.5,
        mod_loop_threshold=0.5,
        hidden_loop_gate=True,
    )
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())

    # 2. rfmoe_norm_scores makes routing scores invariant to input scale (up to FP8 E4M3 rounding)
    moe0 = model.inner_main_network.backbone.blocks[0].moe
    x_probe = mx.random.normal((16, 64))
    _, g_a, s_a = moe0._scores_with_raw(x_probe)
    _, g_b, s_b = moe0._scores_with_raw(x_probe * 0.05)
    mx.eval(g_a, g_b, s_a, s_b)
    assert float(mx.max(mx.abs(s_a - s_b)).item()) < 0.05

    # 3. Deliberately kill EVERY expert (bias = 8.0 -> 100% dead ReLU, d = 0.0) and verify
    #    the symmetric bias controller revives them cleanly under compiled MoD-Loop training!
    for blk in model.inner_main_network.backbone.blocks:
        if blk.moe is not None:
            blk.moe.set_all_biases(np.full((blk.moe.num_experts,), 8.0, dtype=np.float32))
    mx.eval(model.parameters())

    raw = b"def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n" * 64
    cpath = write_byte_corpus(tmp_path / "rfmoe_revive.txt", raw)
    corpus = ByteCorpus([cpath], seq_len=128, offset=cfg.offset)
    trainer = MLXHNetTrainer(
        model,
        corpus,
        HNetTrainingConfig(
            steps=35,
            batch_size=2,
            learning_rate=2e-3,
            fallback_learning_rate=5e-4,
            warmup_steps=2,
            mud_max_row_rms=0.5,
            rfmoe_density_target=0.25,
            rfmoe_bias_controller=True,
            rfmoe_bias_lr=0.5,
            rfmoe_use_zipf_bias=True,
            rfmoe_zipf_s=1.0,
            rfmoe_uniform_alpha=0.1,
            rfmoe_curriculum_ratio=0.3,
            rfmoe_diversity_coef=0.01,
            compile_step=True,
            log_every=100,
            seed=11,
        ),
    )
    # Biases must be frozen out of trainable_parameters so C-Lion never fights the controller
    trainable_keys = {k for k, _ in tree_flatten(model.trainable_parameters())}
    assert not any(k.endswith(".bias") and ".moe." in k for k in trainable_keys)

    hist = trainer.train(log_fn=lambda *_: None)
    assert all(np.isfinite(r["loss"]) for r in hist)
    assert hist[0]["rfmoe_density"] == pytest.approx(0.0, abs=1e-6)
    assert hist[-1]["rfmoe_density"] > 0.05, f"dead experts failed to revive: {hist[-1]['rfmoe_density']}"

    # 4. MoD-Loop recurrent block (L1) must keep Loop-0 full-sequence shape (not overwritten by loop 2)
    blks = model.inner_main_network.backbone.blocks
    assert blks[1].moe.last_gate.shape == blks[0].moe.last_gate.shape
    assert float(blks[1].moe.last_density.item()) > 0.0

    # 5. Checkpoint save/load preserves updated biases and usage_ema cleanly
    ckpt = trainer.save(tmp_path / "rfmoe_opt_a_ckpt")
    reloaded = load_hnet_model(ckpt, dtype=mx.float32)
    assert reloaded.inner_main_network.main_config.rfmoe_norm_scores is True
    b_orig = blks[0].moe.get_expert_bias(0)
    b_load = reloaded.inner_main_network.backbone.blocks[0].moe.get_expert_bias(0)
    assert b_orig < 8.0
    assert b_load == pytest.approx(b_orig, abs=1e-5)


def test_rfmoe_review_fixes_fp32_bias_accum_cache_and_validation(tmp_path) -> None:
    """Verify P1/P2 review fixes: FP32 bias/EMA under BF16, decode cache invalidation,
    grad_accumulation_steps>1 single EMA step, safe freeze/unfreeze, and validation."""
    from hnet.mlx_train import _build_cli_parser, _resolve_cli_configs
    from mlx_model import MLXBitNet

    # P2: Staircase validation & extreme-skew budget preservation
    with pytest.raises(ValueError, match="alpha"):
        MLXBitNet._rfmoe_staircase_target_rates(8, 0.25, use_zipf=True, s=1.0, alpha=-0.1)
    with pytest.raises(ValueError, match="Zipf exponent"):
        MLXBitNet._rfmoe_staircase_target_rates(8, 0.25, use_zipf=True, s=-1.0, alpha=0.1)
    extreme = MLXBitNet._rfmoe_staircase_target_rates(4, 0.5, use_zipf=True, s=100.0, alpha=0.0, max_rate=0.95)
    assert float(np.mean(extreme)) == pytest.approx(0.5, abs=1e-5)

    # P2: CLI rejects --bitnet-rfmoe with --main-backend transformer
    parser = _build_cli_parser()
    with pytest.raises(ValueError, match="--main-backend bitnet"):
        _resolve_cli_configs(parser.parse_args(["--corpus", "dummy.bin", "--bitnet-rfmoe"]))

    cfg = bitloom_config(
        num_stages=3,
        stage_dims=(32, 40, 48, 64),
        encoder_layers=(1, 1, 1),
        decoder_layers=(1, 1, 1),
        target_ratios=(2.0, 2.0, 2.0),
        capacity_factor=1.5,
        capacity_align=8,
        mamba_d_state=8,
        mamba_head_dim=16,
        mamba_chunk_size=16,
        n_layers_main=3,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
    )
    raw = b"alpha beta gamma delta epsilon zeta eta theta iota kappa\n" * 64
    cpath = write_byte_corpus(tmp_path / "rfmoe_fix.txt", raw)
    corpus = ByteCorpus([cpath], seq_len=128, offset=cfg.offset)

    # P1 #5: Failed backend validation must not leave biases frozen
    bad_model = build_bitloom(
        cfg,
        main_config_for(
            cfg, num_loops=2, path_window_size=64, use_rfmoe=True,
            rfmoe_num_experts=4, rfmoe_expert_dim=32, rfmoe_rank=16, rfmoe_backend="host",
        ),
    )
    with pytest.raises(ValueError, match="rfmoe_backend='metal'"):
        MLXHNetTrainer(bad_model, corpus, HNetTrainingConfig(steps=1, batch_size=2, compile_step=True))
    assert any(k.endswith(".bias") and ".moe." in k for k, _ in tree_flatten(bad_model.trainable_parameters()))

    # P1 #1, #4, #5: BF16 model keeps FP32 bias & usage_ema across training, save, load, and accum=2
    main_cfg = main_config_for(
        cfg, num_loops=2, path_window_size=64, use_rfmoe=True,
        rfmoe_num_experts=4, rfmoe_expert_dim=32, rfmoe_rank=16, rfmoe_backend="metal",
    )
    mx.random.seed(811)
    model = build_bitloom(cfg, main_cfg, mod_loop_capacity=0.5, hidden_loop_gate=True)
    model.set_dtype(mx.bfloat16)
    model.inner_main_network.backbone.ensure_rfmoe_fp32_state()
    mx.eval(model.parameters())

    tr_ctrl = MLXHNetTrainer(
        model,
        corpus,
        HNetTrainingConfig(
            steps=3,
            batch_size=2,
            grad_accumulation_steps=2,
            rfmoe_bias_controller=True,
            rfmoe_bias_lr=0.002,  # tiny step (< BF16 ULP around 2.0) must not round to 0
            rfmoe_use_zipf_bias=True,
            compile_step=True,
            seed=3,
        ),
    )
    moe0 = model.inner_main_network.backbone.blocks[0].moe
    assert moe0.usage_ema.dtype == mx.float32
    assert moe0.bank.bias.dtype == mx.float32

    # Set bias = 2.0 (BF16 ULP = 0.0156) and confirm tiny step still changes FP32 bias
    moe0.set_all_biases(np.full((moe0.num_experts,), 2.0, dtype=np.float32))
    ema_before = np.asarray(moe0.usage_ema).copy()
    tr_ctrl.step(0)
    b_after = moe0.get_expert_bias(0)
    assert moe0.bank.bias.dtype == mx.float32
    assert abs(b_after - 2.0) > 1e-5 and abs(b_after - 2.0) < 0.01
    # With accum=2, usage_ema must advance by at most 0.01 (one EMA tick, not two!)
    ema_after = np.asarray(moe0.usage_ema)
    assert float(np.max(np.abs(ema_after - ema_before))) <= 0.01 + 1e-5

    # Reload into BF16 must still preserve FP32 bias and usage_ema
    ckpt = tr_ctrl.save(tmp_path / "bf16_rfmoe_ckpt")
    reloaded = load_hnet_model(ckpt, dtype=mx.bfloat16)
    r_moe0 = reloaded.inner_main_network.backbone.blocks[0].moe
    assert r_moe0.usage_ema.dtype == mx.float32
    assert r_moe0.bank.bias.dtype == mx.float32
    assert r_moe0.get_expert_bias(0) == pytest.approx(b_after, abs=1e-6)

    # P1 #5: Reusing the same model with rfmoe_bias_controller=False cleanly unfreezes bias
    MLXHNetTrainer(model, corpus, HNetTrainingConfig(steps=1, batch_size=2, rfmoe_bias_controller=False, compile_step=True))
    assert any(k.endswith(".bias") and ".moe." in k for k, _ in tree_flatten(model.trainable_parameters()))

    # P1 #2: Pinned RFMoE decode cache invalidates cleanly when theta changes
    reloaded.eval()
    reloaded.pin_inference_weights(prefer_packed=True)
    bb = reloaded.inner_main_network.backbone
    cache = bb.new_inference_cache(batch_size=1)
    x1 = mx.random.normal((1, 1, 64)).astype(mx.bfloat16)
    with bb._inference_weight_context(cache):
        r_moe0.theta = 0.0
        y_open, _, d_open, _ = r_moe0.forward_arrays(x1)
        r_moe0.theta = 1e6
        y_closed, _, d_closed, _ = r_moe0.forward_arrays(x1)
        mx.eval(y_open, y_closed, d_open, d_closed)
    assert float(d_closed.item()) == 0.0
    assert float(mx.max(mx.abs(y_closed)).item()) == 0.0
    reloaded.clear_pinned_inference_weights()


@pytest.mark.parametrize(
    "byte_ngrams,core_engram",
    [(True, False), (False, True), (True, True)],
)
def test_bitloom_engram_causality_streaming_parity_and_compiled_train(
    tmp_path, byte_ngrams: bool, core_engram: bool
) -> None:
    """Verify #1 (Stage-0 Byte N-Grams), #2 (Core L0 Pooled Engram), and #1+#2:
    strict causality, compiled streaming generate() parity, and RFMoE compiled training."""
    from hnet.mlx_train import HNetCMUD

    cfg = bitloom_config(
        num_stages=3,
        stage_dims=(32, 40, 48, 64),
        encoder_layers=(1, 1, 1),
        decoder_layers=(1, 1, 1),
        target_ratios=(2.0, 2.0, 2.0),
        capacity_factor=1.5,
        capacity_align=8,
        mamba_d_state=8,
        mamba_head_dim=16,
        mamba_chunk_size=16,
        n_layers_main=3,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
        byte_ngram_embeddings=byte_ngrams,
        byte_ngram_vocab_size=256,
        byte_ngram_dim=16,
        core_engram=core_engram,
        core_engram_vocab_size=256,
        core_engram_head_dim=8,
        core_engram_kernel_size=4,
    )
    main_cfg = main_config_for(
        cfg,
        num_loops=2,
        path_window_size=64,
        use_rfmoe=True,
        rfmoe_num_experts=4,
        rfmoe_expert_dim=32,
        rfmoe_rank=16,
        rfmoe_backend="metal",
    )
    mx.random.seed(907)
    model = build_bitloom(cfg, main_cfg, mod_loop_capacity=0.5, hidden_loop_gate=True)
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())

    # 1. Strict causality: mutating suffix [16:] cannot change logits[:, :16]
    seq_a = _tokens(1, 28, seed=11)
    seq_b = mx.concatenate([seq_a[:, :16], _tokens(1, 12, seed=99)], axis=1)
    model.eval()
    la = model(seq_a, use_static_capacity=False).logits[:, :16]
    lb = model(seq_b, use_static_capacity=False).logits[:, :16]
    mx.eval(la, lb)
    assert float(mx.max(mx.abs(la - lb)).item()) < 1e-5

    # 2. Compiled streaming prefill + step must match naive full-prefix decode bit-for-bit
    prompt = _tokens(1, 14, seed=53)
    streamed, stats = generate(model, prompt, max_new_bytes=10, eos_id=-1, compile_decode=True)
    seq = prompt
    for _ in range(10):
        nxt = mx.argmax(model(seq, use_static_capacity=False).logits[:, -1:], axis=-1).astype(mx.int32)
        seq = mx.concatenate([seq, nxt], axis=1)
        mx.eval(seq)
    mx.eval(streamed)
    assert stats.bytes_generated == 10
    assert streamed[0].tolist() == seq[0].tolist()

    # 3. Compiled training + HNetCMUD routing + checkpoint roundtrip
    model.train()
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    raw = b"def merge_sort(xs):\n    return xs if len(xs) <= 1 else xs\n" * 64
    cpath = write_byte_corpus(tmp_path / f"eng_{int(byte_ngrams)}_{int(core_engram)}.txt", raw)
    corpus = ByteCorpus([cpath], seq_len=128, offset=cfg.offset)
    trainer = MLXHNetTrainer(
        model,
        corpus,
        HNetTrainingConfig(
            steps=4,
            batch_size=2,
            mud_max_row_rms=0.5,
            rfmoe_bias_controller=True,
            rfmoe_use_zipf_bias=True,
            compile_step=True,
            seed=17,
        ),
    )
    for k, p in tree_flatten(model.trainable_parameters()):
        if k.endswith(("byte_ngrams.embedding.weight", "core_engram.embedding.weight")):
            assert HNetCMUD._is_embedding_parameter(k, p)
        if k.endswith(".short_conv_weight"):
            assert not HNetCMUD._is_mud_parameter(k, p)

    hist = trainer.train(log_fn=lambda *_: None)
    assert all(np.isfinite(r["loss"]) for r in hist)
    ckpt = trainer.save(tmp_path / f"ckpt_{int(byte_ngrams)}_{int(core_engram)}")
    reloaded = load_hnet_model(ckpt, dtype=mx.float32)
    model.set_dtype(mx.float32)
    mx.eval(model.parameters(), reloaded.parameters())
    model.eval()
    reloaded.eval()
    out_a = model(prompt, use_static_capacity=False).logits
    out_b = reloaded(prompt, use_static_capacity=False).logits
    mx.eval(out_a, out_b)
    assert float(mx.max(mx.abs(out_a - out_b)).item()) < 1e-4


@pytest.mark.parametrize("num_stages", [1, 2, 3])
@pytest.mark.parametrize("compiled_decode", [False, True])
def test_engram_multistage_short_prompt_extend_and_rollback_parity(
    num_stages: int, compiled_decode: bool
) -> None:
    """P2 #6 + P2 #3: 1/2/3-stage BF16 short-prompt (< max_size) compiled & eager
    extend_with_hidden must match sequential step_with_hidden on logits and Engram caches."""
    from hnet.mlx_model import _clone_main_cache

    dims = (32, 64) if num_stages == 1 else ((32, 48, 64) if num_stages == 2 else (32, 40, 48, 64))
    layers = (1,) * num_stages
    ratios = (2.0,) * num_stages
    cfg = bitloom_config(
        num_stages=num_stages,
        stage_dims=dims,
        encoder_layers=layers,
        decoder_layers=layers,
        target_ratios=ratios,
        capacity_factor=1.5,
        capacity_align=8,
        mamba_d_state=8,
        mamba_head_dim=16,
        mamba_chunk_size=16,
        n_layers_main=2,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
        mtp_depth=3,
        byte_ngram_embeddings=True,
        byte_ngram_sizes=(3, 4, 5),
        byte_ngram_vocab_size=128,
        byte_ngram_dim=16,
        core_engram=True,
        core_engram_sizes=(3, 4),
        core_engram_vocab_size=128,
        core_engram_head_dim=8,
        core_engram_kernel_size=3,
    )
    main_cfg = main_config_for(cfg, num_loops=1, path_window_size=64)
    mx.random.seed(931 + num_stages)
    model = build_bitloom(cfg, main_cfg, mod_loop_capacity=None, hidden_loop_gate=False)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    model.eval()
    if compiled_decode:
        model.pin_inference_weights(prefer_packed=False)
        model.enable_compiled_decode()

    try:
        # Short prompt (len=2 < max_size=5) leaves leading -1 sentinels in byte_history
        prompt = _tokens(1, 2, seed=71)
        cand = _tokens(1, 5, seed=72)
        _, _, cache0 = model.prefill_with_hidden(prompt)
        cloned = _clone_main_cache(cache0)
        assert cloned.byte_history is not None and mx.array_equal(cloned.byte_history, cache0.byte_history).item()
        assert cloned.core_engram_cnt == cache0.core_engram_cnt

        ext_logits, _, ext_snaps = model.extend_with_hidden(cand, cache0)
        seq_cache = cache0
        for t in range(cand.shape[1]):
            step_logits, _, seq_cache = model.step_with_hidden(cand[:, t : t + 1], seq_cache)
            mx.eval(ext_logits[:, t : t + 1], step_logits)
            diff = float(mx.max(mx.abs(ext_logits[:, t : t + 1].astype(mx.float32) - step_logits.astype(mx.float32))).item())
            assert diff < 2e-2, f"stage={num_stages} t={t} compiled={compiled_decode} logit diff={diff}"
            assert mx.array_equal(ext_snaps[t].byte_history, seq_cache.byte_history).item()
            assert ext_snaps[t].core_engram_cnt == seq_cache.core_engram_cnt
            assert float(mx.max(mx.abs(ext_snaps[t].core_engram_sum - seq_cache.core_engram_sum)).item()) < 1e-4
            assert float(mx.max(mx.abs(ext_snaps[t].core_engram_conv.astype(mx.float32) - seq_cache.core_engram_conv.astype(mx.float32))).item()) < 2e-2
    finally:
        if compiled_decode:
            model.disable_compiled_decode()
            model.clear_pinned_inference_weights()


def test_engram_review_fixes_masking_validation_cache_invalidation_and_defaults(tmp_path) -> None:
    """Verify P1/P2 Engram review fixes: masked byte sentinel, config validation,
    compiled decode invalidation, legacy checkpoint compat, shape check, and BitLoom default."""
    import json
    from hnet.mlx_layers import MLXCoreByteEngram, _rolling_byte_ngram_hashes
    from hnet.mlx_train import _build_cli_parser, _resolve_cli_configs

    # P1 #3 & P2 #4: bitloom_config enables #1 + #2 by default; generic TernaryHNetConfig keeps False; CLI can opt out
    assert bitloom_config().byte_ngram_embeddings is True
    assert bitloom_config().core_engram is True
    assert TernaryHNetConfig().byte_ngram_embeddings is False
    assert TernaryHNetConfig().core_engram is False
    parser = _build_cli_parser()
    cfg_on, _, _ = _resolve_cli_configs(parser.parse_args(["--corpus", "dummy.bin", "--main-backend", "bitnet"]))
    cfg_off, _, _ = _resolve_cli_configs(
        parser.parse_args(
            [
                "--corpus",
                "dummy.bin",
                "--main-backend",
                "bitnet",
                "--no-byte-ngram-embeddings",
                "--no-core-engram",
            ]
        )
    )
    assert cfg_on.byte_ngram_embeddings is True
    assert cfg_on.core_engram is True
    assert cfg_off.byte_ngram_embeddings is False
    assert cfg_off.core_engram is False

    # P2 #1: Reject duplicate sizes and nonpositive byte_ngram_dim
    with pytest.raises(ValueError, match="duplicates"):
        bitloom_config(byte_ngram_embeddings=True, byte_ngram_sizes=(3, 3, 4))
    with pytest.raises(ValueError, match="duplicates"):
        bitloom_config(core_engram=True, core_engram_sizes=(4, 4))
    with pytest.raises(ValueError, match="byte_ngram_dim"):
        bitloom_config(byte_ngram_embeddings=True, byte_ngram_dim=0)

    # P1 #1: Masked internal byte must NOT allow crossing n-grams to hash fake byte 0
    ids = mx.array([[10, 20, 30, 40, 50]], dtype=mx.int32)
    mask = mx.array([[True, False, True, True, True]], dtype=mx.bool_)
    _, valid = _rolling_byte_ngram_hashes(ids, (2, 3), 64, (31, 37, 41), attention_mask=mask)
    mx.eval(valid)
    # Position 2 (immediately after masked pos 1) cannot have a valid 2-gram or 3-gram; pos 3 cannot have valid 3-gram!
    assert bool(valid[0, 0, 2].item()) is False
    assert bool(valid[1, 0, 2].item()) is False
    assert bool(valid[1, 0, 3].item()) is False
    assert bool(valid[0, 0, 3].item()) is True
    assert bool(valid[1, 0, 4].item()) is True

    # P2 #2: Core pooling denominator uses valid-byte counts under internal padding
    mem = mx.array([[[1.0, 2.0], [0.0, 0.0], [3.0, 4.0]]], dtype=mx.float32)
    cum_mem = mx.cumsum(mem, axis=1)
    cum_cnt = mx.cumsum(mx.array([[1.0, 0.0, 1.0]], dtype=mx.float32), axis=1)
    pooled = MLXCoreByteEngram.pool_chunks(cum_mem, mx.array([[2]], dtype=mx.int32), cum_cnt=cum_cnt)
    mx.eval(pooled)
    assert np.allclose(np.asarray(pooled[0, 0]), [2.0, 3.0], atol=1e-5)

    # P1 #2: Compiled decode invalidates cleanly when weights change
    cfg = bitloom_config(
        num_stages=1,
        stage_dims=(32, 64),
        encoder_layers=(1,),
        decoder_layers=(1,),
        target_ratios=(2.0,),
        mamba_d_state=8,
        mamba_head_dim=16,
        mamba_chunk_size=16,
        n_layers_main=2,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
        byte_ngram_embeddings=True,
        byte_ngram_vocab_size=64,
        byte_ngram_dim=16,
    )
    model = build_bitloom(cfg, main_config_for(cfg, num_loops=1, path_window_size=64), mod_loop_capacity=None)
    model.set_dtype(mx.float32)
    model.eval()
    model.enable_compiled_decode()
    prompt = _tokens(1, 6, seed=13)
    nxt = _tokens(1, 1, seed=14)
    _, c0 = model.prefill(prompt)
    y1, _ = model.step(nxt, c0)
    mx.eval(y1)
    # Replace weights via load_weights -> compiled closure must invalidate so output changes
    new_w = [(k, v * 0.0) if k == "output_head.weight" else (k, v) for k, v in tree_flatten(model.parameters())]
    model.load_weights(new_w, strict=False)
    y2, _ = model.step(nxt, c0)
    mx.eval(y2)
    assert float(mx.max(mx.abs(y2)).item()) < 1e-6
    model.disable_compiled_decode()

    # Fused compiled decode with core_engram=True and byte_ngram_embeddings=False
    cfg_core_only = bitloom_config(
        num_stages=1,
        stage_dims=(32, 64),
        encoder_layers=(1,),
        decoder_layers=(1,),
        target_ratios=(2.0,),
        mamba_d_state=8,
        mamba_head_dim=16,
        mamba_chunk_size=16,
        n_layers_main=2,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
        byte_ngram_embeddings=False,
        core_engram=True,
        core_engram_sizes=(2, 3),
        core_engram_vocab_size=64,
        core_engram_head_dim=8,
        core_engram_kernel_size=2,
    )
    m_core = build_bitloom(
        cfg_core_only, main_config_for(cfg_core_only, num_loops=1, path_window_size=64), mod_loop_capacity=None
    )
    m_core.set_dtype(mx.float32)
    m_core.eval()
    assert m_core.byte_ngrams is None and m_core.core_engram is not None
    p_core = _tokens(1, 6, seed=19)
    s_core, _ = generate(m_core, p_core, max_new_bytes=6, eos_id=-1, compile_decode=True)
    ref_core = p_core
    for _ in range(6):
        nxt_c = mx.argmax(m_core(ref_core, use_static_capacity=False).logits[:, -1:], axis=-1).astype(mx.int32)
        ref_core = mx.concatenate([ref_core, nxt_c], axis=1)
        mx.eval(ref_core)
    mx.eval(s_core)
    assert s_core[0].tolist() == ref_core[0].tolist()

    # P1 #3 & P2 #5: Legacy config (without byte_ngram_embeddings/core_engram keys) loads cleanly, and shape mismatch raises
    raw = b"legacy checkpoint test bytes 0123456789\n" * 32
    cpath = write_byte_corpus(tmp_path / "leg.txt", raw)
    legacy_cfg = TernaryHNetConfig(
        stage_dims=(32, 64), encoder_layers=(1,), decoder_layers=(1,), target_ratios=(2.0,),
        mamba_d_state=8, mamba_head_dim=16, mamba_chunk_size=16, n_layers_main=2, n_heads_main=4,
        ffn_multiplier_main=2.0, byte_ngram_embeddings=False,
    )
    m_leg = build_bitloom(legacy_cfg, main_config_for(legacy_cfg, num_loops=1, path_window_size=64), mod_loop_capacity=None)
    tr_leg = MLXHNetTrainer(m_leg, ByteCorpus([cpath], seq_len=64, offset=legacy_cfg.offset), HNetTrainingConfig(steps=1, batch_size=2))
    ckpt = tr_leg.save(tmp_path / "legacy_ckpt")
    # Strip new Engram keys from config.json to simulate pre-Engram checkpoint
    cfg_json = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    for k in list(cfg_json):
        if k.startswith(("byte_ngram", "core_engram")):
            del cfg_json[k]
    (ckpt / "config.json").write_text(json.dumps(cfg_json, indent=2), encoding="utf-8")
    reloaded = load_hnet_model(ckpt, dtype=mx.float32)
    assert reloaded.config.byte_ngram_embeddings is False
    assert reloaded.config.core_engram is False
    assert reloaded.byte_ngrams is None
    assert reloaded.core_engram is None

    # Corrupt a tensor shape in safetensors -> must raise shape mismatch
    weights = dict(mx.load(str(ckpt / "model.safetensors")))
    weights["byte_embeddings.weight"] = mx.zeros((4, 4), dtype=mx.float32)
    mx.save_safetensors(str(ckpt / "model.safetensors"), weights)
    with pytest.raises(ValueError, match="shape mismatch"):
        load_hnet_model(ckpt, dtype=mx.float32)


def test_append_bitloom_rfmoe_experts_preserves_output_trains_new_only_and_reloads(tmp_path) -> None:
    """Phase 4 primitive: cold append is bit-exact, frozen base stays unchanged during training, reload preserves E+k."""
    from hnet.mlx_main import append_bitloom_rfmoe_experts

    cfg = bitloom_config(
        num_stages=1,
        stage_dims=(32, 64),
        encoder_layers=(1,),
        decoder_layers=(1,),
        target_ratios=(2.0,),
        capacity_factor=1.5,
        capacity_align=8,
        mamba_d_state=8,
        mamba_head_dim=16,
        mamba_chunk_size=16,
        n_layers_main=3,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
        byte_ngram_vocab_size=128,
        byte_ngram_dim=16,
        core_engram_vocab_size=128,
        core_engram_head_dim=8,
        core_engram_kernel_size=3,
    )
    main_cfg = main_config_for(
        cfg,
        num_loops=2,
        path_window_size=64,
        use_rfmoe=True,
        rfmoe_num_experts=4,
        rfmoe_expert_dim=32,
        rfmoe_rank=16,
        rfmoe_backend="metal",
    )
    mx.random.seed(991)
    model = build_bitloom(cfg, main_cfg, mod_loop_capacity=0.5, hidden_loop_gate=True)
    model.set_dtype(mx.bfloat16)
    model.inner_main_network.backbone.ensure_rfmoe_fp32_state()
    mx.eval(model.parameters())
    model.eval()

    x = _tokens(1, 24, seed=41)
    y_before = model(x, use_static_capacity=False).logits
    mx.eval(y_before)

    # Snapshot all base weights (trainable weights + old expert biases) before appending
    base_snapshot = {k: mx.array(v) for k, v in tree_flatten(model.trainable_parameters())}
    for bi, blk in enumerate(model.inner_main_network.backbone.blocks):
        if blk.moe is not None:
            base_snapshot[f"backbone.main_network.backbone.blocks.{bi}.moe.bank.bias"] = mx.array(blk.moe.bank.bias)

    # Cold append (bias=1e4 -> never fires) must preserve outputs bit-for-bit
    added = append_bitloom_rfmoe_experts(model, count=2, bias=1e4, freeze_existing=True)
    assert len(added) == 2 * len([b for b in model.inner_main_network.backbone.blocks if b.moe is not None])
    assert model.inner_main_network.main_config.rfmoe_num_experts == 6
    assert model.inner_main_network.backbone.config.rfmoe_num_experts == 6
    for exp in added:
        assert exp.bias.dtype == mx.float32
        assert exp.w_up.weight.dtype == mx.bfloat16
    y_cold = model(x, use_static_capacity=False).logits
    mx.eval(y_cold)
    assert float(mx.max(mx.abs(y_before.astype(mx.float32) - y_cold.astype(mx.float32))).item()) == 0.0

    # Lower new experts' biases flat and train ONLY appended experts
    for exp in added:
        exp.bias = mx.array([0.0], dtype=mx.float32)
    raw = b"Bonjour le monde! Ceci est un test de specialisation des experts.\n" * 64
    cpath = write_byte_corpus(tmp_path / "fr_test.txt", raw)
    corpus = ByteCorpus([cpath], seq_len=64, offset=cfg.offset)
    model.train()
    tr = MLXHNetTrainer(
        model,
        corpus,
        HNetTrainingConfig(
            steps=3,
            batch_size=2,
            learning_rate=2e-3,
            rfmoe_bias_controller=False,
            rfmoe_diversity_coef=0.05,
            compile_step=True,
            seed=7,
        ),
    )
    hist = tr.train(log_fn=lambda *_: None)
    assert all(np.isfinite(r["loss"]) for r in hist)

    # Every base parameter (including old experts & old biases) must be bit-identical
    after_params = dict(tree_flatten(model.parameters()))
    for k, old_v in base_snapshot.items():
        if k.endswith(("usage_ema", "last_usage", "last_fire_rate", "last_gate", "last_gate_mask", "last_density", "last_score_mean")):
            continue
        assert bool(mx.array_equal(old_v, after_params[k]).item()), f"Frozen base param mutated: {k}"

    # Save & reload preserves rfmoe_num_experts=6 and exact forward output
    ckpt = tr.save(tmp_path / "ext_ckpt")
    reloaded = load_hnet_model(ckpt, dtype=mx.bfloat16)
    assert reloaded.inner_main_network.main_config.rfmoe_num_experts == 6
    model.eval()
    reloaded.eval()
    ya = model(x, use_static_capacity=False).logits
    yb = reloaded(x, use_static_capacity=False).logits
    mx.eval(ya, yb)
    assert float(mx.max(mx.abs(ya.astype(mx.float32) - yb.astype(mx.float32))).item()) < 1e-4


def test_bitloom_mamba3_causality_streaming_extend_and_compiled_train(tmp_path, monkeypatch) -> None:
    """Verify SISO Mamba-3: strict FP32/BF16 causality, Metal vs MLX parity,
    compiled streaming + MTP speculative parity, and compiled RFMoE training/reload."""
    from hnet import mlx_kernels

    cfg = bitloom_config(
        num_stages=3,
        stage_dims=(32, 40, 48, 64),
        encoder_layers=(1, 1, 1),
        decoder_layers=(1, 1, 1),
        target_ratios=(2.0, 2.0, 2.0),
        capacity_factor=1.5,
        capacity_align=8,
        mixer="mamba3",
        mamba_d_state=8,
        mamba_head_dim=16,
        mamba_chunk_size=16,
        n_layers_main=3,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
        mtp_depth=3,
        byte_ngram_vocab_size=128,
        byte_ngram_dim=16,
        core_engram_vocab_size=128,
        core_engram_head_dim=8,
        core_engram_kernel_size=3,
    )
    main_cfg = main_config_for(
        cfg,
        num_loops=2,
        path_window_size=64,
        use_rfmoe=True,
        rfmoe_num_experts=4,
        rfmoe_expert_dim=32,
        rfmoe_rank=16,
        rfmoe_backend="metal",
    )
    mx.random.seed(1009)
    model = build_bitloom(cfg, main_cfg, mod_loop_capacity=0.5, hidden_loop_gate=True)
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    model.eval()

    # 1. Strict causality in FP32 AND BF16 (trapezoidal cancellation must leak 0 from suffix)
    seq_a = _tokens(1, 28, seed=21)
    seq_b = mx.concatenate([seq_a[:, :16], _tokens(1, 12, seed=88)], axis=1)
    for dt in (mx.float32, mx.bfloat16):
        model.set_dtype(dt)
        mx.eval(model.parameters())
        la = model(seq_a, use_static_capacity=False).logits[:, :16]
        lb = model(seq_b, use_static_capacity=False).logits[:, :16]
        mx.eval(la, lb)
        diff = float(mx.max(mx.abs(la.astype(mx.float32) - lb.astype(mx.float32))).item())
        assert diff < 1e-4, f"Mamba-3 causality violated in {dt}: {diff}"

    # 2. Metal vs pure-MLX parity + compiled vanilla & MTP-3 speculative generate parity
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    out_metal = model(seq_a, use_static_capacity=False).logits
    monkeypatch.setattr(mlx_kernels, "USE_METAL", False)
    out_ref = model(seq_a, use_static_capacity=False).logits
    monkeypatch.setattr(mlx_kernels, "USE_METAL", True)
    mx.eval(out_metal, out_ref)
    assert float(mx.max(mx.abs(out_metal - out_ref)).item()) < 1e-4

    prompt = _tokens(1, 12, seed=37)
    s_van, _ = generate(model, prompt, max_new_bytes=8, eos_id=-1, compile_decode=True, speculative=False)
    s_spec, _ = generate(model, prompt, max_new_bytes=8, eos_id=-1, compile_decode=True, speculative=True)
    ref_seq = prompt
    for _ in range(8):
        nxt = mx.argmax(model(ref_seq, use_static_capacity=False).logits[:, -1:], axis=-1).astype(mx.int32)
        ref_seq = mx.concatenate([ref_seq, nxt], axis=1)
        mx.eval(ref_seq)
    mx.eval(s_van, s_spec)
    assert s_van[0].tolist() == ref_seq[0].tolist()
    assert s_spec[0].tolist() == ref_seq[0].tolist()

    # 3. Compiled BF16 training + checkpoint save/reload roundtrip
    model.train()
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    raw = b"def fib(n: int) -> int:\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n" * 64
    cpath = write_byte_corpus(tmp_path / "m3_train.txt", raw)
    corpus = ByteCorpus([cpath], seq_len=128, offset=cfg.offset)
    tr = MLXHNetTrainer(
        model,
        corpus,
        HNetTrainingConfig(
            steps=4,
            batch_size=2,
            mud_max_row_rms=0.5,
            rfmoe_bias_controller=True,
            rfmoe_use_zipf_bias=True,
            compile_step=True,
            seed=11,
        ),
    )
    hist = tr.train(log_fn=lambda *_: None)
    assert all(np.isfinite(r["loss"]) for r in hist)
    ckpt = tr.save(tmp_path / "m3_ckpt")
    reloaded = load_hnet_model(ckpt, dtype=mx.float32)
    assert reloaded.config.mixer == "mamba3"
    model.set_dtype(mx.float32)
    mx.eval(model.parameters(), reloaded.parameters())
    model.eval()
    reloaded.eval()
    ya = model(prompt, use_static_capacity=False).logits
    yb = reloaded(prompt, use_static_capacity=False).logits
    mx.eval(ya, yb)
    assert float(mx.max(mx.abs(ya - yb)).item()) < 1e-4


def test_mamba3_default_and_bf16_prefill_immutability(
    tmp_path, monkeypatch
) -> None:
    """Verify Mamba-3 is default, mamba2 is rejected, retired mamba_d_conv is dropped on load,
    and BF16 short-prompt prefill never mutates params."""
    import json
    from hnet import mlx_kernels
    from hnet.mlx_train import _build_cli_parser

    assert TernaryHNetConfig().mixer == "mamba3"
    assert bitloom_config().mixer == "mamba3"
    assert _build_cli_parser().parse_args(["--corpus", "x.txt"]).mixer == "mamba3"

    with pytest.raises(ValueError, match="unsupported mixer"):
        TernaryHNetConfig(mixer="mamba2")

    # Saved Mamba-3 checkpoints with retired `mamba_d_conv` or omitted `mixer` reload cleanly.
    m3_cfg = bitloom_config(
        num_stages=1,
        stage_dims=(32, 64),
        encoder_layers=(1,),
        decoder_layers=(1,),
        target_ratios=(2.0,),
        mamba_d_state=8,
        mamba_head_dim=16,
        mamba_chunk_size=16,
        n_layers_main=1,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
    )
    m3_main = main_config_for(m3_cfg, num_loops=1, path_window_size=64)
    mx.random.seed(123)
    m3_model = build_bitloom(m3_cfg, m3_main, mod_loop_capacity=None, hidden_loop_gate=False)
    raw = b"mamba3 checkpoint reload test bytes\n" * 32
    cpath = write_byte_corpus(tmp_path / "m3.txt", raw)
    corpus = ByteCorpus([cpath], seq_len=64, offset=m3_cfg.offset)
    tr = MLXHNetTrainer(m3_model, corpus, HNetTrainingConfig(steps=1, batch_size=2, compile_step=False))
    ckpt = tr.save(tmp_path / "ckpt_m3")
    cfg_path = ckpt / "config.json"
    cfg_json = json.loads(cfg_path.read_text())
    cfg_json.pop("mixer", None)
    cfg_json["mamba_d_conv"] = 4
    cfg_path.write_text(json.dumps(cfg_json, indent=2))
    reloaded = load_hnet_model(ckpt, dtype=mx.float32)
    assert reloaded.config.mixer == "mamba3"

    # Regression for MLX 0.32 SmallSizePool cumsum(axis_size=1) heap corruption:
    # 2-stage BF16 short-prompt prefill must leave every model parameter untouched.
    cfg = bitloom_config(
        num_stages=2,
        stage_dims=(32, 48, 64),
        encoder_layers=(1, 1),
        decoder_layers=(1, 1),
        target_ratios=(2.0, 2.0),
        capacity_factor=1.5,
        capacity_align=8,
        mamba_d_state=8,
        mamba_head_dim=16,
        mamba_chunk_size=16,
        n_layers_main=2,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
        mtp_depth=3,
        byte_ngram_embeddings=True,
        byte_ngram_sizes=(3, 4, 5),
        byte_ngram_vocab_size=128,
        byte_ngram_dim=16,
        core_engram=True,
        core_engram_sizes=(3, 4),
        core_engram_vocab_size=128,
        core_engram_head_dim=8,
        core_engram_kernel_size=3,
    )
    assert cfg.mixer == "mamba3"
    main_cfg = main_config_for(cfg, num_loops=1, path_window_size=64)
    prompt = mx.array([[247, 68]], dtype=mx.int32)
    for use_metal in (False, True):
        monkeypatch.setattr(mlx_kernels, "USE_METAL", use_metal)
        mx.random.seed(933)
        model = build_bitloom(cfg, main_cfg, mod_loop_capacity=None, hidden_loop_gate=False)
        model.set_dtype(mx.bfloat16)
        mx.eval(model.parameters())
        model.eval()
        snap = {k: np.asarray(v.astype(mx.float32)).copy() for k, v in tree_flatten(model.parameters())}
        logits, hidden, _ = model.prefill_with_hidden(prompt)
        mx.eval(logits, hidden)
        mutated = [
            k
            for k, v in tree_flatten(model.parameters())
            if not np.array_equal(np.asarray(v.astype(mx.float32)), snap[k])
        ]
        assert not mutated, f"BF16 prefill mutated params (use_metal={use_metal}): {mutated[:5]}"


def test_bitloom_grad_accum_4x_rfmoe_mtp_and_async_eval(tmp_path) -> None:
    """4x gradient accumulation runs compiled RFMoE + MTP-3 with single EMA commit and 4x bytes/step."""
    cfg = bitloom_config(
        num_stages=2,
        stage_dims=(32, 48, 64),
        encoder_layers=(1, 1),
        decoder_layers=(1, 1),
        target_ratios=(2.0, 2.0),
        capacity_factor=1.5,
        capacity_align=8,
        mamba_d_state=8,
        mamba_head_dim=16,
        mamba_chunk_size=16,
        n_layers_main=2,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
        mtp_depth=3,
        byte_ngram_embeddings=False,
        core_engram=False,
    )
    main_cfg = main_config_for(
        cfg,
        num_loops=2,
        path_window_size=64,
        use_rfmoe=True,
        rfmoe_num_experts=4,
        rfmoe_expert_dim=32,
        rfmoe_rank=8,
        rfmoe_backend="metal",
    )
    mx.random.seed(77)
    model = build_bitloom(cfg, main_cfg, mod_loop_capacity=0.5, hidden_loop_gate=True)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())

    raw = (b"def add(a, b):\n    return a + b\n" * 64)
    cpath = write_byte_corpus(tmp_path / "accum4.txt", raw)
    corpus = ByteCorpus([cpath], seq_len=64, offset=cfg.offset)
    tcfg = HNetTrainingConfig(
        steps=2,
        batch_size=2,
        grad_accumulation_steps=4,
        compile_step=True,
        mtp_loss_coef=0.3,
        rfmoe_bias_controller=True,
        rfmoe_use_zipf_bias=True,
        log_every=10,
        seed=7,
    )
    trainer = MLXHNetTrainer(model, corpus, tcfg)
    history = trainer.train(log_fn=lambda _: None)
    assert len(history) == 2
    for row in history:
        assert np.isfinite(row["loss"])
        assert np.isfinite(row["grad_norm"])
        assert row["bytes_per_second"] > 0.0
    # Sequential EAGLE-3 MTP-3 runs all 3 steps inside a single compiled graph.
    assert len(trainer._compiled_steps) == 1
    assert all(row["loss"] > row["ce_loss"] for row in history)


def test_cold_engram_signed_gate_parity_training_shutoff_and_checkpoint(tmp_path) -> None:
    """Productized post-Stage-0 cold Engram adapter: 0-diff init, frozen base, exact streaming & MTP extend, bias shutoff, checkpoint."""
    from hnet.mlx_main import append_bitloom_cold_engram, shift_bitloom_cold_engram_bias

    cfg = bitloom_config(
        num_stages=2,
        stage_dims=(32, 48, 64),
        encoder_layers=(1, 1),
        decoder_layers=(1, 1),
        target_ratios=(2.0, 2.0),
        capacity_factor=1.5,
        capacity_align=8,
        mamba_d_state=8,
        mamba_head_dim=16,
        mamba_chunk_size=16,
        n_layers_main=2,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
        mtp_depth=3,
        byte_ngram_embeddings=False,
        core_engram=False,
    )
    main_cfg = main_config_for(cfg, num_loops=1, path_window_size=64)
    mx.random.seed(123)
    model = build_bitloom(cfg, main_cfg, mod_loop_capacity=None, hidden_loop_gate=False)
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    assert model._history_len == 0

    probe = _tokens(1, 24, seed=17)
    base_logits = model(probe, use_static_capacity=False).logits
    mx.eval(base_logits)
    from hnet.mlx_train import _is_transient_memory_state

    base_snap = {
        k: np.asarray(v.astype(mx.float32)).copy()
        for k, v in tree_flatten(model.parameters())
        if not _is_transient_memory_state(k)
    }

    adapter = append_bitloom_cold_engram(
        model,
        sizes=(3, 4, 5),
        vocab_size=128,
        head_dim=8,
        init_bias=0.25,
        name="french",
        freeze_existing=True,
        freeze_bias=True,
    )
    assert model._history_len == 4
    assert len(model.cold_engrams) == 1
    assert adapter.bias.dtype == mx.float32
    assert float(adapter.bias.item()) == pytest.approx(0.25)

    # Exact 0.0 perturbation at step 0 due to zero-init val_proj.
    step0_logits = model(probe, use_static_capacity=False).logits
    mx.eval(step0_logits)
    assert float(mx.max(mx.abs(step0_logits - base_logits)).item()) == 0.0

    # Compiled training updates only adapter weights (not base, not frozen bias).
    raw = b"Bonjour le monde! Les modeles neuronaux parlent francais.\n" * 40
    cpath = write_byte_corpus(tmp_path / "fr.txt", raw)
    corpus = ByteCorpus([cpath], seq_len=48, offset=cfg.offset)
    trainer = MLXHNetTrainer(
        model,
        corpus,
        HNetTrainingConfig(
            steps=4,
            batch_size=2,
            grad_accumulation_steps=1,
            learning_rate=2e-3,
            fallback_learning_rate=2e-3,
            warmup_steps=1,
            compile_step=True,
            log_every=10,
            seed=5,
        ),
    )
    hist = trainer.train(log_fn=lambda _: None)
    assert all(np.isfinite(row["loss"]) for row in hist)

    # Base weights + adapter bias must remain bit-for-bit untouched; val_proj must have learned.
    for k, v in tree_flatten(model.parameters()):
        if k in base_snap:
            assert np.array_equal(np.asarray(v.astype(mx.float32)), base_snap[k]), f"Base param mutated: {k}"
    assert float(adapter.bias.item()) == pytest.approx(0.25)
    assert float(mx.max(mx.abs(adapter.val_proj.weight)).item()) > 0.0

    # Ensure adapter visibly fires on probe by nudging bias slightly negative for the parity test.
    shift_bitloom_cold_engram_bias(model, -2.0)
    full_out = model(probe, use_static_capacity=False)
    full_logits = full_out.logits
    mx.eval(full_logits)
    assert float(adapter.last_fire_rate.item()) > 0.0
    assert float(mx.max(mx.abs(full_logits - base_logits)).item()) > 1e-4

    # Exact parity: forward == prefill + step AND extend_with_hidden (both eager & compiled decode!).
    split = 10
    for use_compiled in (False, True):
        if use_compiled:
            model.enable_compiled_decode()
        else:
            model.disable_compiled_decode()
        l_pre, _, cache = model.prefill_with_hidden(probe[:, :split])
        # Verify batched extend_with_hidden on a clean cache copy before step_with_hidden mutates inner KV.
        from hnet.mlx_model import _clone_main_cache

        ext_cache = _clone_main_cache(cache)
        step_logits = [l_pre]
        cur_cache = cache
        for t in range(split, probe.shape[1]):
            lt, _, cur_cache = model.step_with_hidden(probe[:, t : t + 1], cur_cache)
            step_logits.append(lt)
        streamed_logits = mx.concatenate(step_logits, axis=1)

        # Also verify batched extend_with_hidden (used by MTP-3 speculative decode).
        l_ext, _, ext_snaps = model.extend_with_hidden(probe[:, split : split + 4], ext_cache)
        l_tail, _, _ = model.step_with_hidden(probe[:, split + 4 : split + 5], ext_snaps[-1])
        mx.eval(streamed_logits, l_ext, l_tail)

        assert float(mx.max(mx.abs(streamed_logits - full_logits)).item()) < 1e-4
        assert float(mx.max(mx.abs(l_ext - full_logits[:, split : split + 4])).item()) < 1e-4
        assert float(mx.max(mx.abs(l_tail - full_logits[:, split + 4 : split + 5])).item()) < 1e-4
    model.disable_compiled_decode()

    # Checkpoint round-trip preserves cold_engrams.json, weights, and FP32 bias identically.
    ckpt = trainer.save(tmp_path / "cold_engram_ckpt")
    reloaded = load_hnet_model(ckpt, dtype=mx.float32)
    assert len(reloaded.cold_engrams) == 1
    assert reloaded.cold_engrams[0].name == "french"
    assert reloaded.cold_engrams[0].bias.dtype == mx.float32
    assert float(reloaded.cold_engrams[0].bias.item()) == pytest.approx(float(adapter.bias.item()))
    rel_logits = reloaded(probe, use_static_capacity=False).logits
    mx.eval(rel_logits)
    assert float(mx.max(mx.abs(rel_logits - full_logits)).item()) < 1e-5

    # Exact zero-drift shutoff when shifting bias high.
    shift_bitloom_cold_engram_bias(reloaded, +100.0)
    shutoff_logits = reloaded(probe, use_static_capacity=False).logits
    mx.eval(shutoff_logits)
    assert float(reloaded.cold_engrams[0].last_fire_rate.item()) == 0.0
    assert float(mx.max(mx.abs(shutoff_logits - base_logits)).item()) < 1e-6


def test_reasoning_sft_high_cap_and_uncapped_mod_loop_and_warm_start(tmp_path) -> None:
    """#3: Reasoning SFT CLI preset, un-capped/high-cap MoD-Loop, dense learned early-exit, and R=1->R=4 warm-start."""
    from hnet.mlx_train import _build_cli_parser, _resolve_cli_configs, load_hnet_weights_into

    # 1. Verify CLI preset resolution for all 3 reasoning SFT modes.
    parser = _build_cli_parser()
    _, _, opts_uncap = _resolve_cli_configs(
        parser.parse_args(["--main-backend", "bitnet", "--reasoning-sft"])
    )
    assert opts_uncap["mod_loop_capacity"] == pytest.approx(1.0)
    assert opts_uncap["hidden_loop_gate"] is True
    assert opts_uncap["mod_ratio_loss_weight"] == pytest.approx(0.0)
    assert opts_uncap["loop_gate_coef"] == pytest.approx(1e-3)
    assert opts_uncap["bitnet_loops"] == 4

    _, _, opts_dense = _resolve_cli_configs(
        parser.parse_args(["--main-backend", "bitnet", "--reasoning-sft", "--no-mod-loop"])
    )
    assert opts_dense["mod_loop_capacity"] is None
    assert opts_dense["hidden_loop_gate"] is True
    assert opts_dense["loop_skip_threshold"] == pytest.approx(1e-4)
    assert opts_dense["mod_ratio_loss_weight"] == pytest.approx(0.0)
    assert opts_dense["loop_gate_coef"] == pytest.approx(1e-3)

    _, _, opts_high = _resolve_cli_configs(
        parser.parse_args(["--main-backend", "bitnet", "--reasoning-sft", "--mod-loop-capacity", "0.90"])
    )
    assert opts_high["mod_loop_capacity"] == pytest.approx(0.90)
    assert opts_high["mod_ratio_loss_weight"] == pytest.approx(0.0)
    assert opts_high["loop_gate_coef"] == pytest.approx(1e-3)

    # 2. Save an R=1, mtp_depth=0 base checkpoint and warm-start into R=4, mtp_depth=3, cap=1.0!
    cfg_r1 = bitloom_config(
        num_stages=2,
        stage_dims=(32, 48, 64),
        encoder_layers=(1, 1),
        decoder_layers=(1, 1),
        target_ratios=(2.0, 2.0),
        capacity_factor=1.5,
        capacity_align=8,
        mamba_d_state=8,
        mamba_head_dim=16,
        mamba_chunk_size=16,
        n_layers_main=3,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
        mtp_depth=0,
        byte_ngram_embeddings=False,
        core_engram=False,
    )
    mx.random.seed(301)
    base_model = build_bitloom(
        cfg_r1,
        main_config_for(cfg_r1, num_loops=1, path_window_size=64),
        mod_loop_capacity=None,
        hidden_loop_gate=False,
    )
    base_model.set_dtype(mx.float32)
    mx.eval(base_model.parameters())
    raw = b"Step 1: 17 + 25 = 42. Step 2: 42 * 3 = 126.\n" * 40
    corpus_path = write_byte_corpus(tmp_path / "reason.txt", raw)
    corpus = ByteCorpus([corpus_path], seq_len=48, offset=cfg_r1.offset)
    base_ckpt = MLXHNetTrainer(base_model, corpus, HNetTrainingConfig(steps=1, batch_size=2)).save(
        tmp_path / "base_r1_ckpt"
    )

    cfg_r4 = bitloom_config(
        num_stages=2,
        stage_dims=(32, 48, 64),
        encoder_layers=(1, 1),
        decoder_layers=(1, 1),
        target_ratios=(2.0, 2.0),
        capacity_factor=1.5,
        capacity_align=8,
        mamba_d_state=8,
        mamba_head_dim=16,
        mamba_chunk_size=16,
        n_layers_main=3,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
        mtp_depth=3,
        byte_ngram_embeddings=False,
        core_engram=False,
    )
    sft_model = build_bitloom(
        cfg_r4,
        main_config_for(cfg_r4, num_loops=4, path_window_size=64),
        mod_loop_capacity=1.0,
        mod_loop_threshold=0.5,
        hidden_loop_gate=True,
    )
    loaded_keys, newly_init = load_hnet_weights_into(sft_model, base_ckpt, dtype=mx.float32)
    assert len(loaded_keys) > 0
    assert any("loop_gate_proj" in k for k in newly_init)
    assert any("loop_hidden_gate" in k for k in newly_init)
    assert any(k.startswith("mtp_drafter.") for k in newly_init)
    assert mx.array_equal(sft_model.byte_embeddings.weight, base_model.byte_embeddings.weight).item()

    # 3. Un-capped MoD-Loop (cap=1.0): 0% overflow, 0.0 ratio loss, compiled training, exact parity & R=6 eval.
    sft_trainer = MLXHNetTrainer(
        sft_model,
        corpus,
        HNetTrainingConfig(
            steps=3,
            batch_size=2,
            grad_accumulation_steps=1,
            learning_rate=1e-3,
            warmup_steps=1,
            mod_ratio_loss_weight=0.0,
            loop_gate_coef=1e-3,
            mtp_loss_coef=0.3,
            compile_step=True,
            log_every=10,
            seed=9,
        ),
    )
    hist = sft_trainer.train(log_fn=lambda _: None)
    assert all(np.isfinite(r["loss"]) for r in hist)
    assert all(r["mod_overflow_fraction"] == 0.0 for r in hist)
    assert all(r["mod_ratio_loss"] == 0.0 for r in hist)

    probe = _tokens(1, 20, seed=55)
    out_r6 = sft_model(probe, use_static_capacity=False, num_loops=6)
    mx.eval(out_r6.logits)
    assert bool(mx.all(mx.isfinite(out_r6.logits)).item())

    # Exact train == prefill + step parity on cap=1.0 after checkpoint roundtrip.
    sft_ckpt = sft_trainer.save(tmp_path / "sft_uncap_ckpt")
    rel_uncap = load_hnet_model(sft_ckpt, dtype=mx.float32)
    assert rel_uncap.inner_main_network.mod_loop_capacity == pytest.approx(1.0)
    full_l = rel_uncap(probe, use_static_capacity=False).logits
    l_pre, _, cache = rel_uncap.prefill_with_hidden(probe[:, :10])
    parts = [l_pre]
    for t in range(10, probe.shape[1]):
        lt, _, cache = rel_uncap.step_with_hidden(probe[:, t : t + 1], cache)
        parts.append(lt)
    streamed = mx.concatenate(parts, axis=1)
    mx.eval(full_l, streamed)
    assert float(mx.max(mx.abs(full_l - streamed)).item()) < 1e-4

    # 4. Dense learned un-capped early-exit (mod_loop_capacity=None + loop_skip_threshold=0.5) persists & skips.
    dense_model = build_bitloom(
        cfg_r1,
        main_config_for(cfg_r1, num_loops=4, path_window_size=64),
        mod_loop_capacity=None,
        loop_skip_threshold=0.5,
        hidden_loop_gate=True,
    )
    load_hnet_weights_into(dense_model, base_ckpt, dtype=mx.float32)
    # Push loop_gate_proj bias strongly negative so streaming step deterministically skips extra loops.
    dense_model.inner_main_network.loop_gate_proj.bias = mx.full((3,), -4.0, dtype=mx.float32)
    mx.eval(dense_model.parameters())
    dense_ckpt = MLXHNetTrainer(dense_model, corpus, HNetTrainingConfig(steps=1, batch_size=2)).save(
        tmp_path / "dense_uncap_ckpt"
    )
    rel_dense = load_hnet_model(dense_ckpt, dtype=mx.float32)
    assert rel_dense.inner_main_network.mod_loop_capacity is None
    assert rel_dense.inner_main_network.loop_skip_threshold == pytest.approx(0.5)
    assert rel_dense.inner_main_network.hidden_loop_gate is True
    _, _, d_cache = rel_dense.prefill_with_hidden(probe[:, :10])
    rel_dense.inner_main_network.last_skipped_loops = 0
    for t in range(10, probe.shape[1]):
        _, _, d_cache = rel_dense.step_with_hidden(probe[:, t : t + 1], d_cache)
    assert rel_dense.inner_main_network.last_skipped_loops > 0


def test_batched_3d_cautious_mud_exact_parity_and_legacy_rfmoe_migration(tmp_path) -> None:
    """#5: Batched 3D Cautious MUD matches E x 2D MUD bit-exact; stacked RFMoE + legacy ckpt load cleanly."""
    from mlx_optim import MUD

    mx.random.seed(909)
    # 8-bit block quantization uses QUANT_BLOCK_SIZE=2048: aligned (64*128=8192) is exact with eight_bit=True;
    # unaligned partial-tail (48*96=4608) is exact with eight_bit=False and within 1 FP16 ULP with eight_bit=True.
    for rows, cols, bs, use_8bit in ((64, 128, 32, True), (48, 96, 32, False)):
        w_list = [mx.random.normal((rows, cols)).astype(mx.float32) for _ in range(4)]
        g_list = [mx.random.normal((rows, cols)).astype(mx.float32) * 0.1 for _ in range(4)]
        # Make expert 2 have zero gradient to verify per-expert cautious_mask isolation!
        g_list[2] = mx.zeros_like(g_list[2])
        w_3d = mx.stack(w_list)
        g_3d = mx.stack(g_list)
        mx.eval(w_list, g_list, w_3d, g_3d)

        opt2d = MUD(1e-3, weight_decay=0.05, block_size=bs, eight_bit=use_8bit, max_row_rms=0.5)
        opt3d = MUD(1e-3, weight_decay=0.05, block_size=bs, eight_bit=use_8bit, max_row_rms=0.5)
        st2 = [{} for _ in range(4)]
        for i in range(4):
            opt2d.init_single(w_list[i], st2[i])
        st3: dict = {}
        opt3d.init_single(w_3d, st3)

        for _ in range(3):
            w_list = [opt2d.apply_single(g_list[i], w_list[i], st2[i]) for i in range(4)]
            w_3d = opt3d.apply_single(g_3d, w_3d, st3)
            mx.eval(w_list, w_3d)

        max_diff = float(mx.max(mx.abs(mx.stack(w_list) - w_3d)).item())
        assert max_diff < 1e-6, f"3D MUD vs 2D MUD mismatch for {(rows, cols, bs, use_8bit)}: {max_diff}"

    # Verify stacked RFMoE CMUD routing & legacy .moe.experts.{i}.* checkpoint migration.
    cfg = bitloom_config(
        num_stages=2,
        stage_dims=(32, 48, 64),
        encoder_layers=(1, 1),
        decoder_layers=(1, 1),
        target_ratios=(2.0, 2.0),
        capacity_factor=1.5,
        capacity_align=8,
        mamba_d_state=8,
        mamba_head_dim=16,
        mamba_chunk_size=16,
        n_layers_main=2,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
        byte_ngram_embeddings=False,
        core_engram=False,
    )
    main_cfg = main_config_for(
        cfg,
        num_loops=1,
        path_window_size=64,
        use_rfmoe=True,
        rfmoe_num_experts=4,
        rfmoe_expert_dim=32,
        rfmoe_rank=16,
        rfmoe_backend="metal",
    )
    mx.random.seed(51)
    model = build_bitloom(cfg, main_cfg, mod_loop_capacity=None, hidden_loop_gate=False)
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())

    for k, v in tree_flatten(model.trainable_parameters()):
        if ".moe.bank." in k:
            if k.endswith(".bias"):
                assert not HNetCMUD._is_mud_parameter(k, v)
            else:
                assert HNetCMUD._is_mud_parameter(k, v)

    raw = b"Stacked 3D RFMoE with batched Cautious MUD.\n" * 40
    cpath = write_byte_corpus(tmp_path / "stk.txt", raw)
    corpus = ByteCorpus([cpath], seq_len=48, offset=cfg.offset)
    ckpt = MLXHNetTrainer(model, corpus, HNetTrainingConfig(steps=1, batch_size=2)).save(tmp_path / "stk_ckpt")

    # Synthesize a legacy checkpoint with .moe.experts.{i}.* keys and confirm bit-exact auto-migration.
    weights = dict(mx.load(str(ckpt / "model.safetensors")))
    legacy = {}
    for k, v in weights.items():
        if ".moe.bank." not in k:
            legacy[k] = v
            continue
        prefix, field = k.split(".moe.bank.", 1)
        for i in range(v.shape[0]):
            if field == "bias":
                legacy[f"{prefix}.moe.experts.{i}.bias"] = v[i : i + 1]
            else:
                legacy[f"{prefix}.moe.experts.{i}.{field}.weight"] = v[i]
    legacy_dir = tmp_path / "legacy_ckpt"
    legacy_dir.mkdir()
    for fname in ("config.json", "main_config.json", "bitloom_adapter.json", "training_config.json"):
        (legacy_dir / fname).write_text((ckpt / fname).read_text(encoding="utf-8"), encoding="utf-8")
    mx.save_safetensors(str(legacy_dir / "model.safetensors"), legacy)

    reloaded = load_hnet_model(legacy_dir, dtype=mx.float32)
    probe = _tokens(1, 20, seed=13)
    y1 = model(probe, use_static_capacity=False).logits
    y2 = reloaded(probe, use_static_capacity=False).logits
    mx.eval(y1, y2)
    assert float(mx.max(mx.abs(y1 - y2)).item()) == 0.0


def test_stage_capacity_factors_and_seq_len_warmup(tmp_path) -> None:
    """Per-stage capacity factors eliminate cubic 3-stage padding and seq_len warmup compiles cleanly."""
    cfg = bitloom_config(num_stages=3)
    assert cfg.stage_capacity_factors == (1.2, 1.02, 1.02)
    c0 = cfg.chunk_capacity(1024, 0)
    c1 = cfg.chunk_capacity(c0, 1)
    c2 = cfg.chunk_capacity(c1, 2)
    # Non-compounding per-stage factors shrink S1: 240->208 and S2: 120->88
    assert c0 == 496
    assert c1 == 208
    assert c2 == 88
    # Proportional override scaling preserves non-compounding ratios
    c2_tight = cfg.chunk_capacity(
        cfg.chunk_capacity(cfg.chunk_capacity(1024, 0, capacity_factor_override=1.1), 1, capacity_factor_override=1.1),
        2,
        capacity_factor_override=1.1,
    )
    assert c2_tight < c2

    # Verify seq_len_start -> full seq_len compiled training transition and checkpoint roundtrip.
    small_cfg = bitloom_config(
        num_stages=2,
        stage_dims=(32, 48, 64),
        encoder_layers=(1, 1),
        decoder_layers=(1, 1),
        target_ratios=(2.0, 2.0),
        stage_capacity_factors=(1.25, 1.05),
        capacity_align=8,
        mamba_d_state=8,
        mamba_head_dim=16,
        mamba_chunk_size=16,
        n_layers_main=2,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
        byte_ngram_embeddings=False,
        core_engram=False,
    )
    model = build_bitloom(
        small_cfg,
        main_config_for(small_cfg, num_loops=1, path_window_size=64),
        mod_loop_capacity=None,
        hidden_loop_gate=False,
    )
    raw = b"Sequence length warmup starts shorter then ramps to full context.\n" * 64
    cpath = write_byte_corpus(tmp_path / "seq_warm.txt", raw)
    corpus = ByteCorpus([cpath], seq_len=64, offset=small_cfg.offset)
    tr = MLXHNetTrainer(
        model,
        corpus,
        HNetTrainingConfig(
            steps=4,
            batch_size=2,
            seq_len_start=32,
            seq_len_warmup_steps=2,
            compile_step=True,
            log_every=10,
            seed=3,
        ),
    )
    assert tr.active_seq_len_at(0) == 32
    assert tr.active_seq_len_at(1) == 32
    assert tr.active_seq_len_at(2) == 64
    hist = tr.train(log_fn=lambda _: None)
    assert len(hist) == 4
    assert all(np.isfinite(r["loss"]) for r in hist)
    # Stale L=32 compiled graph was evicted after transitioning to L=64
    assert tr._last_compiled_seq_batch[:2] == (64, 2)
    assert len(tr._compiled_steps) == 1

    ckpt = tr.save(tmp_path / "scf_ckpt")
    reloaded = load_hnet_model(ckpt, dtype=mx.float32)
    assert reloaded.config.stage_capacity_factors == (1.25, 1.05)


@pytest.mark.parametrize("ckpt", [False, True])
def test_step_ste_weight_cache_parity(tmp_path, ckpt: bool) -> None:
    """Step-scoped STE weight cache must match live ternarization across accum & checkpointing."""
    small_cfg = bitloom_config(
        num_stages=2,
        stage_dims=(32, 48, 64),
        encoder_layers=(1, 1),
        decoder_layers=(1, 1),
        target_ratios=(2.0, 2.0),
        stage_capacity_factors=(1.25, 1.05),
        capacity_align=8,
        mamba_d_state=8,
        mamba_head_dim=16,
        mamba_chunk_size=16,
        n_layers_main=3,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
        byte_ngram_embeddings=False,
        core_engram=False,
    )
    raw = b"Step-scoped STE weight caching reuses quantized weights across microbatches.\n" * 64
    cpath = write_byte_corpus(tmp_path / f"ste_cache_{int(ckpt)}.txt", raw)
    corpus = ByteCorpus([cpath], seq_len=64, offset=small_cfg.offset)

    results = []
    final_params = []
    for use_cache in (False, True):
        mx.random.seed(909)
        mcfg = main_config_for(
            small_cfg,
            num_loops=2,
            path_window_size=64,
            use_rfmoe=True,
            rfmoe_backend="metal",
            rfmoe_num_experts=4,
            rfmoe_expert_dim=32,
            rfmoe_rank=16,
        )
        model = build_bitloom(
            small_cfg,
            mcfg,
            checkpoint_activations=ckpt,
            adaptive_looping=True,
            mod_loop_capacity=None,
            hidden_loop_gate=False,
        )
        model.set_dtype(mx.bfloat16)
        mx.eval(model.parameters())
        tr = MLXHNetTrainer(
            model,
            corpus,
            HNetTrainingConfig(
                steps=2,
                batch_size=2,
                grad_accumulation_steps=2,
                learning_rate=1e-3,
                fallback_learning_rate=3e-4,
                mud_eight_bit=True,
                compile_step=True,
                step_ste_weight_cache=use_cache,
                log_every=10,
                seed=7,
            ),
        )
        assert bool(tr._ste_cache_targets) is use_cache
        hist = tr.train(log_fn=lambda _: None)
        results.append(hist)
        final_params.append(dict(tree_flatten(model.trainable_parameters())))

    for r_ref, r_cached in zip(results[0], results[1]):
        assert abs(r_ref["loss"] - r_cached["loss"]) < 5e-4, (r_ref["loss"], r_cached["loss"])
        assert abs(r_ref["grad_norm"] - r_cached["grad_norm"]) < 3e-3, (r_ref["grad_norm"], r_cached["grad_norm"])
    for k in final_params[0]:
        diff = float(mx.max(mx.abs(final_params[0][k].astype(mx.float32) - final_params[1][k].astype(mx.float32))).item())
        assert diff < 2e-3, f"param {k} diverged: {diff}"


def test_selective_checkpointing_and_fused_accum_parity(tmp_path) -> None:
    """Selective Attn/MoE/every2 checkpointing & fused 1/accum scale-clip must match baseline."""
    small_cfg = bitloom_config(
        num_stages=2,
        stage_dims=(32, 48, 64),
        encoder_layers=(1, 1),
        decoder_layers=(1, 1),
        target_ratios=(2.0, 2.0),
        stage_capacity_factors=(1.25, 1.05),
        capacity_align=8,
        mamba_d_state=8,
        mamba_head_dim=16,
        mamba_chunk_size=16,
        n_layers_main=4,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
        byte_ngram_embeddings=False,
        core_engram=False,
    )
    raw = b"Selective checkpointing splits PaTH attention and RFMoE recomputation cleanly.\n" * 64
    cpath = write_byte_corpus(tmp_path / "sel_ckpt.txt", raw)
    corpus = ByteCorpus([cpath], seq_len=64, offset=small_cfg.offset)

    ref_loss = None
    ref_gn = None
    for mode in ("none", "attn", "moe", "every2", "recurrent_attn", "recurrent_moe", "recurrent_every2", "all"):
        mx.random.seed(515)
        mcfg = main_config_for(
            small_cfg,
            num_loops=2,
            path_window_size=64,
            use_rfmoe=True,
            rfmoe_backend="metal",
            rfmoe_num_experts=4,
            rfmoe_expert_dim=32,
            rfmoe_rank=16,
        )
        model = build_bitloom(
            small_cfg,
            mcfg,
            checkpoint_activations=mode,
            adaptive_looping=True,
            mod_loop_capacity=None,
            hidden_loop_gate=False,
        )
        model.set_dtype(mx.bfloat16)
        mx.eval(model.parameters())
        tr = MLXHNetTrainer(
            model,
            corpus,
            HNetTrainingConfig(
                steps=1,
                batch_size=2,
                grad_accumulation_steps=3,
                learning_rate=1e-3,
                fallback_learning_rate=3e-4,
                mud_eight_bit=True,
                compile_step=True,
                log_every=10,
                seed=11,
            ),
        )
        hist = tr.train(log_fn=lambda _: None)
        if ref_loss is None:
            ref_loss = hist[0]["loss"]
            ref_gn = hist[0]["grad_norm"]
        else:
            assert abs(hist[0]["loss"] - ref_loss) < 1e-4, (mode, hist[0]["loss"], ref_loss)
            assert abs(hist[0]["grad_norm"] - ref_gn) < max(2e-3, 1e-3 * ref_gn), (
                mode,
                hist[0]["grad_norm"],
                ref_gn,
            )


def test_split_packing_and_mtp3_stop_before_draft_core_parity() -> None:
    """Split packing packs inner core while keeping outer FP; MTP-3 matches vanilla bit-for-bit."""
    from hnet.mlx_blocks import MLXHBitLinear as OuterHBitLinear
    from mlx_model import MLXHBitLinear as InnerHBitLinear

    cfg = bitloom_config(
        num_stages=3,
        stage_dims=(64, 64, 64, 128),
        encoder_layers=(1, 1, 1),
        decoder_layers=(1, 1, 1),
        target_ratios=(2.0, 2.0, 2.0),
        mamba_d_state=8,
        mamba_head_dim=32,
        mamba_chunk_size=16,
        n_layers_main=4,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
        mtp_depth=3,
        byte_ngram_embeddings=True,
        byte_ngram_vocab_size=128,
        core_engram=True,
        core_engram_vocab_size=128,
    )
    mx.random.seed(123)
    mcfg = main_config_for(cfg, num_loops=2, path_window_size=64)
    model = build_bitloom(cfg, mcfg, mod_loop_capacity=0.5, hidden_loop_gate=True)
    model.eval()
    mx.eval(model.parameters())

    model.pin_inference_weights(prefer_packed=False, prefer_packed_inner=True)
    try:
        outer_mods = [m for _, m in model.named_modules() if isinstance(m, OuterHBitLinear)]
        inner_mods = [m for _, m in model.inner_main_network.backbone.named_modules() if isinstance(m, InnerHBitLinear)]
        assert outer_mods and all(m._pinned_weight is not None and m._pinned_packed is None for m in outer_mods)
        assert inner_mods and any(m._pinned_packed is not None for m in inner_mods)
    finally:
        model.clear_pinned_inference_weights()

    # Exact FP32 parity between single-sync vanilla and stop-before-draft-core MTP-3
    model.pin_inference_weights(prefer_packed=False, prefer_packed_inner=False)
    model.enable_compiled_decode()
    try:
        prompt = _tokens(1, 24, seed=404)
        tok_v, st_v = generate(model, prompt, max_new_bytes=32, eos_id=-1, speculative=False)
        tok_m, st_m = generate(model, prompt, max_new_bytes=32, eos_id=-1, speculative=True)
        assert mx.array_equal(tok_v, tok_m).item()
        assert st_m.main_steps <= st_v.main_steps
    finally:
        model.disable_compiled_decode()
        model.clear_pinned_inference_weights()


def test_sequential_eagle3_drafter_train_roundtrip_and_speculative_parity(tmp_path) -> None:
    """EAGLE-3 sequential drafter trains, round-trips checkpoints, and matches greedy AR bit-for-bit."""
    import math
    from hnet.mlx_train import HNetTrainingConfig, MLXHNetTrainer, load_hnet_model

    cfg = bitloom_config(
        num_stages=3,
        stage_dims=(64, 64, 64, 128),
        encoder_layers=(1, 1, 1),
        decoder_layers=(1, 1, 1),
        target_ratios=(2.0, 2.0, 2.0),
        mamba_d_state=8,
        mamba_head_dim=32,
        mamba_chunk_size=16,
        n_layers_main=4,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
        mtp_depth=4,
        mtp_mode="sequential",
        byte_ngram_embeddings=True,
        byte_ngram_vocab_size=128,
        core_engram=True,
        core_engram_vocab_size=128,
    )
    mx.random.seed(777)
    mcfg = main_config_for(cfg, num_loops=2, path_window_size=64)
    model = build_bitloom(cfg, mcfg, mod_loop_capacity=0.5, hidden_loop_gate=True)
    assert model.mtp_drafter is not None and len(model.mtp_transforms) == 0

    raw = b"Sequential EAGLE-3 byte drafter conditions on hidden state and drafted bytes.\n" * 64
    cpath = write_byte_corpus(tmp_path / "eagle_seq.txt", raw)
    corpus = ByteCorpus([cpath], seq_len=64, offset=cfg.offset)
    tr = MLXHNetTrainer(
        model,
        corpus,
        HNetTrainingConfig(
            steps=2,
            batch_size=2,
            learning_rate=1e-3,
            fallback_learning_rate=3e-4,
            mtp_loss_coef=0.3,
            compile_step=True,
            log_every=10,
            seed=17,
        ),
    )
    w_before = mx.array(model.mtp_drafter.fuse_proj.weight)
    mx.eval(w_before)
    hist = tr.train(log_fn=lambda _: None)
    assert len(hist) == 2 and all(math.isfinite(h["loss"]) for h in hist)
    assert float(mx.max(mx.abs(model.mtp_drafter.fuse_proj.weight - w_before)).item()) > 0.0

    ckpt_dir = tmp_path / "seq_ckpt"
    tr.save(ckpt_dir)
    reloaded = load_hnet_model(ckpt_dir, dtype=mx.float32)
    assert reloaded.config.mtp_mode == "sequential"
    assert reloaded.config.mtp_depth == 4
    assert reloaded.mtp_drafter is not None

    # Verify exact greedy parity between vanilla and batched sequential speculative decode
    reloaded.eval()
    reloaded.pin_inference_weights(prefer_packed=False, prefer_packed_inner=False)
    reloaded.enable_compiled_decode()
    try:
        prompt = _tokens(1, 24, seed=505)
        tok_v, st_v = generate(reloaded, prompt, max_new_bytes=32, eos_id=-1, speculative=False)
        tok_s, st_s = generate(reloaded, prompt, max_new_bytes=32, eos_id=-1, speculative=True)
        assert mx.array_equal(tok_v, tok_s).item()
        assert st_s.main_steps <= st_v.main_steps
    finally:
        reloaded.disable_compiled_decode()
        reloaded.clear_pinned_inference_weights()

    # Verify attach_sequential_drafter + EAGLE-3 KL distillation rollout loss on frozen base
    reloaded.attach_sequential_drafter(mtp_depth=6, freeze_base=True)
    assert reloaded.config.mtp_depth == 6
    trainable_keys = [k for k, _ in tree_flatten(reloaded.trainable_parameters())]
    assert trainable_keys and all(k.startswith("mtp_drafter.") for k in trainable_keys)
    xb = _tokens(2, 32, seed=506)
    out = reloaded(xb, use_static_capacity=False)
    labels = mx.concatenate([xb[:, 1:], mx.zeros((2, 1), dtype=mx.int32)], axis=1)
    lmask = mx.concatenate([mx.ones((2, 31), dtype=mx.bool_), mx.zeros((2, 1), dtype=mx.bool_)], axis=1)
    kl_loss = reloaded.mtp_drafter.rollout_loss(
        mx.stop_gradient(out.decoder_hidden),
        labels,
        lmask,
        reloaded.byte_embeddings,
        reloaded.output_head,
        steps=6,
        target_logits=mx.stop_gradient(out.logits),
        distill_alpha=0.7,
        self_draft_mix=0.5,
    )
    mx.eval(kl_loss)
    assert math.isfinite(float(kl_loss.item())) and float(kl_loss.item()) > 0.0


def test_fused_training_kernels_parity() -> None:
    """Verify exact forward + backward parity of path_causal_softmax, Mamba-3 pre/post, and packed RFMoE."""
    import mlx.nn as nn

    from hnet import mlx_kernels as hk
    from hnet.mlx_layers import MLXTernaryMamba3Block
    from mlx_model import MLXBitNetConfig, MLXRFMoE, _rfmoe_defer_ema
    from mlx_path_kernel import path_causal_softmax

    mx.random.seed(123)

    # 1. path_causal_softmax (both N <= 256 register path and N > 256 loop path)
    for n in (48, 272):
        qk = mx.random.normal((2, 2, n, n)).astype(mx.float32)
        corr = mx.random.normal((2, 2, n, n)).astype(mx.float32) * 0.25
        pref = -mx.cumsum(mx.abs(mx.random.normal((2, 2, n)).astype(mx.float32)) * 0.05, axis=-1)
        go = mx.random.normal((2, 2, n, n)).astype(mx.float32)
        sc = 64.0**-0.5

        def _ref_sm(a, b, p):
            keep = mx.tril(mx.ones((n, n), dtype=mx.bool_))
            l = mx.where(keep, (a - b) * sc + p[..., :, None] - p[..., None, :], -1e9)
            return mx.softmax(l, axis=-1)

        out_r = _ref_sm(qk, corr, pref)
        out_f = path_causal_softmax(qk, corr, pref, sc, mx.float32)
        _, gr = mx.value_and_grad(lambda a, b, p: mx.sum(_ref_sm(a, b, p) * go), argnums=(0, 1, 2))(qk, corr, pref)
        _, gf = mx.value_and_grad(
            lambda a, b, p: mx.sum(path_causal_softmax(a, b, p, sc, mx.float32) * go), argnums=(0, 1, 2)
        )(qk, corr, pref)
        mx.eval(out_r, out_f, gr, gf)
        assert float(mx.max(mx.abs(out_r - out_f)).item()) < 1e-5
        for a, b in zip(gr, gf):
            assert float(mx.max(mx.abs(a - b)).item()) < 2e-4

    # 2. Mamba-3 mamba3_split_silu + per-head mamba3_gated_rmsnorm exact FP32 parity
    for gsize in (32, 64, None):
        y_k = mx.random.normal((2, 33, 256)).astype(mx.float32)
        z_k = mx.random.normal((2, 33, 256)).astype(mx.float32)
        w_k = (mx.ones((256,), dtype=mx.float32) + 0.1 * mx.random.normal((256,)).astype(mx.float32))
        dout_k = mx.random.normal((2, 33, 256)).astype(mx.float32)

        def _gn_ref(yi, zi, wi):
            gs = 256 if gsize is None else gsize
            nh = 256 // gs
            g = (yi * nn.silu(zi)).reshape(2, 33, nh, gs)
            out = (mx.fast.rms_norm(g, None, 1e-6) * wi.reshape(1, 1, nh, gs)).reshape(yi.shape)
            return mx.sum(out * dout_k)

        def _gn_fused(yi, zi, wi):
            out = hk.mamba3_gated_rmsnorm(yi, zi, wi, group_size=gsize, eps=1e-6)
            return mx.sum(out * dout_k)

        lr_gn, gr_gn = mx.value_and_grad(_gn_ref, argnums=(0, 1, 2))(y_k, z_k, w_k)
        lf_gn, gf_gn = mx.value_and_grad(_gn_fused, argnums=(0, 1, 2))(y_k, z_k, w_k)
        mx.eval(lr_gn, lf_gn, gr_gn, gf_gn)
        assert abs(float(lr_gn.item()) - float(lf_gn.item())) < 1e-4
        for a, b in zip(gr_gn, gf_gn):
            assert float(mx.max(mx.abs(a - b)).item()) < 1e-4

    cfg = TernaryHNetConfig(
        stage_dims=(64, 96),
        encoder_layers=(1,),
        decoder_layers=(1,),
        target_ratios=(2.0,),
        mamba_d_state=16,
        mamba_head_dim=32,
        mamba_chunk_size=16,
        mixer="mamba3",
    )
    mb = MLXTernaryMamba3Block(64, config=cfg)
    mx.eval(mb.parameters())
    x = mx.random.normal((2, 32, 64)).astype(mx.float32)
    g = mx.random.normal((2, 32, 64)).astype(mx.float32)
    out_f, grads_f = nn.value_and_grad(mb, lambda a: mx.sum(mb(a) * g))(x)
    mx.eval(out_f, grads_f)
    orig_en = hk.enabled
    hk.enabled = lambda: False
    try:
        out_r, grads_r = nn.value_and_grad(mb, lambda a: mx.sum(mb(a) * g))(x)
        mx.eval(out_r, grads_r)
    finally:
        hk.enabled = orig_en
    assert abs(float(out_f.item()) - float(out_r.item())) < 1e-4
    for (_, a), (_, b) in zip(tree_flatten(grads_f), tree_flatten(grads_r)):
        assert float(mx.max(mx.abs(a - b)).item()) < 5e-4

    # 3. Packed RFMoE forward + backward parity (Hadamard=True, Hadamard=False, d=0, unaligned T)
    for D, E, E_dim, R, B, M, mode in [
        (128, 4, 128, 32, 4, 40, "d25"),   # Hadamard=True, T=160
        (128, 4, 192, 32, 4, 40, "d25"),   # Hadamard=False, T=160
        (128, 4, 128, 32, 4, 40, "d0"),    # Zero active experts
        (128, 4, 128, 32, 1, 137, "d100"), # Unaligned T=137, all active
    ]:
        mcfg = MLXBitNetConfig(
            hidden_size=D,
            num_attention_heads=4,
            use_rfmoe=True,
            rfmoe_num_experts=E,
            rfmoe_expert_dim=E_dim,
            rfmoe_rank=R,
            rfmoe_theta=0.01,
            rfmoe_backend="metal",
            rfmoe_norm_scores=True,
        )
        moe = MLXRFMoE(mcfg)
        mx.eval(moe.parameters())
        xm = mx.random.normal((B, M, D)).astype(mx.float32) * 0.5
        gm_o = mx.random.normal((B, M, D)).astype(mx.float32)
        tok = _rfmoe_defer_ema.set(True)
        try:
            _, _, sr = moe._scores_with_raw(xm.reshape(-1, D))
            mx.eval(sr)
            if mode == "d0":
                moe.bank.bias = mx.full((E,), 1e3, dtype=mx.float32)
            elif mode == "d100":
                moe.bank.bias = mx.zeros((E,), dtype=mx.float32)
            else:
                moe.bank.bias = mx.array(np.quantile(np.asarray(sr), 0.75, axis=1), dtype=mx.float32)
            mx.eval(moe.bank.bias)
            ym = moe._metal_forward(xm)[0]
            yh = moe._host_forward_arrays(xm)[0]
            _, g_m = nn.value_and_grad(moe, lambda a: mx.sum(moe._metal_forward(a)[0] * gm_o))(xm)
            _, g_h = nn.value_and_grad(moe, lambda a: mx.sum(moe._host_forward_arrays(a)[0] * gm_o))(xm)
            mx.eval(ym, yh, g_m, g_h)
            assert float(mx.max(mx.abs(ym - yh)).item()) < 1e-4
            for (k, a), (_, b) in zip(tree_flatten(g_m), tree_flatten(g_h)):
                rel = float(mx.mean(mx.abs(a - b)).item()) / (float(mx.mean(mx.abs(b)).item()) + 1e-6)
                assert rel < 1e-3, f"{mode} E_dim={E_dim} grad {k} rel={rel}"
        finally:
            _rfmoe_defer_ema.reset(tok)


def test_long_context_infini_flushes_and_seq_schedule(tmp_path) -> None:
    """Long-context training trains Infini memory across window flushes and ramps seq_len at constant bytes/step."""
    import math
    import mlx.nn as nn
    from benchmarks.long_horizon_2v3 import evaluate_passkey_recall
    from hnet.mlx_train import build_seq_len_schedule
    from mlx_model import MLXBitNetConfig, MLXPaTHAttention

    # 1. Leading full-window batching + trailing remainder exact FP32 parity (128+128+72 style -> 16+16+8)
    mx.random.seed(11)
    pcfg = MLXBitNetConfig(
        hidden_size=64,
        num_attention_heads=4,
        path_window_size=16,
        use_hadamard=True,
    )
    attn = MLXPaTHAttention(pcfg)
    mx.eval(attn.parameters())
    x = mx.random.normal((2, 40, 64)).astype(mx.float32)  # bounds: (0,16), (16,32), (32,40)
    seg = mx.zeros((2, 40), dtype=mx.int32)
    z_m = mx.zeros((2, 4, 16, 16), dtype=mx.float32)
    z_z = mx.zeros((2, 4, 16), dtype=mx.float32)
    z_i = mx.zeros((2,), dtype=mx.bool_)
    out_batched, *_ = attn.forward_arrays(
        x, seg, z_m, z_z, z_i, update_memory=True, skip_empty_first=True, skip_final_update=True
    )
    # Force unbatched via non-None token_gate=ones (identical algebra, bypasses _batched_path_chunks)
    out_unbatched, *_ = attn.forward_arrays(
        x,
        seg,
        z_m,
        z_z,
        z_i,
        update_memory=True,
        token_gate=mx.ones((2, 40), dtype=mx.float32),
        skip_empty_first=True,
        skip_final_update=True,
    )
    mx.eval(out_batched, out_unbatched)
    assert float(mx.max(mx.abs(out_batched - out_unbatched)).item()) < 1e-4

    # 2. Infini memory_gate gets non-zero gradients when M > path_window_size, zero when M <= path_window_size
    def _loss_with_win(win_size: int) -> float:
        mx.random.seed(17)
        c = bitloom_config(
            num_stages=2,
            stage_dims=(32, 48, 64),
            encoder_layers=(1, 1),
            decoder_layers=(1, 1),
            target_ratios=(2.0, 2.0),
            stage_capacity_factors=(1.25, 1.05),
            capacity_align=8,
            mamba_d_state=8,
            mamba_head_dim=16,
            mamba_chunk_size=16,
            n_layers_main=3,
            n_heads_main=4,
            ffn_multiplier_main=2.0,
            byte_ngram_embeddings=False,
            core_engram=False,
        )
        mc = main_config_for(c, num_loops=1, path_window_size=win_size)
        m = build_bitloom(c, mc, adaptive_looping=False, mod_loop_capacity=None, hidden_loop_gate=False)
        mx.eval(m.parameters())
        toks = _tokens(2, 256, seed=31)
        _, grads = nn.value_and_grad(
            m, lambda t: mx.mean(nn.losses.cross_entropy(m(t[:, :-1], use_static_capacity=True).logits, t[:, 1:]))
        )(toks)
        mx.eval(grads)
        mg_grads = [
            float(mx.max(mx.abs(v)).item())
            for k, v in tree_flatten(grads)
            if k.endswith("memory_gate")
        ]
        assert mg_grads
        return max(mg_grads)

    assert _loss_with_win(win_size=256) == 0.0  # M_cap < 256 -> zero Infini flushes
    assert _loss_with_win(win_size=16) > 1e-7   # M_cap > 16  -> active multi-window Infini gradients!

    # 3. Multi-stage seq_len_schedule with constant-bytes microbatch scaling (128 -> 256 -> 512)
    mx.random.seed(21)
    sched = build_seq_len_schedule([128, 256, 512])
    cfg = bitloom_config(
        num_stages=2,
        stage_dims=(32, 48, 64),
        encoder_layers=(1, 1),
        decoder_layers=(1, 1),
        target_ratios=(2.0, 2.0),
        stage_capacity_factors=(1.25, 1.05),
        capacity_align=8,
        mamba_d_state=8,
        mamba_head_dim=16,
        mamba_chunk_size=16,
        n_layers_main=3,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
        byte_ngram_embeddings=False,
        core_engram=False,
    )
    mcfg = main_config_for(cfg, num_loops=1, path_window_size=16)
    model = build_bitloom(
        cfg,
        mcfg,
        checkpoint_activations="attn",
        adaptive_looping=False,
        mod_loop_capacity=None,
        hidden_loop_gate=False,
    )
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    raw = (b"Long context training with Infini-attention flushes across PaTH windows.\n" * 64)
    cpath = write_byte_corpus(tmp_path / "long_ctx.txt", raw)
    corpus = ByteCorpus([cpath], seq_len=512, offset=cfg.offset)
    tr = MLXHNetTrainer(
        model,
        corpus,
        HNetTrainingConfig(
            steps=6,
            batch_size=1,
            grad_accumulation_steps=2,
            seq_len_schedule=sched,
            learning_rate=1e-3,
            fallback_learning_rate=3e-4,
            mud_eight_bit=True,
            compile_step=True,
            log_every=10,
            seed=7,
        ),
    )
    hist = tr.train(log_fn=lambda _: None)
    assert [int(r["active_seq_len"]) for r in hist] == [128, 128, 256, 256, 512, 512]
    assert [int(r["active_batch_size"]) for r in hist] == [4, 4, 2, 2, 1, 1]
    assert all(int(r["step_bytes"]) == 1024 for r in hist)
    assert all(0.0 < r["infini_gate_mean"] < 1.0 for r in hist)
    assert all(math.isfinite(r["loss"]) for r in hist)

    # 4. Cross-window passkey recall helper runs cleanly
    val_slices = {"text": [_tokens(2, 512, seed=99)]}
    pk = evaluate_passkey_recall(model, val_slices, seq_len=320, num_trials=2)
    assert pk["seq_len"] == 320 and math.isfinite(pk["recall_gain_bpb"])


def test_ultra_long_context_stage_checkpoint_and_doc_sep(tmp_path) -> None:
    """Verify -2.0 memory_gate init, outer stage checkpointing parity, doc_sep windowing, and 64K/128K schedules."""
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from hnet.data import ByteCorpus, write_byte_corpus
    from hnet.mlx_train import (
        HNetTrainingConfig,
        MLXHNetTrainer,
        auto_checkpoint_policy,
        default_long_context_schedule,
    )

    # 1. memory_gate initializes to -2.0 (sigmoid ~0.1192) to avoid ramp shock
    mx.random.seed(5)
    cfg = bitloom_config(
        num_stages=2,
        stage_dims=(32, 32, 64),
        encoder_layers=(2, 1),
        decoder_layers=(1, 1),
        target_ratios=(2.0, 2.0),
        stage_capacity_factors=(1.25, 1.05),
        capacity_align=8,
        mamba_d_state=8,
        mamba_head_dim=16,
        mamba_chunk_size=16,
        n_layers_main=3,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
        byte_ngram_embeddings=False,
        core_engram=False,
    )
    mcfg = main_config_for(cfg, num_loops=1, path_window_size=16, infini_memory_expand=32)
    ref = build_bitloom(
        cfg,
        mcfg,
        checkpoint_stages=False,
        adaptive_looping=False,
        mod_loop_capacity=None,
        hidden_loop_gate=False,
    )
    mx.eval(ref.parameters())
    for blk in ref.inner_main_network.backbone.blocks:
        mg = blk.attn.memory_gate
        mx.eval(mg)
        assert float(mx.max(mx.abs(mg + 2.0)).item()) < 1e-6
        assert blk.attn.memory_dim == 32

    # 2. checkpoint_stages=True matches checkpoint_stages=False exact loss and gradients
    ckpt_m = build_bitloom(
        cfg,
        mcfg,
        checkpoint_stages=True,
        adaptive_looping=False,
        mod_loop_capacity=None,
        hidden_loop_gate=False,
    )
    ckpt_m.update(ref.parameters())
    mx.eval(ckpt_m.parameters())
    toks = _tokens(2, 128, seed=19)

    def _loss(model, x):
        return mx.mean(nn.losses.cross_entropy(model(x[:, :-1], use_static_capacity=True).logits, x[:, 1:]))

    l_ref, g_ref = nn.value_and_grad(ref, lambda x: _loss(ref, x))(toks)
    l_ck, g_ck = nn.value_and_grad(ckpt_m, lambda x: _loss(ckpt_m, x))(toks)
    mx.eval(l_ref, l_ck, g_ref, g_ck)
    assert abs(float(l_ref.item()) - float(l_ck.item())) < 1e-5
    ref_flat = dict(tree_flatten(g_ref))
    ck_flat = dict(tree_flatten(g_ck))
    max_gdiff = max(
        float(mx.max(mx.abs(ref_flat[k] - ck_flat[k])).item()) for k in ref_flat
    )
    assert max_gdiff < 1e-4

    # set_checkpoint_stages toggles 'none' / 'stage0' / 'all' cleanly
    ckpt_m.set_checkpoint_stages(False)
    assert ckpt_m.checkpoint_stages == "none"
    assert ckpt_m.backbone.encoder.checkpoint_blocks is False
    assert ckpt_m.backbone.main_network.decoder.checkpoint_blocks is False
    ckpt_m.set_checkpoint_stages("stage0")
    assert ckpt_m.checkpoint_stages == "stage0"
    assert ckpt_m.backbone.encoder.checkpoint_blocks is True
    assert ckpt_m.backbone.decoder.checkpoint_blocks is True
    assert ckpt_m.backbone.main_network.encoder.checkpoint_blocks is False
    assert ckpt_m.backbone.main_network.decoder.checkpoint_blocks is False
    ckpt_m.set_checkpoint_stages(True)
    assert ckpt_m.checkpoint_stages == "all"
    assert ckpt_m.backbone.main_network.encoder.checkpoint_blocks is True

    # Hardware-aware auto_checkpoint_policy: zero checkpointing when RAM fits, surgical above 62%/80%
    c65 = bitloom_config(num_stages=3, d_main=512, n_layers_main=6)
    c600 = bitloom_config(num_stages=3, d_main=1024, n_layers_main=12)
    assert auto_checkpoint_policy(c65, batch_size=1, seq_len=65536, num_params=64_600_000, budget_gib=24.96)[:2] == ("none", False)
    assert auto_checkpoint_policy(c65, batch_size=1, seq_len=131072, num_params=64_600_000, budget_gib=24.96)[:2] == ("all", "every2")
    assert auto_checkpoint_policy(c600, batch_size=1, seq_len=16384, num_params=492_000_000, budget_gib=24.96)[:2] == ("none", False)
    assert auto_checkpoint_policy(c600, batch_size=1, seq_len=32768, num_params=492_000_000, budget_gib=24.96)[:2] == ("stage0", "every2")
    assert auto_checkpoint_policy(c600, batch_size=1, seq_len=65536, num_params=492_000_000, budget_gib=24.96)[:2] == ("all", "every2")
    # 256 GiB M5 Ultra (~192 GiB GPU budget): 600M @ 64K stays completely uncheckpointed!
    assert auto_checkpoint_policy(c600, batch_size=1, seq_len=65536, num_params=492_000_000, budget_gib=192.0)[:2] == ("none", False)

    # 3. ByteCorpus(doc_sep=b"\x00") drops short docs and never crosses NUL boundaries
    doc_short = b"short"
    doc_a = b"A" * 80
    doc_b = b"B" * 130
    sep_file = write_byte_corpus(tmp_path / "docs.bin", doc_short + b"\x00" + doc_a + b"\x00" + doc_b + b"\x00")
    dc = ByteCorpus([sep_file], seq_len=64, offset=4, doc_sep=b"\x00")
    # doc_short (5B) -> 0 windows; doc_a (80B) -> 1 window; doc_b (130B) -> 2 windows
    assert len(dc) == 3
    batch = dc.batch([0, 1, 2])["tokens"]
    assert int(batch.min()) >= 4 + ord("A")  # zero NUL (0x00) bytes leaked
    assert set(batch[0].tolist()) == {4 + ord("A")}
    assert set(batch[1].tolist()) == {4 + ord("B")}
    assert set(batch[2].tolist()) == {4 + ord("B")}

    # 4. Ultra-long default schedules (32K, 64K, 128K) and cur_batch <= 16 cap
    s32 = default_long_context_schedule(32768)
    s64 = default_long_context_schedule(65536)
    s128 = default_long_context_schedule(131072)
    assert [L for _, L in s32] == [1024, 4096, 16384, 32768]
    assert [L for _, L in s64] == [1024, 4096, 16384, 32768, 65536]
    assert [L for _, L in s128] == [1024, 4096, 16384, 65536, 131072]

    # Verify active_batch_config_at caps cur_batch <= 16 and preserves target step bytes
    raw_big = b"X" * 131072
    big_file = write_byte_corpus(tmp_path / "big.txt", raw_big)
    big_corpus = ByteCorpus([big_file], seq_len=65536, offset=cfg.offset)
    tr = MLXHNetTrainer(
        ckpt_m,
        big_corpus,
        HNetTrainingConfig(
            steps=50,
            batch_size=1,
            grad_accumulation_steps=1,
            seq_len_schedule=s64,
            compile_step=False,
        ),
    )
    assert tr.active_batch_config_at(0) == (1024, 16, 4)
    assert tr.active_batch_config_at(15) == (4096, 16, 1)
    assert tr.active_batch_config_at(25) == (16384, 4, 1)
    assert tr.active_batch_config_at(35) == (32768, 2, 1)
    assert tr.active_batch_config_at(45) == (65536, 1, 1)


def test_rfmoe_compact_gather_mm_and_path_seg_softmax() -> None:
    """Verify compact RFMoE packed_cap (BM=32 + Steel gather_mm) and segment-aware path_causal_softmax parity."""
    import math

    from mlx_path_kernel import path_causal_softmax
    from mlx_rfmoe_kernel import rfmoe_packed_forward

    # 1. Segment-aware path_causal_softmax forward + backward parity vs explicit FP32 softmax
    mx.random.seed(11)
    B, H, N = 2, 4, 64
    qk = mx.random.normal((B, H, N, N)).astype(mx.bfloat16) * 0.4
    corr = mx.random.normal((B, H, N, N)).astype(mx.bfloat16) * 0.1
    pref = mx.cumsum(-mx.abs(mx.random.normal((B, H, N))) * 0.05, axis=-1)
    seg = mx.array([[0] * 40 + [1] * 24, [0] * 50 + [1] * 14], dtype=mx.int32)
    scale = 64.0 ** -0.5
    dout = mx.random.normal((B, H, N, N)).astype(mx.bfloat16)
    mx.eval(qk, corr, pref, seg, dout)

    def _ref_sm(qk_i, corr_i, pref_i):
        keep = mx.tril(mx.ones((N, N), dtype=mx.bool_)) & (seg[:, None, :, None] == seg[:, None, None, :])
        logits = (qk_i.astype(mx.float32) - corr_i.astype(mx.float32)) * scale
        logits = logits + pref_i[..., :, None] - pref_i[..., None, :]
        logits = mx.where(keep, logits, -1e9)
        probs = mx.softmax(logits, axis=-1).astype(mx.bfloat16)
        return mx.sum(probs.astype(mx.float32) * dout.astype(mx.float32))

    def _ker_sm(qk_i, corr_i, pref_i):
        probs = path_causal_softmax(qk_i, corr_i, pref_i, scale, mx.bfloat16, segment_ids=seg)
        return mx.sum(probs.astype(mx.float32) * dout.astype(mx.float32))

    p_ref = mx.softmax(
        mx.where(
            mx.tril(mx.ones((N, N), dtype=mx.bool_)) & (seg[:, None, :, None] == seg[:, None, None, :]),
            (qk.astype(mx.float32) - corr.astype(mx.float32)) * scale + pref[..., :, None] - pref[..., None, :],
            -1e9,
        ),
        axis=-1,
    ).astype(mx.bfloat16)
    p_ker = path_causal_softmax(qk, corr, pref, scale, mx.bfloat16, segment_ids=seg)
    l_ref, g_ref = mx.value_and_grad(_ref_sm, argnums=(0, 1, 2))(qk, corr, pref)
    l_ker, g_ker = mx.value_and_grad(_ker_sm, argnums=(0, 1, 2))(qk, corr, pref)
    mx.eval(p_ref, p_ker, l_ref, l_ker, g_ref, g_ker)
    assert float(mx.max(mx.abs(p_ref.astype(mx.float32) - p_ker.astype(mx.float32))).item()) < 1e-2
    # Segment isolation: zero probability mass across segment boundary (row 40..63 attending to col 0..39)
    assert float(mx.max(mx.abs(p_ker[0, :, 40:, :40].astype(mx.float32))).item()) == 0.0
    for gr, gk in zip(g_ref, g_ker):
        assert float(mx.max(mx.abs(gr.astype(mx.float32) - gk.astype(mx.float32))).item()) < 2e-2

    # 2. Compact RFMoE packed_cap parity on BOTH 512 and 1024 widths
    for hidden_dim in (512, 1024):
        mx.random.seed(23)
        E, T, R = 4, 160, 32
        x = mx.random.normal((T, hidden_dim)).astype(mx.bfloat16) * 0.2
        z = mx.random.normal((E, T, R)).astype(mx.bfloat16) * 0.2
        gate = mx.maximum(mx.random.normal((E, T)).astype(mx.bfloat16) - 0.7, mx.array(0.0, dtype=mx.bfloat16))
        active = gate > 0.0
        bw = mx.random.normal((E, hidden_dim, R)).astype(mx.bfloat16) * 0.1
        uw = mx.random.normal((E, hidden_dim, hidden_dim)).astype(mx.bfloat16) * 0.05
        dw = mx.random.normal((E, hidden_dim, hidden_dim)).astype(mx.bfloat16) * 0.05
        dy = mx.random.normal((T, hidden_dim)).astype(mx.bfloat16)
        mx.eval(x, z, gate, active, bw, uw, dw, dy)
        total_act = int(mx.sum(active.astype(mx.int32)).item())
        compact_cap = max(64, ((total_act + 63) // 64) * 64)
        assert compact_cap * 2 <= E * T  # triggers Steel gather_mm on hidden_dim=1024

        def _run(cap_val):
            def _fn(x_i, z_i, g_i, b_i, u_i, d_i):
                out = rfmoe_packed_forward(
                    x_i, z_i, g_i, active, b_i, u_i, d_i,
                    hadamard_z=True, hadamard_exp=True, packed_cap=cap_val,
                )
                return mx.sum(out.astype(mx.float32) * dy.astype(mx.float32))
            return mx.value_and_grad(_fn, argnums=(0, 1, 2, 3, 4, 5))(x, z, gate, bw, uw, dw)

        v_full, g_full = _run(None)
        v_comp, g_comp = _run(compact_cap)
        mx.eval(v_full, v_comp, g_full, g_comp)
        assert abs(float(v_full.item()) - float(v_comp.item())) < 1e-1
        for gf, gc in zip(g_full, g_comp):
            diff = float(mx.max(mx.abs(gf.astype(mx.float32) - gc.astype(mx.float32))).item())
            scale_g = max(float(mx.max(mx.abs(gf.astype(mx.float32))).item()), 1.0)
            assert diff / scale_g < 5e-2

        # Clamped overflow safety: tiny packed_cap < total_act must produce finite outputs & grads
        v_tiny, g_tiny = _run(64)
        mx.eval(v_tiny, g_tiny)
        assert math.isfinite(float(v_tiny.item()))
        assert all(bool(mx.all(mx.isfinite(g)).item()) for g in g_tiny)


def test_fused_ngram_and_mamba3_pre_ssd_prep_parity() -> None:
    """Exact forward + backward parity for fused Byte N-Gram Engram (#3) and Mamba-3 pre-SSD prep (#4)."""
    from hnet import mlx_kernels
    from hnet.mlx_layers import (
        MLXByteNgramEmbedding,
        MLXCoreByteEngram,
        MLXTernaryMamba3Block,
        _rolling_byte_ngram_hashes,
        _rot_neg_phase_pair,
        _safe_cumsum,
    )
    import mlx.nn as nn

    # 1. Fused Byte N-Gram gather-sum (#1) and Core Engram byte_memory (#2): fwd + bwd parity
    for with_mask in (False, True):
        for with_hist in (False, True):
            mx.random.seed(101)
            B, L, V, D = 2, 48, 257, 32
            sizes = (3, 4, 5, 6)
            ids = mx.random.randint(4, 260, shape=(B, L), dtype=mx.int32)
            hist = mx.random.randint(4, 260, shape=(B, 5), dtype=mx.int32) if with_hist else None
            mask = (mx.arange(L)[None, :] < mx.array([[36], [42]])) if with_mask else None
            table = mx.random.normal((len(sizes) * V, D)).astype(mx.float32) * 0.1
            dy1 = mx.random.normal((B, L, D)).astype(mx.float32)
            dy2 = mx.random.normal((B, L, len(sizes) * D)).astype(mx.float32)
            mx.eval(ids, table, dy1, dy2)
            if hist is not None:
                mx.eval(hist)
            if mask is not None:
                mx.eval(mask)

            from hnet.ngram_hash import hash_bases
            bases = hash_bases(max(sizes))

            def _ref_sum(w):
                idx, val = _rolling_byte_ngram_hashes(ids, sizes, V, bases, history=hist, attention_mask=mask)
                off = (mx.arange(len(sizes), dtype=idx.dtype) * V)[:, None, None]
                g = mx.where(val[..., None], w[idx + off], 0.0)
                return mx.sum(mx.sum(g, axis=0) * dy1)

            def _ker_sum(w):
                out = mlx_kernels.ngram_embed_sum(ids, w, sizes, max_size=max(sizes), vocab_size=V, history=hist, attention_mask=mask)
                return mx.sum(out * dy1)

            v_r, g_r = mx.value_and_grad(_ref_sum)(table)
            v_k, g_k = mx.value_and_grad(_ker_sum)(table)
            mx.eval(v_r, g_r, v_k, g_k)
            assert abs(float(v_r.item()) - float(v_k.item())) < 1e-4
            assert float(mx.max(mx.abs(g_r - g_k)).item()) < 1e-4

            def _ref_core(w):
                idx, val = _rolling_byte_ngram_hashes(ids, sizes, V, bases, history=hist, attention_mask=mask)
                off = (mx.arange(len(sizes), dtype=idx.dtype) * V)[:, None, None]
                g = mx.where(val[..., None], w[idx + off], 0.0)
                mem = g.transpose(1, 2, 0, 3).reshape(B, L, len(sizes) * D).astype(mx.float32)
                return mx.sum(mem * dy2)

            def _ker_core(w):
                mem = mlx_kernels.core_engram_byte_memory(ids, w, sizes, vocab_size=V, history=hist, attention_mask=mask)
                return mx.sum(mem * dy2)

            v_cr, g_cr = mx.value_and_grad(_ref_core)(table)
            v_ck, g_ck = mx.value_and_grad(_ker_core)(table)
            mx.eval(v_cr, g_cr, v_ck, g_ck)
            assert abs(float(v_cr.item()) - float(v_ck.item())) < 1e-4
            assert float(mx.max(mx.abs(g_cr - g_ck)).item()) < 1e-4

    # 2. Fused Mamba-3 pre-SSD prep (#4): exact fwd + all 8 grads parity (masked & unmasked, FP32 & BF16)
    for use_mask in (False, True):
        mx.random.seed(202)
        B, L, N, H = 2, 64, 32, 8
        half = N // 2
        md = 2 * N + 2 * H + half
        eps = 1.1920928955078125e-07
        meta = mx.random.normal((B, L, md)).astype(mx.float32) * 0.4
        bw = mx.random.normal((N,)).astype(mx.float32) * 0.3 + 1.0
        cw = mx.random.normal((N,)).astype(mx.float32) * 0.3 + 1.0
        bb = mx.random.normal((N,)).astype(mx.float32) * 0.2 + 1.0
        cb = mx.random.normal((N,)).astype(mx.float32) * 0.2 + 1.0
        dtb = mx.random.normal((H,)).astype(mx.float32) * 0.2 - 1.5
        lamb = mx.random.normal((H,)).astype(mx.float32) * 0.2
        d_p = mx.random.normal((H,)).astype(mx.float32) * 0.2 + 1.0
        mask = (mx.arange(L)[None, :] < mx.array([[50], [60]])) if use_mask else None
        w_bt = mx.random.normal((B, L, N)).astype(mx.float32)
        w_ct = mx.random.normal((B, L, N)).astype(mx.float32)
        w_dt = mx.random.normal((B, L, H)).astype(mx.float32)
        w_we = mx.random.normal((B, L, H)).astype(mx.float32)
        w_dg = mx.random.normal((B, L, H)).astype(mx.float32)
        mx.eval(meta, bw, cw, bb, cb, dtb, lamb, d_p, w_bt, w_ct, w_dt, w_we, w_dg)

        def _ref_m3(m, b_w, c_w, b_b, c_b, dt_b, lam_b, d_par):
            br = m[..., :N]
            cr = m[..., N : 2 * N]
            dtr = m[..., 2 * N : 2 * N + H]
            lamr = m[..., 2 * N + H : 2 * N + 2 * H]
            thr = m[..., 2 * N + 2 * H :]
            bf = (br * mx.rsqrt(mx.mean(br * br, axis=-1, keepdims=True) + eps)) * b_w + b_b
            cf = (cr * mx.rsqrt(mx.mean(cr * cr, axis=-1, keepdims=True) + eps)) * c_w + c_b
            dt = nn.softplus(dtr + dt_b)
            lam = mx.sigmoid(lamr + lam_b)
            if mask is not None:
                dt = mx.where(mask[..., None], dt, 0.0)
            phi = mx.mean(dt, axis=-1, keepdims=True) * thr
            phase = _safe_cumsum(phi, axis=1)
            bt, ct = _rot_neg_phase_pair(bf, cf, phase)
            gam = lam * dt
            boa = (1.0 - lam) * dt
            w_next = mx.concatenate([boa[:, 1:, :], mx.zeros((B, 1, H), dtype=mx.float32)], axis=1)
            we = gam + w_next
            bc_dot = mx.sum(bf * cf, axis=-1)
            dg = gam * bc_dot[..., None] + d_par[None, None, :]
            return mx.sum(bt * w_bt) + mx.sum(ct * w_ct) + mx.sum(dt * w_dt) + mx.sum(we * w_we) + mx.sum(dg * w_dg)

        def _ker_m3(m, b_w, c_w, b_b, c_b, dt_b, lam_b, d_par):
            bt, ct, dt, we, dg, _ = mlx_kernels.mamba3_pre_ssd_prep(
                m, b_w, c_w, b_b, c_b, dt_b, lam_b, d_par,
                d_state=N, num_heads=H, out_dtype=mx.float32, attention_mask=mask, eps=eps,
            )
            return mx.sum(bt * w_bt) + mx.sum(ct * w_ct) + mx.sum(dt * w_dt) + mx.sum(we * w_we) + mx.sum(dg * w_dg)

        vr, gr = mx.value_and_grad(_ref_m3, argnums=(0, 1, 2, 3, 4, 5, 6, 7))(meta, bw, cw, bb, cb, dtb, lamb, d_p)
        vk, gk = mx.value_and_grad(_ker_m3, argnums=(0, 1, 2, 3, 4, 5, 6, 7))(meta, bw, cw, bb, cb, dtb, lamb, d_p)
        mx.eval(vr, gr, vk, gk)
        assert abs(float(vr.item()) - float(vk.item())) < 1e-3
        for idx_g, (g_ref, g_ker) in enumerate(zip(gr, gk)):
            err = float(mx.max(mx.abs(g_ref - g_ker)).item())
            assert err < 2e-3, f"grad[{idx_g}] mismatch (mask={use_mask}): {err}"


def test_latent_rfmoe_parity_cold_append_checkpoint_and_scaling_rule(tmp_path) -> None:
    """Latent-RFMoE + shared expert matches host/packed/M1, supports latent cold append, & scales at >=2048."""
    import mlx.nn as nn
    from hnet.mlx_main import bitloom_rfmoe_config
    from mlx_model import MLXRFMoE

    # 1. Scale-aware rule: full-width <2048, 4x Latent-RFMoE >=2048
    small = bitloom_rfmoe_config(512)
    mid = bitloom_rfmoe_config(1024)
    large = bitloom_rfmoe_config(2048)
    xlarge = bitloom_rfmoe_config(4096)
    assert small["rfmoe_latent_dim"] is None and small["rfmoe_num_experts"] == 12
    assert mid["rfmoe_latent_dim"] is None and mid["rfmoe_num_experts"] == 12
    assert large["rfmoe_latent_dim"] == 512 and large["rfmoe_shared_expert_dim"] == 512 and large["rfmoe_num_experts"] == 40
    assert xlarge["rfmoe_latent_dim"] == 1024 and xlarge["rfmoe_shared_expert_dim"] == 1024 and xlarge["rfmoe_num_experts"] == 40

    # 2. Metal packed vs host vs M=1 fused decode parity + gradients + Phase-4 latent cold append
    mx.random.seed(31)
    cfg = MLXBitNetConfig(
        hidden_size=128,
        num_attention_heads=4,
        intermediate_size=256,
        vocab_size=64,
        num_prelude_layers=1,
        num_recurrent_layers=1,
        num_coda_layers=1,
        num_loops=1,
        block_size=1,
        path_window_size=32,
        use_engram=False,
        use_rfmoe=True,
        rfmoe_num_experts=8,
        rfmoe_expert_dim=64,
        rfmoe_rank=32,
        rfmoe_latent_dim=64,
        rfmoe_shared_expert_dim=64,
        rfmoe_backend="metal",
        rfmoe_norm_scores=True,
    )
    moe = MLXRFMoE(cfg)
    moe.set_dtype(mx.bfloat16)
    mx.eval(moe.parameters())

    x = (mx.random.normal((2, 80, 128)) * 0.5).astype(mx.bfloat16)
    _, grads = nn.value_and_grad(moe, lambda m, inp: mx.mean(m(inp).astype(mx.float32) ** 2))(moe, x)
    mx.eval(grads)
    gflat = dict(tree_flatten(grads))
    for k in ("latent_down.weight", "latent_up.weight", "shared_up.weight", "shared_down.weight", "bank.a_gate", "bank.w_up", "bank.w_down"):
        assert float(mx.max(mx.abs(gflat[k])).item()) > 0.0, f"zero grad on {k}"

    moe.eval()
    y_metal = moe(x)
    moe.backend = "host"
    y_host = moe(x)
    moe.backend = "metal"
    mx.eval(y_metal, y_host)
    assert float(mx.max(mx.abs(y_metal.astype(mx.float32) - y_host.astype(mx.float32))).item()) < 5e-2

    x1 = x[:1, :1]
    moe.backend = "host"
    y1_host = moe(x1)
    moe.backend = "metal"
    moe.pin_stacked_weights(mx.bfloat16, prefer_packed=False)
    y1_m1 = moe(x1)
    mx.eval(y1_host, y1_m1)
    assert float(mx.max(mx.abs(y1_host.astype(mx.float32) - y1_m1.astype(mx.float32))).item()) < 5e-2
    moe.clear_pinned_stacked_weights()

    cold = moe.add_expert(bias=0.01)
    assert cold.w_up.weight.shape == (64, 64)
    assert cold.w_down.weight.shape == (64, 64)
    mx.eval(moe(x1))

    # 3. Full BitLoom checkpoint save/load round-trip
    hcfg = bitloom_config(
        num_stages=3,
        d_main=128,
        n_layers_main=4,
        mtp_depth=4,
        mamba_d_state=16,
        mamba_head_dim=32,
        mamba_chunk_size=16,
    )
    mcfg = main_config_for(
        hcfg,
        num_loops=2,
        path_window_size=32,
        use_rfmoe=True,
        rfmoe_num_experts=12,
        rfmoe_expert_dim=64,
        rfmoe_rank=32,
        rfmoe_latent_dim=64,
        rfmoe_shared_expert_dim=64,
        rfmoe_backend="metal",
    )
    model = build_bitloom(hcfg, mcfg, mod_loop_capacity=0.5, hidden_loop_gate=True)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    cp = write_byte_corpus(tmp_path / "latent.bin", b"latent rfmoe bitloom checkpoint test\n" * 64)
    tr = MLXHNetTrainer(
        model,
        ByteCorpus(cp, seq_len=64, offset=hcfg.offset),
        HNetTrainingConfig(steps=2, batch_size=2, compile_step=True, log_every=100),
    )
    tr.train(log_fn=lambda *_: None)
    cdir = tr.save(tmp_path / "ckpt")
    reloaded = load_hnet_model(cdir, dtype=mx.bfloat16)
    assert reloaded.inner_main_network.main_config.rfmoe_latent_dim == 64
    assert reloaded.inner_main_network.main_config.rfmoe_shared_expert_dim == 64
    toks = _tokens(1, 32, seed=9)
    o1, o2 = model(toks).logits, reloaded(toks).logits
    mx.eval(o1, o2)
    assert float(mx.max(mx.abs(o1 - o2)).item()) == 0.0









