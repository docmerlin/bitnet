"""Tests for plugging MLXBitNet into H-Net as the innermost main network."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from blt.mlx_data import ByteCorpus, write_byte_corpus
from hnet.config import TernaryHNetConfig
from hnet.mlx_generate import generate
from hnet.mlx_main import MLXBitNetMainNetwork, build_bitloom, build_hnet_bitnet, main_config_for
from hnet.mlx_model import MLXTernaryHNetModel
from hnet.mlx_train import HNetCMUD, HNetTrainingConfig, MLXHNetTrainer, load_hnet_model
from mlx.utils import tree_flatten
from mlx_model import MLXBitNet, MLXBitNetConfig


def _hnet_cfg(**overrides) -> TernaryHNetConfig:
    base = dict(
        stage_dims=(32, 64),
        encoder_layers=(2,),
        decoder_layers=(2,),
        target_ratios=(4.0,),
        mixer="mamba2",
        mamba_d_state=8,
        mamba_d_conv=4,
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


@pytest.mark.parametrize("stages", [1, 2])
@pytest.mark.parametrize("num_loops", [1, 2])
def test_hnet_bitnet_forward_and_causality(stages: int, num_loops: int) -> None:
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


@pytest.mark.parametrize("stages", [1, 2])
def test_hnet_bitnet_streaming_generate_matches_naive(stages: int) -> None:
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
    mx.random.seed(19)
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


def test_packed_ternary_outer_mamba2_pinning_parity_and_memory() -> None:
    from blt.mlx_layers import MLXHBitLinear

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
            learning_rate=2e-3,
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

    # Streaming generate (automatic MoD hard-skip) must match naive full-prefix decode bit-for-bit!
    prompt = _tokens(1, 12, seed=41)
    streamed, stats = generate(reloaded, prompt, max_new_bytes=10, eos_id=-1)
    mx.eval(streamed)
    assert stats.bytes_generated == 10
    assert stats.skipped_loops > 0

    seq = prompt
    for _ in range(10):
        out = reloaded(seq, use_static_capacity=False)
        nxt = mx.argmax(out.logits[:, -1:], axis=-1).astype(mx.int32)
        seq = mx.concatenate([seq, nxt], axis=1)
        mx.eval(seq)
    assert streamed[0].tolist() == seq[0].tolist()






