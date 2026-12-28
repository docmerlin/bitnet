"""Comprehensive unit, causality, streaming, training, and parity tests for H-Net."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
import pytest
import torch

from blt.mlx_data import ByteCorpus, write_byte_corpus
from hnet.config import TernaryHNetConfig
from hnet.mlx_generate import generate
from hnet.mlx_layers import (
    MLXChunkLayer,
    MLXDeChunkLayer,
    MLXMamba3State,
    MLXRoutingModule,
    MLXTernaryMamba3Block,
    mlx_ratio_loss,
    mlx_ste_ones,
)
from hnet.mlx_model import MLXTernaryHNetModel
from hnet.mlx_train import HNetCMUD, HNetTrainingConfig, MLXHNetTrainer, load_hnet_model
from hnet.model import TernaryHNetModel


def _tiny_cfg(**overrides) -> TernaryHNetConfig:
    defaults = dict(
        stage_dims=(32, 64),
        encoder_layers=(2,),
        decoder_layers=(2,),
        target_ratios=(4.0,),
        mixer="mamba3",
        mamba_d_state=8,
        mamba_expand=2,
        mamba_head_dim=16,
        mamba_chunk_size=16,
        stage_heads=(2,),
        local_window=16,
        n_layers_main=2,
        n_heads_main=4,
        ffn_multiplier_main=2.0,
        ffn_multiplier_stage=2.0,
        use_hadamard=True,
        capacity_factor=1.5,
        capacity_align=8,
    )
    defaults.update(overrides)
    return TernaryHNetConfig(**defaults)


def test_mamba3_ssd_chunked_matches_streaming_step() -> None:
    """Chunked Mamba-3 SSD (non-multiple of chunk_size) must match exact O(1) recurrent step()."""
    mx.random.seed(0)
    cfg = _tiny_cfg(mamba_chunk_size=16)
    block = MLXTernaryMamba3Block(32, config=cfg)
    seq_len = 37  # spans 3 chunks with 11 padded tail steps
    x = mx.random.normal((2, seq_len, 32))
    mx.eval(block.parameters(), x)

    y_full, full_state = block.prefill(x)
    mx.eval(y_full, full_state.ssm_state, full_state.prev_x, full_state.prev_b, full_state.phase)

    # Run step-by-step from zero state
    state = MLXMamba3State(
        ssm_state=mx.zeros((2, block.num_heads, block.head_dim, block.d_state)),
        prev_x=mx.zeros((2, block.num_heads, block.head_dim)),
        prev_b=mx.zeros((2, block.d_state)),
        phase=mx.zeros((2, block.half_state)),
    )
    outs = []
    for t in range(seq_len):
        y_t, state = block.step(x[:, t : t + 1], state)
        outs.append(y_t)
    y_step = mx.concatenate(outs, axis=1)
    mx.eval(y_step, state.ssm_state, state.prev_x, state.prev_b, state.phase)

    max_diff = float(mx.max(mx.abs(y_full - y_step)).item())
    state_diff = float(mx.max(mx.abs(full_state.ssm_state - state.ssm_state)).item())
    assert max_diff < 2e-4, f"SSD vs step mismatch: {max_diff}"
    assert state_diff < 2e-4, f"final SSM state mismatch: {state_diff}"

    # Also verify prefill(prefix) + step(suffix) matches full forward.
    split = 21
    y_pre, pre_state = block.prefill(x[:, :split])
    rest = []
    st = pre_state
    for t in range(split, seq_len):
        y_t, st = block.step(x[:, t : t + 1], st)
        rest.append(y_t)
    y_hybrid = mx.concatenate([y_pre, *rest], axis=1)
    mx.eval(y_hybrid)
    assert float(mx.max(mx.abs(y_full - y_hybrid)).item()) < 2e-4


def test_routing_module_properties_and_streaming() -> None:
    router = MLXRoutingModule(16)
    # Construct sequence: [a, a, -a, -a, b] where b is orthogonal to a.
    a = mx.zeros((1, 1, 16))
    a = mx.concatenate([mx.ones((1, 1, 1)), mx.zeros((1, 1, 15))], axis=-1)
    b_vec = mx.concatenate([mx.zeros((1, 1, 1)), mx.ones((1, 1, 1)), mx.zeros((1, 1, 14))], axis=-1)
    h = mx.concatenate([a, a, -a, -a, b_vec], axis=1)
    out = router(h)
    mx.eval(out.boundary_prob, out.boundary_mask, out.selected_prob)

    probs = out.boundary_prob[0].tolist()
    masks = out.boundary_mask[0].tolist()
    assert probs[0] == pytest.approx(1.0, abs=1e-6)
    assert probs[1] == pytest.approx(0.0, abs=1e-6)  # identical a -> a
    assert probs[2] == pytest.approx(1.0, abs=1e-6)  # opposite a -> -a
    assert probs[3] == pytest.approx(0.0, abs=1e-6)  # identical -a -> -a
    assert probs[4] == pytest.approx(0.5, abs=1e-6)  # orthogonal -a -> b
    assert masks == [True, False, True, False, True]

    # Streaming router.step must match batch forward identically.
    prev_q = None
    step_probs = []
    for t in range(h.shape[1]):
        p_t, _, _, prev_q = router.step(h[:, t : t + 1], prev_q)
        step_probs.append(float(p_t[0, 0].item()))
    assert step_probs == pytest.approx(probs, abs=1e-6)

    # Suffix padding mask clears p and b on padded positions.
    mask = mx.array([[True, True, True, False, False]])
    masked_out = router(h, attention_mask=mask)
    mx.eval(masked_out.boundary_prob, masked_out.boundary_mask)
    assert masked_out.boundary_prob[0, 3].item() == 0.0
    assert masked_out.boundary_mask[0, 4].item() is False


def test_dechunk_parallel_ema_matches_sequential_including_p_eq_1() -> None:
    """Parallel associative-scan EMA matches sequential recurrence even at p_k == 1.0."""
    mx.random.seed(1)
    dechunk = MLXDeChunkLayer()
    B, M, D = 2, 19, 12
    z = mx.random.normal((B, M, D))
    # Include exact 1.0 (zero decay), 0.5, and interior values.
    p_np = np.random.default_rng(1).uniform(0.5, 1.0, size=(B, M)).astype(np.float32)
    p_np[:, 0] = 1.0
    p_np[:, 5] = 1.0
    p_np[:, 12] = 0.5
    p = mx.array(p_np)
    token_idx = mx.broadcast_to(mx.arange(M, dtype=mx.int32)[None, :], (B, M))

    y_par = dechunk(z, p, token_idx)
    mx.eval(y_par)

    # Reference sequential EMA in numpy float64
    z_np = np.asarray(z)
    ref = np.zeros_like(z_np, dtype=np.float64)
    ref[:, 0] = z_np[:, 0]
    for k in range(1, M):
        pk = p_np[:, k : k + 1].astype(np.float64)
        ref[:, k] = pk * z_np[:, k] + (1.0 - pk) * ref[:, k - 1]
    assert np.allclose(np.asarray(y_par), ref, atol=1e-5)

    # Backward gradient through p must be finite even where p == 1.0.
    def loss_fn(p_in):
        return mx.sum(dechunk(z, p_in, token_idx) ** 2)

    grad_p = mx.grad(loss_fn)(p)
    mx.eval(grad_p)
    assert bool(mx.all(mx.isfinite(grad_p)).item())


def test_ratio_loss_minimum_and_gradient_direction() -> None:
    N = 4.0
    # At F = G = 1/N, ratio_loss == 1.0.
    b_opt = mx.array([[1, 0, 0, 0, 1, 0, 0, 0]], dtype=mx.bool_)
    p_opt = mx.full((1, 8), 0.25, dtype=mx.float32)
    val = float(mlx_ratio_loss(b_opt, p_opt, N).item())
    assert val == pytest.approx(1.0, abs=1e-6)

    # Over-selecting (F = 0.5 > 0.25): dL/dp > 0 pushes probabilities down.
    b_high = mx.array([[1, 1, 0, 0, 1, 1, 0, 0]], dtype=mx.bool_)
    g_high = mx.grad(lambda p: mlx_ratio_loss(b_high, p, N))(mx.full((1, 8), 0.5))
    mx.eval(g_high)
    assert float(mx.mean(g_high).item()) > 0.0

    # Under-selecting (F = 0.125 < 0.25): dL/dp < 0 pushes probabilities up.
    b_low = mx.array([[1, 0, 0, 0, 0, 0, 0, 0]], dtype=mx.bool_)
    g_low = mx.grad(lambda p: mlx_ratio_loss(b_low, p, N))(mx.full((1, 8), 0.125))
    mx.eval(g_low)
    assert float(mx.mean(g_low).item()) < 0.0

    # ste_ones forward == 1.0, backward == 1.0.
    x = mx.array([0.6, 0.8])
    assert mx.allclose(mlx_ste_ones(x), mx.ones_like(x)).item()
    gx = mx.grad(lambda v: mx.sum(mlx_ste_ones(v) * mx.array([2.0, 3.0])))(x)
    mx.eval(gx)
    assert mx.allclose(gx, mx.array([2.0, 3.0])).item()


@pytest.mark.parametrize("mixer", ["mamba3", "transformer"])
@pytest.mark.parametrize("stages", [1, 2])
def test_hnet_strict_causality(mixer: str, stages: int) -> None:
    """Mutating future bytes tokens[:, split:] must not alter logits[:, :split]."""
    mx.random.seed(42)
    if stages == 1:
        cfg = _tiny_cfg(mixer=mixer, capacity_factor=None)
    else:
        cfg = _tiny_cfg(
            mixer=mixer,
            stage_dims=(32, 48, 64),
            encoder_layers=(1, 1),
            decoder_layers=(1, 1),
            target_ratios=(2.0, 2.0),
            stage_heads=(2, 2),
            capacity_factor=None,
        )
    model = MLXTernaryHNetModel(cfg)
    tokens_a = mx.random.randint(4, 260, (1, 32), dtype=mx.int32)
    split = 17
    tail = (tokens_a[:, split:] + 7) % 256 + 4
    tokens_b = mx.concatenate([tokens_a[:, :split], tail], axis=1)

    out_a = model(tokens_a, use_static_capacity=False)
    out_b = model(tokens_b, use_static_capacity=False)
    mx.eval(out_a.logits, out_b.logits)

    diff = float(mx.max(mx.abs(out_a.logits[:, :split] - out_b.logits[:, :split])).item())
    assert diff < 1e-4, f"Future token leakage detected ({mixer}, stages={stages}): {diff}"


def test_hnet_router_receives_ce_gradients_end_to_end() -> None:
    """Router Q/K projections must receive non-zero gradients from pure CE loss via EMA + STE."""
    mx.random.seed(7)
    cfg = _tiny_cfg(capacity_factor=1.5)
    model = MLXTernaryHNetModel(cfg)
    tokens = mx.random.randint(4, 260, (2, 32), dtype=mx.int32)

    def ce_only_loss(toks):
        out = model(toks, use_static_capacity=True)
        return mx.mean(nn.losses.cross_entropy(out.logits[:, :-1], toks[:, 1:]))

    loss, grads = nn.value_and_grad(model, ce_only_loss)(tokens)
    mx.eval(loss, grads)
    flat = dict(tree_flatten(grads))

    for key in (
        "backbone.router.q_proj.weight",
        "backbone.router.k_proj.weight",
        "backbone.residual_proj.weight",
        "backbone.pad_dimension",
    ):
        assert key in flat, f"Missing gradient for {key}"
        g = flat[key]
        assert bool(mx.all(mx.isfinite(g)).item()), f"Non-finite gradient for {key}"
        assert float(mx.max(mx.abs(g)).item()) > 0.0, f"Zero gradient for {key}"


@pytest.mark.parametrize("mixer", ["mamba3", "transformer"])
@pytest.mark.parametrize("stages", [1, 2])
def test_hnet_streaming_generate_matches_naive_autoregressive(mixer: str, stages: int) -> None:
    """Streaming O(1) generate() must be bit-identical to full-prefix greedy decoding."""
    mx.random.seed(11)
    if stages == 1:
        cfg = _tiny_cfg(mixer=mixer, capacity_factor=None)
    else:
        cfg = _tiny_cfg(
            mixer=mixer,
            stage_dims=(32, 48, 64),
            encoder_layers=(1, 1),
            decoder_layers=(1, 1),
            target_ratios=(2.0, 2.0),
            stage_heads=(2, 2),
            capacity_factor=None,
        )
    model = MLXTernaryHNetModel(cfg)
    mx.eval(model.parameters())
    prompt = mx.array([[cfg.bos_id, 69, 70, 71, 72, 73, 74, 75]], dtype=mx.int32)
    n_new = 12

    stream_toks, stats = generate(model, prompt, max_new_bytes=n_new, eos_id=-1, pin_weights=True)

    # Naive full-prefix greedy decoding reference
    ref = prompt
    for _ in range(n_new):
        out = model(ref, use_static_capacity=False)
        nxt = mx.argmax(out.logits[:, -1:], axis=-1).astype(mx.int32)
        ref = mx.concatenate([ref, nxt], axis=1)
    mx.eval(stream_toks, ref)

    assert bool(mx.array_equal(stream_toks, ref).item()), (
        f"Streaming mismatch ({mixer}, stages={stages}): "
        f"stream={stream_toks[0].tolist()} vs ref={ref[0].tolist()}"
    )
    assert stats.bytes_generated == n_new


@pytest.mark.parametrize("mixer", ["transformer"])
@pytest.mark.parametrize("stages", [1, 2])
def test_hnet_mlx_torch_numerical_parity(mixer: str, stages: int) -> None:
    """Exact 1:1 parameter transfer between PyTorch and MLX H-Net matches to < 2e-4."""
    torch.manual_seed(123)
    if stages == 1:
        cfg = _tiny_cfg(mixer=mixer, capacity_factor=1.5)
    else:
        cfg = _tiny_cfg(
            mixer=mixer,
            stage_dims=(32, 48, 64),
            encoder_layers=(1, 1),
            decoder_layers=(1, 1),
            target_ratios=(2.0, 2.0),
            stage_heads=(2, 2),
            capacity_factor=1.5,
        )

    pt_model = TernaryHNetModel(cfg).eval()
    mx_model = MLXTernaryHNetModel(cfg)

    pt_state = {k: v.detach().cpu().numpy() for k, v in pt_model.state_dict().items()}
    mx_keys = {k for k, _ in tree_flatten(mx_model.parameters())}
    assert set(pt_state.keys()) == mx_keys, (
        f"Param name mismatch: pt_only={set(pt_state) - mx_keys}, mx_only={mx_keys - set(pt_state)}"
    )
    mx_model.load_weights([(k, mx.array(v)) for k, v in pt_state.items()], strict=True)
    mx.eval(mx_model.parameters())

    tokens_np = np.random.default_rng(123).integers(4, 260, size=(2, 24), dtype=np.int32)
    with torch.no_grad():
        pt_out = pt_model(torch.from_numpy(tokens_np).long(), use_static_capacity=True)
    mx_out = mx_model(mx.array(tokens_np, dtype=mx.int32), use_static_capacity=True)
    mx.eval(mx_out.logits, mx_out.total_ratio_loss)

    logit_diff = float(np.max(np.abs(pt_out.logits.numpy() - np.asarray(mx_out.logits))))
    ratio_diff = abs(float(pt_out.total_ratio_loss.item()) - float(mx_out.total_ratio_loss.item()))
    assert logit_diff < 2e-4, f"MLX vs PyTorch logit diff ({mixer}, stages={stages}): {logit_diff}"
    assert ratio_diff < 1e-5, f"MLX vs PyTorch ratio_loss diff: {ratio_diff}"


def test_hnet_mlx_trainer_compiled_learns_and_checkpoints(tmp_path) -> None:
    """Compiled MLXHNetTrainer with HNetCMUD decreases loss and round-trips checkpoints."""
    mx.random.seed(0)
    cfg = _tiny_cfg(capacity_factor=1.5, target_ratios=(4.0,))
    model = MLXTernaryHNetModel(cfg)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())

    # Verify HNetCMUD parameter routing excludes embeddings, output_head, router Q/K, residual_proj.
    for path, param in tree_flatten(model.trainable_parameters()):
        if path.endswith(("byte_embeddings.weight", "output_head.weight")):
            assert HNetCMUD._is_embedding_parameter(path, param)
            assert not HNetCMUD._is_mud_parameter(path, param)
        elif path.endswith(
            (".router.q_proj.weight", ".router.k_proj.weight", ".residual_proj.weight")
        ):
            assert not HNetCMUD._is_mud_parameter(path, param)

    corpus_path = write_byte_corpus(tmp_path / "toy.bin", ("The quick brown fox jumps! " * 40).encode("utf-8"))
    corpus = ByteCorpus(corpus_path, seq_len=32, offset=cfg.offset)
    trainer = MLXHNetTrainer(
        model,
        corpus,
        HNetTrainingConfig(
            steps=25,
            batch_size=4,
            learning_rate=4e-3,
            fallback_learning_rate=1e-3,
            warmup_steps=3,
            compile_step=True,
            log_every=100,
        ),
    )
    history = trainer.train(log_fn=lambda _: None)
    assert np.isfinite(history[-1]["loss"])
    assert history[-1]["ce_loss"] < history[0]["ce_loss"] * 0.75

    save_dir = trainer.save(tmp_path / "ckpt")
    reloaded = load_hnet_model(save_dir, dtype=mx.bfloat16)
    probe = mx.array(corpus.batch([0])["tokens"], dtype=mx.int32)
    out_orig = model(probe)
    out_load = reloaded(probe)
    mx.eval(out_orig.logits, out_load.logits)
    assert mx.array_equal(out_orig.logits, out_load.logits).item()
