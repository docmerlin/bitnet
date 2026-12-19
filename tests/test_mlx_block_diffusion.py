"""Token diffusion: information boundaries, cache parity, and parallel decoding."""
import json

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np
import pytest

from mlx_block_diffusion import (
    BlockDiffusionConfig, TernaryBlockDiffusion, all_blocks_loss, attention_mask,
    corrupt_all_blocks, corrupt_block,
    evaluate, generate, load_checkpoint, masked_loss, save_checkpoint,
)


def tiny(positions="rope"):
    mx.random.seed(4)
    return TernaryBlockDiffusion(BlockDiffusionConfig(
        vocab_size=258, hidden_size=16, num_heads=2, intermediate_size=32,
        num_layers=2, token_block_size=4, max_seq_len=32, positions=positions))


def test_mask_is_causal_on_prefix_and_bidirectional_on_block():
    mask = attention_mask(5, 3).tolist()
    assert mask[0][1] == -float("inf")
    assert mask[2][3] == -float("inf")
    assert mask[3][4] == 0
    assert mask[4][0] == 0


def test_suffix_cannot_change_prefix_and_can_change_earlier_block_position():
    model = tiny()
    a, _ = model(mx.array([[1, 2, 3, 4, 5]]), 3)
    b, _ = model(mx.array([[1, 2, 3, 4, 8]]), 3)
    assert mx.allclose(a[:, :3], b[:, :3]).item()
    assert not mx.allclose(a[:, 3], b[:, 3]).item()


@pytest.mark.parametrize("positions", ["rope", "learned"])
def test_clean_cache_matches_full_forward_after_multiple_commits(positions):
    model = tiny(positions)
    _, cache = model(mx.array([[1, 2, 3]]), 3)
    _, cache = model(mx.array([[4, 5]]), 5, cache)
    cached, _ = model(mx.array([[258, 6, 258]]), 5, cache)
    full, _ = model(mx.array([[1, 2, 3, 4, 5, 258, 6, 258]]), 5)
    assert mx.allclose(cached, full[:, 5:], atol=2e-5, rtol=2e-5).item()
    # A denoising evaluation must not mutate the committed cache.
    assert cache[0][0].shape[2] == 5


def test_masked_loss_has_finite_nonzero_ternary_gradients():
    model = tiny()
    clean = mx.array([[1, 2, 3, 4, 5]])
    loss, grads = nn.value_and_grad(model, masked_loss)(
        model, clean, 2, mx.array([[258, 4, 258]]), mx.array([[True, False, True]]))
    assert mx.isfinite(loss).item()
    flat = dict(tree_flatten(grads))
    assert all(mx.all(mx.isfinite(g)).item() for g in flat.values())
    assert mx.any(flat["layers.0.qkv.weight"] != 0).item()
    zero = masked_loss(model, clean, 2, clean[:, 2:], mx.zeros((1, 3), dtype=mx.bool_))
    assert zero.item() == 0


def test_masked_loss_scores_exact_target_positions_and_no_visible_tokens():
    class FixedLogits(nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = mx.array([[[0., 1., 2.], [3., 0., 1.], [1., 4., 0.],
                                     [0., 2., 3.], [2., 1., 0.]]])

        def __call__(self, tokens, prefix_length):
            return self.logits, []

    net = FixedLogits()
    clean = mx.array([[1, 0, 2, 1, 0]])
    loss, grads = nn.value_and_grad(net, masked_loss)(
        net, clean, 1, mx.array([[3, 2, 3, 0]]), mx.array([[True, False, True, False]]))
    expected = ((mx.logsumexp(net.logits[0, 1]) - net.logits[0, 1, 0]) +
                (mx.logsumexp(net.logits[0, 3]) - net.logits[0, 3, 1])) / 2
    assert mx.allclose(loss, expected).item()
    gradient = grads["logits"]
    assert mx.all(gradient[:, [0, 2, 4]] == 0).item()
    assert gradient[0, 1, 0].item() < 0 and gradient[0, 3, 1].item() < 0


def test_masked_training_can_retrieve_ordered_context_with_distractors():
    # Guards against a finite-gradient model that only learns a token prior.
    mx.random.seed(1337)
    net = TernaryBlockDiffusion(BlockDiffusionConfig(
        vocab_size=16, hidden_size=64, num_heads=4, intermediate_size=128,
        num_layers=2, token_block_size=8, max_seq_len=48))
    optimizer = optim.Adam(learning_rate=0.001)
    value_grad = nn.value_and_grad(net, masked_loss)
    rng = np.random.default_rng(123)
    masked = mx.ones((32, 8), dtype=mx.bool_)
    corrupted = mx.full((32, 8), 16, dtype=mx.int32)
    for _ in range(120):
        prefix = rng.integers(0, 8, (32, 24), dtype=np.int32)
        suffix = np.repeat(prefix[:, -1:], 8, axis=1)
        clean = mx.array(np.concatenate([prefix, suffix], axis=1))
        loss, grads = value_grad(net, clean, 24, corrupted, masked)
        optimizer.update(net, grads)
        mx.eval(loss, net.parameters(), optimizer.state)
    # Fresh prefixes exclude memorization of the training sequences.
    prefix = rng.integers(0, 8, (256, 24), dtype=np.int32)
    inputs = mx.array(np.concatenate([prefix, np.full((256, 8), 16, dtype=np.int32)], axis=1))
    logits, _ = net(inputs, 24)
    accuracy = mx.mean(mx.argmax(logits[:, 24:], axis=-1) == mx.array(prefix[:, -1:]))
    assert accuracy.item() > 0.99


def test_corruption_keeps_unmasked_targets_and_never_outputs_mask_class():
    model = tiny()
    targets = mx.ones((32, 4), dtype=mx.int32)
    corrupted, masked = corrupt_block(targets, 258)
    assert mx.all(mx.where(masked, corrupted == 258, corrupted == targets)).item()
    logits, _ = model(corrupted, 0)
    assert logits.shape == (32, 4, 258)


@pytest.mark.parametrize("steps", [1, 2, 3, 8])
def test_parallel_generation_finishes_partial_blocks_and_counts_passes(steps):
    model = tiny()
    tokens, stats = generate(model, [1, 2], max_new_tokens=7, denoise_steps=steps)
    assert tokens[:2] == [1, 2]
    assert len(tokens) == 9
    assert all(0 <= t < 258 for t in tokens)
    assert stats["denoise_forwards"] == min(steps, 4) + min(steps, 3)
    assert stats["commit_forwards"] == 1
    assert stats["generated_tokens"] == 7


def test_eos_and_zero_output():
    model = tiny()
    tokens, _ = generate(model, [1], 4, 1)
    eos = tokens[1]
    stopped, stats = generate(model, [1], 4, 1, eos_id=eos)
    assert stopped == [1, eos]
    assert stats["generated_tokens"] == 1
    unchanged, stats = generate(model, [1], 0)
    assert unchanged == [1] and stats["denoise_forwards"] == 0


def test_checkpoint_round_trip(tmp_path):
    model = tiny()
    save_checkpoint(tmp_path, model, "byte", 258, 1)
    loaded, tokenizer = load_checkpoint(tmp_path)
    x = mx.array([[1, 258, 258]])
    assert mx.array_equal(model(x, 1)[0], loaded(x, 1)[0]).item()
    assert tokenizer.decode(tokenizer.encode("héllo")) == "héllo"


def test_invalid_context_and_steps_rejected():
    model = tiny()
    with pytest.raises(ValueError, match="max_seq_len"):
        generate(model, [1], 32)
    with pytest.raises(ValueError, match="positive steps"):
        generate(model, [1], 4, 0)


def test_heldout_metrics_are_finite_and_count_only_masked_tokens():
    model = tiny()
    metrics = evaluate(model, mx.arange(30), batches=2, batch_size=2)
    for rate, values in metrics.items():
        assert values["masked_ce"] > 0
        assert 0 <= values["masked_accuracy"] <= 1
        assert 0 <= values["masked_tokens"] <= 16
    assert metrics["1.0"]["masked_tokens"] == 16


@pytest.mark.parametrize("positions", ["rope", "learned"])
def test_all_blocks_loss_matches_per_block_inference_passes(positions):
    model = tiny(positions)
    mx.random.seed(9)
    clean = mx.random.randint(0, 258, (2, 16))
    corrupted, masked = corrupt_all_blocks(clean, 4, model.config.mask_id)
    masked = masked | (mx.arange(16) % 4 == 0)[None]  # every block has a target
    corrupted = mx.where(masked, model.config.mask_id, clean)
    total, count = 0.0, 0
    for start in range(0, 16, 4):
        tokens = mx.concatenate([clean[:, :start], corrupted[:, start:start + 4]], axis=1)
        logits, _ = model(tokens, start)
        losses = nn.losses.cross_entropy(logits[:, start:], clean[:, start:start + 4])
        total += mx.sum(losses * masked[:, start:start + 4]).item()
        count += mx.sum(masked[:, start:start + 4]).item()
    assert abs(all_blocks_loss(model, clean, corrupted, masked).item() - total / count) < 1e-5


def test_v1_checkpoint_without_positions_loads_as_learned(tmp_path):
    model = tiny("learned")
    save_checkpoint(tmp_path, model, "byte", 258, 1)
    config = json.loads((tmp_path / "config.json").read_text())
    del config["model"]["positions"]  # written before RoPE existed
    (tmp_path / "config.json").write_text(json.dumps(config))
    loaded, _ = load_checkpoint(tmp_path)
    assert loaded.config.positions == "learned"
    tokens = mx.array([[1, 2, 3, 4, 5]])
    assert mx.allclose(loaded(tokens, 3)[0], model(tokens, 3)[0]).item()
