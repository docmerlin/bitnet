"""Validate the matched AR baseline, not its speed on test hardware."""
import mlx.core as mx
import mlx.nn as nn
import pytest

from benchmark_block_diffusion import ar_generate, ar_loss, pin_weights
from mlx_block_diffusion import BlockDiffusionConfig, TernaryBlockDiffusion


def model():
    mx.random.seed(42)
    return TernaryBlockDiffusion(BlockDiffusionConfig(
        vocab_size=16, hidden_size=16, num_heads=2, intermediate_size=32,
        num_layers=2, token_block_size=4, max_seq_len=24))


def test_ar_cached_generation_matches_full_causal_recomputation():
    net = model()
    reference = [1, 2, 3]
    for _ in range(6):
        logits, _ = net(mx.array([reference]), len(reference))
        reference.append(mx.argmax(logits[0, -1]).item())
    generated, stats = ar_generate(net, [1, 2, 3], 6)
    assert generated == reference
    assert stats["generated_tokens"] == 6


def test_ar_loss_matches_shifted_causal_cross_entropy():
    net = model()
    clean = mx.array([[1, 2, 3, 4, 5]])
    logits, _ = net(clean[:, :-1], 4)
    expected = nn.losses.cross_entropy(logits, clean[:, 1:], reduction="mean")
    assert mx.allclose(ar_loss(net, clean), expected).item()


def test_pinning_dense_ternary_preserves_generation():
    net = model()
    before, _ = ar_generate(net, [1, 2], 6)
    pin_weights(net, True)
    after, _ = ar_generate(net, [1, 2], 6)
    assert before == after
    pin_weights(net, False)
    assert net.layers[0].qkv._pinned_dense is None


def test_ar_rejects_overlong_generation():
    with pytest.raises(ValueError):
        ar_generate(model(), [1, 2], 30)
