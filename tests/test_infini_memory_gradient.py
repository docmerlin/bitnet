"""Infini memory must be trainable, and the PaTH window knob must not lie."""

import mlx.core as mx
import pytest

from config import effective_path_window
from mlx_model import MLXBitNetConfig, MLXPaTHAttention


BATCH, HEADS, CHUNK, HEAD_DIM = 2, 4, 32, 32


def test_effective_path_window_is_capped_by_block_size():
    # The regression that made the path-window ablation measure nothing: at seq
    # 1024 with 16 blocks, windows of 64 and 1024 produce the same 64-wide chunk.
    narrow, wide = (
        effective_path_window(path_window_size=size, block_size=16, sequence_length=1024)
        for size in (64, 1024)
    )
    assert narrow == wide == 64
    # It does bind once the block count leaves room for it.
    assert effective_path_window(path_window_size=128, block_size=4, sequence_length=1024) == 128


@pytest.mark.parametrize("delta_rule", [True, False])
def test_mlx_memory_write_path_is_differentiable(delta_rule):
    config = MLXBitNetConfig(
        hidden_size=128,
        num_attention_heads=HEADS,
        vocab_size=256,
        block_size=4,
        path_window_size=1024,
        infini_delta_rule=delta_rule,
    )
    attention = MLXPaTHAttention(config)
    keys = mx.random.normal((BATCH, HEADS, CHUNK, HEAD_DIM))
    values = mx.random.normal((BATCH, HEADS, CHUNK, HEAD_DIM))
    queries = mx.random.normal((BATCH, HEADS, CHUNK, HEAD_DIM))
    rows = mx.ones((BATCH,), dtype=mx.bool_)

    def loss(keys, values):
        memory_m, memory_z, _ = attention._next_memory(
            keys,
            values,
            rows,
            mx.zeros((BATCH, HEADS, HEAD_DIM, HEAD_DIM)),
            mx.zeros((BATCH, HEADS, HEAD_DIM)),
            mx.zeros((BATCH,), dtype=mx.bool_),
        )
        return attention._retrieve_memory(queries, memory_m, memory_z).square().mean()

    key_grad, value_grad = mx.grad(loss, argnums=(0, 1))(keys, values)
    mx.eval(key_grad, value_grad)
    # Detaching the carry here leaves only sigma(Q) trainable, which turns the
    # memory into a fixed content-free blur.
    assert float(mx.abs(key_grad).mean()) > 0.0
    assert float(mx.abs(value_grad).mean()) > 0.0


def test_mlx_infini_decay_multiscale_grad_freeze_and_decode_parity():
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    mx.random.seed(123)
    cfg = MLXBitNetConfig(
        hidden_size=64,
        num_attention_heads=4,
        vocab_size=256,
        block_size=1,
        path_window_size=8,
        infini_decay=True,
    )
    attn = MLXPaTHAttention(cfg)
    mx.eval(attn.parameters())
    gammas = mx.sigmoid(attn.memory_decay)
    mx.eval(gammas)
    # Multi-scale init spans recency (~0.70) to near-lossless (~0.999)
    assert float(gammas[0].item()) < 0.75
    assert float(gammas[-1].item()) > 0.998

    # Needs >= 3 windows (24 > 2*8) so window 1 flushes decayed prior from window 0
    # and window 2 reads it.
    x = mx.random.normal((2, 24, 64))
    _, grads = nn.value_and_grad(attn, lambda m, inp: m(inp).square().mean())(attn, x)
    mx.eval(grads)
    g_decay = dict(tree_flatten(grads))["memory_decay"]
    assert float(mx.max(mx.abs(g_decay)).item()) > 0.0

    # Frozen mode excludes memory_decay from trainable parameters
    cfg_frozen = MLXBitNetConfig(
        hidden_size=64,
        num_attention_heads=4,
        vocab_size=256,
        block_size=1,
        path_window_size=8,
        infini_decay=True,
        infini_decay_freeze=True,
    )
    attn_f = MLXPaTHAttention(cfg_frozen)
    assert "memory_decay" not in dict(tree_flatten(attn_f.trainable_parameters()))

    # Prefill vs incremental decode parity across multiple decayed flushes
    x1 = x[:1]
    c_pre = attn.new_inference_cache(batch_size=1)
    y_pre = attn.prefill(x1, c_pre, update_memory=True)
    c_inc = attn.new_inference_cache(batch_size=1)
    ys = [attn.incremental(x1[:, t : t + 1], c_inc, update_memory=True) for t in range(x1.shape[1])]
    y_inc = mx.concatenate(ys, axis=1)
    mx.eval(y_pre, y_inc, c_pre.memory_m, c_inc.memory_m)
    assert float(mx.max(mx.abs(y_pre - y_inc)).item()) < 1e-4
    assert float(mx.max(mx.abs(c_pre.memory_m - c_inc.memory_m)).item()) < 1e-4

