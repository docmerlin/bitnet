"""Whole-model contract tests for the MLX BLT student."""

import mlx.core as mx
import numpy as np
import pytest

from blt.config import TernaryBLTConfig
from blt.mlx_model import MLXTernaryBLTModel


def _config(**overrides) -> TernaryBLTConfig:
    base = dict(
        local_dim=64,
        global_dim=64,
        decoder_dim=64,
        n_layers_local_encoder=2,
        n_layers_global=2,
        n_layers_local_decoder=2,
        n_heads_local_encoder=4,
        n_heads_global=4,
        n_heads_local_decoder=4,
        n_heads_cross=4,
        local_window=None,
        patch_size=4,
    )
    base.update(overrides)
    return TernaryBLTConfig(**base)


def _model(config: TernaryBLTConfig) -> MLXTernaryBLTModel:
    mx.random.seed(0)
    mlx_model = MLXTernaryBLTModel(config)
    mx.eval(mlx_model.parameters())
    return mlx_model


def _tokens(config, batch=2, seq=16):
    rng = np.random.default_rng(1)
    return rng.integers(config.offset, config.offset + 256, size=(batch, seq)).astype(np.int32)


@pytest.mark.parametrize("cross_attn_k", [1, 2, 4])
@pytest.mark.parametrize(
    "dims",
    [
        dict(),  # uniform widths, no projections
        dict(local_dim=32, global_dim=64, decoder_dim=32),  # every projection live
        dict(local_dim=64, global_dim=32, decoder_dim=64),
    ],
)
def test_full_forward_shapes_and_finite(dims, cross_attn_k):
    config = _config(cross_attn_k=cross_attn_k, **dims)
    mlx_model = _model(config)
    tokens = _tokens(config)

    actual = mlx_model(mx.array(tokens))
    mx.eval(
        actual.logits,
        actual.encoder_hidden,
        actual.encoder_patches,
        actual.global_hidden,
        actual.decoder_hidden,
    )

    assert actual.logits.shape == (2, 16, config.vocab_size)
    assert actual.encoder_hidden.shape == (2, 16, config.local_dim)
    assert actual.encoder_patches.shape == (2, 4, config.global_dim)
    assert actual.global_hidden.shape == (2, 4, config.global_dim)
    assert actual.decoder_hidden.shape == (2, 16, config.decoder_dim)
    assert bool(mx.all(mx.isfinite(actual.logits)).item())


def test_explicit_patch_lengths_are_preserved():
    config = _config()
    mlx_model = _model(config)
    tokens = _tokens(config, seq=12)
    lengths = np.array([[5, 3, 4], [2, 6, 4]], dtype=np.int32)

    actual = mlx_model(mx.array(tokens), patch_lengths=mx.array(lengths))
    mx.eval(actual.logits, actual.patch_lengths)
    assert actual.logits.shape == (2, 12, config.vocab_size)
    assert np.array_equal(np.asarray(actual.patch_lengths), lengths)


def test_padded_batch_zeroes_decoder_state():
    config = _config(pad_id=300)
    mlx_model = _model(config)
    tokens = _tokens(config, seq=16)
    tokens[1, 11:] = 300  # suffix padding on the second row only

    actual = mlx_model(mx.array(tokens))
    mx.eval(actual.logits, actual.decoder_hidden)
    assert bool(mx.all(mx.isfinite(actual.logits)).item())
    # Padded positions carry no decoder state.
    assert np.abs(np.asarray(actual.decoder_hidden)[1, 11:]).max() == 0.0


def test_interior_padding_is_refused():
    config = _config(pad_id=300)
    mlx_model = _model(config)
    tokens = _tokens(config, seq=16)
    mask = np.ones((2, 16), dtype=bool)
    mask[0, 5] = False  # hole, not a suffix
    with pytest.raises(ValueError, match="suffix-padded"):
        mlx_model(mx.array(tokens), attention_mask=mx.array(mask))


def test_mismatched_mask_shape_is_refused():
    config = _config()
    mlx_model = _model(config)
    with pytest.raises(ValueError, match="same shape as input_ids"):
        mlx_model(mx.array(_tokens(config)), attention_mask=mx.ones((2, 4), dtype=mx.bool_))


def test_byte_mtp_heads_match_selected_path():
    config = _config(mtp_depth=2)
    mlx_model = _model(config)
    tokens = _tokens(config)

    mlx_output = mlx_model(mx.array(tokens))
    actual = mlx_model.mtp_logits(mlx_output.decoder_hidden)
    selected = [
        mlx_model.selected_mtp_logits(mlx_output.decoder_hidden, mx.array(index, dtype=mx.int32))
        for index in range(config.mtp_depth)
    ]
    mx.eval(actual, selected)

    assert len(actual) == config.mtp_depth
    for mlx_logits, selected_logits in zip(actual, selected):
        assert mlx_logits.shape == (2, 16, config.vocab_size)
        assert mx.allclose(selected_logits, mlx_logits, rtol=1e-5, atol=1e-5).item()
