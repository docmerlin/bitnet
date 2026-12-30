"""Unit and behavioral tests for the MLX byte entropy model and patching rules."""

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from blt.config import TernaryBLTConfig
from blt.mlx_entropy_model import MLXByteEntropyModel
from blt.mlx_entropy_model import boundaries_by_count as mlx_boundaries_by_count
from blt.mlx_entropy_model import boundaries_from_entropy as mlx_boundaries
from blt.mlx_entropy_model import calibrate_threshold as mlx_calibrate
from blt.mlx_entropy_model import cap_patch_lengths as mlx_cap
from blt.mlx_entropy_model import next_byte_entropy as mlx_entropy
from blt.mlx_entropy_model import patch_lengths_from_starts as mlx_lengths
from blt.mlx_entropy_model import uniform_patch_lengths


def _config() -> TernaryBLTConfig:
    return TernaryBLTConfig(local_dim=32, global_dim=32, decoder_dim=32, n_heads_cross=4)


def _model(**kwargs) -> MLXByteEntropyModel:
    settings = dict(dim=32, num_layers=2, num_heads=4, max_seq_len=64)
    settings.update(kwargs)
    mx.random.seed(0)
    model = MLXByteEntropyModel(_config(), **settings)
    mx.eval(model.parameters())
    return model


def _tokens(batch=2, seq=24, seed=1):
    return np.random.default_rng(seed).integers(4, 260, size=(batch, seq)).astype(np.int32)


def test_next_byte_entropy_matches_numpy():
    rng = np.random.default_rng(2)
    logits = rng.standard_normal((2, 6, 260)).astype(np.float32) * 3
    shifted = logits - logits.max(axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    probs = np.exp(log_probs)
    expected = -(probs * log_probs).sum(axis=-1)
    actual = np.asarray(mlx_entropy(mx.array(logits)))
    assert np.abs(actual - expected).max() < 1e-5


@pytest.mark.parametrize(
    "threshold,relative",
    [(1.0, None), (None, 0.5), (0.5, 0.25)],
)
def test_boundary_rules_and_first_byte_invariant(threshold, relative):
    rng = np.random.default_rng(3)
    entropy = rng.uniform(0.0, 5.0, size=(3, 20)).astype(np.float32)
    starts = np.asarray(
        mlx_boundaries(mx.array(entropy), threshold=threshold, relative_threshold=relative)
    )
    assert starts.shape == entropy.shape
    assert np.all(starts[:, 0])
    # Verify exact global / relative decision rule on positions t >= 1.
    predicted = entropy[:, :-1]
    fires = np.ones_like(predicted, dtype=bool)
    if threshold is not None:
        fires &= predicted > threshold
    if relative is not None:
        rise = np.concatenate(
            [np.full((entropy.shape[0], 1), -np.inf, dtype=np.float32), predicted[:, 1:] - predicted[:, :-1]],
            axis=1,
        )
        fires &= rise > relative
    expected = np.concatenate([np.ones((entropy.shape[0], 1), dtype=bool), fires], axis=1)
    assert np.array_equal(starts, expected)


@pytest.mark.parametrize("max_patch_length", [1, 2, 3, 5, 16])
def test_cap_and_lengths_preserve_total_and_bound_width(max_patch_length):
    rng = np.random.default_rng(4)
    starts = rng.random((3, 32)) < 0.2
    starts[:, 0] = True

    capped = mlx_cap(mx.array(starts), max_patch_length)
    lengths = np.asarray(mlx_lengths(capped))
    assert np.all(lengths.sum(axis=1) == 32)
    assert lengths.max() <= max_patch_length


@pytest.mark.parametrize("cap", [0, 1, 3, 8])
def test_next_patch_decision_shares_capped_segmentation(monkeypatch, cap):
    model = _model()
    model.max_patch_length = cap
    entropy = mx.array([[0.0] * 17, [0.0, 9.0] + [0.0] * 15])
    monkeypatch.setattr(model, "entropy", lambda ids: entropy[:, :ids.shape[1]])
    tokens = mx.ones((2, 17), dtype=mx.int32)
    for cut in range(1, 17):
        lengths = model.predict_patch_lengths(tokens[:, :cut + 1], threshold=1.0)
        starts = mx.any(mx.cumsum(lengths, axis=1)[:, :-1] == cut, axis=1)
        assert np.array_equal(
            np.asarray(model.opens_new_patch(tokens[:, :cut], threshold=1.0)), np.asarray(starts)
        )
        if cap:
            assert int(mx.max(lengths)) <= cap


def test_calibration_is_monotonic_with_target_patch_size():
    model = _model()
    tokens = mx.array(_tokens(batch=4, seq=64, seed=5))
    thresholds = [
        mlx_calibrate(model, tokens, target_patch_size=target)
        for target in (2.0, 4.0, 8.0)
    ]
    assert thresholds[0] <= thresholds[1] <= thresholds[2]


def test_mlx_model_trains_down():
    config = _config()
    mx.random.seed(0)
    model = MLXByteEntropyModel(config, dim=32, num_layers=1, num_heads=4, max_seq_len=64)
    mx.eval(model.parameters())
    import mlx.optimizers as optim

    optimizer = optim.AdamW(learning_rate=3e-3)
    tokens = mx.array(_tokens(batch=4, seq=24, seed=6))
    loss_and_grad = mx.value_and_grad(lambda m: m.loss(tokens))

    first = float(model.loss(tokens))
    for _ in range(40):
        loss, grads = loss_and_grad(model)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state)
    assert float(loss) < first


def test_threshold_is_not_a_trainable_parameter():
    # It is calibration state, not something gradient descent should move.
    mlx_model = MLXByteEntropyModel(_config(), dim=32, num_layers=1, num_heads=4)
    names = {name for name, _ in tree_flatten(mlx_model.trainable_parameters())}
    assert not any("_threshold" in name for name in names)


def test_oversized_sequence_is_refused():
    model = MLXByteEntropyModel(_config(), dim=32, num_layers=1, num_heads=4, max_seq_len=16)
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        model(mx.zeros((1, 17), dtype=mx.int32))


def test_disabled_cap_is_identity():
    starts = mx.array([[True, False, True, False]])
    assert np.array_equal(np.asarray(mlx_cap(starts, 0)), np.asarray(starts))
    assert np.array_equal(np.asarray(mlx_cap(starts, -1)), np.asarray(starts))
    empty = mx.zeros((2, 0), dtype=mx.bool_)
    assert np.array_equal(np.asarray(mlx_cap(empty, 4)), np.asarray(empty))


@pytest.mark.parametrize("seq_len,num_patches", [(1, 1), (8, 1), (8, 8), (10, 3), (64, 16), (7, 4)])
def test_fixed_count_widths_match_positional_starts(seq_len, num_patches):
    dummy = mx.zeros((3, seq_len))
    expected = mlx_lengths(mlx_boundaries_by_count(dummy, num_patches))
    actual = uniform_patch_lengths(3, seq_len, num_patches)
    assert np.array_equal(np.asarray(actual), np.asarray(expected))
    assert np.all(np.asarray(actual).sum(axis=1) == seq_len)
    widths = np.asarray(actual)[0]
    assert widths.max() - widths.min() <= 1


def test_predict_patch_lengths_fixed_count_skips_entropy(monkeypatch):
    model = _model()
    tokens = mx.array(_tokens(seq=16))

    def boom(_ids):
        raise AssertionError("fixed-count mode must not run entropy")

    monkeypatch.setattr(model, "entropy", boom)
    lengths = np.asarray(model.predict_patch_lengths(tokens, num_patches=4))
    assert lengths.shape == (2, 4)
    assert np.all(lengths.sum(axis=1) == 16)
