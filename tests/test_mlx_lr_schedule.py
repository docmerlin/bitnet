"""Shape of the LR multiplier for both schedules."""

from __future__ import annotations

import pytest

from mlx_train import lr_multiplier


TOTAL, WARMUP, COOLDOWN = 1000, 100, 400


def _wsd(step: int) -> float:
    return lr_multiplier(step, TOTAL, WARMUP, COOLDOWN, 0.1, "wsd")


def _cosine(step: int) -> float:
    return lr_multiplier(step, TOTAL, WARMUP, COOLDOWN, 0.1, "cosine")


def test_wsd_warms_up_holds_then_decays_to_the_floor() -> None:
    assert _wsd(0) == pytest.approx(0.01)
    assert _wsd(WARMUP - 1) == pytest.approx(1.0)
    # Plateau: every step between warmup and the decay sits at the peak rate.
    assert all(_wsd(step) == pytest.approx(1.0) for step in range(WARMUP, TOTAL - COOLDOWN))
    # Halfway through the decay is halfway between the peak and the 0.1 floor.
    assert _wsd(TOTAL - COOLDOWN // 2) == pytest.approx(0.55)
    # The tail lands on the floor, not on zero -- the last steps still learn.
    assert _wsd(TOTAL) == pytest.approx(0.1)


def test_cosine_still_decays_from_the_first_post_warmup_step() -> None:
    # The distinguishing property: cosine starts falling immediately, WSD does not.
    assert _cosine(WARMUP + 1) < 1.0
    assert _wsd(WARMUP + 1) == pytest.approx(1.0)


def test_wsd_holds_the_floor_past_the_end() -> None:
    assert _wsd(TOTAL * 2) == pytest.approx(0.1)


def test_hnet_learning_rate_at_defaults_to_wsd() -> None:
    from hnet.mlx_train import HNetTrainingConfig, learning_rate_at

    cfg = HNetTrainingConfig(steps=1000, warmup_steps=100, learning_rate=1e-3, wsd_decay_ratio=0.15)
    assert cfg.lr_schedule == "wsd"
    # Warmup
    assert learning_rate_at(0, cfg) == pytest.approx(1e-5)
    assert learning_rate_at(99, cfg) == pytest.approx(1e-3)
    # Stable plateau (steps 100..864)
    stable_end = 1000 - round(900 * 0.15)
    assert all(learning_rate_at(s, cfg) == pytest.approx(1e-3) for s in range(100, stable_end))
    # Linear cooldown to 0
    assert learning_rate_at(stable_end + (1000 - stable_end) // 2, cfg) < 1e-3
    assert learning_rate_at(1000, cfg) == pytest.approx(0.0)
    # Pure stable plateau when wsd_decay_ratio == 0
    flat_cfg = HNetTrainingConfig(steps=1000, warmup_steps=100, learning_rate=1e-3, wsd_decay_ratio=0.0)
    assert learning_rate_at(999, flat_cfg) == pytest.approx(1e-3)
    # Explicit cosine still decays immediately after warmup
    cos_cfg = HNetTrainingConfig(steps=1000, warmup_steps=100, learning_rate=1e-3, lr_schedule="cosine")
    assert learning_rate_at(101, cos_cfg) < 1e-3

