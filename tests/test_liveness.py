"""Tests for the shadow liveness accumulator (ADR-053)."""
import math

from shieldcall.fusion.liveness import (
    LivenessAccumulator,
    LivenessConfig,
    loudness_contour_std,
)


def test_insufficient_until_min_chunks():
    acc = LivenessAccumulator()
    assert acc.update(4.0)[1] == "insufficient"
    assert acc.update(4.0)[1] == "insufficient"
    assert acc.update(4.0)[1] == "warn"


def test_negative_cap_is_asymmetric():
    acc = LivenessAccumulator()
    for _ in range(20):
        s, _, _ = acc.update(-4.0)
    assert s == -2.0


def test_positive_cap():
    acc = LivenessAccumulator()
    for _ in range(20):
        s, _, _ = acc.update(4.0)
    assert s == 8.0


def test_switch_recovers_from_real_speech():
    # Eight real chunks then fake chunks. With the old symmetric
    # cap this took far longer. ADR-053 measured the difference.
    acc = LivenessAccumulator()
    for _ in range(8):
        acc.update(-2.0)
    states = [acc.update(2.0)[1] for _ in range(4)]
    assert "warn" in states


def test_abstain_band():
    acc = LivenessAccumulator()
    for _ in range(3):
        _, state, _ = acc.update(0.1)
    assert state == "abstain"


def test_clear_state():
    acc = LivenessAccumulator()
    for _ in range(3):
        _, state, _ = acc.update(-4.0)
    assert state == "clear"


def test_llr_clip():
    acc = LivenessAccumulator(LivenessConfig(beta=0.0))
    s, _, _ = acc.update(100.0)
    assert s == 4.0


def test_dial_bounds():
    acc = LivenessAccumulator()
    for _ in range(20):
        acc.update(4.0)
    assert 99.0 < acc.dial < 100.0
    acc.reset()
    assert acc.dial == 50.0
    assert acc.t == 0


def test_custom_config():
    cfg = LivenessConfig(beta=0.7, cap_neg=2.0, warn_t=2.0)
    acc = LivenessAccumulator(cfg)
    for _ in range(3):
        _, state, _ = acc.update(0.5)
    assert state == "abstain"


def test_loudness_contour_std_flat_is_zero():
    assert loudness_contour_std([-20.0] * 200) == 0.0


def test_loudness_contour_std_drift_beats_flat():
    drift = [-30.0 + 0.1 * i for i in range(200)]
    assert loudness_contour_std(drift) > 1.0


def test_loudness_contour_std_short_input():
    assert loudness_contour_std([]) == 0.0
    assert loudness_contour_std([-20.0]) == 0.0
    assert math.isfinite(loudness_contour_std([-20.0, -10.0]))
