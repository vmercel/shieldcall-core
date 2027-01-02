import math

import pytest

from shieldcall.fusion.liveness import LivenessAccumulator, LivenessConfig
from shieldcall.fusion.shadow_accumulator import (
    PlattMap,
    ShadowAccumulator,
    ShadowAccumulatorConfig,
)


def test_identity_platt_matches_sprint1():
    cfg = ShadowAccumulatorConfig(
        beta=0.9, cap_neg=2.0, warn_t=1.0, platt=PlattMap(1.0, 0.0))
    new = ShadowAccumulator(cfg)
    old = LivenessAccumulator(LivenessConfig())
    for score in [0.5, -1.0, 2.0, 2.0, -3.0, 1.5]:
        snap = new.update_score(score)
        s, state, dial = old.update(score)
        assert snap.state_value == pytest.approx(s)
        assert snap.state == state
        assert snap.dial == pytest.approx(dial)


def test_platt_math():
    p = PlattMap(0.5, -0.25)
    assert p.llr(2.0) == pytest.approx(0.75)
    assert p.prob(2.0) == pytest.approx(1 / (1 + math.exp(-0.75)))
    assert p.prob(3.0) > p.prob(2.0)


def test_switch_warns_with_asymmetric_cap():
    acc = ShadowAccumulator()
    for _ in range(8):
        acc.update_llr(-4.0)
    states = [acc.update_llr(4.0).state for _ in range(4)]
    assert "warn" in states


def test_negative_cap_floor():
    acc = ShadowAccumulator()
    snap = None
    for _ in range(20):
        snap = acc.update_llr(-4.0)
    assert snap.state_value == pytest.approx(-1.0)


def test_insufficient_then_abstain():
    acc = ShadowAccumulator()
    assert acc.update_llr(0.0).state == "insufficient"
    assert acc.update_llr(0.0).state == "insufficient"
    assert acc.update_llr(0.0).state == "abstain"


def test_warn_at_threshold():
    cfg = ShadowAccumulatorConfig(beta=0.0, warn_t=2.0, min_chunks=1)
    assert ShadowAccumulator(cfg).update_llr(2.0).state == "warn"


def test_reset():
    acc = ShadowAccumulator()
    acc.update_llr(4.0)
    acc.reset()
    snap = acc.update_llr(0.0)
    assert snap.chunks == 1
    assert snap.dial == pytest.approx(50.0)


def test_invalid_config():
    with pytest.raises(ValueError):
        ShadowAccumulatorConfig(beta=1.0)
    with pytest.raises(ValueError):
        ShadowAccumulatorConfig(cap_neg=0.0)
    with pytest.raises(ValueError):
        PlattMap(a=0.0)


def test_nonfinite_score_rejected_state_unchanged():
    acc = ShadowAccumulator()
    acc.update_llr(1.0)
    before = acc.s
    with pytest.raises(ValueError):
        acc.update_score(float("nan"))
    assert acc.s == before
    assert acc.t == 1


def test_dial_bounds():
    acc = ShadowAccumulator()
    for _ in range(30):
        snap = acc.update_llr(4.0)
    assert 0 < snap.dial < 100
