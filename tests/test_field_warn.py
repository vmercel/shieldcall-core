import pytest

from shieldcall.fusion.field_warn import FieldWarnConfig, FieldWarnPolicy


def test_frozen_defaults_are_the_adr056_policy():
    cfg = FieldWarnConfig()
    assert cfg.threshold == 0.68
    assert cfg.ema_alpha == 0.5
    assert cfg.confirm_chunks == 2
    assert cfg.rearm_below == 0.40
    assert cfg.rearm_chunks == 2


def test_warn_needs_two_consecutive_chunks_over_threshold():
    policy = FieldWarnPolicy()
    first = policy.update(0.90)
    assert first.smoothed == pytest.approx(0.90)
    assert not first.warn_started and not first.warn_active
    second = policy.update(0.90)
    assert second.warn_started and second.warn_active
    third = policy.update(0.90)
    assert not third.warn_started and third.warn_active


def test_platt_shrunk_probs_warn_at_068_but_not_080():
    # The ADR-056 failure mode: smoothed probability settles near
    # 0.72 on wire audio, under the baseline scorer threshold.
    frozen = FieldWarnPolicy()
    baseline = FieldWarnPolicy(FieldWarnConfig(threshold=0.80))
    frozen_starts = [frozen.update(0.72).warn_started for _ in range(6)]
    baseline_starts = [baseline.update(0.72).warn_started
                       for _ in range(6)]
    assert any(frozen_starts)
    assert not any(baseline_starts)


def test_ema_math_matches_harness():
    policy = FieldWarnPolicy()
    assert policy.update(0.60).smoothed == pytest.approx(0.60)
    assert policy.update(0.20).smoothed == pytest.approx(0.40)
    assert policy.update(0.20).smoothed == pytest.approx(0.30)


def test_rearm_below_040_for_two_chunks_then_can_warn_again():
    policy = FieldWarnPolicy()
    for _ in range(3):
        policy.update(0.95)
    assert policy.update(0.0).warn_active
    # EMA after the two zero chunks: 0.475, then 0.2375 (one under)
    snap = policy.update(0.0)
    assert snap.warn_active
    snap = policy.update(0.0)
    assert not snap.warn_active
    starts = [policy.update(0.95).warn_started for _ in range(4)]
    assert any(starts)


def test_abstention_leaves_ema_and_counters_unchanged():
    policy = FieldWarnPolicy()
    policy.update(0.90)
    snap = policy.update(None)
    assert snap.smoothed == pytest.approx(0.90)
    assert not snap.warn_started
    # The abstain did not reset the over counter: one more scored
    # chunk over threshold confirms the warn.
    assert policy.update(0.90).warn_started


def test_probability_is_clamped_and_nonfinite_refused():
    policy = FieldWarnPolicy()
    assert policy.update(1.5).smoothed == pytest.approx(1.0)
    with pytest.raises(ValueError):
        policy.update(float("nan"))
    with pytest.raises(ValueError):
        policy.update(float("inf"))


def test_reset_clears_state():
    policy = FieldWarnPolicy()
    for _ in range(3):
        policy.update(0.95)
    policy.reset()
    snap = policy.update(0.10)
    assert snap.smoothed == pytest.approx(0.10)
    assert not snap.warn_active and snap.chunks == 1


def test_invalid_config_refused():
    with pytest.raises(ValueError):
        FieldWarnConfig(threshold=1.0)
    with pytest.raises(ValueError):
        FieldWarnConfig(threshold=0.30, rearm_below=0.40)
    with pytest.raises(ValueError):
        FieldWarnConfig(ema_alpha=0.0)
    with pytest.raises(ValueError):
        FieldWarnConfig(confirm_chunks=0)
