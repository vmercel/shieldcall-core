"""BOCPD change-point detection with ephemeral voice continuity (ADR-024).

Ground truth is synthetic data with known change points,
so every expected value below is derived, not asserted
from the code under test. Nothing here touches licensed
ASVspoof data, and no model is downloaded: there is no
speaker-embedding encoder in this slice, so continuity
is tested through caller-supplied embeddings and the
detector through synthetic joint streams.
"""

import math

import numpy as np
import pytest

from shieldcall.acoustic.bocpd import (
    BocpdConfig,
    BocpdDetector,
    VoiceContinuity,
)
from shieldcall.acoustic.cascade import CascadeConfig, CascadeTrigger
from shieldcall.eval.bocpd import (
    BocpdSequence,
    InsufficientBocpdDataError,
    bocpd_score,
    evaluate_bocpd,
)
from shieldcall.runtime.shadow import ShadowConfig, ShadowObserver


# ------------------------------------------------------- voice continuity


def _unit(x, y, z=0.0):
    vec = np.array([x, y, z], dtype=np.float64)
    return vec / np.linalg.norm(vec)


def test_continuity_reports_no_kappa_before_reference_complete():
    voice = VoiceContinuity()
    for _ in range(5):
        assert voice.observe(_unit(1, 0)) is None
    assert not voice.reference_complete
    assert voice.observe(_unit(1, 0)) is None
    assert voice.reference_complete


def test_continuity_kappa_same_voice_near_one_opposite_near_minus_one():
    voice = VoiceContinuity(reference_steps=2)
    voice.observe(_unit(1, 0))
    voice.observe(_unit(1, 0))
    assert voice.observe(_unit(1, 0)) == pytest.approx(1.0)
    assert voice.observe(_unit(-1, 0)) == pytest.approx(-1.0)
    assert voice.observe(_unit(0, 1)) == pytest.approx(0.0)


def test_continuity_reference_is_the_mean_of_the_first_steps():
    voice = VoiceContinuity(reference_steps=2)
    voice.observe(_unit(1, 0))
    voice.observe(_unit(0, 1))
    # Reference is the mean of (1, 0) and (0, 1): a vector
    # along the diagonal has cosine 1, an axis vector has
    # cosine 1 / sqrt(2).
    assert voice.observe(_unit(1, 1)) == pytest.approx(1.0)
    assert voice.observe(_unit(1, 0)) == pytest.approx(1.0 / math.sqrt(2.0))


def test_continuity_rejects_bad_embeddings():
    voice = VoiceContinuity()
    with pytest.raises(ValueError):
        voice.observe([0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        voice.observe([float("nan"), 1.0])
    with pytest.raises(ValueError):
        voice.observe([])
    voice.observe([1.0, 0.0])
    with pytest.raises(ValueError):
        voice.observe([1.0, 0.0, 0.0])


def test_continuity_reset_zeroizes_and_starts_a_new_reference():
    voice = VoiceContinuity(reference_steps=2)
    voice.observe(_unit(1, 0))
    voice.observe(_unit(1, 0))
    assert voice.observe(_unit(1, 0)) == pytest.approx(1.0)
    reference_before = voice.reference
    voice.reset()
    assert not voice.reference_complete
    assert voice.reference is None
    assert voice.steps_seen == 0
    assert voice.observe(_unit(0, 1)) is None
    assert voice.observe(_unit(0, 1)) is None
    # The new reference is the new voice, not the old one.
    assert voice.observe(_unit(0, 1)) == pytest.approx(1.0)
    assert voice.observe(_unit(1, 0)) == pytest.approx(0.0)
    assert reference_before is not None


def test_continuity_instances_share_no_state():
    first = VoiceContinuity(reference_steps=1)
    second = VoiceContinuity(reference_steps=1)
    first.observe(_unit(1, 0))
    assert second.reference_complete is False
    assert second.observe(_unit(0, 1)) is None


def test_continuity_config_validation():
    with pytest.raises(ValueError):
        VoiceContinuity(reference_steps=0)
    with pytest.raises(ValueError):
        VoiceContinuity(step_sec=0.0)


# ------------------------------------------------------------------- BOCPD


def test_bocpd_config_validation():
    for kwargs in (
        {"hazard": 0.0},
        {"hazard": 1.0},
        {"hazard": float("nan")},
        {"change_window": -1},
        {"prior_kappa": 0.0},
        {"prior_alpha": -1.0},
        {"prior_betas": (0.0,)},
        {"prior_means": (0.0, 1.0), "prior_betas": (1.0,)},
        {"max_run_length": 0},
    ):
        with pytest.raises(ValueError):
            BocpdConfig(**kwargs)


def test_bocpd_first_observation_splits_by_hazard():
    detector = BocpdDetector(BocpdConfig(hazard=0.25))
    step = detector.update([0.0, 0.9])
    # The first observation belongs to no run yet, so both
    # the changepoint and the growth term use the prior
    # predictive: the posterior is exactly [hazard, 1-hazard].
    assert step.posterior == pytest.approx((0.25, 0.75))
    assert step.change_probability == pytest.approx(1.0)
    assert step.step_index == 1


def test_bocpd_posterior_sums_to_one_and_grows_with_steps():
    detector = BocpdDetector()
    for index in range(10):
        step = detector.update([-1.0, 0.95])
        assert sum(step.posterior) == pytest.approx(1.0)
        assert len(step.posterior) == index + 2
        assert all(0.0 <= p <= 1.0 for p in step.posterior)
    assert detector.n_obs == 10


def test_bocpd_constant_stream_stays_quiet_after_the_window():
    detector = BocpdDetector()
    probabilities = [detector.update([-1.0, 0.95]).change_probability for _ in range(20)]
    for probability in probabilities[3:]:
        assert probability < 0.5
    assert detector.change_probability < 0.01


def test_bocpd_step_change_crosses_threshold_within_two_steps():
    detector = BocpdDetector()
    for _ in range(10):
        detector.update([-1.0, 0.95])
    first = detector.update([1.5, 0.2]).change_probability
    second = detector.update([1.5, 0.2]).change_probability
    assert first > 0.5
    assert second > 0.5
    # The change is old news once the run length grows past
    # the window: h_t falls again, as its definition says.
    for _ in range(4):
        detector.update([1.5, 0.2])
    assert detector.change_probability < 0.5


def test_bocpd_one_dimensional_stream_detects_a_step():
    detector = BocpdDetector()
    for _ in range(10):
        detector.update([0.0])
    assert detector.update([6.0]).change_probability > 0.5


def test_bocpd_most_likely_run_length_restarts_after_a_step():
    detector = BocpdDetector()
    for _ in range(10):
        step = detector.update([-1.0, 0.95])
    assert step.most_likely_run_length == 10
    step = detector.update([1.5, 0.2])
    assert step.most_likely_run_length <= 2


def test_bocpd_rejects_bad_observations():
    detector = BocpdDetector()
    with pytest.raises(ValueError):
        detector.update([])
    with pytest.raises(ValueError):
        detector.update([float("nan"), 0.5])
    with pytest.raises(ValueError):
        detector.update([float("inf")])
    detector.update([0.0, 0.5])
    with pytest.raises(ValueError):
        detector.update([0.0])


def test_bocpd_reset_clears_posterior_and_statistics():
    detector = BocpdDetector()
    for _ in range(5):
        detector.update([-1.0, 0.95])
    detector.reset()
    assert detector.n_obs == 0
    assert detector.posterior == (1.0,)
    assert detector.change_probability == 0.0
    assert detector.dropped_mass == 0.0
    step = detector.update([0.0, 0.9])
    assert step.posterior == pytest.approx((0.01, 0.99))


def test_bocpd_is_deterministic_for_a_fixed_sequence():
    observations = [[-1.0, 0.95]] * 8 + [[1.5, 0.2]] * 4
    first = BocpdDetector()
    second = BocpdDetector()
    for observation in observations:
        assert first.update(observation).posterior == pytest.approx(
            second.update(observation).posterior
        )


def test_bocpd_run_length_cap_renormalises_and_counts_dropped_mass():
    detector = BocpdDetector(BocpdConfig(max_run_length=3))
    for _ in range(12):
        step = detector.update([0.0, 0.9])
    assert len(step.posterior) == 4
    assert sum(step.posterior) == pytest.approx(1.0)
    assert step.dropped_mass > 0.0


def test_bocpd_change_window_zero_is_changepoint_at_this_step_only():
    detector = BocpdDetector(BocpdConfig(change_window=0))
    for _ in range(10):
        detector.update([-1.0, 0.95])
    assert detector.change_probability < 0.5
    assert detector.update([1.5, 0.2]).change_probability > 0.5


# ------------------------------------------------------- cascade trigger


def _trigger():
    return CascadeTrigger(CascadeConfig(audit_probability=0.0, seed=7))


def test_trigger_posterior_above_threshold_fires_with_bocpd_source():
    trigger = _trigger()
    trigger.decide(-5.0)
    decision = trigger.decide(-5.0, changepoint_posterior=0.8)
    assert decision.triggered
    assert decision.reasons == {"changepoint"}
    assert decision.changepoint is True
    assert decision.changepoint_posterior == 0.8
    assert decision.changepoint_source == "bocpd"


def test_trigger_posterior_at_threshold_does_not_fire():
    trigger = _trigger()
    trigger.decide(-5.0)
    decision = trigger.decide(-5.0, changepoint_posterior=0.5)
    assert not decision.triggered
    assert decision.reasons == set()
    assert decision.changepoint_source == "bocpd"


def test_trigger_posterior_below_threshold_does_not_fire():
    trigger = _trigger()
    trigger.decide(-5.0)
    decision = trigger.decide(-5.0, changepoint_posterior=0.2)
    assert not decision.triggered
    assert decision.changepoint is False


def test_trigger_default_source_is_none_and_cusum_source_recorded():
    trigger = _trigger()
    first = trigger.decide(-5.0)
    assert first.changepoint_source == "none"
    assert first.changepoint_posterior is None
    second = trigger.decide(-5.0, changepoint=True)
    assert second.changepoint_source == "cusum"
    assert second.changepoint_posterior is None


def test_trigger_refuses_two_changepoint_sources():
    trigger = _trigger()
    with pytest.raises(ValueError):
        trigger.decide(-5.0, changepoint=True, changepoint_posterior=0.8)


def test_trigger_refuses_posterior_outside_zero_to_one():
    trigger = _trigger()
    for bad in (-0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            trigger.decide(-5.0, changepoint_posterior=bad)


# ---------------------------------------------------------------- evaluator


def _unchanged_observations(n=16):
    return tuple(
        (-1.0 + 0.05 * math.sin(i), 0.95 + 0.01 * math.cos(i)) for i in range(n)
    )


def _spliced_observations(n=16, cut=8):
    observations = []
    for i in range(n):
        if i < cut:
            observations.append((-1.0 + 0.05 * math.sin(i), 0.95 + 0.01 * math.cos(i)))
        else:
            observations.append((1.5 + 0.05 * math.sin(i), 0.2 + 0.01 * math.cos(i)))
    return tuple(observations)


def test_evaluator_separated_splice_sets_pass_the_kill_criterion():
    sequences = [
        BocpdSequence(0, _unchanged_observations(), f"unchanged-{i}") for i in range(6)
    ] + [BocpdSequence(1, _spliced_observations(), f"spliced-{i}") for i in range(6)]
    report = evaluate_bocpd(sequences)
    assert report.auc == pytest.approx(1.0)
    assert report.detection_rate == pytest.approx(1.0)
    assert report.false_alarm_rate == pytest.approx(0.0)
    assert report.passes_kill_criterion is True
    assert report.n_spliced == 6
    assert report.n_unchanged == 6
    assert report.n_too_short == 0


def test_evaluator_single_class_has_no_auc_and_does_not_pass():
    sequences = [BocpdSequence(0, _unchanged_observations(), f"u{i}") for i in range(4)]
    report = evaluate_bocpd(sequences)
    assert report.auc is None
    assert report.passes_kill_criterion is False


def test_evaluator_too_short_sequences_are_counted_not_scored():
    sequences = [
        BocpdSequence(0, _unchanged_observations()),
        BocpdSequence(1, ((-1.0, 0.95), (1.5, 0.2))),
        BocpdSequence(1, _spliced_observations()),
    ]
    report = evaluate_bocpd(sequences)
    assert report.n_sequences == 3
    assert report.n_too_short == 1
    assert len(report.scores) == 2


def test_evaluator_refuses_empty_and_all_too_short():
    with pytest.raises(InsufficientBocpdDataError):
        evaluate_bocpd([])
    with pytest.raises(InsufficientBocpdDataError):
        evaluate_bocpd([BocpdSequence(0, ((-1.0, 0.95),))])


def test_bocpd_score_refuses_sequences_within_the_change_window():
    with pytest.raises(InsufficientBocpdDataError):
        bocpd_score([(-1.0, 0.95), (-1.0, 0.95)])
    assert bocpd_score(_unchanged_observations()) < 0.5
    assert bocpd_score(_spliced_observations()) > 0.5


def test_bocpd_sequence_validation():
    with pytest.raises(ValueError):
        BocpdSequence(2, ((-1.0, 0.95),))
    with pytest.raises(ValueError):
        BocpdSequence(0, ((float("nan"), 0.95),))
    with pytest.raises(ValueError):
        BocpdSequence(0, ((),))


# -------------------------------------------------------------------- shadow


def _feed_window(observer, posterior=None, llr=-5.0, t0=0.0):
    record = None
    for i in range(10):
        hop = np.full(80, 0.1, dtype=np.float32)
        record = observer.observe_frame(
            hop, True, t0 + i * 0.01, llr, False, None,
            changepoint_posterior=posterior,
        )
    return record


def test_shadow_latches_the_largest_posterior_in_the_window():
    observer = ShadowObserver(
        ShadowConfig(window_sec=0.1, sample_rate=8000, seed=7)
    )
    try:
        _feed_window(observer, posterior=None)
        record = None
        for i in range(10):
            hop = np.full(80, 0.1, dtype=np.float32)
            record = observer.observe_frame(
                hop, True, 0.1 + i * 0.01, -5.0, False, None,
                changepoint_posterior=0.2 if i < 5 else 0.8,
            )
        assert record is not None
        assert record.changepoint_posterior == 0.8
        assert record.changepoint_source == "bocpd"
        assert "changepoint" in record.decision.reasons
        assert record.changepoint_latched is False
    finally:
        observer.close()


def test_shadow_posterior_latch_resets_between_windows():
    observer = ShadowObserver(
        ShadowConfig(window_sec=0.1, sample_rate=8000, seed=7)
    )
    try:
        _feed_window(observer, posterior=0.9)
        record = _feed_window(observer, posterior=None, t0=0.1)
        assert record is not None
        assert record.changepoint_posterior is None
        assert record.changepoint_source == "none"
        assert "changepoint" not in record.decision.reasons
    finally:
        observer.close()


def test_shadow_refuses_posterior_with_a_cusum_alarm():
    observer = ShadowObserver(
        ShadowConfig(window_sec=0.1, sample_rate=8000, seed=7)
    )
    try:
        with pytest.raises(ValueError):
            for i in range(10):
                hop = np.full(80, 0.1, dtype=np.float32)
                observer.observe_frame(
                    hop, True, i * 0.01, -5.0, True, None,
                    changepoint_posterior=0.8,
                )
    finally:
        observer.close()
