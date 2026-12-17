"""Tests for the closed-loop false-challenge diagnosis (ADR-033)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from shieldcall.eval.closed_loop_diagnosis import (
    diagnose_closed_loop,
    scorer_separation,
    summarize,
)
from shieldcall.eval.speech_data import SpeechClip

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "diagnose_closed_loop.py"


def _clips(n: int = 2) -> list:
    rng = np.random.RandomState(0)
    return [
        SpeechClip(
            path=Path("clip.flac"),
            speaker_id="spk",
            chapter_id="ch",
            utt_id=f"utt{i}",
            audio=(rng.randn(4000).astype(np.float32) * 0.05),
            sample_rate=8000,
        )
        for i in range(n)
    ]


def test_diagnosis_traces_every_step_with_percept_belief_and_gate():
    diagnosis = diagnose_closed_loop(_clips(), [], n_per_class=2)
    assert diagnosis.n_per_class == 2
    assert len(diagnosis.runs) == 8
    assert {run.hypothesis for run in diagnosis.runs} == {
        "benign",
        "social_engineering",
        "synthetic_full",
        "handoff",
    }
    for run in diagnosis.runs:
        assert run.steps, "a run with no decision steps traces nothing"
        for i, step in enumerate(run.steps):
            assert step.step == i
            assert 0.0 <= step.synth <= 1.0
            assert 0.0 <= step.fraud <= 1.0
            assert step.belief, "belief must be recorded at every step"
            assert abs(sum(step.belief.values()) - 1.0) < 1e-6
            assert step.voi_machine_mass >= 0.0
            assert step.voi_information_gain >= 0.0
            assert step.action
        # First-challenge bookkeeping agrees with the steps.
        challenged = [s for s in run.steps if s.action == "challenge"]
        if challenged:
            assert run.first_challenge_step == challenged[0].step
        else:
            assert run.first_challenge_step is None


def test_challenge_step_always_carries_a_passing_gate():
    diagnosis = diagnose_closed_loop(_clips(), [], n_per_class=2)
    for run in diagnosis.runs:
        step = run.challenge_step()
        if step is not None:
            assert step.gate_passes is True, (
                "a gated challenge is never selected, so a "
                "challenge step must carry a passing gate"
            )


def test_summary_recovers_challenge_counts_and_steps():
    diagnosis = diagnose_closed_loop(_clips(), [], n_per_class=2)
    summary = summarize(diagnosis)
    for hypothesis, row in summary.by_hypothesis.items():
        runs = [r for r in diagnosis.runs if r.hypothesis == hypothesis]
        assert row.n == len(runs) == 2
        assert row.challenged_k == sum(1 for r in runs if r.challenged)
        assert row.challenged_rate == pytest.approx(row.challenged_k / 2)
        if row.challenged_k:
            assert row.median_first_challenge_step is not None
            assert row.median_synth_at_challenge is not None
    # Audio-kind separation is reported for both kinds.
    assert summary.bona_kind_runs == 4
    assert summary.spoof_kind_runs == 4
    assert summary.bona_kind_median_max_synth is not None


def test_diagnosis_rejects_bad_inputs():
    with pytest.raises(ValueError):
        diagnose_closed_loop([], [])
    with pytest.raises(ValueError):
        diagnose_closed_loop(_clips(), [], n_per_class=0)


def test_scorer_separation_reports_bona_and_spoof_separately():
    class _StubScorer:
        def reset(self):
            return None

        def score_frame(self, frame):
            from shieldcall.acoustic.scorer import AcousticScore

            return AcousticScore(
                timestamp_sec=frame.timestamp_sec,
                frame_index=frame.frame_index,
                synthetic_prob=0.9,
                confidence=1.0,
                is_speech=True,
                features=np.zeros(8, dtype=np.float32),
                residual_cue=0.0,
            )

    clips = _clips()
    spoof = [clip.audio.copy() for clip in clips]
    separation = scorer_separation(clips, spoof, _StubScorer())
    assert len(separation.bona_scores) == 2
    assert len(separation.spoof_scores) == 2
    assert separation.bona_above_half == 2
    assert separation.spoof_above_half == 2
    assert separation.bona_mean == pytest.approx(0.9)


def test_scorer_separation_rejects_missing_inputs():
    with pytest.raises(ValueError):
        scorer_separation([], [np.zeros(10, dtype=np.float32)], object())
    with pytest.raises(ValueError):
        scorer_separation(_clips(), [], object())
    with pytest.raises(ValueError):
        scorer_separation(_clips(), [np.zeros(10, dtype=np.float32)], None)


def test_script_rejects_bad_arguments_without_writing(tmp_path):
    output = tmp_path / "report.json"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--n-per-class", "0", "--output", str(output)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert not output.exists()


def test_diagnosis_counts_agree_with_measurement_on_synthetic_clips():
    from shieldcall.eval.voi_gate import measure_closed_loop

    clips = _clips()
    measurement = measure_closed_loop(clips, [], n_per_class=2)
    diagnosis = diagnose_closed_loop(clips, [], n_per_class=2)
    summary = summarize(diagnosis)
    # Direct check: challenged runs per hypothesis equal the
    # measurement challenge counts on the same inputs.
    for hypothesis, row in measurement.rows["agent"].items():
        assert summary.by_hypothesis[hypothesis].challenged_k == row.challenge_k


def test_default_diagnosis_matches_explicit_adopted_weight():
    # ADR-038: None means the production default, which
    # ADR-037 set to weight 0.
    clips = _clips()
    default = diagnose_closed_loop(clips, [], n_per_class=1)
    explicit = diagnose_closed_loop(
        clips, [], n_per_class=1, residual_lift_weight=0.0
    )
    for default_run, explicit_run in zip(default.runs, explicit.runs):
        assert default_run.hypothesis == explicit_run.hypothesis
        assert default_run.first_challenge_step == (
            explicit_run.first_challenge_step
        )
        assert default_run.max_synth == pytest.approx(explicit_run.max_synth)


def test_compare_lift_weights_reports_both_arms_paired():
    from shieldcall.eval.closed_loop_diagnosis import compare_lift_weights

    comparison = compare_lift_weights(_clips(), [], n_per_class=1)
    assert comparison.historical.residual_lift_weight == pytest.approx(0.65)
    assert comparison.adopted.residual_lift_weight == 0.0
    for arm in (comparison.historical, comparison.adopted):
        assert arm.runs_total == 4
        assert 0 <= arm.challenged_total <= 4
        assert (
            arm.challenged_on_first_speech_step
            <= arm.challenged_within_two_speech_steps
            <= arm.challenged_total
        )
    assert set(comparison.challenged_delta_by_hypothesis) == {
        "benign",
        "social_engineering",
        "synthetic_full",
        "handoff",
    }
    for hypothesis, delta in comparison.challenged_delta_by_hypothesis.items():
        assert delta == (
            comparison.adopted.summary.by_hypothesis[hypothesis].challenged_k
            - comparison.historical.summary.by_hypothesis[
                hypothesis
            ].challenged_k
        )
    # The report shape carries both arms.
    report = comparison.to_dict()
    assert report["historical"]["residual_lift_weight"] == pytest.approx(0.65)
    assert report["adopted"]["residual_lift_weight"] == 0.0


def test_historical_lift_never_lowers_paired_max_synth():
    # The lift is a max against the blend, so on paired
    # runs it can only raise the percept.
    clips = _clips()
    historical = diagnose_closed_loop(
        clips, [], n_per_class=1, residual_lift_weight=0.65
    )
    adopted = diagnose_closed_loop(
        clips, [], n_per_class=1, residual_lift_weight=0.0
    )
    for historical_run, adopted_run in zip(historical.runs, adopted.runs):
        assert historical_run.hypothesis == adopted_run.hypothesis
        assert historical_run.max_synth >= adopted_run.max_synth - 1e-9


def test_out_of_range_lift_weight_refused_through_diagnosis():
    with pytest.raises(ValueError):
        diagnose_closed_loop(
            _clips(), [], n_per_class=1, residual_lift_weight=1.5
        )
