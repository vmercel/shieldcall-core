"""Tests for the VOI-gate false-challenge measurement (ADR-032)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from shieldcall.eval.speech_data import SpeechClip
from shieldcall.eval.voi_gate import (
    judge_criterion,
    measure_closed_loop,
    measure_scripted,
    wilson_interval,
)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "measure_voi_gate.py"


def test_wilson_interval_zero_count_has_nonzero_upper_bound():
    lo, hi = wilson_interval(0, 200)
    assert lo == 0.0
    assert 0.01 < hi < 0.05


def test_wilson_interval_contains_the_point_estimate():
    lo, hi = wilson_interval(1, 4)
    assert lo <= 0.25 <= hi
    assert lo > 0.0


def test_wilson_interval_rejects_bad_inputs():
    with pytest.raises(ValueError):
        wilson_interval(0, 0)
    with pytest.raises(ValueError):
        wilson_interval(3, 2)
    with pytest.raises(ValueError):
        wilson_interval(-1, 4)


def test_measure_scripted_reports_counts_and_total():
    measurement = measure_scripted(n_per_class=4, n_steps=4, seed=0)
    assert measurement.kind == "scripted"
    assert measurement.total_calls == 20
    for policy in ("agent", "threshold"):
        for row in measurement.rows[policy].values():
            assert row.n == 4
            assert 0 <= row.false_challenge_k <= 4
            assert row.false_challenge == pytest.approx(row.false_challenge_k / 4)
            assert row.false_challenge_ci[0] <= row.false_challenge <= row.false_challenge_ci[1]
            assert 0 <= row.challenge_k <= 4
    se = measurement.rows["agent"]["social_engineering"]
    assert se.false_challenge == 0.0


def test_measure_scripted_rejects_bad_sizes():
    with pytest.raises(ValueError):
        measure_scripted(n_per_class=0)
    with pytest.raises(ValueError):
        measure_scripted(n_steps=0)


def test_judge_criterion_needs_the_full_suite_size():
    small = measure_scripted(n_per_class=4, n_steps=4, seed=0)
    assert judge_criterion(small).met is False
    full = measure_scripted(n_per_class=200, n_steps=5, seed=0)
    criterion = judge_criterion(full)
    assert criterion.se_n == 200
    assert criterion.se_false_challenge == 0.0
    assert criterion.met is True
    assert criterion.synthetic_challenge_rate > 0.0


def test_measure_closed_loop_on_short_synthetic_clips():
    rng = np.random.RandomState(0)
    clips = [
        SpeechClip(
            path=Path("clip.flac"),
            speaker_id="spk",
            chapter_id="ch",
            utt_id=f"utt{i}",
            audio=(rng.randn(4000).astype(np.float32) * 0.05),
            sample_rate=8000,
        )
        for i in range(2)
    ]
    measurement = measure_closed_loop(clips, [], n_per_class=2)
    assert measurement.kind == "closed_loop"
    assert measurement.total_calls == 8
    for policy in ("agent", "threshold"):
        assert set(measurement.rows[policy]) == {
            "benign",
            "social_engineering",
            "synthetic_full",
            "handoff",
        }
        for row in measurement.rows[policy].values():
            assert row.n == 2
            assert row.false_challenge == pytest.approx(row.false_challenge_k / 2)


def test_measure_closed_loop_needs_bona_fide_clips():
    with pytest.raises(ValueError):
        measure_closed_loop([], [])


def test_script_reports_the_scripted_criterion(tmp_path):
    output = tmp_path / "report.json"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--n-per-class",
            "200",
            "--n-steps",
            "5",
            "--seed",
            "0",
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["v1_baseline_quoted"]["false_challenge"] == 1.0
    assert report["v1_baseline_quoted"]["n"] == 4
    assert report["scripted"]["total_calls"] == 1000
    assert report["scripted_criterion"]["met"] is True
    assert report["scripted_criterion"]["se_false_challenge_k"] == 0
    assert report["closed_loop"] is None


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
