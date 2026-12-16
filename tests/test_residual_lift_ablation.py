"""Tests for the residual-lift ablation (ADR-035, adopted ADR-037)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from shieldcall.acoustic.scorer import AcousticScore
from shieldcall.eval.percept_amplification import ClipDecomposition, FuseRow
from shieldcall.eval.residual_lift_ablation import (
    ablate_corpus,
    ablate_kind,
    judge_acceptance,
)
from shieldcall.fusion.engine import FusionEngine
from shieldcall.linguistic.scorer import LinguisticScore
from shieldcall.pipeline import PipelineConfig, ShieldCallPipeline

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "measure_residual_lift_ablation.py"
)


def _row(blend: float, residual: float) -> FuseRow:
    effective = max(blend, 0.65 * residual + 0.35 * blend)
    return FuseRow(
        timestamp_sec=0.0,
        has_speech=True,
        last=blend,
        peak=blend,
        blend=blend,
        residual_cue=residual,
        effective=effective,
        reported=effective,
    )


def _clip(kind: str, rows, speaker_id=None) -> ClipDecomposition:
    return ClipDecomposition(
        kind=kind,
        full_clip_mean=0.5,
        truncated_frame_mean=0.5,
        truncated_frame_p90=0.6,
        truncated_frame_max=0.7,
        residual_cue_mean=0.9,
        prototype_cue_mean=0.2,
        n_speech_frames=len(rows),
        fuse_rows=tuple(rows),
        max_reported_diff=0.0,
        speaker_id=speaker_id,
    )


def _ac(synth: float, residual: float) -> AcousticScore:
    return AcousticScore(
        timestamp_sec=1.0,
        frame_index=10,
        synthetic_prob=synth,
        confidence=0.8,
        is_speech=True,
        features=np.zeros(64, dtype=np.float32),
        residual_cue=residual,
        prototype_cue=0.2,
    )


def _li() -> LinguisticScore:
    return LinguisticScore(
        timestamp_sec=1.0,
        fraud_prob=0.0,
        confidence=0.8,
        active_groups=[],
        escalation_factor=1.0,
        discourse_stage="PAYMENT",
        progression_depth=0,
    )


def test_default_lift_weight_is_adopted_zero():
    # ADR-037: the ADR-035 acceptance test passed on
    # the larger corpus (ADR-036), so weight 0 is the
    # production default and a residual cue at 1.0
    # cannot lift the blend.
    fe = FusionEngine(use_conformal=False)
    assert fe.residual_lift_weight == pytest.approx(0.0)
    fe.update_acoustic(_ac(0.5, residual=1.0))
    fe.update_linguistic(_li())
    risk = fe.fuse(1.0)
    assert risk.acoustic_synth_prob == pytest.approx(0.5)


def test_historical_lift_weight_still_exact_when_set():
    # The pre-adoption behaviour remains one explicit
    # argument away, for comparison and rollback.
    fe = FusionEngine(use_conformal=False, residual_lift_weight=0.65)
    fe.update_acoustic(_ac(0.5, residual=1.0))
    fe.update_linguistic(_li())
    risk = fe.fuse(1.0)
    # max(0.5, 0.65 * 1.0 + 0.35 * 0.5) = 0.825.
    assert risk.acoustic_synth_prob == pytest.approx(0.825)


def test_zero_lift_weight_counts_residual_once():
    fe = FusionEngine(use_conformal=False, residual_lift_weight=0.0)
    fe.update_acoustic(_ac(0.5, residual=1.0))
    fe.update_linguistic(_li())
    risk = fe.fuse(1.0)
    # The blend alone: the residual cue cannot lift it.
    assert risk.acoustic_synth_prob == pytest.approx(0.5)


def test_lift_weight_validated():
    with pytest.raises(ValueError):
        FusionEngine(residual_lift_weight=-0.1)
    with pytest.raises(ValueError):
        FusionEngine(residual_lift_weight=1.1)


def test_pipeline_config_forwards_lift_weight():
    pipe = ShieldCallPipeline(
        PipelineConfig(
            residual_lift_weight=0.0,
            shadow_enabled=False,
            passport_enabled=False,
        )
    )
    try:
        assert pipe.fusion.residual_lift_weight == 0.0
    finally:
        pipe.close()
    assert PipelineConfig().residual_lift_weight == pytest.approx(0.0)


def test_ablation_removes_lift_and_reselects_max_row():
    # Row 1 wins with the lift (residual 1.0); row 2
    # wins without it (higher blend).
    clip = _clip("bona", [_row(0.5, 1.0), _row(0.7, 0.0)])
    summary = ablate_kind("bona", [clip])
    assert summary.median_max_effective_on == pytest.approx(0.825)
    assert summary.median_max_effective_off == pytest.approx(0.7)
    assert summary.median_first_effective_on == pytest.approx(0.825)
    assert summary.median_first_effective_off == pytest.approx(0.5)


def test_acceptance_met_when_separation_kept():
    bona = [_clip("bona", [_row(0.5, 1.0), _row(0.5, 1.0)])]
    spoof = [_clip("spoof", [_row(0.7, 1.0), _row(0.7, 1.0)])]
    result = ablate_corpus(bona + spoof)
    verdict = result["verdict"]
    assert verdict.bona_max_falls
    # Separation grows from 0.07 (lift on) to 0.2 (off).
    assert verdict.separation_max_on == pytest.approx(0.07)
    assert verdict.separation_max_off == pytest.approx(0.2)
    assert verdict.met


def test_acceptance_fails_closed_without_speech():
    bona = ablate_kind("bona", [_clip("bona", [])])
    spoof = ablate_kind("spoof", [_clip("spoof", [_row(0.7, 1.0)])])
    verdict = judge_acceptance(bona, spoof)
    assert not verdict.met
    assert not verdict.bona_max_falls


def test_ablation_rejects_empty_corpus():
    with pytest.raises(ValueError):
        ablate_corpus([])


def test_script_rejects_bad_arguments_without_writing(tmp_path):
    output = tmp_path / "report.json"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--nonsense", "--output", str(output)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert not output.exists()


def test_speaker_level_medians_aggregate_per_speaker_first():
    # Speaker A contributes three clips at blend 0.9,
    # speaker B one clip at 0.1. The clip-level median
    # is 0.9; the speaker-level median averages the
    # two speaker medians and lands at 0.5, so a
    # separation carried by one speaker is visible.
    clips = [
        _clip("bona", [_row(0.9, 0.0)], speaker_id="A"),
        _clip("bona", [_row(0.9, 0.0)], speaker_id="A"),
        _clip("bona", [_row(0.9, 0.0)], speaker_id="A"),
        _clip("bona", [_row(0.1, 0.0)], speaker_id="B"),
    ]
    summary = ablate_kind("bona", clips)
    assert summary.n_speakers == 2
    assert summary.median_max_effective_off == pytest.approx(0.9)
    assert summary.speaker_median_max_effective_off == pytest.approx(0.5)
    assert summary.speaker_median_median_effective_off == pytest.approx(0.5)


def test_speakerless_clips_contribute_no_speaker_row():
    summary = ablate_kind("bona", [_clip("bona", [_row(0.5, 1.0)])])
    assert summary.n_speakers == 0
    assert summary.speaker_median_max_effective_on is None
    assert summary.speaker_median_max_effective_off is None
    # Clip-level medians are unaffected.
    assert summary.median_max_effective_on == pytest.approx(0.825)


def test_script_rejects_zero_test_speakers_without_writing(tmp_path):
    output = tmp_path / "report.json"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--test-speakers",
            "0",
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert not output.exists()


def test_ablation_lift_on_uses_historical_weight_post_adoption():
    # Post-adoption decomposition rows carry effective
    # equal to blend (weight 0). The ablation must
    # still compute lift-on at the historical 0.65
    # from blend and residual cue, or the comparison
    # degenerates and cannot be re-run on a future
    # real-spoof corpus.
    row = FuseRow(
        timestamp_sec=0.0,
        has_speech=True,
        last=0.5,
        peak=0.5,
        blend=0.5,
        residual_cue=1.0,
        effective=0.5,
        reported=0.5,
    )
    summary = ablate_kind("bona", [_clip("bona", [row])])
    assert summary.median_max_effective_on == pytest.approx(0.825)
    assert summary.median_max_effective_off == pytest.approx(0.5)
