"""Tests for the percept amplification decomposition (ADR-034)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from shieldcall.acoustic.scorer import AcousticScore
from shieldcall.eval.percept_amplification import (
    decompose_clip,
    decompose_corpus,
    summarize_kind,
)
from shieldcall.eval.speech_data import SpeechClip

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "measure_percept_amplification.py"
)


class _StubScorer:
    """Deterministic scorer: prob and cues from frame index.

    Speech on every frame. The residual cue runs high
    and the prototype cue low, mirroring the measured
    corpus, so the historical residual lift would bind
    on most rows; since ADR-037 the default weight is
    0 and it must not.
    Embedding is None so the pipeline's coverage-gap
    path stays out of the stub.
    """

    def reset(self):
        return None

    def score_frame(self, frame):
        prob = 0.4 + 0.05 * (frame.frame_index % 7)
        return AcousticScore(
            timestamp_sec=frame.timestamp_sec,
            frame_index=frame.frame_index,
            synthetic_prob=prob,
            confidence=0.8,
            is_speech=True,
            features=np.zeros(8, dtype=np.float32),
            residual_cue=0.9,
            prototype_cue=0.2,
            embedding=None,
        )


def _clip(n_samples: int = 24000) -> SpeechClip:
    rng = np.random.RandomState(0)
    return SpeechClip(
        path=Path("clip.flac"),
        speaker_id="spk",
        chapter_id="ch",
        utt_id="utt0",
        audio=(rng.randn(n_samples).astype(np.float32) * 0.05),
        sample_rate=8000,
    )


def test_decomposition_stages_and_replication_agree_with_pipeline():
    clip = _clip()
    result = decompose_clip(clip.audio, clip.sample_rate, _StubScorer(), "bona")
    # Stage 2 aggregates the stub's frame pattern.
    assert result.n_speech_frames > 0
    assert result.truncated_frame_mean is not None
    assert result.truncated_frame_max >= result.truncated_frame_p90
    assert result.truncated_frame_p90 >= result.truncated_frame_mean
    assert result.residual_cue_mean == pytest.approx(0.9)
    assert result.prototype_cue_mean == pytest.approx(0.2)
    # Stage 3 replication matches what the pipeline reported.
    assert result.fuse_rows
    assert result.max_reported_diff < 1e-9
    for row in result.speech_rows:
        assert row.blend == pytest.approx(0.55 * row.peak + 0.45 * row.last)
        # ADR-037: default weight 0, so the effective
        # synth is the blend however high the residual
        # cue runs, and the replication still agrees
        # with what the pipeline reported.
        assert row.effective == pytest.approx(row.blend)
        assert row.reported == pytest.approx(row.effective)
    assert result.residual_lift_share == pytest.approx(0.0)
    assert result.median_residual_lift == pytest.approx(0.0)
    assert result.max_row is not None
    assert result.max_row.effective >= result.median_effective
    assert result.first_speech_row is result.speech_rows[0]


def test_decomposition_truncates_to_closed_loop_seconds():
    # 4 s at 8 kHz in, 2.5 s of fuse rows out: fuse
    # every 10 frames at a 10 ms hop is one row per
    # 100 ms, so at most 26 rows including frame 0.
    clip = _clip(n_samples=32000)
    result = decompose_clip(clip.audio, clip.sample_rate, _StubScorer(), "bona")
    assert len(result.fuse_rows) <= 26
    assert result.fuse_rows[-1].timestamp_sec <= 2.5


def test_decompose_corpus_summarizes_both_kinds():
    clips = [_clip(), _clip()]
    spoof = [clip.audio.copy() for clip in clips]
    decomposed, summaries = decompose_corpus(clips, spoof, _StubScorer())
    assert len(decomposed) == 4
    assert summaries["bona"].n_clips == 2
    assert summaries["spoof"].n_clips == 2
    assert summaries["bona"].median_max_effective is not None
    assert summaries["bona"].max_reported_diff < 1e-9
    # Identical audio under both kinds gives identical medians.
    assert summaries["bona"].median_full_clip_mean == pytest.approx(
        summaries["spoof"].median_full_clip_mean
    )


def test_decomposition_rejects_bad_inputs():
    clip = _clip()
    with pytest.raises(ValueError):
        decompose_clip(clip.audio, clip.sample_rate, None, "bona")
    with pytest.raises(ValueError):
        decompose_clip(np.zeros(0, dtype=np.float32), 8000, _StubScorer(), "bona")
    with pytest.raises(ValueError):
        decompose_corpus([], [clip.audio], _StubScorer())
    with pytest.raises(ValueError):
        decompose_corpus([clip], [], _StubScorer())
    with pytest.raises(ValueError):
        decompose_corpus([clip], [clip.audio], None)


def test_summarize_kind_with_no_clips_reports_none():
    summary = summarize_kind("bona", [])
    assert summary.n_clips == 0
    assert summary.median_full_clip_mean is None
    assert summary.max_reported_diff == 0.0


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
