"""Decomposing the percept amplification (ADR-034).

ADR-033 located the closed-loop false challenges upstream
of the VOI gate, in the acoustic percept, and left one
gap: whole-clip scorer scores for bona fide speech sit
near 0.54, while the per-step synth percepts the planner
sees reach a median maximum near 0.90. This module
decomposes that gap stage by stage on the same audio,
so each stage's contribution is measured rather than
guessed:

1. the whole-clip mean score (``score_acoustic_clip``,
   full clip, as in the ADR-033 scorer separation);
2. the frame scores on the 2.5 s truncation the closed
   loop actually runs: mean, 90th percentile, maximum,
   and the residual and prototype cue means behind them;
3. the pipeline fuse rows on that truncation: the last
   speech frame score, the peak over the last 15 speech
   frames, the 0.55 peak / 0.45 last blend, the residual
   cue, and the effective synth after fusion's residual
   lift, ``max(blend, w * residual + (1 - w) * blend)``
   at the pipeline's configured weight ``w`` (0 since
   ADR-037 adopted weight 0; the historical lift was
   0.65).

The fuse-row components replicate ``FusionEngine``'s
effective-synth arithmetic from the acoustic scores the
pipeline emits, and every row is cross-checked against
the ``acoustic_synth_prob`` the pipeline itself reports.
A drift between the replication and the pipeline shows
up as a nonzero ``max_reported_diff`` instead of passing
silently.

Nothing here changes a default, a weight, or a
threshold. The scorer, the fusion, the pipeline, and
the planner are untouched; this is measurement only,
and it decides nothing about which stage is fixed
first.
"""

from __future__ import annotations

import statistics
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..audio.preprocessor import TelephonyPreprocessor
from ..pipeline import PipelineConfig, ShieldCallPipeline
from .protocols import score_acoustic_clip
from .speech_data import SpeechClip

# The closed loop truncates every clip to 2.5 s
# (compare_closed_loop); the decomposition holds the
# audio constant at that truncation for stages 2 and 3.
CLOSED_LOOP_SECONDS = 2.5
# FusionEngine keeps the last 15 speech frame scores
# for its peak (coactivation_window default).
PEAK_WINDOW = 15


@dataclass(frozen=True)
class FuseRow:
    """One pipeline fuse step, decomposed.

    ``reported`` is the acoustic_synth_prob on the
    FusedRisk the pipeline emitted; ``effective`` is
    the replication from the components. They must
    agree; the clip record carries the largest gap.
    """

    timestamp_sec: float
    has_speech: bool
    last: float
    peak: float
    blend: float
    residual_cue: float
    effective: float
    reported: float

    @property
    def peak_lift(self) -> float:
        """Blend minus last: what peak weighting adds."""
        return self.blend - self.last

    @property
    def residual_lift(self) -> float:
        """Effective minus blend: what the residual lift adds."""
        return self.effective - self.blend

    def to_dict(self) -> Dict[str, object]:
        return {
            "timestamp_sec": self.timestamp_sec,
            "has_speech": self.has_speech,
            "last": self.last,
            "peak": self.peak,
            "blend": self.blend,
            "residual_cue": self.residual_cue,
            "effective": self.effective,
            "reported": self.reported,
            "peak_lift": self.peak_lift,
            "residual_lift": self.residual_lift,
        }


@dataclass(frozen=True)
class ClipDecomposition:
    """Stage-by-stage scores for one clip."""

    kind: str
    full_clip_mean: float
    truncated_frame_mean: Optional[float]
    truncated_frame_p90: Optional[float]
    truncated_frame_max: Optional[float]
    residual_cue_mean: Optional[float]
    prototype_cue_mean: Optional[float]
    n_speech_frames: int
    fuse_rows: Tuple[FuseRow, ...]
    max_reported_diff: float
    # ADR-036: which speaker the clip came from, when
    # known. The LPC counterpart of a bona fide clip
    # carries the same speaker, since it is derived
    # from that clip. None for synthetic constructions.
    speaker_id: Optional[str] = None

    @property
    def speech_rows(self) -> Tuple[FuseRow, ...]:
        return tuple(row for row in self.fuse_rows if row.has_speech)

    @property
    def first_speech_row(self) -> Optional[FuseRow]:
        rows = self.speech_rows
        return rows[0] if rows else None

    @property
    def max_row(self) -> Optional[FuseRow]:
        rows = self.speech_rows
        if not rows:
            return None
        return max(rows, key=lambda row: row.effective)

    @property
    def median_effective(self) -> Optional[float]:
        rows = self.speech_rows
        if not rows:
            return None
        return float(statistics.median(row.effective for row in rows))

    @property
    def median_peak_lift(self) -> Optional[float]:
        rows = self.speech_rows
        if not rows:
            return None
        return float(statistics.median(row.peak_lift for row in rows))

    @property
    def median_residual_lift(self) -> Optional[float]:
        rows = self.speech_rows
        if not rows:
            return None
        return float(statistics.median(row.residual_lift for row in rows))

    @property
    def residual_lift_share(self) -> Optional[float]:
        """Share of speech fuse rows where the residual lift binds."""
        rows = self.speech_rows
        if not rows:
            return None
        active = sum(1 for row in rows if row.residual_lift > 1e-9)
        return active / len(rows)

    def to_dict(self) -> Dict[str, object]:
        first = self.first_speech_row
        peak_row = self.max_row
        return {
            "kind": self.kind,
            "speaker_id": self.speaker_id,
            "full_clip_mean": self.full_clip_mean,
            "truncated_frame_mean": self.truncated_frame_mean,
            "truncated_frame_p90": self.truncated_frame_p90,
            "truncated_frame_max": self.truncated_frame_max,
            "residual_cue_mean": self.residual_cue_mean,
            "prototype_cue_mean": self.prototype_cue_mean,
            "n_speech_frames": self.n_speech_frames,
            "n_fuse_rows": len(self.fuse_rows),
            "n_speech_fuse_rows": len(self.speech_rows),
            "median_effective": self.median_effective,
            "median_peak_lift": self.median_peak_lift,
            "median_residual_lift": self.median_residual_lift,
            "residual_lift_share": self.residual_lift_share,
            "first_speech_row": first.to_dict() if first else None,
            "max_row": peak_row.to_dict() if peak_row else None,
            "max_reported_diff": self.max_reported_diff,
        }


def _frame_stage(audio: np.ndarray, sr: int, scorer) -> Tuple[List[float], List[float], List[float]]:
    """Speech frame scores and cues at the pipeline rate.

    Uses the pipeline's own preprocessor settings
    (8 kHz target by default, 25 ms frames, 10 ms hop)
    so this stage differs from the pipeline stage only
    in aggregation, not in framing.
    """
    config = PipelineConfig()
    pre = TelephonyPreprocessor(
        target_sr=config.target_sr,
        frame_ms=config.frame_ms,
        hop_ms=config.hop_ms,
    )
    scorer.reset()
    probs: List[float] = []
    residuals: List[float] = []
    prototypes: List[float] = []
    for frame in pre.stream_from_array(audio, sr, chunk_ms=100.0):
        score = scorer.score_frame(frame)
        if score.is_speech:
            probs.append(float(score.synthetic_prob))
            residuals.append(float(score.residual_cue))
            prototypes.append(float(score.prototype_cue))
    return probs, residuals, prototypes


def _pipeline_stage(audio: np.ndarray, sr: int, scorer) -> Tuple[List[FuseRow], float]:
    """Fuse rows from the real pipeline, decomposed.

    Shadow and passport are disabled: both are recorded
    only and never affect the risk (ADR-018, ADR-026),
    so disabling them changes speed, not scores. The
    chunking and fuse cadence match run_pipeline_agent.
    """
    pipe = ShieldCallPipeline(
        PipelineConfig(
            channel=None,
            fuse_every_n_frames=10,
            shadow_enabled=False,
            passport_enabled=False,
        )
    )
    pipe.acoustic = scorer
    history: deque = deque(maxlen=PEAK_WINDOW)
    last_acoustic = None
    rows: List[FuseRow] = []
    max_diff = 0.0
    try:
        for event in pipe.stream(audio, sr, chunk_ms=250.0):
            acoustic = event.acoustic
            if acoustic is not None:
                # Mirror FusionEngine.update_acoustic:
                # speech scores are sticky, non-speech
                # frames never replace them.
                if acoustic.is_speech:
                    last_acoustic = acoustic
                    history.append(float(acoustic.synthetic_prob))
                elif last_acoustic is None:
                    last_acoustic = acoustic
            if event.risk is None:
                continue
            if history:
                last = float(history[-1])
                peak = float(max(history))
            elif last_acoustic is not None:
                last = float(last_acoustic.synthetic_prob)
                peak = last
            else:
                last = 0.0
                peak = 0.0
            blend = 0.55 * peak + 0.45 * last
            residual = (
                float(getattr(last_acoustic, "residual_cue", 0.0) or 0.0)
                if last_acoustic is not None
                else 0.0
            )
            # ADR-037: replicate at the pipeline's
            # configured weight, not the historical
            # 0.65, so the cross-check stays exact
            # whatever weight the pipeline runs.
            w = pipe.fusion.residual_lift_weight
            effective = float(
                np.clip(
                    max(blend, w * residual + (1.0 - w) * blend),
                    0.0,
                    1.0,
                )
            )
            reported = float(event.risk.acoustic_synth_prob)
            max_diff = max(max_diff, abs(effective - reported))
            rows.append(
                FuseRow(
                    timestamp_sec=float(event.risk.timestamp_sec),
                    has_speech=bool(history),
                    last=last,
                    peak=peak,
                    blend=blend,
                    residual_cue=residual,
                    effective=effective,
                    reported=reported,
                )
            )
    finally:
        pipe.close()
    return rows, max_diff


def decompose_clip(
    audio: np.ndarray,
    sr: int,
    scorer,
    kind: str,
    speaker_id: Optional[str] = None,
) -> ClipDecomposition:
    """Decompose one clip across the three stages."""
    if scorer is None:
        raise ValueError("decomposition needs a scorer")
    audio = np.asarray(audio)
    if audio.size == 0:
        raise ValueError("decomposition needs non-empty audio")
    truncated = audio[: min(len(audio), int(sr * CLOSED_LOOP_SECONDS))]
    full_mean = float(score_acoustic_clip(audio, sr, scorer))
    probs, residuals, prototypes = _frame_stage(truncated, sr, scorer)
    rows, max_diff = _pipeline_stage(truncated, sr, scorer)
    return ClipDecomposition(
        kind=kind,
        full_clip_mean=full_mean,
        truncated_frame_mean=float(np.mean(probs)) if probs else None,
        truncated_frame_p90=float(np.percentile(probs, 90)) if probs else None,
        truncated_frame_max=float(np.max(probs)) if probs else None,
        residual_cue_mean=float(np.mean(residuals)) if residuals else None,
        prototype_cue_mean=float(np.mean(prototypes)) if prototypes else None,
        n_speech_frames=len(probs),
        fuse_rows=tuple(rows),
        max_reported_diff=max_diff,
        speaker_id=speaker_id,
    )


@dataclass(frozen=True)
class KindSummary:
    """Medians across clips of one kind, stage by stage."""

    kind: str
    n_clips: int
    median_full_clip_mean: Optional[float]
    median_truncated_frame_mean: Optional[float]
    median_truncated_frame_p90: Optional[float]
    median_truncated_frame_max: Optional[float]
    median_residual_cue_mean: Optional[float]
    median_prototype_cue_mean: Optional[float]
    median_median_effective: Optional[float]
    median_first_speech_effective: Optional[float]
    median_max_effective: Optional[float]
    median_max_row_last: Optional[float]
    median_max_row_peak: Optional[float]
    median_max_row_blend: Optional[float]
    median_max_row_residual_cue: Optional[float]
    median_peak_lift: Optional[float]
    median_residual_lift: Optional[float]
    median_residual_lift_share: Optional[float]
    max_reported_diff: float

    def to_dict(self) -> Dict[str, object]:
        return dict(self.__dict__)


def _median(values: Sequence[Optional[float]]) -> Optional[float]:
    present = [float(v) for v in values if v is not None]
    if not present:
        return None
    return float(statistics.median(present))


def summarize_kind(kind: str, clips: Sequence[ClipDecomposition]) -> KindSummary:
    selected = [clip for clip in clips if clip.kind == kind]
    return KindSummary(
        kind=kind,
        n_clips=len(selected),
        median_full_clip_mean=_median([c.full_clip_mean for c in selected]),
        median_truncated_frame_mean=_median(
            [c.truncated_frame_mean for c in selected]
        ),
        median_truncated_frame_p90=_median(
            [c.truncated_frame_p90 for c in selected]
        ),
        median_truncated_frame_max=_median(
            [c.truncated_frame_max for c in selected]
        ),
        median_residual_cue_mean=_median([c.residual_cue_mean for c in selected]),
        median_prototype_cue_mean=_median(
            [c.prototype_cue_mean for c in selected]
        ),
        median_median_effective=_median([c.median_effective for c in selected]),
        median_first_speech_effective=_median(
            [
                c.first_speech_row.effective if c.first_speech_row else None
                for c in selected
            ]
        ),
        median_max_effective=_median(
            [c.max_row.effective if c.max_row else None for c in selected]
        ),
        median_max_row_last=_median(
            [c.max_row.last if c.max_row else None for c in selected]
        ),
        median_max_row_peak=_median(
            [c.max_row.peak if c.max_row else None for c in selected]
        ),
        median_max_row_blend=_median(
            [c.max_row.blend if c.max_row else None for c in selected]
        ),
        median_max_row_residual_cue=_median(
            [c.max_row.residual_cue if c.max_row else None for c in selected]
        ),
        median_peak_lift=_median([c.median_peak_lift for c in selected]),
        median_residual_lift=_median([c.median_residual_lift for c in selected]),
        median_residual_lift_share=_median(
            [c.residual_lift_share for c in selected]
        ),
        max_reported_diff=max((c.max_reported_diff for c in selected), default=0.0),
    )


def decompose_corpus(
    bona: Sequence[SpeechClip],
    spoof: Sequence[np.ndarray],
    scorer,
) -> Tuple[List[ClipDecomposition], Dict[str, KindSummary]]:
    """Decompose bona fide clips and their spoof counterparts."""
    if not bona:
        raise ValueError("decomposition needs bona fide clips")
    if not spoof:
        raise ValueError("decomposition needs spoof audio")
    if scorer is None:
        raise ValueError("decomposition needs a scorer")
    sr = bona[0].sample_rate
    clips: List[ClipDecomposition] = []
    for clip in bona:
        clips.append(
            decompose_clip(
                clip.audio,
                clip.sample_rate,
                scorer,
                "bona",
                speaker_id=clip.speaker_id,
            )
        )
    for index, audio in enumerate(spoof):
        # Spoof audio is the vocoded counterpart of the
        # bona fide clip at the same index when the two
        # sequences line up; only then is the speaker
        # known.
        speaker_id = (
            bona[index].speaker_id if index < len(bona) else None
        )
        clips.append(
            decompose_clip(audio, sr, scorer, "spoof", speaker_id=speaker_id)
        )
    summaries = {
        kind: summarize_kind(kind, clips) for kind in ("bona", "spoof")
    }
    return clips, summaries
