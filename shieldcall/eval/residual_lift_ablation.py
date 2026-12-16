"""Residual-lift ablation (ADR-035).

ADR-034 decomposed the percept amplification and left
three candidate stages for the next fix: the residual
heuristic, its double entry through the fusion lift,
or the one-step belief flip. ADR-035 decides the
double entry is addressed first, because it is the
only one of the three that is a structural defect
provable without new data: the residual cue already
carries weight 0.45 inside the frame score, and the
fusion lift ``max(blend, 0.65 * residual + 0.35 *
blend)`` then lets the same cue override the blend a
second time. Retuning the heuristic itself needs
labelled real spoof audio, and damping the belief
update would mask an upstream fault while also
delaying genuine detections.

This module measures the counterfactual on the
ADR-034 decomposition: the same fuse rows with the
lift removed (effective synth is the peak blend, so
the residual cue counts exactly once, inside the
frame score). It also states the pre-registered
acceptance test an adoption decision must pass on a
larger or real-spoof corpus before the production
default moves:

1. the bona fide median maximum effective synth
   falls when the lift is removed;
2. the spoof-minus-bona separation at the maximum
   row does not shrink;
3. the spoof-minus-bona separation at the median
   row does not shrink;
4. the ADR-034 replication still agrees with the
   pipeline (max reported diff is zero), so the
   counterfactual rows are the pipeline's own
   arithmetic, not an approximation.

Judging the test on the current 32-clip toy corpus
is reported for the record only. It adopts nothing:
the FusionEngine default stays at the historical
0.65 weight until the same test passes on a corpus
that can carry the verdict.

ADR-036 runs the same test on the larger held-out
corpus (every speaker the scorer was not fitted on)
and adds a speaker-level sensitivity check beside
the clip-level medians: per-speaker medians first,
then the median across speakers, so a separation
driven by a few speakers is visible. The registered
verdict still comes from the clip-level medians.
The test was met there, and ADR-037 adopted weight
0 as the production default.

Since adoption, the decomposition's effective values
already exclude the lift, so lift-on rows are
computed here from each row's blend and residual cue
at the historical weight. That keeps the comparison
identical to the pre-adoption one and re-runnable on
any future corpus, including a real-spoof one.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from .percept_amplification import ClipDecomposition

# The pre-adoption lift weight (ADR-035). Lift-on rows
# are computed at this weight explicitly (ADR-037), so
# the ablation does not depend on the pipeline default.
HISTORICAL_LIFT_WEIGHT = 0.65


@dataclass(frozen=True)
class KindAblation:
    """Medians across clips of one kind, lift on vs off."""

    kind: str
    n_clips: int
    median_first_effective_on: Optional[float]
    median_first_effective_off: Optional[float]
    median_median_effective_on: Optional[float]
    median_median_effective_off: Optional[float]
    median_max_effective_on: Optional[float]
    median_max_effective_off: Optional[float]
    max_reported_diff: float
    # ADR-036 speaker-level sensitivity: median across
    # speakers of each speaker's median clip value.
    # Clips without a speaker contribute no row, so a
    # corpus with no speaker ids reports None here.
    n_speakers: int = 0
    speaker_median_median_effective_on: Optional[float] = None
    speaker_median_median_effective_off: Optional[float] = None
    speaker_median_max_effective_on: Optional[float] = None
    speaker_median_max_effective_off: Optional[float] = None

    def to_dict(self) -> Dict[str, object]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class AcceptanceVerdict:
    """The ADR-035 acceptance test, judged on one corpus."""

    bona_max_falls: bool
    max_separation_kept: bool
    median_separation_kept: bool
    replication_exact: bool
    separation_max_on: Optional[float]
    separation_max_off: Optional[float]
    separation_median_on: Optional[float]
    separation_median_off: Optional[float]

    @property
    def met(self) -> bool:
        return (
            self.bona_max_falls
            and self.max_separation_kept
            and self.median_separation_kept
            and self.replication_exact
        )

    def to_dict(self) -> Dict[str, object]:
        out = dict(self.__dict__)
        out["met"] = self.met
        return out


def _median(values: Sequence[Optional[float]]) -> Optional[float]:
    present = [float(v) for v in values if v is not None]
    if not present:
        return None
    return float(statistics.median(present))


def _lift_on(row) -> float:
    """Effective synth at the historical lift weight."""
    w = HISTORICAL_LIFT_WEIGHT
    return min(
        max(row.blend, w * row.residual_cue + (1.0 - w) * row.blend),
        1.0,
    )


def _clip_values(clip: ClipDecomposition):
    """(first, median, max) effective synth, lift on and off.

    Lift on is computed at the historical weight from
    each row's blend and residual cue (ADR-037), not
    read from the row's effective value, which
    excludes the lift since adoption. Lift off means
    the effective synth is the peak blend on every
    speech row. The maximum row is re-selected under
    each condition, because removing the lift can move
    which row is largest.
    """
    rows = clip.speech_rows
    if not rows:
        return (None, None, None), (None, None, None)
    on_values = [_lift_on(row) for row in rows]
    on = (
        on_values[0],
        float(statistics.median(on_values)),
        max(on_values),
    )
    off = (
        rows[0].blend,
        float(statistics.median(row.blend for row in rows)),
        max(row.blend for row in rows),
    )
    return on, off


def _speaker_median(
    selected: Sequence[ClipDecomposition],
    pairs,
    condition: int,
    position: int,
) -> Optional[float]:
    """Median across speakers of per-speaker medians.

    ``condition`` is 0 for lift on, 1 for lift off;
    ``position`` is the _clip_values index (1 median
    row, 2 maximum row). Clips with no speaker id or
    no speech rows contribute nothing.
    """
    by_speaker: Dict[str, List[Optional[float]]] = {}
    for clip, pair in zip(selected, pairs):
        if clip.speaker_id is None:
            continue
        by_speaker.setdefault(clip.speaker_id, []).append(
            pair[condition][position]
        )
    per_speaker = [
        _median(values) for values in by_speaker.values()
    ]
    return _median(per_speaker)


def ablate_kind(
    kind: str, clips: Sequence[ClipDecomposition]
) -> KindAblation:
    selected = [clip for clip in clips if clip.kind == kind]
    pairs = [_clip_values(clip) for clip in selected]
    speakers = {
        clip.speaker_id for clip in selected if clip.speaker_id is not None
    }
    return KindAblation(
        kind=kind,
        n_clips=len(selected),
        median_first_effective_on=_median([p[0][0] for p in pairs]),
        median_first_effective_off=_median([p[1][0] for p in pairs]),
        median_median_effective_on=_median([p[0][1] for p in pairs]),
        median_median_effective_off=_median([p[1][1] for p in pairs]),
        median_max_effective_on=_median([p[0][2] for p in pairs]),
        median_max_effective_off=_median([p[1][2] for p in pairs]),
        max_reported_diff=max(
            (clip.max_reported_diff for clip in selected), default=0.0
        ),
        n_speakers=len(speakers),
        speaker_median_median_effective_on=_speaker_median(
            selected, pairs, 0, 1
        ),
        speaker_median_median_effective_off=_speaker_median(
            selected, pairs, 1, 1
        ),
        speaker_median_max_effective_on=_speaker_median(
            selected, pairs, 0, 2
        ),
        speaker_median_max_effective_off=_speaker_median(
            selected, pairs, 1, 2
        ),
    )


def _separation(
    spoof: Optional[float], bona: Optional[float]
) -> Optional[float]:
    if spoof is None or bona is None:
        return None
    return spoof - bona


def judge_acceptance(
    bona: KindAblation, spoof: KindAblation
) -> AcceptanceVerdict:
    """Judge the pre-registered ADR-035 acceptance test.

    Missing values fail closed: a corpus with no
    speech rows for either kind cannot pass.
    """
    sep_max_on = _separation(
        spoof.median_max_effective_on, bona.median_max_effective_on
    )
    sep_max_off = _separation(
        spoof.median_max_effective_off, bona.median_max_effective_off
    )
    sep_med_on = _separation(
        spoof.median_median_effective_on,
        bona.median_median_effective_on,
    )
    sep_med_off = _separation(
        spoof.median_median_effective_off,
        bona.median_median_effective_off,
    )
    bona_max_falls = (
        bona.median_max_effective_on is not None
        and bona.median_max_effective_off is not None
        and bona.median_max_effective_off < bona.median_max_effective_on
    )
    return AcceptanceVerdict(
        bona_max_falls=bona_max_falls,
        max_separation_kept=(
            sep_max_on is not None
            and sep_max_off is not None
            and sep_max_off >= sep_max_on
        ),
        median_separation_kept=(
            sep_med_on is not None
            and sep_med_off is not None
            and sep_med_off >= sep_med_on
        ),
        replication_exact=(
            bona.max_reported_diff == 0.0 and spoof.max_reported_diff == 0.0
        ),
        separation_max_on=sep_max_on,
        separation_max_off=sep_max_off,
        separation_median_on=sep_med_on,
        separation_median_off=sep_med_off,
    )


def ablate_corpus(
    clips: Sequence[ClipDecomposition],
) -> Dict[str, object]:
    """Ablation summaries plus the acceptance verdict."""
    if not clips:
        raise ValueError("ablation needs decomposed clips")
    kinds = {kind: ablate_kind(kind, clips) for kind in ("bona", "spoof")}
    verdict = judge_acceptance(kinds["bona"], kinds["spoof"])
    return {"kinds": kinds, "verdict": verdict}
