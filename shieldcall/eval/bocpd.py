"""Offline splice-set evaluation for BOCPD handoff detection (ADR-024).

TDD Table 31: BOCPD with continuity continues only if
handoff detection AUC is at least 0.75 on splice sets;
otherwise keep CUSUM and record the negative result.
This module is that measurement, on operator-labelled
sequences of joint observations. It generates no data:
sequences come from the caller or from the lab script
over a labelled export.

The per-call score is the largest change probability
h_t over steps after the first w, where w is the
detector change window. The first w steps cannot
discriminate: h_t is 1 there by the definition of
h_t, whatever the data says. Sequences of w steps or
fewer are therefore refused as too short to judge,
counted by reason, never scored as no-change.

Labels follow the repo convention: 1 is a spliced call
(a voice change inside the call), 0 is a call with no
change. Nothing here touches a live decision path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from ..acoustic.bocpd import BocpdConfig, BocpdDetector
from .metrics import auc_roc

# TDD Table 31: handoff detection continues only at this AUC.
MIN_HANDOFF_AUC = 0.75


class InsufficientBocpdDataError(ValueError):
    """No evaluable splice sequence was supplied.

    Raised instead of any invented AUC. The message
    states the counts, so the operator knows exactly
    what collection is still owed.
    """


@dataclass(frozen=True)
class BocpdSequence:
    """One labelled call, as a sequence of joint observations.

    ``observations`` is one joint vector per step, in
    call order. In the TDD use each vector is
    (Tier 0 LLR, voice-continuity kappa) for one window.
    ``sequence_id`` names the call for audit; it is
    carried verbatim and never used to split or group.
    """

    label: int
    observations: Tuple[Tuple[float, ...], ...]
    sequence_id: str = ""

    def __post_init__(self) -> None:
        if self.label not in (0, 1):
            raise ValueError("label must be 0 (no change) or 1 (spliced)")
        for observation in self.observations:
            if len(observation) == 0:
                raise ValueError("observations must not be empty vectors")
            for value in observation:
                if not math.isfinite(float(value)):
                    raise ValueError("observations must be finite")


@dataclass(frozen=True)
class BocpdReport:
    """Splice-set measurement for one detector configuration."""

    n_sequences: int
    n_spliced: int
    n_unchanged: int
    n_too_short: int
    auc: Optional[float]
    detection_rate: float
    false_alarm_rate: float
    threshold: float
    change_window: int
    hazard: float
    passes_kill_criterion: bool
    scores: Tuple[float, ...]
    labels: Tuple[int, ...]
    sequence_ids: Tuple[str, ...]


def bocpd_score(
    observations: Sequence[Sequence[float]],
    config: Optional[BocpdConfig] = None,
) -> float:
    """Per-call handoff score: max h_t after the first w steps.

    Refuses sequences of w steps or fewer: they cannot
    discriminate, and scoring them would report the
    trivial early h_t of 1 as evidence.
    """
    cfg = config or BocpdConfig()
    rows = [tuple(float(v) for v in obs) for obs in observations]
    if len(rows) <= cfg.change_window:
        raise InsufficientBocpdDataError(
            f"sequence has {len(rows)} steps, no more than the "
            f"change window {cfg.change_window}; it cannot be scored"
        )
    detector = BocpdDetector(cfg)
    best = 0.0
    for index, observation in enumerate(rows, start=1):
        step = detector.update(observation)
        if index > cfg.change_window:
            best = max(best, step.change_probability)
    return float(best)


def evaluate_bocpd(
    sequences: Sequence[BocpdSequence],
    config: Optional[BocpdConfig] = None,
    *,
    threshold: float = 0.5,
) -> BocpdReport:
    """Measure the detector on labelled splice sequences.

    Too-short sequences are counted and excluded, never
    scored. With only one class present the AUC is None
    and the kill criterion is not met: a single-class
    set cannot show discrimination.
    """
    cfg = config or BocpdConfig()
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    rows = list(sequences)
    if not rows:
        raise InsufficientBocpdDataError("evaluate_bocpd needs at least one sequence")
    scores: List[float] = []
    labels: List[int] = []
    ids: List[str] = []
    n_too_short = 0
    for sequence in rows:
        if len(sequence.observations) <= cfg.change_window:
            n_too_short += 1
            continue
        scores.append(bocpd_score(sequence.observations, cfg))
        labels.append(sequence.label)
        ids.append(sequence.sequence_id)
    if not scores:
        raise InsufficientBocpdDataError(
            f"no evaluable sequence: {len(rows)} supplied, "
            f"{n_too_short} too short for change window {cfg.change_window}"
        )
    spliced = [s for s, lab in zip(scores, labels) if lab == 1]
    unchanged = [s for s, lab in zip(scores, labels) if lab == 0]
    detection_rate = (
        sum(1 for s in spliced if s > threshold) / len(spliced) if spliced else 0.0
    )
    false_alarm_rate = (
        sum(1 for s in unchanged if s > threshold) / len(unchanged) if unchanged else 0.0
    )
    auc = auc_roc(labels, scores) if spliced and unchanged else None
    return BocpdReport(
        n_sequences=len(rows),
        n_spliced=len(spliced),
        n_unchanged=len(unchanged),
        n_too_short=n_too_short,
        auc=None if auc is None else float(auc),
        detection_rate=float(detection_rate),
        false_alarm_rate=float(false_alarm_rate),
        threshold=float(threshold),
        change_window=int(cfg.change_window),
        hazard=float(cfg.hazard),
        passes_kill_criterion=bool(auc is not None and auc >= MIN_HANDOFF_AUC),
        scores=tuple(float(s) for s in scores),
        labels=tuple(int(lab) for lab in labels),
        sequence_ids=tuple(ids),
    )


__all__ = [
    "BocpdReport",
    "BocpdSequence",
    "InsufficientBocpdDataError",
    "MIN_HANDOFF_AUC",
    "bocpd_score",
    "evaluate_bocpd",
]
