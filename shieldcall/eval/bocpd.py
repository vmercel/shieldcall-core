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
from dataclasses import asdict, dataclass
from itertools import product
from typing import Dict, List, Optional, Sequence, Tuple

from ..acoustic.bocpd import (
    DEFAULT_CHANGE_WINDOW,
    DEFAULT_HAZARD,
    DEFAULT_PRIOR_KAPPA,
    BocpdConfig,
    BocpdDetector,
)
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
    "BocpdCandidate",
    "BocpdFit",
    "BocpdFitEvaluation",
    "BocpdReport",
    "BocpdSequence",
    "DEFAULT_FIT_CHANGE_WINDOWS",
    "DEFAULT_FIT_HAZARDS",
    "DEFAULT_FIT_PRIOR_STRENGTHS",
    "DEFAULT_MIN_PER_CLASS",
    "InsufficientBocpdDataError",
    "MIN_HANDOFF_AUC",
    "bocpd_score",
    "config_to_dict",
    "evaluate_bocpd",
    "evaluate_bocpd_fit",
    "fit_bocpd",
]


# ------------------------------------------------- hyperparameter fitting
# ADR-030: fitting the BOCPD hazard, change window, and
# prior strength on labelled splice sets, judged on
# held-out calls. This is a procedure, not a result:
# it returns a fitted configuration, never installs
# one, and no fitted value ships from this module,
# because no labelled splice set exists yet to fit on.
# The labels are call-level only (spliced or not), so
# the fit is discriminative -- the configuration whose
# per-call scores best separate the classes -- not a
# rate estimate from labelled change times, which no
# export carries.

# ADR-030 item 1: the default grid. Every value is an
# ADR-030 parameter, not a TDD quotation. The grid
# includes the ADR-024 defaults (hazard 0.01, window 2,
# strength 1.0), so the fit can always be compared
# with the provisional values on the same calls.
DEFAULT_FIT_HAZARDS: Tuple[float, ...] = (0.005, 0.01, 0.02, 0.05)
DEFAULT_FIT_CHANGE_WINDOWS: Tuple[int, ...] = (1, 2, 3)
DEFAULT_FIT_PRIOR_STRENGTHS: Tuple[float, ...] = (0.5, 1.0, 2.0, 5.0)

# ADR-030 item 3: minimum calls of each class in each
# set, matching the ADR-022 gate minimum of 20 per class.
DEFAULT_MIN_PER_CLASS = 20


def config_to_dict(config: BocpdConfig) -> Dict[str, object]:
    """JSON-ready form of a BOCPD configuration."""
    return {
        "hazard": float(config.hazard),
        "change_window": int(config.change_window),
        "prior_means": [float(v) for v in config.prior_means],
        "prior_kappa": float(config.prior_kappa),
        "prior_alpha": float(config.prior_alpha),
        "prior_betas": [float(v) for v in config.prior_betas],
        "max_run_length": int(config.max_run_length),
    }


def _report_to_dict(report: BocpdReport) -> Dict[str, object]:
    """JSON-ready form of a BOCPD report (tuples as lists)."""
    data = asdict(report)
    data["scores"] = [float(v) for v in report.scores]
    data["labels"] = [int(v) for v in report.labels]
    data["sequence_ids"] = [str(v) for v in report.sequence_ids]
    return data


@dataclass(frozen=True)
class BocpdCandidate:
    """One grid configuration scored on the fit set (ADR-030).

    ``report`` is the ADR-024 evaluator's report for this
    configuration on exactly the evaluable fit sequences:
    the same sequences for every candidate, so the AUCs
    are comparable.
    """

    config: BocpdConfig
    report: BocpdReport

    def to_dict(self) -> Dict[str, object]:
        return {"config": config_to_dict(self.config), "report": _report_to_dict(self.report)}


@dataclass(frozen=True)
class BocpdFit:
    """Grid-search fit of the BOCPD hyperparameters (ADR-030).

    ``candidates`` are in selection order, best first.
    ``n_sequences`` counts every sequence supplied,
    including too-short ones; ``n_evaluable``,
    ``n_spliced``, and ``n_unchanged`` count only the
    sequences every candidate was scored on. The fitted
    configuration is returned, never installed: the
    cascade and shadow defaults stay at the ADR-024
    provisional values until an operator adopts a fit
    on held-out evidence.
    """

    candidates: Tuple[BocpdCandidate, ...]
    best_config: BocpdConfig
    best_report: BocpdReport
    default_config: BocpdConfig
    default_report: BocpdReport
    n_sequences: int
    n_evaluable: int
    n_spliced: int
    n_unchanged: int
    n_too_short: int
    hazards: Tuple[float, ...]
    change_windows: Tuple[int, ...]
    prior_strengths: Tuple[float, ...]
    min_per_class: int
    threshold: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "candidates": [c.to_dict() for c in self.candidates],
            "best_config": config_to_dict(self.best_config),
            "best_report": _report_to_dict(self.best_report),
            "default_config": config_to_dict(self.default_config),
            "default_report": _report_to_dict(self.default_report),
            "n_sequences": int(self.n_sequences),
            "n_evaluable": int(self.n_evaluable),
            "n_spliced": int(self.n_spliced),
            "n_unchanged": int(self.n_unchanged),
            "n_too_short": int(self.n_too_short),
            "hazards": [float(v) for v in self.hazards],
            "change_windows": [int(v) for v in self.change_windows],
            "prior_strengths": [float(v) for v in self.prior_strengths],
            "min_per_class": int(self.min_per_class),
            "threshold": float(self.threshold),
        }


@dataclass(frozen=True)
class BocpdFitEvaluation:
    """Held-out judgement of a fitted BOCPD configuration (ADR-030).

    ``criterion_met`` is True only when the held-out AUC
    reaches the TDD Table 31 value of 0.75. ``held_out``
    and ``default_held_out`` are scored on the same
    held-out calls, so the fit's gain or loss against
    the ADR-024 defaults is visible, not assumed.
    ``held_out_from_training`` is the operator's
    attestation, carried verbatim, never inferred.
    """

    fit: BocpdFit
    held_out: BocpdReport
    default_held_out: BocpdReport
    criterion_met: bool
    held_out_auc_minus_default_auc: Optional[float]
    n_eval_sequences: int
    n_eval_too_short: int
    held_out_from_training: bool = False

    def to_dict(self) -> Dict[str, object]:
        return {
            "fit": self.fit.to_dict(),
            "held_out": _report_to_dict(self.held_out),
            "default_held_out": _report_to_dict(self.default_held_out),
            "criterion_met": bool(self.criterion_met),
            "held_out_auc_minus_default_auc": self.held_out_auc_minus_default_auc,
            "n_eval_sequences": int(self.n_eval_sequences),
            "n_eval_too_short": int(self.n_eval_too_short),
            "held_out_from_training": bool(self.held_out_from_training),
        }


def _validate_grid(
    hazards: Sequence[float],
    change_windows: Sequence[int],
    prior_strengths: Sequence[float],
) -> Tuple[Tuple[float, ...], Tuple[int, ...], Tuple[float, ...]]:
    """Validate and dedupe a grid; an empty grid is refused."""
    hazard_values = []
    for value in hazards:
        number = float(value)
        if not math.isfinite(number) or not 0.0 < number < 1.0:
            raise ValueError("fit hazards must be in (0, 1)")
        hazard_values.append(number)
    window_values = []
    for value in change_windows:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("fit change windows must be non-negative ints")
        if value < 0:
            raise ValueError("fit change windows must be non-negative ints")
        window_values.append(int(value))
    strength_values = []
    for value in prior_strengths:
        number = float(value)
        if not math.isfinite(number) or number <= 0:
            raise ValueError("fit prior strengths must be positive and finite")
        strength_values.append(number)
    if not hazard_values or not window_values or not strength_values:
        raise ValueError("fit grid needs at least one hazard, change window, and prior strength")
    return (
        tuple(sorted(set(hazard_values))),
        tuple(sorted(set(window_values))),
        tuple(sorted(set(strength_values))),
    )


def _validate_dimensions(sequences: Sequence[BocpdSequence], *, what: str) -> None:
    """Every sequence in a set must share one observation dimension.

    The TDD joint stream is (Tier 0 LLR, kappa); a set
    mixing dimensions has no single detector to fit.
    Empty sequences carry no dimension and are left to
    the too-short rule.
    """
    dimension: Optional[int] = None
    for sequence in sequences:
        if not isinstance(sequence, BocpdSequence):
            raise ValueError(f"{what} sequences must be BocpdSequence objects")
        for observation in sequence.observations:
            if dimension is None:
                dimension = len(observation)
            elif len(observation) != dimension:
                raise ValueError(
                    f"{what} sequences mix observation dimensions "
                    f"({dimension} and {len(observation)}); sequence "
                    f"{sequence.sequence_id!r} cannot be fitted with the rest"
                )


def _split_evaluable(
    sequences: Sequence[BocpdSequence], max_window: int
) -> Tuple[List[BocpdSequence], int]:
    """Split sequences by the uniform too-short rule (ADR-030 item 2).

    Sequences at or below the largest window in the grid
    are excluded for every candidate alike, so no window
    wins by excluding the calls it scores worst.
    """
    evaluable = [s for s in sequences if len(s.observations) > max_window]
    return evaluable, len(sequences) - len(evaluable)


def _check_class_counts(
    evaluable: Sequence[BocpdSequence],
    *,
    min_per_class: int,
    what: str,
    n_too_short: int,
) -> Tuple[int, int]:
    """Both classes must meet the minimum in the evaluable set."""
    n_spliced = sum(1 for s in evaluable if s.label == 1)
    n_unchanged = sum(1 for s in evaluable if s.label == 0)
    if n_spliced < int(min_per_class) or n_unchanged < int(min_per_class):
        raise InsufficientBocpdDataError(
            f"{what} set needs at least {int(min_per_class)} spliced and "
            f"{int(min_per_class)} unchanged sequences after the too-short "
            f"exclusion, got {n_spliced} spliced and {n_unchanged} unchanged "
            f"of {len(evaluable)} evaluable ({n_too_short} too short); "
            "no configuration fitted"
        )
    return n_spliced, n_unchanged


def _selection_key(candidate: BocpdCandidate) -> Tuple[float, float, float, float, float, float, float, int, float]:
    """Ordering for candidates: AUC first, defaults on ties.

    Exact ties on AUC are broken by detection rate, then
    false-alarm rate, then distance to the ADR-024
    defaults (window, log hazard, log strength), so
    evidence that cannot distinguish configurations
    keeps the provisional values. The final hazard,
    window, and strength terms make the order total and
    deterministic over a deduped grid.
    """
    report = candidate.report
    auc = -1.0 if report.auc is None else float(report.auc)
    config = candidate.config
    strength = float(config.prior_kappa)
    return (
        -auc,
        -float(report.detection_rate),
        float(report.false_alarm_rate),
        float(abs(int(config.change_window) - DEFAULT_CHANGE_WINDOW)),
        abs(math.log(float(config.hazard) / DEFAULT_HAZARD)),
        abs(math.log(strength / DEFAULT_PRIOR_KAPPA)),
        float(config.hazard),
        int(config.change_window),
        strength,
    )


def fit_bocpd(
    sequences: Sequence[BocpdSequence],
    *,
    hazards: Sequence[float] = DEFAULT_FIT_HAZARDS,
    change_windows: Sequence[int] = DEFAULT_FIT_CHANGE_WINDOWS,
    prior_strengths: Sequence[float] = DEFAULT_FIT_PRIOR_STRENGTHS,
    min_per_class: int = DEFAULT_MIN_PER_CLASS,
    threshold: float = 0.5,
) -> BocpdFit:
    """Fit the BOCPD hyperparameters on labelled splice sequences (ADR-030).

    Every configuration in the grid is scored on exactly
    the evaluable sequences, and the winner is the
    highest fit AUC under the stated tie-breaks. The
    fitted configuration is returned, never installed.
    Raises ``InsufficientBocpdDataError`` instead of any
    guessed configuration when the evaluable set cannot
    support a fit.
    """
    if int(min_per_class) < 1:
        raise ValueError("min_per_class must be at least 1")
    if not math.isfinite(float(threshold)) or not 0.0 <= float(threshold) <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    hazard_values, window_values, strength_values = _validate_grid(
        hazards, change_windows, prior_strengths
    )
    rows = list(sequences)
    if not rows:
        raise InsufficientBocpdDataError("bocpd fitting needs at least one sequence")
    _validate_dimensions(rows, what="fit")
    max_window = max(window_values)
    evaluable, n_too_short = _split_evaluable(rows, max_window)
    n_spliced, n_unchanged = _check_class_counts(
        evaluable,
        min_per_class=int(min_per_class),
        what="fit",
        n_too_short=n_too_short,
    )
    candidates: List[BocpdCandidate] = []
    for hazard, window, strength in product(hazard_values, window_values, strength_values):
        config = BocpdConfig(
            hazard=float(hazard),
            change_window=int(window),
            prior_kappa=float(strength),
            prior_alpha=float(strength),
        )
        report = evaluate_bocpd(evaluable, config, threshold=float(threshold))
        candidates.append(BocpdCandidate(config=config, report=report))
    candidates.sort(key=_selection_key)
    default_config = BocpdConfig()
    default_report = next(
        (c.report for c in candidates if c.config == default_config),
        evaluate_bocpd(evaluable, default_config, threshold=float(threshold)),
    )
    best = candidates[0]
    return BocpdFit(
        candidates=tuple(candidates),
        best_config=best.config,
        best_report=best.report,
        default_config=default_config,
        default_report=default_report,
        n_sequences=len(rows),
        n_evaluable=len(evaluable),
        n_spliced=n_spliced,
        n_unchanged=n_unchanged,
        n_too_short=n_too_short,
        hazards=hazard_values,
        change_windows=window_values,
        prior_strengths=strength_values,
        min_per_class=int(min_per_class),
        threshold=float(threshold),
    )


def evaluate_bocpd_fit(
    fit_sequences: Sequence[BocpdSequence],
    eval_sequences: Sequence[BocpdSequence],
    *,
    hazards: Sequence[float] = DEFAULT_FIT_HAZARDS,
    change_windows: Sequence[int] = DEFAULT_FIT_CHANGE_WINDOWS,
    prior_strengths: Sequence[float] = DEFAULT_FIT_PRIOR_STRENGTHS,
    min_per_class: int = DEFAULT_MIN_PER_CLASS,
    threshold: float = 0.5,
    held_out_from_training: bool = False,
) -> BocpdFitEvaluation:
    """Fit on one splice set and judge the winner on a disjoint set (ADR-030).

    The two sets must be disjoint by ``sequence_id``:
    an overlap is refused naming the ids, and unnamed
    sequences are refused because disjointness cannot
    be proved for them. ``held_out_from_training`` is
    the operator's attestation that both sets are held
    out from backbone training; it is reported
    verbatim, never inferred.
    """
    hazard_values, window_values, strength_values = _validate_grid(
        hazards, change_windows, prior_strengths
    )
    fit_rows = list(fit_sequences)
    eval_rows = list(eval_sequences)
    if not fit_rows or not eval_rows:
        raise InsufficientBocpdDataError(
            "bocpd fit evaluation needs at least one fit sequence and one evaluation sequence"
        )
    _validate_dimensions(fit_rows, what="fit")
    _validate_dimensions(eval_rows, what="evaluation")
    unnamed = sum(1 for s in fit_rows + eval_rows if not str(s.sequence_id))
    if unnamed:
        raise ValueError(
            f"{unnamed} sequences carry no sequence_id; fit and evaluation "
            "sets must be proved disjoint by id, or the held-out claim is false"
        )
    overlap = sorted({str(s.sequence_id) for s in fit_rows} & {str(s.sequence_id) for s in eval_rows})
    if overlap:
        raise ValueError(
            f"fit and evaluation sets share {len(overlap)} sequence ids "
            f"{overlap[:5]}; the evaluation set must be disjoint by "
            "sequence_id from the fit set, or the held-out claim is false"
        )
    fit = fit_bocpd(
        fit_rows,
        hazards=hazard_values,
        change_windows=window_values,
        prior_strengths=strength_values,
        min_per_class=int(min_per_class),
        threshold=float(threshold),
    )
    max_window = max(window_values)
    evaluable, n_too_short = _split_evaluable(eval_rows, max_window)
    _check_class_counts(
        evaluable,
        min_per_class=int(min_per_class),
        what="evaluation",
        n_too_short=n_too_short,
    )
    held_out = evaluate_bocpd(evaluable, fit.best_config, threshold=float(threshold))
    default_held_out = evaluate_bocpd(
        evaluable, BocpdConfig(), threshold=float(threshold)
    )
    auc_delta: Optional[float] = None
    if held_out.auc is not None and default_held_out.auc is not None:
        auc_delta = float(held_out.auc) - float(default_held_out.auc)
    return BocpdFitEvaluation(
        fit=fit,
        held_out=held_out,
        default_held_out=default_held_out,
        criterion_met=bool(
            held_out.auc is not None and held_out.auc >= MIN_HANDOFF_AUC
        ),
        held_out_auc_minus_default_auc=auc_delta,
        n_eval_sequences=len(eval_rows),
        n_eval_too_short=n_too_short,
        held_out_from_training=bool(held_out_from_training),
    )
