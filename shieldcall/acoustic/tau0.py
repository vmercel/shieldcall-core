"""Tau0 fitted from benign shadow traffic (TDD v2.0 section 6.5;
ADR-020; ADR-016 follow-up (b)).

``tau0`` is the Tier 0 LLR threshold that triggers Tier 1. Its
neutral default (0.0, in ``CascadeConfig``) is not a fitted
operating point. TDD Table 31 fixes the target before the work
starts: the cascade trigger rate must be at most 0.15 on benign
traffic. This module fits tau0 from labelled shadow windows
once the operator has them; it invents no threshold from
synthetic data and returns none when the evidence cannot
support one.

The fit charges every trigger reason against the same
budget. The first window of each call, a latched
change-point alarm, a latched requested action, and the
random audit all trigger whether tau0 is high or low, so
tau0 is fitted against the budget that remains after those
reasons, measured on the same benign windows. When the
other reasons alone already exceed the target, the scope
is infeasible and its tau0 is None: no threshold can fix
that case, and returning one would pretend otherwise.

Labels are the operator's. Shadow records carry no label,
and none is inferred from CSCF tiers or Tier 1 scores,
which would be circular. Fitting and reporting on the
same windows is optimistic by construction (a quantile
threshold meets its target in-sample up to ties), so the
fit reports a bootstrap interval and evaluation is a
separate function meant for held-out rows.

Labels follow the repo convention: 1 = spoof, 0 = bona fide.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple, Union

from .cascade import MAX_BENIGN_TRIGGER_RATE

# ADR-020 item 3: a cell earns its own tau0 only with at least
# this many benign windows. Fewer fall back to the pooled fit,
# visibly, in ``fallback_cells``. A tail quantile needs more
# support than the affine maps of ADR-005 (minimum 20 per
# class); 50 is the floor below which the rank this
# estimator returns is mostly noise.
DEFAULT_MIN_BENIGN_WINDOWS = 50
DEFAULT_BOOTSTRAP_SAMPLES = 200


class InsufficientShadowDataError(ValueError):
    """Too few benign shadow windows to fit tau0.

    Raised instead of any guessed threshold. The message
    states the counts, so the operator knows exactly what
    shadow collection is still owed.
    """


@dataclass(frozen=True)
class Tau0Row:
    """One labelled window for tau0 fitting or evaluation.

    ``other_triggered`` covers the change-point, requested-
    action, and random-audit reasons only. The first-window
    reason is carried separately in ``is_first_window`` so
    it is charged once and never double-counted. ``cell``
    is the channel cell (ADR-005/ADR-007); ``"unknown"``
    when the export carries none.
    """

    tier0_llr: float
    label: int
    cell: str = "unknown"
    other_triggered: bool = False
    is_first_window: bool = False


@dataclass(frozen=True)
class Tau0CellFit:
    """Tau0 fit for one channel cell (or the pooled scope)."""

    cell: str
    n_benign: int
    n_spoof: int
    tau0: Optional[float]
    feasible: bool
    fallback: bool
    other_trigger_rate: float
    benign_trigger_rate: Optional[float]
    tau0_only_rate: Optional[float]
    spoof_tier0_recall: Optional[float]


@dataclass(frozen=True)
class Tau0Fit:
    """Tau0 fit over a labelled shadow export (ADR-020)."""

    target_trigger_rate: float
    min_benign_windows: int
    n_windows: int
    n_benign: int
    n_spoof: int
    tau0: Optional[float]
    feasible: bool
    fallback_cells: FrozenSet[str]
    cells: Dict[str, Tau0CellFit]
    other_trigger_rate: float
    benign_trigger_rate: Optional[float]
    tau0_only_rate: Optional[float]
    spoof_tier0_recall: Optional[float]
    bootstrap_ci_low: Optional[float] = None
    bootstrap_ci_high: Optional[float] = None
    bootstrap_samples: int = 0

    def tau0_for(self, cell: str) -> Optional[float]:
        """Tau0 for a cell: its own fit, else the pooled fit.

        Returns None when the pooled fit itself is infeasible,
        so no caller can mistake an absent threshold for 0.0.
        """
        fitted = self.cells.get(str(cell))
        if fitted is not None and not fitted.fallback and fitted.tau0 is not None:
            return fitted.tau0
        return self.tau0


@dataclass(frozen=True)
class Tau0Evaluation:
    """Tau0 measured on rows the fit did not see (ADR-020 item 5)."""

    n_windows: int
    n_benign: int
    n_spoof: int
    target_trigger_rate: float
    benign_trigger_rate: float
    tau0_only_rate: float
    other_trigger_rate: float
    spoof_tier0_recall: Optional[float]
    spoof_tier0_miss_rate: Optional[float]
    passes_target: bool


def _validate_rows(rows: Sequence[Tau0Row]) -> List[Tau0Row]:
    rows = list(rows)
    if not rows:
        raise ValueError("tau0 fitting needs at least one row")
    for row in rows:
        if not isinstance(row, Tau0Row):
            raise ValueError("rows must be Tau0Row objects")
        if not math.isfinite(float(row.tier0_llr)):
            raise ValueError("tier0_llr must be finite")
        if row.label not in (0, 1):
            raise ValueError("label must be 0 (bona fide) or 1 (spoof)")
        if not isinstance(row.cell, str) or not row.cell:
            raise ValueError("cell must be a non-empty string")
    return rows


def _other_triggered(row: Tau0Row) -> bool:
    return bool(row.other_triggered or row.is_first_window)


def _scope_threshold(
    benign: Sequence[Tau0Row], remaining_budget: float
) -> Optional[float]:
    """Order-statistic tau0 for one scope, or None if infeasible.

    ``remaining_budget`` is the trigger-rate budget left after
    the other reasons, as a fraction of all benign windows in
    scope. The threshold is chosen over the benign windows
    the other reasons did not trigger: with ``k`` allowed
    LLR triggers, tau0 is the LLR at rank ``k`` in
    descending order, so at most ``k`` windows exceed it.
    A window whose LLR equals tau0 does not trigger on the
    LLR reason (strict ``>`` in ``CascadeTrigger``), so ties
    can only undershoot the target, never overshoot it.
    """
    if remaining_budget < 0:
        return None
    free = [float(r.tier0_llr) for r in benign if not _other_triggered(r)]
    if not free:
        # Every benign window already triggers on another
        # reason. Any tau0 meets the rate; return the most
        # conservative one, above which no LLR can trigger.
        return float(max(float(r.tier0_llr) for r in benign))
    allowed = int(math.floor(remaining_budget * len(benign) + 1e-9))
    # The 1e-9 guards the exact-boundary case against binary
    # floating error: 0.15 - 0.10 is 0.049999... in float,
    # which would otherwise floor one allowed trigger away.
    ordered = sorted(free, reverse=True)
    if allowed <= 0:
        return float(ordered[0])
    if allowed >= len(ordered):
        return float(ordered[-1])
    return float(ordered[allowed])


def _scope_rates(
    benign: Sequence[Tau0Row],
    spoof: Sequence[Tau0Row],
    tau0: Optional[float],
) -> Tuple[float, Optional[float], Optional[float], Optional[float]]:
    """Other rate, benign trigger rate, tau0-only rate, spoof recall."""
    other = (
        sum(1 for r in benign if _other_triggered(r)) / len(benign) if benign else 0.0
    )
    if tau0 is None:
        return float(other), None, None, None
    triggered = sum(
        1 for r in benign if _other_triggered(r) or float(r.tier0_llr) > tau0
    )
    tau0_only = sum(1 for r in benign if float(r.tier0_llr) > tau0) / len(benign)
    recall = (
        sum(1 for r in spoof if float(r.tier0_llr) > tau0) / len(spoof)
        if spoof
        else None
    )
    return float(other), float(triggered / len(benign)), float(tau0_only), recall


def _bootstrap_ci(
    benign: Sequence[Tau0Row],
    tau0: float,
    *,
    samples: int,
    seed: Optional[int],
    confidence: float,
) -> Tuple[Optional[float], Optional[float]]:
    """Percentile bootstrap interval for the benign trigger rate.

    Resamples benign rows with replacement, keeping each
    row's LLR paired with its other-trigger flags. The
    interval describes the fitted tau0's rate, it never
    moves the threshold.
    """
    if samples <= 0 or not benign:
        return None, None
    rng = random.Random(seed)
    n = len(benign)
    rates = []
    for _ in range(samples):
        drawn = [benign[rng.randrange(n)] for _ in range(n)]
        triggered = sum(
            1 for r in drawn if _other_triggered(r) or float(r.tier0_llr) > tau0
        )
        rates.append(triggered / n)
    ordered = sorted(rates)
    tail = (1.0 - float(confidence)) / 2.0
    low_index = int(math.floor(tail * len(ordered)))
    high_index = int(math.ceil((1.0 - tail) * len(ordered))) - 1
    low_index = max(0, min(low_index, len(ordered) - 1))
    high_index = max(0, min(high_index, len(ordered) - 1))
    return float(ordered[low_index]), float(ordered[high_index])


def fit_tau0(
    rows: Sequence[Tau0Row],
    *,
    target_trigger_rate: float = MAX_BENIGN_TRIGGER_RATE,
    min_benign_windows: int = DEFAULT_MIN_BENIGN_WINDOWS,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    bootstrap_seed: Optional[int] = None,
    confidence: float = 0.95,
) -> Tau0Fit:
    """Fit tau0 from labelled benign shadow windows (ADR-020).

    The pooled fit needs at least ``min_benign_windows``
    benign windows, or ``InsufficientShadowDataError`` is
    raised and no tau0 is returned. Per-cell fits use the
    same minimum; cells below it fall back to the pooled
    tau0 and are listed in ``fallback_cells``. A scope
    whose other-reason rate alone exceeds the target is
    infeasible: its tau0 is None and the pooled
    ``feasible`` flag is False. The bootstrap interval
    bounds the pooled benign trigger rate at the fitted
    tau0; it is evidence about the threshold, not a
    second fit.
    """
    rows = _validate_rows(rows)
    target = float(target_trigger_rate)
    if not (0.0 < target <= 1.0) or not math.isfinite(target):
        raise ValueError("target_trigger_rate must be in (0, 1]")
    if int(min_benign_windows) < 1:
        raise ValueError("min_benign_windows must be at least 1")
    if int(bootstrap_samples) < 0:
        raise ValueError("bootstrap_samples must not be negative")
    if not (0.0 < float(confidence) < 1.0):
        raise ValueError("confidence must be in (0, 1)")
    benign = [r for r in rows if r.label == 0]
    spoof = [r for r in rows if r.label == 1]
    if len(benign) < int(min_benign_windows):
        raise InsufficientShadowDataError(
            f"tau0 needs at least {int(min_benign_windows)} benign shadow "
            f"windows, got {len(benign)} of {len(rows)} rows; no tau0 fitted"
        )
    # The other rate is computed independently of any LLR
    # threshold inside _scope_rates; tau0=0.0 here only
    # fills the remaining return slots, which are discarded.
    other_rate, _, _, _ = _scope_rates(benign, spoof, 0.0)
    remaining = target - other_rate
    pooled_tau0 = _scope_threshold(benign, remaining)
    feasible = pooled_tau0 is not None
    _, pooled_rate, pooled_only, pooled_recall = _scope_rates(
        benign, spoof, pooled_tau0
    )
    ci_low, ci_high = (None, None)
    if feasible and pooled_tau0 is not None:
        ci_low, ci_high = _bootstrap_ci(
            benign,
            pooled_tau0,
            samples=int(bootstrap_samples),
            seed=bootstrap_seed,
            confidence=float(confidence),
        )

    cells: Dict[str, Tau0CellFit] = {}
    fallback: set = set()
    by_cell: Dict[str, List[Tau0Row]] = {}
    for row in rows:
        by_cell.setdefault(row.cell, []).append(row)
    for cell, cell_rows in sorted(by_cell.items()):
        cell_benign = [r for r in cell_rows if r.label == 0]
        cell_spoof = [r for r in cell_rows if r.label == 1]
        cell_other = (
            sum(1 for r in cell_benign if _other_triggered(r)) / len(cell_benign)
            if cell_benign
            else 0.0
        )
        if len(cell_benign) < int(min_benign_windows):
            fallback.add(cell)
            _, c_rate, c_only, c_recall = _scope_rates(
                cell_benign, cell_spoof, pooled_tau0
            )
            cells[cell] = Tau0CellFit(
                cell=cell,
                n_benign=len(cell_benign),
                n_spoof=len(cell_spoof),
                tau0=pooled_tau0,
                feasible=feasible,
                fallback=True,
                other_trigger_rate=float(cell_other),
                benign_trigger_rate=c_rate,
                tau0_only_rate=c_only,
                spoof_tier0_recall=c_recall,
            )
            continue
        cell_tau0 = _scope_threshold(cell_benign, target - cell_other)
        _, c_rate, c_only, c_recall = _scope_rates(
            cell_benign, cell_spoof, cell_tau0
        )
        cells[cell] = Tau0CellFit(
            cell=cell,
            n_benign=len(cell_benign),
            n_spoof=len(cell_spoof),
            tau0=cell_tau0,
            feasible=cell_tau0 is not None,
            fallback=False,
            other_trigger_rate=float(cell_other),
            benign_trigger_rate=c_rate,
            tau0_only_rate=c_only,
            spoof_tier0_recall=c_recall,
        )

    return Tau0Fit(
        target_trigger_rate=target,
        min_benign_windows=int(min_benign_windows),
        n_windows=len(rows),
        n_benign=len(benign),
        n_spoof=len(spoof),
        tau0=pooled_tau0,
        feasible=feasible,
        fallback_cells=frozenset(fallback),
        cells=cells,
        other_trigger_rate=float(other_rate),
        benign_trigger_rate=pooled_rate,
        tau0_only_rate=pooled_only,
        spoof_tier0_recall=pooled_recall,
        bootstrap_ci_low=ci_low,
        bootstrap_ci_high=ci_high,
        bootstrap_samples=int(bootstrap_samples) if feasible else 0,
    )


def evaluate_tau0(
    rows: Sequence[Tau0Row],
    tau0: Union[float, Mapping[str, float]],
    *,
    pooled_tau0: Optional[float] = None,
    target_trigger_rate: float = MAX_BENIGN_TRIGGER_RATE,
) -> Tau0Evaluation:
    """Measure a tau0 on rows the fit did not see (ADR-020 item 5).

    ``tau0`` is one threshold for every cell, or a mapping
    from cell to threshold. With a mapping, every cell
    present in ``rows`` needs an entry, or ``pooled_tau0``
    must be supplied as the fallback; a missing cell raises
    naming the cell, instead of silently counting its
    windows as untriggered. The caller is responsible for
    the rows being held out from the fit: this function
    cannot know whether two exports overlap.
    """
    rows = _validate_rows(rows)
    target = float(target_trigger_rate)
    if not (0.0 < target <= 1.0) or not math.isfinite(target):
        raise ValueError("target_trigger_rate must be in (0, 1]")

    def threshold_for(cell: str) -> float:
        if isinstance(tau0, Mapping):
            if cell in tau0:
                value = float(tau0[cell])
            elif pooled_tau0 is not None:
                value = float(pooled_tau0)
            else:
                raise ValueError(
                    f"no tau0 for cell {cell!r} and no pooled_tau0 supplied"
                )
        else:
            value = float(tau0)
        if not math.isfinite(value):
            raise ValueError("tau0 must be finite")
        return value

    benign = [r for r in rows if r.label == 0]
    spoof = [r for r in rows if r.label == 1]
    other_rate = (
        sum(1 for r in benign if _other_triggered(r)) / len(benign) if benign else 0.0
    )
    triggered = sum(
        1
        for r in benign
        if _other_triggered(r) or float(r.tier0_llr) > threshold_for(r.cell)
    )
    tau0_only = (
        sum(1 for r in benign if float(r.tier0_llr) > threshold_for(r.cell))
        / len(benign)
        if benign
        else 0.0
    )
    recall = (
        sum(1 for r in spoof if float(r.tier0_llr) > threshold_for(r.cell))
        / len(spoof)
        if spoof
        else None
    )
    benign_rate = triggered / len(benign) if benign else 0.0
    return Tau0Evaluation(
        n_windows=len(rows),
        n_benign=len(benign),
        n_spoof=len(spoof),
        target_trigger_rate=target,
        benign_trigger_rate=float(benign_rate),
        tau0_only_rate=float(tau0_only),
        other_trigger_rate=float(other_rate),
        spoof_tier0_recall=recall,
        spoof_tier0_miss_rate=(1.0 - recall) if recall is not None else None,
        passes_target=bool(benign_rate <= target),
    )


def rows_from_shadow_records(records, labels, *, cell="unknown"):
    """Convert shadow records plus operator labels to Tau0Rows.

    ``records`` are ``ShadowWindowRecord`` objects (ADR-018);
    ``labels`` is an aligned sequence of 0/1 labels, one per
    record. ``cell`` is one channel cell for all records, or
    an aligned sequence of cells. The shadow record carries
    no label and no cell, and none is invented here. The
    ``first_window`` decision reason is not counted as an
    other reason: first-window charging comes from
    ``window_index == 0`` alone.
    """
    from .cascade import CascadeTrigger as _Trigger

    records = list(records)
    labels = list(labels)
    if len(records) != len(labels):
        raise ValueError(
            f"{len(records)} shadow records but {len(labels)} labels: "
            "labels must align one per record"
        )
    if isinstance(cell, str):
        cells = [cell] * len(records)
    else:
        cells = list(cell)
        if len(cells) != len(records):
            raise ValueError(
                f"{len(records)} shadow records but {len(cells)} cells: "
                "cells must align one per record"
            )
    other_reasons = {
        _Trigger.REASON_CHANGEPOINT,
        _Trigger.REASON_REQUESTED_ACTION,
        _Trigger.REASON_RANDOM_AUDIT,
    }
    rows = []
    for record, label, record_cell in zip(records, labels, cells):
        reasons = set(getattr(record.decision, "reasons", frozenset()))
        rows.append(
            Tau0Row(
                tier0_llr=float(record.tier0_llr),
                label=int(label),
                cell=str(record_cell),
                other_triggered=bool(reasons & other_reasons),
                is_first_window=bool(int(record.window_index) == 0),
            )
        )
    return rows


__all__ = [
    "DEFAULT_BOOTSTRAP_SAMPLES",
    "DEFAULT_MIN_BENIGN_WINDOWS",
    "InsufficientShadowDataError",
    "Tau0CellFit",
    "Tau0Evaluation",
    "Tau0Fit",
    "Tau0Row",
    "evaluate_tau0",
    "fit_tau0",
    "rows_from_shadow_records",
]
