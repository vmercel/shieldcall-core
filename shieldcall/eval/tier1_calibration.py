"""Per-cell Tier 1 calibration on held-out window scores (ADR-023).

ADR-005 fitted per-cell affine LLR maps, and ADR-021 measured
Tier 1 on labelled 2 s windows, but the two halves never met:
no procedure fitted the maps on one set of window rows and
measured them on another. This module is that procedure.

The fit set and the evaluation set must be disjoint by call:
windows from one call share a speaker, a channel, and a
recording, so a window-level split leaks the call into both
sides. Call overlap is checked here and refused, naming the
calls. Call-disjointness is necessary, not sufficient: the
rows must also be held out from the data the scorer was
trained on, which no module can verify from the rows alone.
That part is the operator's attestation, carried as
``held_out_from_training`` and reported verbatim, never
assumed (the ADR-022 pattern).

Rows must be uncalibrated: a row that already carries a
fitted LLR already has a calibrator, and fitting a second
affine map over the first map's output would
double-calibrate. Pre-calibrated rows are refused, naming
the calls, in both the fit and the evaluation sets.

The evaluation measures the same held-out rows three ways:
uncalibrated, calibrated with the single pooled map, and
calibrated with the per-cell maps. The per-cell claim is
judged against the pooled baseline, not against
uncalibrated scores: the TDD section 5 criterion is that
per-cell calibration narrows the best-to-worst actDCF
spread without raising pooled minDCF. The 20% spread
reduction is an ADR-023 parameter, stated as such.

Labels follow the repo convention: 1 = spoof, 0 = bona fide.
Labels are the operator's; none is inferred. Nothing here
touches a live decision path: CSCF stays the production
fusion, and a fitted calibration is returned, never
installed.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..fusion.calibration import PerCellCalibrator, cllr
from .windowed_tier1 import WindowScoreRow, measure_windowed

# ADR-023 item 4: the spread-reduction target the held-out
# criterion is judged against. TDD Table 31 fixes the
# criterion in words (narrow the spread without raising
# pooled minDCF); the number is this ADR's parameter, not a
# TDD quotation.
SPREAD_REDUCTION_TARGET = 0.20

# ADR-005 item 3: a cell earns its own map only with at
# least this many trials of each class in the fit set.
DEFAULT_MIN_CLASS_COUNT = 20

# Binary float guard for the "without raising pooled
# minDCF" check, in the ADR-020 pattern.
_MIN_DCF_TOLERANCE = 1e-12

# G2 (ADR-005): pooled actDCF within 10% of pooled minDCF.
_G2_TOLERANCE = 0.10


class InsufficientCalibrationDataError(ValueError):
    """The fit row set cannot support a per-cell calibration.

    Raised instead of any guessed map. The message states
    the counts, so the operator knows exactly what fit
    collection is still owed.
    """


@dataclass(frozen=True)
class CellCalibration:
    """Fitted map for one channel cell (ADR-023 item 2).

    ``fit_cllr`` is the Cllr of the fitted LLRs on the fit
    rows themselves: in-sample evidence about the fit,
    never a held-out claim.
    """

    cell: str
    n_windows: int
    n_spoof: int
    n_bona: int
    a: float
    b: float
    fallback: bool
    fit_cllr: float

    def to_dict(self) -> dict:
        """JSON-ready cell fit."""
        return {
            "cell": str(self.cell),
            "n_windows": int(self.n_windows),
            "n_spoof": int(self.n_spoof),
            "n_bona": int(self.n_bona),
            "a": float(self.a),
            "b": float(self.b),
            "fallback": bool(self.fallback),
            "fit_cllr": float(self.fit_cllr),
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> "CellCalibration":
        """Rebuild a cell fit from :meth:`to_dict` output."""
        if not isinstance(data, Mapping):
            raise ValueError("cell calibration must be a JSON object")
        try:
            return cls(
                cell=str(data["cell"]),
                n_windows=int(data["n_windows"]),
                n_spoof=int(data["n_spoof"]),
                n_bona=int(data["n_bona"]),
                a=float(data["a"]),
                b=float(data["b"]),
                fallback=bool(data["fallback"]),
                fit_cllr=float(data["fit_cllr"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "cell calibration needs cell, counts, a, b, "
                "fallback, and fit_cllr"
            ) from exc


@dataclass(frozen=True)
class Tier1Calibration:
    """Per-cell Tier 1 calibration fitted on held-out window rows.

    ``maps`` holds one map per fitted cell, with fallback
    cells mapped to the pooled map, as the ADR-005
    calibrator stores them. ``fit_cllr`` is the pooled
    in-sample Cllr of the fitted LLRs on the fit rows.
    """

    min_class_count: int
    n_windows: int
    n_calls: int
    n_spoof: int
    n_bona: int
    model_sha256: Optional[str]
    pooled: Tuple[float, float]
    maps: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    fallback_cells: FrozenSet[str] = frozenset()
    cells: Dict[str, CellCalibration] = field(default_factory=dict)
    fit_cllr: float = 1.0

    def map_for(self, cell: str) -> Tuple[float, float]:
        """Affine map for ``cell``; the pooled map when unknown."""
        return self.maps.get(str(cell), self.pooled)

    def llr(self, cell: str, score: float) -> float:
        """Calibrated LLR of one raw score in ``cell``."""
        a, b = self.map_for(cell)
        return float(a * score + b)

    def to_calibrator(self) -> PerCellCalibrator:
        """A ``PerCellCalibrator`` carrying these fitted maps.

        The scorer accepts any object with ``llr(cell,
        score)``; this is the object to hand it when the
        operator adopts the fitted calibration.
        """
        return PerCellCalibrator.from_dict(self.to_dict()["calibrator"])

    def to_dict(self) -> dict:
        """JSON-ready fitted calibration, including the calibrator."""
        return {
            "min_class_count": int(self.min_class_count),
            "n_windows": int(self.n_windows),
            "n_calls": int(self.n_calls),
            "n_spoof": int(self.n_spoof),
            "n_bona": int(self.n_bona),
            "model_sha256": self.model_sha256,
            "pooled": [float(self.pooled[0]), float(self.pooled[1])],
            "maps": {
                str(cell): [float(a), float(b)]
                for cell, (a, b) in sorted(self.maps.items())
            },
            "fallback_cells": sorted(str(c) for c in self.fallback_cells),
            "cells": {
                str(cell): detail.to_dict()
                for cell, detail in sorted(self.cells.items())
            },
            "fit_cllr": float(self.fit_cllr),
            "calibrator": {
                "min_class_count": int(self.min_class_count),
                "pooled": [float(self.pooled[0]), float(self.pooled[1])],
                "maps": {
                    str(cell): [float(a), float(b)]
                    for cell, (a, b) in sorted(self.maps.items())
                },
                "fallback_cells": sorted(str(c) for c in self.fallback_cells),
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> "Tier1Calibration":
        """Rebuild a calibration from :meth:`to_dict` output."""
        if not isinstance(data, Mapping):
            raise ValueError("tier1 calibration must be a JSON object")
        try:
            raw_maps = data["maps"]
            raw_cells = data["cells"]
            pooled = (float(data["pooled"][0]), float(data["pooled"][1]))
            maps: Dict[str, Tuple[float, float]] = {}
            for cell, pair in raw_maps.items():
                maps[str(cell)] = (float(pair[0]), float(pair[1]))
            cells = {
                str(cell): CellCalibration.from_dict(detail)
                for cell, detail in raw_cells.items()
            }
            fallback = frozenset(str(c) for c in data["fallback_cells"])
            fit = cls(
                min_class_count=int(data["min_class_count"]),
                n_windows=int(data["n_windows"]),
                n_calls=int(data["n_calls"]),
                n_spoof=int(data["n_spoof"]),
                n_bona=int(data["n_bona"]),
                model_sha256=data.get("model_sha256"),
                pooled=pooled,
                maps=maps,
                fallback_cells=fallback,
                cells=cells,
                fit_cllr=float(data["fit_cllr"]),
            )
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise ValueError(
                "tier1 calibration needs min_class_count, counts, "
                "pooled, maps, fallback_cells, cells, and fit_cllr"
            ) from exc
        if set(maps) != set(cells):
            raise ValueError("calibration maps and cell fits name different cells")
        for cell, detail in cells.items():
            if detail.cell != cell or (detail.a, detail.b) != maps[cell]:
                raise ValueError(f"cell fit for {cell!r} disagrees with its map")
            if detail.fallback != (cell in fallback):
                raise ValueError(
                    f"cell fit for {cell!r} disagrees with fallback_cells"
                )
            if detail.fallback and maps[cell] != pooled:
                raise ValueError(
                    f"fallback cell {cell!r} must map to the pooled map"
                )
        if not all(math.isfinite(v) for pair in maps.values() for v in pair):
            raise ValueError("calibration maps must be finite")
        return fit


@dataclass(frozen=True)
class Tier1CalibrationEvaluation:
    """Held-out evaluation of a fitted per-cell calibration.

    ``held_out`` is the ADR-021 report over the evaluation
    rows calibrated with the per-cell maps;
    ``pooled_only`` is the same report over the same rows
    calibrated with the single pooled map; ``uncalibrated``
    is the same report over the raw scores. ``criterion_met``
    is None when the actDCF spread is unavailable on the
    held-out set, not False: an unmeasurable criterion is
    not a failed one.
    """

    fit: Tier1Calibration
    held_out: dict
    pooled_only: dict
    uncalibrated: dict
    spread_reduction: Optional[float]
    pooled_min_dcf_delta: Optional[float]
    spread_reduction_target: float
    criterion_met: Optional[bool]
    pooled_actdcf_gap_to_mindcf: Optional[float]
    pooled_actdcf_within_10pct_of_mindcf: Optional[bool]
    n_eval_windows: int
    n_eval_calls: int
    model_sha256: Optional[str]
    call_disjoint: bool = True
    held_out_from_training: bool = False

    def to_dict(self) -> dict:
        """JSON-ready evaluation report."""
        return {
            "fit": self.fit.to_dict(),
            "held_out": self.held_out,
            "pooled_only": self.pooled_only,
            "uncalibrated": self.uncalibrated,
            "spread_reduction": self.spread_reduction,
            "pooled_min_dcf_delta": self.pooled_min_dcf_delta,
            "spread_reduction_target": float(self.spread_reduction_target),
            "criterion_met": self.criterion_met,
            "pooled_actdcf_gap_to_mindcf": self.pooled_actdcf_gap_to_mindcf,
            "pooled_actdcf_within_10pct_of_mindcf": (
                self.pooled_actdcf_within_10pct_of_mindcf
            ),
            "n_eval_windows": int(self.n_eval_windows),
            "n_eval_calls": int(self.n_eval_calls),
            "model_sha256": self.model_sha256,
            "call_disjoint": bool(self.call_disjoint),
            "held_out_from_training": bool(self.held_out_from_training),
        }


def _validate_rows(
    rows: Sequence[WindowScoreRow], *, what: str
) -> List[WindowScoreRow]:
    """Check rows are uncalibrated, typed, and unduplicated.

    Raises ``ValueError`` naming the offending calls for
    pre-calibrated rows and duplicated windows, so neither
    failure is silent. ``WindowScoreRow`` itself already
    enforces finite scores, labels in (0, 1), and
    non-empty call and cell strings.
    """
    rows = list(rows)
    for row in rows:
        if not isinstance(row, WindowScoreRow):
            raise ValueError(f"{what} rows must be WindowScoreRow objects")
    calibrated = sorted({str(r.call_id) for r in rows if r.llr is not None})
    if calibrated:
        raise ValueError(
            f"{what} rows already carry a fitted LLR in calls "
            f"{calibrated[:5]}; fit and evaluate on uncalibrated "
            "scores only, or the second map double-calibrates"
        )
    seen = set()
    for row in rows:
        key = (str(row.call_id), int(row.window_index))
        if key in seen:
            raise ValueError(
                f"{what} rows repeat window {key[0]!r} index {key[1]}: "
                "each (call_id, window_index) pair must appear once"
            )
        seen.add(key)
    return rows


def _model_sha(rows: Sequence[WindowScoreRow]) -> Optional[str]:
    """The single model SHA over ``rows``, or None when unpinned."""
    shas = {str(r.model_sha256) for r in rows if r.model_sha256 is not None}
    if len(shas) > 1:
        raise ValueError(
            f"rows come from {len(shas)} different model files; "
            "pooling scores across models is meaningless"
        )
    return next(iter(shas)) if shas else None


def _grouped(rows: Sequence[WindowScoreRow]) -> Dict[str, Tuple[List[float], List[int]]]:
    grouped: Dict[str, Tuple[List[float], List[int]]] = {}
    for row in rows:
        scores, labels = grouped.setdefault(str(row.cell), ([], []))
        scores.append(float(row.score))
        labels.append(int(row.label))
    return grouped


def fit_tier1_calibration(
    fit_rows: Sequence[WindowScoreRow],
    *,
    min_class_count: int = DEFAULT_MIN_CLASS_COUNT,
) -> Tier1Calibration:
    """Fit per-cell Tier 1 calibration on the fit rows only (ADR-023 item 2).

    The caller owns the train / calibration / test
    separation: this function fits on exactly the rows it
    is given and never splits them. Low-support cells fall
    back to the pooled map, visibly, under the ADR-005
    rule.
    """
    if int(min_class_count) < 1:
        raise ValueError("min_class_count must be at least 1")
    rows = _validate_rows(fit_rows, what="fit")
    if not rows:
        raise InsufficientCalibrationDataError(
            "calibration needs at least one fit window, got none"
        )
    labels = [int(r.label) for r in rows]
    n_spoof = sum(1 for y in labels if y == 1)
    n_bona = sum(1 for y in labels if y == 0)
    if n_spoof == 0 or n_bona == 0:
        raise InsufficientCalibrationDataError(
            f"single-class fit set: {len(rows)} windows over "
            f"{len({str(r.call_id) for r in rows})} calls, "
            f"{n_spoof} spoof and {n_bona} bona fide; "
            "no calibration fitted"
        )
    calibrator = PerCellCalibrator(
        min_class_count=int(min_class_count)
    ).fit(_grouped(rows))
    grouped = _grouped(rows)
    cells: Dict[str, CellCalibration] = {}
    for cell in sorted(grouped):
        scores, cell_labels = grouped[cell]
        a, b = calibrator.map_for(cell)
        fitted = calibrator.transform(cell, scores)
        cells[cell] = CellCalibration(
            cell=cell,
            n_windows=len(scores),
            n_spoof=sum(1 for y in cell_labels if y == 1),
            n_bona=sum(1 for y in cell_labels if y == 0),
            a=float(a),
            b=float(b),
            fallback=cell in calibrator.fallback_cells,
            fit_cllr=float(cllr(cell_labels, fitted)),
        )
    fitted_all = np.array(
        [calibrator.llr(r.cell, r.score) for r in rows], dtype=float
    )
    return Tier1Calibration(
        min_class_count=int(min_class_count),
        n_windows=len(rows),
        n_calls=len({str(r.call_id) for r in rows}),
        n_spoof=n_spoof,
        n_bona=n_bona,
        model_sha256=_model_sha(rows),
        pooled=calibrator.pooled,
        maps=dict(calibrator.maps),
        fallback_cells=frozenset(calibrator.fallback_cells),
        cells=cells,
        fit_cllr=float(cllr(labels, fitted_all)),
    )


def apply_calibration(
    rows: Sequence[WindowScoreRow], calibration: Tier1Calibration
) -> List[WindowScoreRow]:
    """Return ``rows`` with fitted LLRs attached, one per row.

    The input rows are unchanged. Rows that already carry
    an LLR are refused (see :func:`_validate_rows`): this
    function never re-fits over an existing calibration.
    Whole-clip values and model provenance are preserved
    as supplied.
    """
    checked = _validate_rows(rows, what="evaluation")
    return [
        replace(row, llr=float(calibration.llr(row.cell, row.score)))
        for row in checked
    ]


def _apply_pooled(
    rows: Sequence[WindowScoreRow], pooled: Tuple[float, float]
) -> List[WindowScoreRow]:
    """The pooled-only baseline: one map for every cell."""
    a, b = float(pooled[0]), float(pooled[1])
    return [replace(row, llr=float(a * float(row.score) + b)) for row in rows]


def _spread(report: dict) -> Optional[float]:
    value = report.get("actdcf_spread")
    return None if value is None else float(value)


def evaluate_tier1_calibration(
    fit_rows: Sequence[WindowScoreRow],
    eval_rows: Sequence[WindowScoreRow],
    *,
    min_class_count: int = DEFAULT_MIN_CLASS_COUNT,
    p_target: float = 0.05,
    c_miss: float = 1.0,
    c_fa: float = 1.0,
    n_boot: int = 0,
    seed: int = 0,
    held_out_from_training: bool = False,
    spread_reduction_target: float = SPREAD_REDUCTION_TARGET,
) -> Tier1CalibrationEvaluation:
    """Fit on ``fit_rows`` and measure on held-out ``eval_rows`` (ADR-023).

    The two sets must be disjoint by call and must agree
    on model provenance; both are checked here and refused
    with the offending calls named. ``held_out_from_training``
    is the operator's attestation that both sets are held
    out from scorer training: it is reported verbatim and
    is never inferred from the rows.
    """
    if int(min_class_count) < 1:
        raise ValueError("min_class_count must be at least 1")
    if int(n_boot) < 0:
        raise ValueError("n_boot must not be negative")
    target = float(spread_reduction_target)
    if not (0.0 <= target <= 1.0) or not math.isfinite(target):
        raise ValueError("spread_reduction_target must be in [0, 1]")
    fit_checked = _validate_rows(fit_rows, what="fit")
    eval_checked = _validate_rows(eval_rows, what="evaluation")
    fit_calls = {str(r.call_id) for r in fit_checked}
    eval_calls = {str(r.call_id) for r in eval_checked}
    overlap = sorted(fit_calls & eval_calls)
    if overlap:
        raise ValueError(
            f"fit and evaluation sets share {len(overlap)} calls "
            f"{overlap[:5]}; the evaluation set must be disjoint "
            "by call from the fit set, or the held-out claim is false"
        )
    fit_sha = _model_sha(fit_checked)
    eval_sha = _model_sha(eval_checked)
    if fit_sha is not None and eval_sha is not None and fit_sha != eval_sha:
        raise ValueError(
            "fit and evaluation rows come from different model files; "
            "pooling scores across models is meaningless"
        )
    model_sha256 = fit_sha if fit_sha is not None else eval_sha
    fit = fit_tier1_calibration(fit_checked, min_class_count=int(min_class_count))
    kwargs = dict(p_target=p_target, c_miss=c_miss, c_fa=c_fa, n_boot=n_boot, seed=seed)
    uncalibrated = measure_windowed(eval_checked, **kwargs)
    per_cell = measure_windowed(apply_calibration(eval_checked, fit), **kwargs)
    pooled_only = measure_windowed(_apply_pooled(eval_checked, fit.pooled), **kwargs)

    per_cell_spread = _spread(per_cell)
    pooled_spread = _spread(pooled_only)
    # A spread needs at least two two-class cells to be
    # meaningful: one cell always reports a 0.0 spread,
    # which is no spread at all, not a narrowed one.
    two_class_cells = sum(
        1
        for cell_report in per_cell["cells"].values()
        if cell_report.get("act_dcf") is not None
    )
    if two_class_cells < 2 or per_cell_spread is None or pooled_spread is None:
        spread_reduction = None
    elif pooled_spread <= 0.0:
        spread_reduction = 0.0 if per_cell_spread == 0.0 else None
    else:
        spread_reduction = float((pooled_spread - per_cell_spread) / pooled_spread)
    per_cell_min_dcf = per_cell["pooled"].get("min_dcf")
    pooled_min_dcf = pooled_only["pooled"].get("min_dcf")
    if per_cell_min_dcf is None or pooled_min_dcf is None:
        pooled_min_dcf_delta = None
    else:
        pooled_min_dcf_delta = float(per_cell_min_dcf) - float(pooled_min_dcf)
    if spread_reduction is None or pooled_min_dcf_delta is None:
        criterion_met = None
    else:
        criterion_met = bool(
            spread_reduction >= target
            and pooled_min_dcf_delta <= _MIN_DCF_TOLERANCE
        )
    act_dcf = per_cell["pooled"].get("act_dcf")
    min_dcf = per_cell["pooled"].get("min_dcf")
    if act_dcf is None or min_dcf is None or float(min_dcf) <= 0.0:
        gap = None
        within = None
    else:
        gap = float(act_dcf) / float(min_dcf) - 1.0
        within = bool(gap <= _G2_TOLERANCE)
    return Tier1CalibrationEvaluation(
        fit=fit,
        held_out=per_cell,
        pooled_only=pooled_only,
        uncalibrated=uncalibrated,
        spread_reduction=spread_reduction,
        pooled_min_dcf_delta=pooled_min_dcf_delta,
        spread_reduction_target=target,
        criterion_met=criterion_met,
        pooled_actdcf_gap_to_mindcf=gap,
        pooled_actdcf_within_10pct_of_mindcf=within,
        n_eval_windows=int(per_cell["n_windows"]),
        n_eval_calls=int(per_cell["n_calls"]),
        model_sha256=model_sha256,
        call_disjoint=True,
        held_out_from_training=bool(held_out_from_training),
    )


__all__ = [
    "CellCalibration",
    "DEFAULT_MIN_CLASS_COUNT",
    "InsufficientCalibrationDataError",
    "SPREAD_REDUCTION_TARGET",
    "Tier1Calibration",
    "Tier1CalibrationEvaluation",
    "apply_calibration",
    "evaluate_tier1_calibration",
    "fit_tier1_calibration",
    "load_tier1_calibrator",
    "tier1_calibrator_from_dict",
]


def tier1_calibrator_from_dict(data: Mapping) -> PerCellCalibrator:
    """Rebuild a fitted calibrator from a saved calibration (ADR-025).

    Accepts exactly the two formats the codebase writes: a
    ``PerCellCalibrator`` serialisation directly, or a
    ``Tier1Calibration`` report, which carries that same
    serialisation under its ``"calibrator"`` key (the format
    the ADR-023 script writes with ``--calibration-out``).
    Validation is ``PerCellCalibrator.from_dict`` itself,
    so a hand-edited file cannot silently become a
    different calibration.
    """
    if not isinstance(data, Mapping):
        raise ValueError("tier1 calibration must be a JSON object")
    payload = data.get("calibrator", data)
    if not isinstance(payload, Mapping):
        raise ValueError("tier1 calibration 'calibrator' must be a JSON object")
    return PerCellCalibrator.from_dict(payload)


def load_tier1_calibrator(path: Union[str, Path]) -> PerCellCalibrator:
    """Load a fitted calibrator from one JSON file (ADR-025).

    Fail-closed: a missing file, malformed JSON, or a map
    refused by the ADR-023 validation raises ``ValueError``
    naming the path, instead of returning an uncalibrated
    or guessed calibrator. The caller that asked for
    calibration must refuse to run, not run uncalibrated.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(
            f"cannot read tier1 calibration file {str(path)!r}: {exc}"
        ) from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"tier1 calibration file {str(path)!r} is not valid JSON: {exc}"
        ) from exc
    try:
        return tier1_calibrator_from_dict(data)
    except ValueError as exc:
        raise ValueError(
            f"tier1 calibration file {str(path)!r} refused: {exc}"
        ) from exc
