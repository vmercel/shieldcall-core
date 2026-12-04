"""Windowed Tier 1 re-measurement (TDD v2.0 section 6.5; ADR-021).

Phase 8 measured the truncated wav2vec2 encoder on whole
clips: 11.78% pooled EER, 0.442 min t-DCF on the full
ASVspoof 2021 LA evaluation. The cascade scores fixed 2 s
slices of far-end speech, with no silence trim and
per-window normalisation (ADR-016 item 5). The whole-clip
figure says nothing about 2 s windows, and this module
never quotes it for windowed scores. What it does is
measure windowed scores, labelled, with the ADR-005
metrics: EER and minDCF always, actDCF, Cllr, and
Cllr-min only when every row carries a fitted calibrated
LLR. A raw Tier 1 score is a spoof logit, not an LLR
(ADR-016 item 6), so it is never fed to actDCF or Cllr
as if it were one.

Two row sources feed the one evaluator: labelled clips
scored offline by ``scripts/measure_windowed_tier1.py``,
and labelled shadow records from the ADR-018 observer
via :func:`rows_from_shadow_records`. Labels are always
the operator's; none is inferred from a CSCF tier or a
Tier 1 score.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..fusion.calibration import cllr, cllr_min
from .metrics import (
    act_dcf,
    bootstrap_ci,
    equal_error_rate,
    min_dcf,
    per_cell_report,
)


class InsufficientWindowDataError(ValueError):
    """The row set cannot support a windowed measurement.

    Raised when there are no rows, or when only one class
    is present, so an EER over the set is undefined. The
    counts are in the message, so the operator sees what
    was supplied instead of an empty report.
    """


@dataclass(frozen=True)
class WindowScoreRow:
    """One scored 2 s window, with its operator label.

    ``score`` is the uncalibrated Tier 1 spoof logit
    (higher means more spoof-like). ``llr`` is present
    only when a fitted calibrator produced it for this
    window; mixing rows with and without ``llr`` is
    refused by the evaluator (ADR-021 item 2).
    ``clip_score`` / ``clip_llr`` are whole-clip scores
    for the same call, supplied by the operator under
    whatever protocol produced them; the evaluator does
    not re-score clips and does not claim the clip
    numbers are Phase 8 protocol numbers.
    """

    call_id: str
    window_index: int
    label: int
    score: float
    llr: Optional[float] = None
    cell: str = "unknown"
    clip_score: Optional[float] = None
    clip_llr: Optional[float] = None
    model_sha256: Optional[str] = None

    def __post_init__(self) -> None:
        if not str(self.call_id):
            raise ValueError("call_id must be a non-empty string")
        if int(self.window_index) < 0:
            raise ValueError("window_index must be non-negative")
        if int(self.label) not in (0, 1):
            raise ValueError("label must be 0 (bona fide) or 1 (spoof)")
        for name in ("score", "llr", "clip_score", "clip_llr"):
            value = getattr(self, name)
            if value is not None and not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if not str(self.cell):
            raise ValueError("cell must be a non-empty string")

    def to_dict(self) -> dict:
        """JSON-ready row, as written by the scoring script."""
        return {
            "call_id": str(self.call_id),
            "window_index": int(self.window_index),
            "label": int(self.label),
            "score": float(self.score),
            "llr": None if self.llr is None else float(self.llr),
            "cell": str(self.cell),
            "clip_score": None if self.clip_score is None else float(self.clip_score),
            "clip_llr": None if self.clip_llr is None else float(self.clip_llr),
            "model_sha256": self.model_sha256,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "WindowScoreRow":
        """Rebuild a row from :meth:`to_dict` output."""
        if not isinstance(data, dict):
            raise ValueError("window row must be a JSON object")
        return cls(
            call_id=str(data["call_id"]),
            window_index=int(data["window_index"]),
            label=int(data["label"]),
            score=float(data["score"]),
            llr=None if data.get("llr") is None else float(data["llr"]),
            cell=str(data.get("cell") or "unknown"),
            clip_score=None
            if data.get("clip_score") is None
            else float(data["clip_score"]),
            clip_llr=None
            if data.get("clip_llr") is None
            else float(data["clip_llr"]),
            model_sha256=data.get("model_sha256"),
        )


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -500.0, 500.0)))


def _uncalibrated_row(
    labels: np.ndarray,
    scores: np.ndarray,
    p_target: float,
    c_miss: float,
    c_fa: float,
    n_boot: int,
    seed: int,
) -> dict:
    """One metric row over uncalibrated scores.

    EER and minDCF are monotone-invariant, so they are
    evaluated on the sigmoid posterior. actDCF, Cllr,
    and Cllr-min need calibrated LLRs and stay None:
    the raw score is never treated as an LLR.
    """
    n_spoof = int((labels == 1).sum())
    n_bona = int((labels == 0).sum())
    row: dict = {"n": int(len(labels)), "n_spoof": n_spoof, "n_bona": n_bona}
    if n_spoof == 0 or n_bona == 0 or len(labels) == 0:
        row.update(
            {"eer": None, "min_dcf": None, "act_dcf": None, "cllr": None, "cllr_min": None}
        )
        return row
    posterior = _sigmoid(scores)
    row["eer"] = float(equal_error_rate(labels, posterior))
    row["min_dcf"] = float(min_dcf(labels, posterior, p_target, c_miss, c_fa))
    row["act_dcf"] = None
    row["cllr"] = None
    row["cllr_min"] = None
    if n_boot > 0:
        _, lo, hi = bootstrap_ci(
            labels, posterior, equal_error_rate, n_boot=n_boot, seed=seed
        )
        row["eer_ci"] = [float(lo), float(hi)]
    return row


def _calibrated_rows(
    cells: Dict[str, Tuple[np.ndarray, np.ndarray]],
    p_target: float,
    c_miss: float,
    c_fa: float,
    n_boot: int,
    seed: int,
) -> dict:
    """Per-cell and pooled rows over fitted LLRs, via ADR-005.

    ``per_cell_report`` bootstraps with its own default
    seed; the seed is not configurable there, so the
    ``eer_ci`` values it returns are reproducible but
    not seed-controlled by this module. That is stated
    here so a caller does not assume otherwise.
    """
    report = per_cell_report(
        cells, p_target=p_target, c_miss=c_miss, c_fa=c_fa, n_boot=n_boot
    )
    cells_out = {}
    for key, row in report["cells"].items():
        row = dict(row)
        if "eer_ci" in row and row["eer_ci"] is not None:
            row["eer_ci"] = [float(row["eer_ci"][0]), float(row["eer_ci"][1])]
        cells_out[key] = row
    pooled = dict(report["pooled"])
    if "eer_ci" in pooled and pooled["eer_ci"] is not None:
        pooled["eer_ci"] = [float(pooled["eer_ci"][0]), float(pooled["eer_ci"][1])]
    return {
        "cells": cells_out,
        "pooled": pooled,
        "actdcf_spread": report["actdcf_spread"],
        "pooled_min_dcf": report["pooled_min_dcf"],
    }


def _call_level_rows(
    call_ids: Sequence[str],
    labels: np.ndarray,
    values: np.ndarray,
    calibrated: bool,
    p_target: float,
    c_miss: float,
    c_fa: float,
    n_boot: int,
    seed: int,
) -> dict:
    """One row per call, from the mean window value.

    The pooled window metrics are window-weighted: a
    long call dominates them. This view is call-weighted
    instead, one score per call, and is labelled as such
    wherever it is reported. Calls must carry one label
    each; a call labelled both ways is refused.
    """
    by_call: Dict[str, List[float]] = {}
    call_label: Dict[str, int] = {}
    for call_id, label, value in zip(call_ids, labels, values):
        if call_id in call_label and call_label[call_id] != int(label):
            raise ValueError(f"call {call_id!r} carries both labels")
        call_label[call_id] = int(label)
        by_call.setdefault(str(call_id), []).append(float(value))
    mean_labels = np.array([call_label[c] for c in by_call], dtype=int)
    mean_values = np.array(
        [float(np.mean(by_call[c])) for c in by_call], dtype=float
    )
    if calibrated:
        report = _calibrated_rows(
            {"pooled": (mean_labels, mean_values)},
            p_target,
            c_miss,
            c_fa,
            n_boot,
            seed,
        )
        row = dict(report["pooled"])
        row["n_calls"] = int(len(by_call))
        return row
    row = _uncalibrated_row(
        mean_labels, mean_values, p_target, c_miss, c_fa, n_boot, seed
    )
    row["n_calls"] = int(len(by_call))
    return row


def measure_windowed(
    rows: Sequence[WindowScoreRow],
    *,
    p_target: float = 0.05,
    c_miss: float = 1.0,
    c_fa: float = 1.0,
    n_boot: int = 0,
    seed: int = 0,
) -> dict:
    """Measure Tier 1 on labelled 2 s windows.

    Returns a JSON-ready report: pooled and per-cell
    window metrics, the call-weighted view, and the
    whole-clip comparison when clip scores are
    supplied. Raises
    :class:`InsufficientWindowDataError` on an empty
    or single-class row set, and ``ValueError`` on
    mixed calibrated/uncalibrated rows, mixed model
    provenance, or inconsistent clip values within a
    call. No threshold is fitted or returned: the EER
    threshold is an oracle threshold, and operating
    thresholds belong to the shadow gate, not to this
    measurement.
    """
    rows = list(rows)
    labels = np.array([r.label for r in rows], dtype=int)
    call_ids = [str(r.call_id) for r in rows]
    if len(rows) == 0:
        raise InsufficientWindowDataError("no window rows supplied")
    if int((labels == 1).sum()) == 0 or int((labels == 0).sum()) == 0:
        raise InsufficientWindowDataError(
            f"single-class row set: {len(rows)} windows over "
            f"{len(set(call_ids))} calls, "
            f"{int((labels == 1).sum())} spoof and "
            f"{int((labels == 0).sum())} bona fide"
        )
    has_llr = [r.llr is not None for r in rows]
    if any(has_llr) and not all(has_llr):
        bad = sorted({r.call_id for r, ok in zip(rows, has_llr) if not ok})
        raise ValueError(
            "mixed calibrated and uncalibrated rows: rows without an LLR "
            f"in calls {bad}; supply an LLR for every row or for none"
        )
    calibrated = bool(all(has_llr))
    shas = {r.model_sha256 for r in rows if r.model_sha256 is not None}
    if len(shas) > 1:
        raise ValueError(
            f"rows come from {len(shas)} different model files; "
            "pooling scores across models is meaningless"
        )
    values = np.array(
        [r.llr if calibrated else r.score for r in rows], dtype=float
    )

    grouped: Dict[str, List[Tuple[int, float]]] = {}
    for row, value in zip(rows, values):
        grouped.setdefault(str(row.cell), []).append((int(row.label), float(value)))
    cells_in: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        cell: (
            np.array([v[0] for v in items], dtype=int),
            np.array([v[1] for v in items], dtype=float),
        )
        for cell, items in grouped.items()
    }
    if calibrated:
        windowed = _calibrated_rows(cells_in, p_target, c_miss, c_fa, n_boot, seed)
    else:
        cells_out = {
            cell: _uncalibrated_row(
                pair[0], pair[1], p_target, c_miss, c_fa, n_boot, seed
            )
            for cell, pair in cells_in.items()
        }
        pooled_row = _uncalibrated_row(
            labels, values, p_target, c_miss, c_fa, n_boot, seed
        )
        windowed = {
            "cells": cells_out,
            "pooled": pooled_row,
            "actdcf_spread": None,
            "pooled_min_dcf": pooled_row["min_dcf"],
        }

    per_call_counts = [len([r for r in rows if str(r.call_id) == c]) for c in set(call_ids)]
    call_weighted = _call_level_rows(
        call_ids, labels, values, calibrated, p_target, c_miss, c_fa, n_boot, seed
    )

    report: dict = {
        "n_windows": int(len(rows)),
        "n_calls": int(len(set(call_ids))),
        "n_spoof_windows": int((labels == 1).sum()),
        "n_bona_windows": int((labels == 0).sum()),
        "calibrated": calibrated,
        "calibration": (
            "fitted LLRs" if calibrated else "uncalibrated scores"
        ),
        "model_sha256": next(iter(shas)) if shas else None,
        "windows_per_call": {
            "min": int(min(per_call_counts)),
            "max": int(max(per_call_counts)),
            "mean": float(np.mean(per_call_counts)),
        },
        "pooled": windowed["pooled"],
        "cells": windowed["cells"],
        "actdcf_spread": windowed["actdcf_spread"],
        "pooled_min_dcf": windowed["pooled_min_dcf"],
        "call_weighted": call_weighted,
        "clip_comparison": _clip_comparison(
            rows, p_target, c_miss, c_fa, n_boot, seed
        ),
    }
    return report


def _clip_comparison(
    rows: Sequence[WindowScoreRow],
    p_target: float,
    c_miss: float,
    c_fa: float,
    n_boot: int,
    seed: int,
) -> Optional[dict]:
    """Whole-clip metrics over calls carrying clip scores.

    Returns None when no row carries a clip score.
    Clip values must be consistent within a call, and
    the clip basis (LLR or score) must be uniform over
    the compared calls, by the same rule as the window
    metrics. Calls without a clip score are excluded
    from the comparison and counted, never scored as
    zero.
    """
    clip_rows = [r for r in rows if r.clip_score is not None or r.clip_llr is not None]
    if not clip_rows:
        return None
    by_call: Dict[str, List[WindowScoreRow]] = {}
    for row in rows:
        by_call.setdefault(str(row.call_id), []).append(row)
    compared_ids: List[str] = []
    clip_labels: List[int] = []
    clip_values: List[float] = []
    for call_id, members in by_call.items():
        supplied = [m for m in members if m.clip_score is not None or m.clip_llr is not None]
        if not supplied:
            continue
        if len(supplied) != len(members):
            raise ValueError(
                f"call {call_id!r} carries a clip score on only "
                f"{len(supplied)} of {len(members)} windows"
            )
        scores = {m.clip_score for m in members}
        llrs = {m.clip_llr for m in members}
        if len(scores) != 1 or len(llrs) != 1:
            raise ValueError(f"call {call_id!r} carries inconsistent clip values")
        labels = {m.label for m in members}
        if len(labels) != 1:
            raise ValueError(f"call {call_id!r} carries both labels")
        compared_ids.append(call_id)
        clip_labels.append(next(iter(labels)))
        clip_values.append(members[0].clip_llr if members[0].clip_llr is not None else members[0].clip_score)
    if not compared_ids:
        return None
    has_clip_llr = [
        next(m for m in by_call[c] if True).clip_llr is not None for c in compared_ids
    ]
    if any(has_clip_llr) and not all(has_clip_llr):
        raise ValueError(
            "mixed calibrated and uncalibrated clip scores over the "
            "compared calls; supply a clip LLR for every compared "
            "call or for none"
        )
    clip_calibrated = bool(all(has_clip_llr))
    labels_arr = np.array(clip_labels, dtype=int)
    values_arr = np.array(clip_values, dtype=float)
    if int((labels_arr == 1).sum()) == 0 or int((labels_arr == 0).sum()) == 0:
        row = {
            "n": int(len(compared_ids)),
            "n_spoof": int((labels_arr == 1).sum()),
            "n_bona": int((labels_arr == 0).sum()),
            "eer": None,
            "min_dcf": None,
            "act_dcf": None,
            "cllr": None,
            "cllr_min": None,
            "n_calls": int(len(compared_ids)),
        }
    elif clip_calibrated:
        report = _calibrated_rows(
            {"pooled": (labels_arr, values_arr)},
            p_target,
            c_miss,
            c_fa,
            n_boot,
            seed,
        )
        row = dict(report["pooled"])
        row["n_calls"] = int(len(compared_ids))
    else:
        row = _uncalibrated_row(
            labels_arr, values_arr, p_target, c_miss, c_fa, n_boot, seed
        )
        row["n_calls"] = int(len(compared_ids))
    row["calibrated"] = clip_calibrated
    return {
        "n_calls_windowed": int(len(by_call)),
        "n_calls_with_clip": int(len(compared_ids)),
        "n_calls_compared": int(len(compared_ids)),
        "metrics": row,
    }


def rows_from_shadow_records(
    records,
    labels: Sequence[int],
    *,
    call_id: str,
    cells: Optional[object] = None,
) -> Tuple[List[WindowScoreRow], Dict[str, int]]:
    """Adapt ADR-018 shadow records to window score rows.

    ``records`` are ``ShadowWindowRecord`` objects from
    one call (the observer holds no call identifier, so
    the caller supplies one). ``labels`` is the
    operator's label per record, aligned by position;
    a length mismatch raises. Only records Tier 1
    actually scored become rows. Unscored records are
    counted by reason in the returned exclusions dict:
    the record's unavailability reason, ``"dropped"``
    for a queue-dropped window, or ``"pending"`` for
    a record read before the background worker filled
    it. The calibrated LLR is used only when the
    record is marked calibrated. When ``cells`` is not
    supplied, each record's own cell (ADR-025) is used.
    """
    records = list(records)
    labels = list(labels)
    if len(records) != len(labels):
        raise ValueError(
            f"{len(records)} shadow records but {len(labels)} labels; "
            "labels must align with records by position"
        )
    if isinstance(cells, str):
        cell_list = [cells] * len(records)
    elif cells is None:
        # ADR-025: the record carries the cell it was scored
        # under; records built before that carry no cell
        # attribute and fall back to "unknown".
        cell_list = [str(getattr(r, "cell", "unknown") or "unknown") for r in records]
    else:
        cell_list = list(cells)  # type: ignore[arg-type]
        if len(cell_list) != len(records):
            raise ValueError(
                f"{len(records)} shadow records but {len(cell_list)} cells"
            )
    rows: List[WindowScoreRow] = []
    excluded: Dict[str, int] = {}
    for record, label, cell in zip(records, labels, cell_list):
        score = getattr(record, "tier1_score", None)
        if score is None:
            reason = getattr(record, "tier1_unavailable_reason", None)
            if reason is None and getattr(record, "tier1_dropped", False):
                reason = "dropped"
            elif reason is None:
                reason = "pending"
            excluded[str(reason)] = excluded.get(str(reason), 0) + 1
            continue
        llr = None
        if getattr(record, "tier1_calibrated", False):
            llr = getattr(record, "tier1_llr", None)
        rows.append(
            WindowScoreRow(
                call_id=str(call_id),
                window_index=int(getattr(record, "window_index")),
                label=int(label),
                score=float(score),
                llr=None if llr is None else float(llr),
                cell=str(cell),
                model_sha256=getattr(record, "tier1_model_sha256", None),
            )
        )
    return rows, excluded


__all__ = [
    "InsufficientWindowDataError",
    "WindowScoreRow",
    "measure_windowed",
    "rows_from_shadow_records",
]
