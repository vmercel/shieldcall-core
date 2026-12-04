"""Seven-day shadow gate G7 (TDD v2.0 section 11.2; ADR-022).

TDD Table 22 fixes the G7 criterion in one line:
at least 7 days scored in shadow, with disagreement
against the incumbent reviewed. This module turns
that line into a runnable procedure with criteria
written before any run is scored. It judges an
operator-labelled export of shadow windows, never a
live call: CSCF stays the production fusion, no
threshold is fitted or adopted, and a PASS here is
not a promotion. Promotion needs every other gate in
TDD Table 22 (G1 to G6 and G8) plus a human sign-off.

Three verdicts. PASS means every check passed on
complete evidence. FAIL is reserved for complete
evidence that contradicts a kill criterion: the
cascade check, computed over Tier 1 scores for every
window (TDD Table 31 via ADR-016). Anything missing
is INCOMPLETE, never a pass and never a fail: too
short a run, too few scored windows, scores missing,
disagreements unreviewed, provenance unpinned, or no
held-out attestation. The evaluator cannot verify
held-out-ness from the rows alone; ``held_out`` is
the operator's attestation, and the report says so.

Labels are always the operator's; none is inferred
from a CSCF tier or a Tier 1 score, which would be
circular. Windowed accuracy is reported, not gated
on value: TDD pre-registers no windowed EER pass
threshold, so none is invented here. The 11.78%
whole-clip Phase 8 figure describes a different
scoring protocol and is never quoted for 2 s
windows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple

from ..acoustic.cascade import CascadeRow, evaluate_cascade
from .windowed_tier1 import (
    InsufficientWindowDataError,
    WindowScoreRow,
    measure_windowed,
)


# TDD Table 22 (G7): at least 7 days scored in shadow.
MIN_SPAN_DAYS = 7
MIN_DISTINCT_DAYS = 7
# ADR-022 parameters, stated as such, not TDD quotations:
# the minimum scored evidence a gate verdict may rest on,
# and the largest triggered-but-unscored fraction the
# evidence may carry before it is too incomplete to judge.
MIN_SCORED_WINDOWS = 100
MIN_SCORED_PER_CLASS = 20
MAX_TRIGGERED_UNSCORED_FRACTION = 0.20

SECONDS_PER_DAY = 86400.0

VERDICT_PASS = "pass"
VERDICT_FAIL = "fail"
VERDICT_INCOMPLETE = "incomplete"

# CSCF tiers (shieldcall/fusion/engine.py FusedRisk): SAFE,
# SUSPICIOUS, HIGH_RISK, ABSTAIN. Only SAFE and HIGH_RISK
# are verdicts in a direction; SUSPICIOUS and ABSTAIN
# never disagree with Tier 1 (ADR-022 item 7).
_CSCF_TIERS = frozenset({"SAFE", "SUSPICIOUS", "HIGH_RISK", "ABSTAIN"})


@dataclass(frozen=True)
class GateWindow:
    """One labelled shadow window, as exported by the operator.

    ``timestamp_sec`` is the wall-clock time of the
    window (epoch seconds). ``label`` is the operator's
    label: 0 bona fide, 1 spoof. ``tier1_score`` is the
    Tier 1 spoof score for the window, however obtained;
    ``scored_in_shadow`` says whether it came from the
    live shadow worker (True) or an offline re-score
    (False). A window with no score carries
    ``tier1_unavailable_reason`` when the reason is
    known. ``reviewed`` attests that a human reviewed
    this window; it matters only when the window
    disagrees with CSCF, and an unreviewed disagreement
    blocks a pass. ``tier1_llr`` is present only when
    a fitted calibrator produced it; a calibrated claim
    without an LLR is refused.
    """

    call_id: str
    window_index: int
    timestamp_sec: float
    label: int
    triggered: bool
    tier1_score: Optional[float] = None
    tier1_llr: Optional[float] = None
    tier1_calibrated: bool = False
    cscf_tier: Optional[str] = None
    reviewed: bool = False
    cell: str = "unknown"
    model_sha256: Optional[str] = None
    scored_in_shadow: bool = False
    tier1_unavailable_reason: Optional[str] = None

    def __post_init__(self) -> None:
        if not str(self.call_id):
            raise ValueError("call_id must be a non-empty string")
        if int(self.window_index) < 0:
            raise ValueError("window_index must be non-negative")
        timestamp = float(self.timestamp_sec)
        if not math.isfinite(timestamp):
            raise ValueError("timestamp_sec must be finite")
        if int(self.label) not in (0, 1):
            raise ValueError("label must be 0 (bona fide) or 1 (spoof)")
        for name in ("tier1_score", "tier1_llr"):
            value = getattr(self, name)
            if value is not None and not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if bool(self.tier1_calibrated) and self.tier1_llr is None:
            raise ValueError(
                "tier1_calibrated is true but no tier1_llr is supplied; "
                "a calibrated claim without an LLR is refused"
            )
        if self.cscf_tier is not None and str(self.cscf_tier) not in _CSCF_TIERS:
            raise ValueError(
                f"cscf_tier must be one of {sorted(_CSCF_TIERS)} or None, "
                f"got {self.cscf_tier!r}"
            )
        if not str(self.cell):
            raise ValueError("cell must be a non-empty string")

    def to_dict(self) -> dict:
        """JSON-ready window, as read and written by the gate script."""
        return {
            "call_id": str(self.call_id),
            "window_index": int(self.window_index),
            "timestamp_sec": float(self.timestamp_sec),
            "label": int(self.label),
            "triggered": bool(self.triggered),
            "tier1_score": None
            if self.tier1_score is None
            else float(self.tier1_score),
            "tier1_llr": None if self.tier1_llr is None else float(self.tier1_llr),
            "tier1_calibrated": bool(self.tier1_calibrated),
            "cscf_tier": self.cscf_tier,
            "reviewed": bool(self.reviewed),
            "cell": str(self.cell),
            "model_sha256": self.model_sha256,
            "scored_in_shadow": bool(self.scored_in_shadow),
            "tier1_unavailable_reason": self.tier1_unavailable_reason,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GateWindow":
        """Rebuild a window from :meth:`to_dict` output."""
        if not isinstance(data, dict):
            raise ValueError("gate window must be a JSON object")
        try:
            call_id = str(data["call_id"])
            window_index = int(data["window_index"])
            timestamp_sec = float(data["timestamp_sec"])
            label = int(data["label"])
            triggered = bool(data["triggered"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "gate window needs call_id, window_index, "
                "timestamp_sec, label, and triggered"
            ) from exc
        score = data.get("tier1_score")
        llr = data.get("tier1_llr")
        return cls(
            call_id=call_id,
            window_index=window_index,
            timestamp_sec=timestamp_sec,
            label=label,
            triggered=triggered,
            tier1_score=None if score is None else float(score),
            tier1_llr=None if llr is None else float(llr),
            tier1_calibrated=bool(data.get("tier1_calibrated", False)),
            cscf_tier=data.get("cscf_tier"),
            reviewed=bool(data.get("reviewed", False)),
            cell=str(data.get("cell") or "unknown"),
            model_sha256=data.get("model_sha256"),
            scored_in_shadow=bool(data.get("scored_in_shadow", False)),
            tier1_unavailable_reason=data.get("tier1_unavailable_reason"),
        )


@dataclass(frozen=True)
class GateCheck:
    """One gate check: its status and the evidence behind it."""

    name: str
    status: str  # "pass", "fail", or "incomplete"
    detail: str

    def to_dict(self) -> dict:
        return {"name": self.name, "status": self.status, "detail": self.detail}


@dataclass
class ShadowGateReport:
    """The G7 verdict over one labelled shadow export.

    ``checks`` carries one entry per check in ADR-022
    decision order. ``cascade`` is the ADR-016 kill
    report when every row carried a Tier 1 score, else
    None with the reason in the cascade check. ``windowed``
    is the ADR-021 measurement when it was computable,
    else None. A PASS verdict means every check passed;
    it is not a promotion, and ``promoted`` stays False:
    no code path in this module promotes anything.
    """

    verdict: str
    checks: List[GateCheck] = field(default_factory=list)
    n_windows: int = 0
    n_calls: int = 0
    n_scored: int = 0
    span_days: Optional[float] = None
    distinct_days: int = 0
    first_timestamp_sec: Optional[float] = None
    last_timestamp_sec: Optional[float] = None
    gap_days: List[str] = field(default_factory=list)
    excluded_by_reason: Dict[str, int] = field(default_factory=dict)
    cascade: Optional[dict] = None
    windowed: Optional[dict] = None
    disagreement: Dict[str, object] = field(default_factory=dict)
    model_sha256: Optional[str] = None
    held_out: bool = False
    tau0: Optional[float] = None
    promoted: bool = False

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "checks": [check.to_dict() for check in self.checks],
            "n_windows": self.n_windows,
            "n_calls": self.n_calls,
            "n_scored": self.n_scored,
            "span_days": self.span_days,
            "distinct_days": self.distinct_days,
            "first_timestamp_sec": self.first_timestamp_sec,
            "last_timestamp_sec": self.last_timestamp_sec,
            "gap_days": list(self.gap_days),
            "excluded_by_reason": dict(self.excluded_by_reason),
            "cascade": self.cascade,
            "windowed": self.windowed,
            "disagreement": dict(self.disagreement),
            "model_sha256": self.model_sha256,
            "held_out": self.held_out,
            "tau0": self.tau0,
            "promoted": False,
            "promotion_note": (
                "A passing gate is not a promotion. Promotion needs "
                "every other gate in TDD Table 22 (G1 to G6 and G8) "
                "plus a human sign-off; no default moves."
            ),
        }


def _check(name: str, status: str, detail: str) -> GateCheck:
    if status not in (VERDICT_PASS, VERDICT_FAIL, VERDICT_INCOMPLETE):
        raise ValueError(f"unknown check status {status!r}")
    return GateCheck(name=name, status=status, detail=detail)


def _utc_date(timestamp_sec: float) -> str:
    return datetime.fromtimestamp(float(timestamp_sec), tz=timezone.utc).date().isoformat()


def evaluate_shadow_gate(
    rows: Sequence[GateWindow],
    *,
    tier1_threshold: Optional[float] = None,
    held_out: bool = False,
    tau0: Optional[float] = None,
    min_scored_windows: int = MIN_SCORED_WINDOWS,
    min_scored_per_class: int = MIN_SCORED_PER_CLASS,
    max_triggered_unscored_fraction: float = MAX_TRIGGERED_UNSCORED_FRACTION,
) -> ShadowGateReport:
    """Run the G7 gate over labelled shadow windows.

    ``tier1_threshold`` is the operator's Tier 1 operating
    threshold: without it the cascade and disagreement
    checks cannot run and report incomplete. ``held_out``
    is the operator's attestation that the export is held
    out from the tau0 and calibration fits it judges.
    Raises ``ValueError`` on an empty input, a duplicate
    (call_id, window_index) pair, or mixed model
    provenance across scored rows. Returns a report
    whose verdict is "pass", "fail", or "incomplete";
    only the cascade check can fail, and only on
    complete evidence.
    """
    rows = list(rows)
    if not rows:
        raise ValueError("evaluate_shadow_gate needs at least one window")
    if tier1_threshold is not None and not math.isfinite(float(tier1_threshold)):
        raise ValueError("tier1_threshold must be finite")
    if min_scored_windows < 1:
        raise ValueError("min_scored_windows must be at least 1")
    if min_scored_per_class < 1:
        raise ValueError("min_scored_per_class must be at least 1")
    if not 0.0 <= float(max_triggered_unscored_fraction) <= 1.0:
        raise ValueError("max_triggered_unscored_fraction must be in [0, 1]")
    seen = set()
    for row in rows:
        key = (str(row.call_id), int(row.window_index))
        if key in seen:
            raise ValueError(
                f"duplicate window {key[0]!r} index {key[1]}: "
                "each (call_id, window_index) pair must appear once"
            )
        seen.add(key)
    scored = [row for row in rows if row.tier1_score is not None]
    shas = {row.model_sha256 for row in scored if row.model_sha256 is not None}
    if len(shas) > 1:
        raise ValueError(
            f"scored rows come from {len(shas)} different model files; "
            "pooling scores across models is meaningless"
        )
    model_sha256 = next(iter(shas)) if shas else None

    timestamps = sorted(float(row.timestamp_sec) for row in rows)
    first_ts, last_ts = timestamps[0], timestamps[-1]
    span_days = (last_ts - first_ts) / SECONDS_PER_DAY
    dates = sorted({_utc_date(row.timestamp_sec) for row in rows})
    scored_dates = sorted(
        {_utc_date(row.timestamp_sec) for row in scored}
    )
    gap_days = [date for date in dates if date not in set(scored_dates)]

    excluded: Dict[str, int] = {}
    for row in rows:
        if row.tier1_score is None:
            reason = row.tier1_unavailable_reason or "pending"
            excluded[str(reason)] = excluded.get(str(reason), 0) + 1

    checks: List[GateCheck] = []

    # Coverage: span and distinct scored days (TDD G7).
    if span_days >= MIN_SPAN_DAYS and len(scored_dates) >= MIN_DISTINCT_DAYS:
        checks.append(
            _check(
                "coverage",
                VERDICT_PASS,
                f"span {span_days:.2f} days over {len(scored_dates)} "
                f"distinct UTC dates with scored windows, "
                f"{len({str(r.call_id) for r in rows})} calls",
            )
        )
    else:
        checks.append(
            _check(
                "coverage",
                VERDICT_INCOMPLETE,
                f"span {span_days:.2f} days and {len(scored_dates)} "
                "distinct UTC dates with scored windows; G7 needs "
                f"at least {MIN_SPAN_DAYS} days and "
                f"{MIN_DISTINCT_DAYS} scored dates",
            )
        )

    # Minimum scored evidence (ADR-022 parameters).
    scored_spoof = sum(1 for row in scored if row.label == 1)
    scored_bona = sum(1 for row in scored if row.label == 0)
    if (
        len(scored) >= min_scored_windows
        and scored_spoof >= min_scored_per_class
        and scored_bona >= min_scored_per_class
    ):
        checks.append(
            _check(
                "evidence_counts",
                VERDICT_PASS,
                f"{len(scored)} scored windows: {scored_spoof} spoof, "
                f"{scored_bona} bona fide",
            )
        )
    else:
        checks.append(
            _check(
                "evidence_counts",
                VERDICT_INCOMPLETE,
                f"{len(scored)} scored windows ({scored_spoof} spoof, "
                f"{scored_bona} bona fide); gate needs at least "
                f"{min_scored_windows} scored with at least "
                f"{min_scored_per_class} of each class",
            )
        )

    # Completeness: triggered windows the live path never scored.
    triggered = [row for row in rows if row.triggered]
    unscored_triggered = [row for row in triggered if row.tier1_score is None]
    if not triggered:
        checks.append(
            _check(
                "scored_completeness",
                VERDICT_INCOMPLETE,
                "no window triggered, so no Tier 1 score was ever "
                "sought; a shadow run with no triggers judges nothing",
            )
        )
        triggered_unscored_fraction = None
    else:
        triggered_unscored_fraction = len(unscored_triggered) / len(triggered)
        if triggered_unscored_fraction <= max_triggered_unscored_fraction:
            checks.append(
                _check(
                    "scored_completeness",
                    VERDICT_PASS,
                    f"{len(unscored_triggered)} of {len(triggered)} "
                    "triggered windows unscored "
                    f"({triggered_unscored_fraction:.3f})",
                )
            )
        else:
            checks.append(
                _check(
                    "scored_completeness",
                    VERDICT_INCOMPLETE,
                    f"{len(unscored_triggered)} of {len(triggered)} "
                    "triggered windows unscored "
                    f"({triggered_unscored_fraction:.3f}, above the "
                    f"{max_triggered_unscored_fraction} limit); "
                    "excluded by reason: "
                    + ", ".join(f"{k}={v}" for k, v in sorted(excluded.items())),
                )
            )

    # Cascade kill criteria (ADR-016, TDD Table 31), whole.
    cascade_report: Optional[dict] = None
    unscored = [row for row in rows if row.tier1_score is None]
    if tier1_threshold is None:
        checks.append(
            _check(
                "cascade_kill_criteria",
                VERDICT_INCOMPLETE,
                "no Tier 1 threshold supplied; the cascade kill "
                "criteria cannot be computed without one",
            )
        )
    elif unscored:
        unscored_spoof = sum(1 for row in unscored if row.label == 1)
        unscored_bona = sum(1 for row in unscored if row.label == 0)
        checks.append(
            _check(
                "cascade_kill_criteria",
                VERDICT_INCOMPLETE,
                f"{len(unscored)} windows carry no Tier 1 score "
                f"({unscored_spoof} spoof, {unscored_bona} bona fide); "
                "the cascade miss gap needs always-on scores for "
                "every window, supplied by an offline re-score",
            )
        )
    else:
        cascade = evaluate_cascade(
            [
                CascadeRow(
                    label=int(row.label),
                    triggered=bool(row.triggered),
                    tier1_score=float(row.tier1_score),  # type: ignore[arg-type]
                )
                for row in rows
            ],
            float(tier1_threshold),
        )
        cascade_report = {
            "n_windows": cascade.n_windows,
            "n_spoof": cascade.n_spoof,
            "n_bona": cascade.n_bona,
            "n_triggered": cascade.n_triggered,
            "trigger_rate": cascade.trigger_rate,
            "benign_trigger_rate": cascade.benign_trigger_rate,
            "fnr_trigger": cascade.fnr_trigger,
            "always_on_miss_rate": cascade.always_on_miss_rate,
            "cascade_miss_rate": cascade.cascade_miss_rate,
            "miss_gap": cascade.miss_gap,
            "expected_cost": cascade.expected_cost,
            "cost_ratio": cascade.cost_ratio,
            "passes_kill_criteria": cascade.passes_kill_criteria,
            "tier1_threshold": cascade.tier1_threshold,
        }
        if cascade.passes_kill_criteria:
            checks.append(
                _check(
                    "cascade_kill_criteria",
                    VERDICT_PASS,
                    f"benign trigger rate {cascade.benign_trigger_rate:.3f} "
                    "(limit 0.15), miss gap "
                    f"{cascade.miss_gap:.3f} (limit 0.01)",
                )
            )
        else:
            checks.append(
                _check(
                    "cascade_kill_criteria",
                    VERDICT_FAIL,
                    f"benign trigger rate {cascade.benign_trigger_rate:.3f} "
                    "(limit 0.15), miss gap "
                    f"{cascade.miss_gap:.3f} (limit 0.01): "
                    "the cascade kill criteria fail on complete evidence",
                )
            )

    # Windowed Tier 1 accuracy, reported not gated on value.
    windowed_report: Optional[dict] = None
    try:
        windowed_report = measure_windowed(
            [
                WindowScoreRow(
                    call_id=str(row.call_id),
                    window_index=int(row.window_index),
                    label=int(row.label),
                    score=float(row.tier1_score),  # type: ignore[arg-type]
                    llr=None
                    if not row.tier1_calibrated
                    else row.tier1_llr,
                    cell=str(row.cell),
                    model_sha256=row.model_sha256,
                )
                for row in scored
            ]
        )
    except InsufficientWindowDataError as exc:
        windowed_report = None
        checks.append(
            _check(
                "windowed_accuracy",
                VERDICT_INCOMPLETE,
                f"windowed measurement not computable: {exc}",
            )
        )
    except ValueError as exc:
        windowed_report = None
        checks.append(
            _check(
                "windowed_accuracy",
                VERDICT_INCOMPLETE,
                f"windowed measurement refused: {exc}",
            )
        )
    if windowed_report is not None:
        pooled = windowed_report["pooled"]
        checks.append(
            _check(
                "windowed_accuracy",
                VERDICT_PASS,
                f"windowed measurement reported: pooled EER "
                f"{pooled['eer']}, minDCF {pooled['min_dcf']}, "
                f"calibration {windowed_report['calibration']}; "
                "no EER pass value is pre-registered, so the "
                "measurement is certified, not judged, here",
            )
        )

    # Disagreement with the incumbent, reviewed.
    disagreement: Dict[str, object] = {
        "n_scored_with_cscf_tier": 0,
        "n_disagreements": 0,
        "n_reviewed": 0,
        "n_unreviewed": 0,
        "unreviewed_windows": [],
        "safe_but_spoof_like": 0,
        "high_risk_but_bona_like": 0,
    }
    if tier1_threshold is None:
        checks.append(
            _check(
                "disagreement_review",
                VERDICT_INCOMPLETE,
                "no Tier 1 threshold supplied; disagreement with "
                "CSCF cannot be classified without one",
            )
        )
    else:
        unreviewed: List[dict] = []
        for row in scored:
            if row.cscf_tier is None:
                continue
            disagreement["n_scored_with_cscf_tier"] = int(
                disagreement["n_scored_with_cscf_tier"]  # type: ignore[arg-type]
            ) + 1
            spoof_like = float(row.tier1_score) > float(tier1_threshold)  # type: ignore[arg-type]
            is_disagreement = (
                row.cscf_tier == "SAFE"
                and spoof_like
            ) or (
                row.cscf_tier == "HIGH_RISK"
                and not spoof_like
            )
            if not is_disagreement:
                continue
            disagreement["n_disagreements"] = int(disagreement["n_disagreements"]) + 1  # type: ignore[arg-type]
            if row.cscf_tier == "SAFE":
                disagreement["safe_but_spoof_like"] = int(
                    disagreement["safe_but_spoof_like"]  # type: ignore[arg-type]
                ) + 1
            else:
                disagreement["high_risk_but_bona_like"] = int(
                    disagreement["high_risk_but_bona_like"]  # type: ignore[arg-type]
                ) + 1
            if row.reviewed:
                disagreement["n_reviewed"] = int(disagreement["n_reviewed"]) + 1  # type: ignore[arg-type]
            else:
                disagreement["n_unreviewed"] = int(disagreement["n_unreviewed"]) + 1  # type: ignore[arg-type]
                unreviewed.append(
                    {
                        "call_id": str(row.call_id),
                        "window_index": int(row.window_index),
                        "cscf_tier": row.cscf_tier,
                    }
                )
        disagreement["unreviewed_windows"] = unreviewed
        n_dis = int(disagreement["n_disagreements"])  # type: ignore[arg-type]
        n_unrev = int(disagreement["n_unreviewed"])  # type: ignore[arg-type]
        if n_unrev:
            checks.append(
                _check(
                    "disagreement_review",
                    VERDICT_INCOMPLETE,
                    f"{n_dis} disagreements with CSCF, {n_unrev} "
                    "unreviewed; review is owed on: "
                    + ", ".join(
                        f"{w['call_id']}#{w['window_index']}" for w in unreviewed
                    ),
                )
            )
        else:
            checks.append(
                _check(
                    "disagreement_review",
                    VERDICT_PASS,
                    f"{n_dis} disagreements with CSCF, all reviewed; "
                    "disagreement rate "
                    + (
                        f"{n_dis / max(int(disagreement['n_scored_with_cscf_tier']), 1):.3f} "
                        "over scored windows with a CSCF tier"
                        if int(disagreement["n_scored_with_cscf_tier"])  # type: ignore[arg-type]
                        else "over no scored windows with a CSCF tier"
                    ),
                )
            )

    # Provenance: one model SHA across scored rows.
    if not scored:
        checks.append(
            _check(
                "model_provenance",
                VERDICT_INCOMPLETE,
                "no scored windows, so no model is pinned by the export",
            )
        )
    elif model_sha256 is None:
        checks.append(
            _check(
                "model_provenance",
                VERDICT_INCOMPLETE,
                "scored rows carry no model SHA-256; the gate must "
                "pin which model it judged",
            )
        )
    elif any(row.model_sha256 is None for row in scored):
        checks.append(
            _check(
                "model_provenance",
                VERDICT_INCOMPLETE,
                "some scored rows carry no model SHA-256 while others "
                f"carry {model_sha256}; provenance must be uniform",
            )
        )
    else:
        checks.append(
            _check(
                "model_provenance",
                VERDICT_PASS,
                f"all scored rows pin model {model_sha256}",
            )
        )

    # Held-out attestation (ADR-022 item 8).
    if held_out:
        checks.append(
            _check(
                "held_out_evidence",
                VERDICT_PASS,
                "operator attests the export is held out from the "
                "tau0 and calibration fits it judges",
            )
        )
    else:
        checks.append(
            _check(
                "held_out_evidence",
                VERDICT_INCOMPLETE,
                "no held-out attestation: the export may be the same "
                "traffic the fitted parameters were tuned on, which "
                "would make the verdict optimistic by construction",
            )
        )

    statuses = [check.status for check in checks]
    # Missing evidence dominates: a run still being
    # gathered cannot fail, however badly its partial
    # evidence looks, because later days may change
    # it. FAIL needs every check computable and the
    # cascade check failed.
    if VERDICT_INCOMPLETE in statuses:
        verdict = VERDICT_INCOMPLETE
    elif VERDICT_FAIL in statuses:
        verdict = VERDICT_FAIL
    else:
        verdict = VERDICT_PASS

    return ShadowGateReport(
        verdict=verdict,
        checks=checks,
        n_windows=len(rows),
        n_calls=len({str(row.call_id) for row in rows}),
        n_scored=len(scored),
        span_days=float(span_days),
        distinct_days=len(scored_dates),
        first_timestamp_sec=float(first_ts),
        last_timestamp_sec=float(last_ts),
        gap_days=gap_days,
        excluded_by_reason=excluded,
        cascade=cascade_report,
        windowed=windowed_report,
        disagreement=disagreement,
        model_sha256=model_sha256,
        held_out=bool(held_out),
        tau0=None if tau0 is None else float(tau0),
    )


def gate_rows_from_shadow_records(
    records,
    labels: Sequence[int],
    timestamps: Sequence[float],
    *,
    call_id: str,
    cells: Optional[object] = None,
    reviewed: Optional[Sequence[bool]] = None,
) -> Tuple[List[GateWindow], Dict[str, int]]:
    """Adapt ADR-018 shadow records to gate windows.

    ``records`` are ``ShadowWindowRecord`` objects from
    one call (the observer holds no call identifier, so
    the caller supplies one). ``labels`` is the
    operator's label per record, ``timestamps`` the
    wall-clock time per record, both aligned by
    position; a length mismatch raises. The shadow
    record carries no label or timestamp, and none is
    invented here. When no cells are supplied, each
    record's own cell (ADR-025) is used; records built
    before that carry no cell and fall back to
    "unknown". Only records Tier 1
    actually scored carry a score; unscored records
    become rows with no score and their unavailability
    reason, counted in the returned exclusions dict.
    The calibrated LLR is used only when the record is
    marked calibrated. ``reviewed`` is an aligned
    sequence of review attestations, defaulting to
    unreviewed for every record.
    """
    records = list(records)
    labels = list(labels)
    timestamps = list(timestamps)
    if len(records) != len(labels):
        raise ValueError(
            f"{len(records)} shadow records but {len(labels)} labels; "
            "labels must align with records by position"
        )
    if len(records) != len(timestamps):
        raise ValueError(
            f"{len(records)} shadow records but {len(timestamps)} "
            "timestamps; timestamps must align with records by position"
        )
    if isinstance(cells, str):
        cell_list = [cells] * len(records)
    elif cells is None:
        cell_list = [str(getattr(r, "cell", "unknown") or "unknown") for r in records]
    else:
        cell_list = list(cells)  # type: ignore[arg-type]
        if len(cell_list) != len(records):
            raise ValueError(
                f"{len(records)} shadow records but {len(cell_list)} cells"
            )
    if reviewed is None:
        reviewed_list = [False] * len(records)
    else:
        reviewed_list = [bool(v) for v in reviewed]
        if len(reviewed_list) != len(records):
            raise ValueError(
                f"{len(records)} shadow records but {len(reviewed_list)} "
                "review flags"
            )
    rows: List[GateWindow] = []
    excluded: Dict[str, int] = {}
    for record, label, timestamp, cell, is_reviewed in zip(
        records, labels, timestamps, cell_list, reviewed_list
    ):
        score = getattr(record, "tier1_score", None)
        if score is None:
            reason = getattr(record, "tier1_unavailable_reason", None)
            if reason is None and getattr(record, "tier1_dropped", False):
                reason = "dropped"
            elif reason is None:
                reason = "pending"
            excluded[str(reason)] = excluded.get(str(reason), 0) + 1
        llr = None
        if getattr(record, "tier1_calibrated", False):
            llr = getattr(record, "tier1_llr", None)
        rows.append(
            GateWindow(
                call_id=str(call_id),
                window_index=int(getattr(record, "window_index")),
                timestamp_sec=float(timestamp),
                label=int(label),
                triggered=bool(getattr(record.decision, "triggered")),
                tier1_score=None if score is None else float(score),
                tier1_llr=None if llr is None else float(llr),
                tier1_calibrated=bool(getattr(record, "tier1_calibrated", False)),
                cscf_tier=getattr(record, "cscf_tier", None),
                reviewed=bool(is_reviewed),
                cell=str(cell),
                model_sha256=getattr(record, "tier1_model_sha256", None),
                scored_in_shadow=score is not None,
                tier1_unavailable_reason=getattr(
                    record, "tier1_unavailable_reason", None
                ),
            )
        )
    return rows, excluded


__all__ = [
    "MAX_TRIGGERED_UNSCORED_FRACTION",
    "MIN_DISTINCT_DAYS",
    "MIN_SCORED_PER_CLASS",
    "MIN_SCORED_WINDOWS",
    "MIN_SPAN_DAYS",
    "GateCheck",
    "GateWindow",
    "ShadowGateReport",
    "VERDICT_FAIL",
    "VERDICT_INCOMPLETE",
    "VERDICT_PASS",
    "evaluate_shadow_gate",
    "gate_rows_from_shadow_records",
]
