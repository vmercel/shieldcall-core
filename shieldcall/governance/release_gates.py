"""Release gates G1 to G8 (ADR-042, TDD 11.2 Table 22).

No model, lexicon, or calibration map reaches a user without
passing every gate. This module judges an evidence document
against the pre-registered Table 22 thresholds; it produces
no evidence of its own.

Each gate returns ``pass``, ``fail``, or ``not_evaluated``.
Missing or empty evidence is ``not_evaluated`` and can never
count towards a release. Malformed evidence (wrong types,
out-of-range numbers, candidate and incumbent scored on
different cells) raises :class:`ReleaseGateError` instead of
producing a verdict, so a broken report cannot be mistaken
for a judged one. A candidate is releasable only when all
eight gates pass and a human sign-off is recorded.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

PASS = "pass"
FAIL = "fail"
NOT_EVALUATED = "not_evaluated"

# Table 22 thresholds, verbatim. EERs are percentage points.
G1_POOLED_EER_REGRESSION_POINTS = 0.3
G1_CELL_EER_REGRESSION_POINTS = 1.0
G2_ACTDCF_OVER_MINDCF = 1.10
G5_SUBGROUP_OVER_POOLED = 1.5
G6_FRAME_P95_MS = 8.0
G6_TIME_TO_WARNING_P95_S = 2.0
G7_MIN_SHADOW_DAYS = 7.0

_EPS = 1e-9
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ReleaseGateError(ValueError):
    """Malformed evidence: no verdict can be given."""


@dataclass(frozen=True)
class GateResult:
    gate: str
    name: str
    verdict: str
    reasons: tuple = ()

    def to_dict(self) -> dict:
        return {
            "gate": self.gate,
            "name": self.name,
            "verdict": self.verdict,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class ReleaseReport:
    candidate: str
    gates: tuple
    sign_off: dict | None = None

    @property
    def releasable(self) -> bool:
        return (
            all(g.verdict == PASS for g in self.gates)
            and self.sign_off is not None
        )

    def to_dict(self) -> dict:
        return {
            "candidate": self.candidate,
            "releasable": self.releasable,
            "sign_off": self.sign_off,
            "gates": [g.to_dict() for g in self.gates],
        }


def _num(value, where: str, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReleaseGateError(f"{where}: expected a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value) or value < lo or value > hi:
        raise ReleaseGateError(
            f"{where}: {value} outside [{lo}, {hi}]"
        )
    return value


def _eer(value, where: str) -> float:
    return _num(value, where, 0.0, 100.0)


def _nonneg(value, where: str) -> float:
    return _num(value, where, 0.0, math.inf)


def _rate(value, where: str) -> float:
    return _num(value, where, 0.0, 1.0)


def _bool(value, where: str) -> bool:
    if not isinstance(value, bool):
        raise ReleaseGateError(f"{where}: expected true/false, got {value!r}")
    return value


def _section(evidence: dict, gate: str):
    """Return the gate's evidence dict, or None if not evaluated."""
    raw = evidence.get(gate)
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ReleaseGateError(f"{gate}: evidence must be an object")
    if not raw:
        return None
    return raw


def _paired_maps(ev: dict, gate: str, cand_key: str, inc_key: str,
                 parse) -> tuple:
    """Candidate/incumbent maps over identical non-empty keys."""
    cand, inc = ev.get(cand_key), ev.get(inc_key)
    if cand is None and inc is None:
        return None
    if not isinstance(cand, dict) or not isinstance(inc, dict):
        raise ReleaseGateError(
            f"{gate}: {cand_key} and {inc_key} must both be objects"
        )
    if not cand and not inc:
        return None
    if not cand or not inc:
        raise ReleaseGateError(
            f"{gate}: {cand_key} and {inc_key} must both be non-empty"
        )
    if set(cand) != set(inc):
        raise ReleaseGateError(
            f"{gate}: candidate keys {sorted(cand)} do not match "
            f"incumbent keys {sorted(inc)}; comparisons are like for like"
        )
    return (
        {k: parse(v, f"{gate}.{cand_key}.{k}") for k, v in cand.items()},
        {k: parse(v, f"{gate}.{inc_key}.{k}") for k, v in inc.items()},
    )


def _required(ev: dict, gate: str, keys) -> bool:
    """True when every key is present; missing keys mean the
    gate was not fully measured, which is not_evaluated."""
    return all(ev.get(k) is not None for k in keys)


def _result(gate, name, failures, missing=None):
    if missing:
        return GateResult(gate, name, NOT_EVALUATED, tuple(missing))
    if failures:
        return GateResult(gate, name, FAIL, tuple(failures))
    return GateResult(gate, name, PASS)


def _g1(evidence):
    gate, name = "G1", "Frozen suite"
    ev = _section(evidence, gate)
    if ev is None:
        return _result(gate, name, [], ["no frozen-suite evidence"])
    keys = ("candidate_pooled_eer", "incumbent_pooled_eer",
            "candidate_min_dcf", "incumbent_min_dcf")
    cells = _paired_maps(ev, gate, "candidate_cell_eer",
                         "incumbent_cell_eer", _eer)
    if not _required(ev, gate, keys) or cells is None:
        return _result(gate, name, [], ["frozen-suite evidence incomplete"])
    cand_cells, inc_cells = cells
    failures = []
    pooled = _eer(ev["candidate_pooled_eer"], "G1.candidate_pooled_eer")
    pooled_inc = _eer(ev["incumbent_pooled_eer"], "G1.incumbent_pooled_eer")
    if pooled - pooled_inc > G1_POOLED_EER_REGRESSION_POINTS + _EPS:
        failures.append(
            f"pooled EER regression {pooled - pooled_inc:.3f} points "
            f"exceeds {G1_POOLED_EER_REGRESSION_POINTS}"
        )
    for cell in sorted(cand_cells):
        regression = cand_cells[cell] - inc_cells[cell]
        if regression > G1_CELL_EER_REGRESSION_POINTS + _EPS:
            failures.append(
                f"cell {cell} EER regression {regression:.3f} points "
                f"exceeds {G1_CELL_EER_REGRESSION_POINTS}"
            )
    cand_dcf = _nonneg(ev["candidate_min_dcf"], "G1.candidate_min_dcf")
    inc_dcf = _nonneg(ev["incumbent_min_dcf"], "G1.incumbent_min_dcf")
    if cand_dcf > inc_dcf + _EPS:
        failures.append(
            f"pooled minDCF rises {inc_dcf} to {cand_dcf}"
        )
    return _result(gate, name, failures)


def _g2(evidence):
    gate, name = "G2", "Calibration"
    ev = _section(evidence, gate)
    if ev is None:
        return _result(gate, name, [], ["no calibration evidence"])
    keys = ("candidate_pooled_cllr", "incumbent_pooled_cllr",
            "candidate_act_dcf", "candidate_min_dcf")
    cells = _paired_maps(ev, gate, "candidate_cell_cllr",
                         "incumbent_cell_cllr", _nonneg)
    if not _required(ev, gate, keys) or cells is None:
        return _result(gate, name, [], ["calibration evidence incomplete"])
    cand_cells, inc_cells = cells
    failures = []
    pooled = _nonneg(ev["candidate_pooled_cllr"], "G2.candidate_pooled_cllr")
    pooled_inc = _nonneg(ev["incumbent_pooled_cllr"],
                         "G2.incumbent_pooled_cllr")
    if pooled > pooled_inc + _EPS:
        failures.append(f"pooled Cllr {pooled} worse than incumbent {pooled_inc}")
    for cell in sorted(cand_cells):
        if cand_cells[cell] > inc_cells[cell] + _EPS:
            failures.append(
                f"cell {cell} Cllr {cand_cells[cell]} worse than "
                f"incumbent {inc_cells[cell]}"
            )
    act = _nonneg(ev["candidate_act_dcf"], "G2.candidate_act_dcf")
    minimum = _nonneg(ev["candidate_min_dcf"], "G2.candidate_min_dcf")
    if act > G2_ACTDCF_OVER_MINDCF * minimum + _EPS:
        failures.append(
            f"actDCF {act} more than 10% above minDCF {minimum}"
        )
    return _result(gate, name, failures)


def _g3(evidence):
    gate, name = "G3", "Unseen attacks"
    ev = _section(evidence, gate)
    if ev is None:
        return _result(gate, name, [], ["no leave-families-out evidence"])
    families = _paired_maps(ev, gate, "candidate_family_eer",
                            "incumbent_family_eer", _eer)
    if families is None:
        return _result(gate, name, [], ["leave-families-out evidence incomplete"])
    cand, inc = families
    failures = [
        f"family {fam} EER {cand[fam]} worse than incumbent {inc[fam]}"
        for fam in sorted(cand)
        if cand[fam] > inc[fam] + _EPS
    ]
    return _result(gate, name, failures)


def _g4(evidence):
    gate, name = "G4", "False-alert budget"
    ev = _section(evidence, gate)
    if ev is None:
        return _result(gate, name, [], ["no conformal certificate evidence"])
    if not _required(ev, gate, ("conformal_certificate", "target_rate",
                                "certified_cell_rates")):
        return _result(gate, name, [], ["conformal evidence incomplete"])
    certified = _bool(ev["conformal_certificate"], "G4.conformal_certificate")
    target = _rate(ev["target_rate"], "G4.target_rate")
    rates_raw = ev["certified_cell_rates"]
    if not isinstance(rates_raw, dict) or not rates_raw:
        raise ReleaseGateError("G4.certified_cell_rates must be a non-empty object")
    rates = {k: _rate(v, f"G4.certified_cell_rates.{k}")
             for k, v in rates_raw.items()}
    failures = []
    if not certified:
        failures.append("no conformal risk control certificate")
    for cell in sorted(rates):
        if rates[cell] > target + _EPS:
            failures.append(
                f"cell {cell} certified rate {rates[cell]} above "
                f"target {target}"
            )
    return _result(gate, name, failures)


def _g5(evidence):
    gate, name = "G5", "Fairness"
    ev = _section(evidence, gate)
    if ev is None:
        return _result(gate, name, [], ["no subgroup false-alert evidence"])
    if not _required(ev, gate, ("pooled_false_alert_rate",
                                "subgroup_false_alert_rates")):
        return _result(gate, name, [], ["fairness evidence incomplete"])
    pooled = _rate(ev["pooled_false_alert_rate"], "G5.pooled_false_alert_rate")
    raw = ev["subgroup_false_alert_rates"]
    if not isinstance(raw, dict) or not raw:
        raise ReleaseGateError(
            "G5.subgroup_false_alert_rates must be a non-empty object"
        )
    rates = {k: _rate(v, f"G5.subgroup_false_alert_rates.{k}")
             for k, v in raw.items()}
    limit = G5_SUBGROUP_OVER_POOLED * pooled
    failures = [
        f"subgroup {group} false-alert rate {rates[group]} exceeds "
        f"1.5x pooled {pooled}"
        for group in sorted(rates)
        if rates[group] > limit + _EPS
    ]
    return _result(gate, name, failures)


def _g6(evidence):
    gate, name = "G6", "Latency"
    ev = _section(evidence, gate)
    if ev is None:
        return _result(gate, name, [], ["no latency evidence"])
    if not _required(ev, gate, ("frame_p95_ms", "time_to_warning_p95_s",
                                "reference_hardware")):
        return _result(gate, name, [], ["latency evidence incomplete"])
    hardware = ev["reference_hardware"]
    if not isinstance(hardware, str) or not hardware.strip():
        raise ReleaseGateError("G6.reference_hardware must name the hardware")
    frame = _nonneg(ev["frame_p95_ms"], "G6.frame_p95_ms")
    warning = _nonneg(ev["time_to_warning_p95_s"], "G6.time_to_warning_p95_s")
    failures = []
    if frame > G6_FRAME_P95_MS + _EPS:
        failures.append(f"frame p95 {frame} ms exceeds {G6_FRAME_P95_MS} ms")
    if warning > G6_TIME_TO_WARNING_P95_S + _EPS:
        failures.append(
            f"time-to-warning p95 {warning} s exceeds "
            f"{G6_TIME_TO_WARNING_P95_S} s"
        )
    return _result(gate, name, failures)


def _g7(evidence):
    gate, name = "G7", "Shadow"
    ev = _section(evidence, gate)
    if ev is None:
        return _result(gate, name, [], ["no shadow evidence"])
    if not _required(ev, gate, ("shadow_days", "disagreements_total",
                                "disagreements_reviewed")):
        return _result(gate, name, [], ["shadow evidence incomplete"])
    days = _nonneg(ev["shadow_days"], "G7.shadow_days")
    total = ev["disagreements_total"]
    reviewed = ev["disagreements_reviewed"]
    for label, value in (("disagreements_total", total),
                         ("disagreements_reviewed", reviewed)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ReleaseGateError(f"G7.{label} must be a non-negative integer")
    if reviewed > total:
        raise ReleaseGateError(
            "G7.disagreements_reviewed exceeds disagreements_total"
        )
    failures = []
    if days < G7_MIN_SHADOW_DAYS - _EPS:
        failures.append(f"shadow run {days} days is under 7 days")
    if reviewed < total:
        failures.append(
            f"{total - reviewed} of {total} disagreements unreviewed"
        )
    return _result(gate, name, failures)


def _g8(evidence):
    gate, name = "G8", "Provenance"
    ev = _section(evidence, gate)
    if ev is None:
        return _result(gate, name, [], ["no provenance evidence"])
    if not _required(ev, gate, ("signed_artifact", "slsa_provenance",
                                "data_manifest_sha256", "model_card_updated")):
        return _result(gate, name, [], ["provenance evidence incomplete"])
    failures = []
    if not _bool(ev["signed_artifact"], "G8.signed_artifact"):
        failures.append("artifact is not signed")
    if not _bool(ev["slsa_provenance"], "G8.slsa_provenance"):
        failures.append("no SLSA provenance")
    manifest = ev["data_manifest_sha256"]
    if not isinstance(manifest, str) or not _SHA256_RE.match(manifest):
        failures.append("data manifest hash is not a SHA-256 hex digest")
    if not _bool(ev["model_card_updated"], "G8.model_card_updated"):
        failures.append("model card not updated")
    return _result(gate, name, failures)


_GATES = (_g1, _g2, _g3, _g4, _g5, _g6, _g7, _g8)


def _sign_off(evidence: dict):
    raw = evidence.get("sign_off")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ReleaseGateError("sign_off must be an object")
    name, date = raw.get("name"), raw.get("date")
    if not isinstance(name, str) or not name.strip():
        raise ReleaseGateError("sign_off.name must name the human signing off")
    if not isinstance(date, str) or not _DATE_RE.match(date):
        raise ReleaseGateError("sign_off.date must be YYYY-MM-DD")
    return {"name": name, "date": date}


def evaluate_release(evidence: dict) -> ReleaseReport:
    """Judge one candidate's evidence against G1 to G8.

    ``evidence`` maps gate ids to evidence objects, plus a
    ``candidate`` label and an optional human ``sign_off``.
    Unknown top-level keys are malformed: a mistyped gate id
    must not silently drop a gate.
    """
    if not isinstance(evidence, dict):
        raise ReleaseGateError("evidence must be an object")
    allowed = {f"G{i}" for i in range(1, 9)} | {"candidate", "sign_off"}
    unknown = sorted(set(evidence) - allowed)
    if unknown:
        raise ReleaseGateError(f"unknown evidence keys: {unknown}")
    candidate = evidence.get("candidate", "")
    if not isinstance(candidate, str):
        raise ReleaseGateError("candidate must be a string label")
    return ReleaseReport(
        candidate=candidate,
        gates=tuple(fn(evidence) for fn in _GATES),
        sign_off=_sign_off(evidence),
    )


def evidence_template() -> dict:
    """Empty evidence document: every gate not_evaluated."""
    return {
        "candidate": "",
        "G1": {
            "candidate_pooled_eer": None,
            "incumbent_pooled_eer": None,
            "candidate_cell_eer": {},
            "incumbent_cell_eer": {},
            "candidate_min_dcf": None,
            "incumbent_min_dcf": None,
        },
        "G2": {
            "candidate_pooled_cllr": None,
            "incumbent_pooled_cllr": None,
            "candidate_cell_cllr": {},
            "incumbent_cell_cllr": {},
            "candidate_act_dcf": None,
            "candidate_min_dcf": None,
        },
        "G3": {"candidate_family_eer": {}, "incumbent_family_eer": {}},
        "G4": {
            "conformal_certificate": None,
            "target_rate": None,
            "certified_cell_rates": {},
        },
        "G5": {
            "pooled_false_alert_rate": None,
            "subgroup_false_alert_rates": {},
        },
        "G6": {
            "frame_p95_ms": None,
            "time_to_warning_p95_s": None,
            "reference_hardware": None,
        },
        "G7": {
            "shadow_days": None,
            "disagreements_total": None,
            "disagreements_reviewed": None,
        },
        "G8": {
            "signed_artifact": None,
            "slsa_provenance": None,
            "data_manifest_sha256": None,
            "model_card_updated": None,
        },
        "sign_off": None,
    }
