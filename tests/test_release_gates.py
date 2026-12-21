"""Release gates G1 to G8 (ADR-042, TDD 11.2 Table 22).

The contract: Table 22 thresholds verbatim, boundary values
pass, missing evidence is not_evaluated and never releases,
malformed evidence raises instead of producing a verdict,
and a release needs all eight gates plus a human sign-off.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from shieldcall.governance.release_gates import (
    FAIL,
    NOT_EVALUATED,
    PASS,
    ReleaseGateError,
    evaluate_release,
    evidence_template,
)

ROOT = Path(__file__).resolve().parents[1]


def _passing():
    return {
        "candidate": "candidate-x",
        "G1": {
            "candidate_pooled_eer": 11.9,
            "incumbent_pooled_eer": 11.78,
            "candidate_cell_eer": {"pstn_nb": 13.0, "wideband": 9.0},
            "incumbent_cell_eer": {"pstn_nb": 12.5, "wideband": 9.4},
            "candidate_min_dcf": 0.44,
            "incumbent_min_dcf": 0.442,
        },
        "G2": {
            "candidate_pooled_cllr": 0.50,
            "incumbent_pooled_cllr": 0.52,
            "candidate_cell_cllr": {"pstn_nb": 0.60},
            "incumbent_cell_cllr": {"pstn_nb": 0.60},
            "candidate_act_dcf": 0.484,
            "candidate_min_dcf": 0.44,
        },
        "G3": {
            "candidate_family_eer": {"tts": 12.0, "vc": 15.0},
            "incumbent_family_eer": {"tts": 12.0, "vc": 16.0},
        },
        "G4": {
            "conformal_certificate": True,
            "target_rate": 0.01,
            "certified_cell_rates": {"pstn_nb": 0.01, "wideband": 0.004},
        },
        "G5": {
            "pooled_false_alert_rate": 0.01,
            "subgroup_false_alert_rates": {"accent_a": 0.015, "aac": 0.002},
        },
        "G6": {
            "frame_p95_ms": 8.0,
            "time_to_warning_p95_s": 2.0,
            "reference_hardware": "reference host, named in the report",
        },
        "G7": {
            "shadow_days": 7,
            "disagreements_total": 12,
            "disagreements_reviewed": 12,
        },
        "G8": {
            "signed_artifact": True,
            "slsa_provenance": True,
            "data_manifest_sha256": "a" * 64,
            "model_card_updated": True,
        },
        "sign_off": {"name": "A. Human", "date": "2026-12-21"},
    }


def _verdict(evidence, gate):
    report = evaluate_release(evidence)
    return next(g for g in report.gates if g.gate == gate)


def test_all_gates_pass_with_sign_off_is_releasable():
    report = evaluate_release(_passing())
    assert [g.verdict for g in report.gates] == [PASS] * 8
    assert report.releasable


def test_no_sign_off_is_not_releasable():
    evidence = _passing()
    del evidence["sign_off"]
    report = evaluate_release(evidence)
    assert all(g.verdict == PASS for g in report.gates)
    assert not report.releasable


def test_empty_evidence_is_not_evaluated_everywhere():
    report = evaluate_release({})
    assert [g.verdict for g in report.gates] == [NOT_EVALUATED] * 8
    assert not report.releasable


def test_template_evaluates_to_not_evaluated():
    report = evaluate_release(evidence_template())
    assert [g.verdict for g in report.gates] == [NOT_EVALUATED] * 8


def test_partial_evidence_leaves_other_gates_not_evaluated():
    evidence = {"G6": _passing()["G6"]}
    report = evaluate_release(evidence)
    verdicts = {g.gate: g.verdict for g in report.gates}
    assert verdicts["G6"] == PASS
    assert verdicts["G1"] == NOT_EVALUATED
    assert not report.releasable


@pytest.mark.parametrize(
    "gate,mutate",
    [
        ("G1", lambda e: e["G1"].update(candidate_pooled_eer=12.09)),
        ("G1", lambda e: e["G1"]["candidate_cell_eer"].update(pstn_nb=13.51)),
        ("G1", lambda e: e["G1"].update(candidate_min_dcf=0.443)),
        ("G2", lambda e: e["G2"].update(candidate_pooled_cllr=0.53)),
        ("G2", lambda e: e["G2"]["candidate_cell_cllr"].update(pstn_nb=0.61)),
        ("G2", lambda e: e["G2"].update(candidate_act_dcf=0.485)),
        ("G3", lambda e: e["G3"]["candidate_family_eer"].update(vc=16.1)),
        ("G4", lambda e: e["G4"].update(conformal_certificate=False)),
        ("G4", lambda e: e["G4"]["certified_cell_rates"].update(pstn_nb=0.011)),
        ("G5", lambda e: e["G5"]["subgroup_false_alert_rates"].update(accent_a=0.0151)),
        ("G6", lambda e: e["G6"].update(frame_p95_ms=8.01)),
        ("G6", lambda e: e["G6"].update(time_to_warning_p95_s=2.01)),
        ("G7", lambda e: e["G7"].update(shadow_days=6.9)),
        ("G7", lambda e: e["G7"].update(disagreements_reviewed=11)),
        ("G8", lambda e: e["G8"].update(signed_artifact=False)),
        ("G8", lambda e: e["G8"].update(slsa_provenance=False)),
        ("G8", lambda e: e["G8"].update(data_manifest_sha256="not-a-hash")),
        ("G8", lambda e: e["G8"].update(model_card_updated=False)),
    ],
)
def test_each_criterion_can_fail_its_gate(gate, mutate):
    evidence = _passing()
    mutate(evidence)
    result = _verdict(evidence, gate)
    assert result.verdict == FAIL
    assert result.reasons
    assert not evaluate_release(evidence).releasable


def test_boundary_values_pass():
    evidence = _passing()
    evidence["G1"]["candidate_pooled_eer"] = 12.08  # exactly +0.30
    evidence["G1"]["candidate_cell_eer"]["pstn_nb"] = 13.5  # exactly +1.0
    assert _verdict(evidence, "G1").verdict == PASS


def test_g5_zero_pooled_rate():
    evidence = _passing()
    evidence["G5"] = {
        "pooled_false_alert_rate": 0.0,
        "subgroup_false_alert_rates": {"accent_a": 0.0},
    }
    assert _verdict(evidence, "G5").verdict == PASS
    evidence["G5"]["subgroup_false_alert_rates"]["accent_a"] = 0.001
    assert _verdict(evidence, "G5").verdict == FAIL


@pytest.mark.parametrize(
    "mutate",
    [
        lambda e: e.update(G9={}),
        lambda e: e["G1"].update(candidate_pooled_eer=117.8),
        lambda e: e["G1"].update(candidate_pooled_eer="11.9"),
        lambda e: e["G1"].update(candidate_pooled_eer=True),
        lambda e: e["G1"]["candidate_cell_eer"].pop("wideband"),
        lambda e: e["G3"]["incumbent_family_eer"].update(extra=1.0),
        lambda e: e["G5"].update(pooled_false_alert_rate=1.5),
        lambda e: e["G6"].update(reference_hardware="  "),
        lambda e: e["G7"].update(disagreements_reviewed=13),
        lambda e: e["G7"].update(disagreements_total=-1),
        lambda e: e["G8"].update(signed_artifact="yes"),
        lambda e: e.update(sign_off={"name": "", "date": "2026-12-21"}),
        lambda e: e.update(sign_off={"name": "A. Human", "date": "21-12-2026"}),
    ],
)
def test_malformed_evidence_raises(mutate):
    evidence = _passing()
    mutate(evidence)
    with pytest.raises(ReleaseGateError):
        evaluate_release(evidence)


def test_incomplete_gate_evidence_is_not_evaluated_not_failed():
    evidence = _passing()
    evidence["G1"] = {"candidate_pooled_eer": 11.9}
    assert _verdict(evidence, "G1").verdict == NOT_EVALUATED


def test_report_is_json_shaped():
    payload = evaluate_release(_passing()).to_dict()
    assert json.loads(json.dumps(payload))["releasable"] is True
    assert payload["gates"][0]["gate"] == "G1"


def _run_cli(*args, stdin=""):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "release_gates.py"), *args],
        input=stdin, capture_output=True, text=True, cwd=ROOT,
    )


def test_cli_template_then_evaluate_blocks_release():
    template = _run_cli("template")
    assert template.returncode == 0
    judged = _run_cli("evaluate", "-", stdin=template.stdout)
    assert judged.returncode == 1
    assert json.loads(judged.stdout)["releasable"] is False


def test_cli_evaluate_passing_and_malformed():
    passing = _run_cli("evaluate", "-", stdin=json.dumps(_passing()))
    assert passing.returncode == 0
    malformed = _run_cli("evaluate", "-", stdin="{not json")
    assert malformed.returncode == 2
    unknown = copy.deepcopy(_passing())
    unknown["G9"] = {}
    assert _run_cli("evaluate", "-", stdin=json.dumps(unknown)).returncode == 2
