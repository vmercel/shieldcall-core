"""Seven-day shadow gate G7 (ADR-022, TDD v2.0 section 11.2).

Tests use synthetic rows with known ground truth,
following the cascade, calibration, tau0, and
windowed test pattern. No licensed ASVspoof data is
touched, no model is downloaded, and no live call is
scored. Synthetic rows prove the gate procedure, not
any verdict on real traffic: no shadow export exists
yet, so every verdict here is over invented test
data, labelled as such by the test names.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from shieldcall.acoustic.cascade import CascadeDecision
from shieldcall.eval.shadow_gate import (
    GateWindow,
    evaluate_shadow_gate,
    gate_rows_from_shadow_records,
)
from shieldcall.runtime.shadow import ShadowWindowRecord

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "run_shadow_gate.py"

# 2026-11-01 00:00 UTC, an exact day boundary.
BASE_TS = 1761955200.0
SHA = "0123456789abcdef" * 4


def _window(i, *, call_id="call-1", label=0, triggered=False, score=None,
            cscf_tier="SUSPICIOUS", reviewed=False, day_span=8,
            sha=SHA, scored_in_shadow=False, reason=None):
    return GateWindow(
        call_id=call_id,
        window_index=i,
        timestamp_sec=BASE_TS + (i % day_span) * 86400.0 + 3600.0,
        label=label,
        triggered=triggered,
        tier1_score=score,
        cscf_tier=cscf_tier,
        reviewed=reviewed,
        model_sha256=sha,
        scored_in_shadow=scored_in_shadow,
        tier1_unavailable_reason=reason,
    )


def _passing_rows():
    """120 scored windows over 8 days; cascade kill criteria met.

    Bona fide: 5 of 60 triggered (rate 0.083). Spoof: 58
    of 60 triggered and scored above threshold; the other
    2 are untriggered and scored below threshold, so the
    cascade miss rate equals the always-on miss rate and
    the miss gap is zero. No CSCF disagreement.
    """
    rows = []
    for i in range(60):
        rows.append(_window(
            i, call_id=f"call-{i // 12}", label=0,
            triggered=i < 5, score=-2.0,
        ))
    for j in range(60):
        i = 60 + j
        rows.append(_window(
            i, call_id=f"call-{i // 12}", label=1,
            triggered=j < 58, score=2.0 if j < 58 else -1.0,
        ))
    return rows


def _check_statuses(report):
    return {check.name: check.status for check in report.checks}


def test_passing_gate():
    report = evaluate_shadow_gate(
        _passing_rows(), tier1_threshold=0.0, held_out=True, tau0=-0.5
    )
    assert report.verdict == "pass"
    assert all(check.status == "pass" for check in report.checks)
    assert report.span_days >= 7.0
    assert report.distinct_days == 8
    assert report.n_windows == 120
    assert report.n_scored == 120
    assert report.model_sha256 == SHA
    assert report.tau0 == -0.5
    assert report.promoted is False
    assert report.cascade is not None
    assert report.cascade["passes_kill_criteria"] is True
    assert report.cascade["benign_trigger_rate"] == pytest.approx(5 / 60)
    assert report.cascade["miss_gap"] == pytest.approx(0.0)
    assert report.windowed is not None
    assert report.windowed["pooled"]["eer"] == pytest.approx(0.0)
    assert report.disagreement["n_disagreements"] == 0
    dumped = report.to_dict()
    assert dumped["promoted"] is False
    assert json.dumps(dumped)  # JSON-ready


def test_gate_fails_when_benign_trigger_rate_exceeds_limit():
    rows = _passing_rows()
    rows = [
        GateWindow(
            call_id=row.call_id, window_index=row.window_index,
            timestamp_sec=row.timestamp_sec, label=row.label,
            triggered=True if row.label == 0 and row.window_index < 20
            else row.triggered,
            tier1_score=row.tier1_score, cscf_tier=row.cscf_tier,
            reviewed=row.reviewed, model_sha256=row.model_sha256,
        )
        for row in rows
    ]
    report = evaluate_shadow_gate(
        rows, tier1_threshold=0.0, held_out=True
    )
    assert report.verdict == "fail"
    statuses = _check_statuses(report)
    assert statuses["cascade_kill_criteria"] == "fail"
    assert report.cascade["benign_trigger_rate"] == pytest.approx(20 / 60)


def test_incomplete_when_span_under_seven_days():
    rows = [
        _window(i, label=i % 2, triggered=True,
                score=2.0 if i % 2 else -2.0, day_span=3)
        for i in range(120)
    ]
    report = evaluate_shadow_gate(
        rows, tier1_threshold=0.0, held_out=True
    )
    assert report.verdict == "incomplete"
    assert _check_statuses(report)["coverage"] == "incomplete"
    assert report.span_days < 7.0


def test_incomplete_without_held_out_attestation():
    report = evaluate_shadow_gate(
        _passing_rows(), tier1_threshold=0.0, held_out=False
    )
    assert report.verdict == "incomplete"
    assert _check_statuses(report)["held_out_evidence"] == "incomplete"


def test_incomplete_without_threshold():
    report = evaluate_shadow_gate(_passing_rows(), held_out=True)
    assert report.verdict == "incomplete"
    statuses = _check_statuses(report)
    assert statuses["cascade_kill_criteria"] == "incomplete"
    assert statuses["disagreement_review"] == "incomplete"


def test_incomplete_when_scores_missing_for_cascade():
    rows = []
    for i, row in enumerate(_passing_rows()):
        if i < 10:
            rows.append(_window(
                i, call_id=row.call_id, label=row.label,
                triggered=True, score=None,
                reason="tier1 unavailable",
            ))
        else:
            rows.append(row)
    report = evaluate_shadow_gate(
        rows, tier1_threshold=0.0, held_out=True
    )
    assert report.verdict == "incomplete"
    assert _check_statuses(report)["cascade_kill_criteria"] == "incomplete"
    assert report.excluded_by_reason == {"tier1 unavailable": 10}


def test_incomplete_when_unreviewed_disagreement():
    rows = []
    for i, row in enumerate(_passing_rows()):
        if i in (60, 61):
            rows.append(_window(
                i, call_id=row.call_id, label=1, triggered=True,
                score=2.0, cscf_tier="SAFE", reviewed=False,
            ))
        else:
            rows.append(row)
    report = evaluate_shadow_gate(
        rows, tier1_threshold=0.0, held_out=True
    )
    assert report.verdict == "incomplete"
    assert _check_statuses(report)["disagreement_review"] == "incomplete"
    assert report.disagreement["n_disagreements"] == 2
    assert report.disagreement["n_unreviewed"] == 2
    assert report.disagreement["safe_but_spoof_like"] == 2


def test_reviewed_disagreement_passes():
    rows = []
    for i, row in enumerate(_passing_rows()):
        if i in (60, 61):
            rows.append(_window(
                i, call_id=row.call_id, label=1, triggered=True,
                score=2.0, cscf_tier="SAFE", reviewed=True,
            ))
        elif i in (0, 1):
            rows.append(_window(
                i, call_id=row.call_id, label=0, triggered=True,
                score=-2.0, cscf_tier="HIGH_RISK", reviewed=True,
            ))
        else:
            rows.append(row)
    report = evaluate_shadow_gate(
        rows, tier1_threshold=0.0, held_out=True
    )
    assert report.verdict == "pass"
    assert report.disagreement["n_disagreements"] == 4
    assert report.disagreement["high_risk_but_bona_like"] == 2
    assert report.disagreement["n_reviewed"] == 4


def test_suspicious_and_abstain_never_disagree():
    rows = []
    for i, row in enumerate(_passing_rows()):
        tier = "SUSPICIOUS" if i % 2 == 0 else "ABSTAIN"
        rows.append(_window(
            i, call_id=row.call_id, label=row.label,
            triggered=row.triggered, score=row.tier1_score,
            cscf_tier=tier,
        ))
    report = evaluate_shadow_gate(
        rows, tier1_threshold=0.0, held_out=True
    )
    assert report.disagreement["n_disagreements"] == 0
    assert report.verdict == "pass"


def test_incomplete_on_thin_or_single_class_evidence():
    thin = [
        _window(i, label=i % 2, triggered=True,
                score=2.0 if i % 2 else -2.0)
        for i in range(10)
    ]
    report = evaluate_shadow_gate(
        thin, tier1_threshold=0.0, held_out=True
    )
    assert report.verdict == "incomplete"
    assert _check_statuses(report)["evidence_counts"] == "incomplete"

    single_class = [
        _window(i, label=0, triggered=i < 5, score=-2.0)
        for i in range(120)
    ]
    report = evaluate_shadow_gate(
        single_class, tier1_threshold=0.0, held_out=True
    )
    assert report.verdict == "incomplete"
    assert _check_statuses(report)["windowed_accuracy"] == "incomplete"


def test_incomplete_when_too_many_triggered_windows_unscored():
    rows = []
    for i, row in enumerate(_passing_rows()):
        if i < 20:
            rows.append(_window(
                i, call_id=row.call_id, label=row.label,
                triggered=True, score=None, reason="queue full; window dropped",
            ))
        else:
            rows.append(row)
    report = evaluate_shadow_gate(
        rows, tier1_threshold=0.0, held_out=True
    )
    assert report.verdict == "incomplete"
    assert _check_statuses(report)["scored_completeness"] == "incomplete"


def test_incomplete_when_provenance_missing():
    rows = [
        _window(i, call_id=row.call_id, label=row.label,
                triggered=row.triggered, score=row.tier1_score, sha=None)
        for i, row in enumerate(_passing_rows())
    ]
    report = evaluate_shadow_gate(
        rows, tier1_threshold=0.0, held_out=True
    )
    assert report.verdict == "incomplete"
    assert _check_statuses(report)["model_provenance"] == "incomplete"


def test_duplicate_window_and_bad_rows_refused():
    rows = _passing_rows()
    with pytest.raises(ValueError, match="duplicate window"):
        evaluate_shadow_gate(rows + [rows[0]])
    with pytest.raises(ValueError, match="at least one window"):
        evaluate_shadow_gate([])
    with pytest.raises(ValueError, match="cscf_tier"):
        GateWindow(
            call_id="c", window_index=0, timestamp_sec=BASE_TS,
            label=0, triggered=False, cscf_tier="MAYBE",
        )
    with pytest.raises(ValueError, match="calibrated"):
        GateWindow(
            call_id="c", window_index=0, timestamp_sec=BASE_TS,
            label=0, triggered=False, tier1_calibrated=True,
        )
    with pytest.raises(ValueError, match="different model files"):
        evaluate_shadow_gate([
            _window(0, label=0, triggered=True, score=-2.0, sha="a" * 64),
            _window(1, label=1, triggered=True, score=2.0, sha="b" * 64),
        ])


def test_window_round_trip():
    row = _window(3, label=1, triggered=True, score=1.5,
                  cscf_tier="HIGH_RISK", reviewed=True)
    assert GateWindow.from_dict(row.to_dict()) == row


def _shadow_record(index, triggered, score=None, calibrated=False,
                   cscf_tier="SUSPICIOUS", reason=None):
    return ShadowWindowRecord(
        window_index=index,
        start_sec=float(index * 2),
        end_sec=float(index * 2 + 2),
        decision=CascadeDecision(
            window_index=index, triggered=triggered,
            reasons=frozenset({"first_window"}) if triggered else frozenset(),
            tier0_llr=0.5, changepoint=False, requested_action=False,
            audit_draw=0.5, audit_triggered=False,
        ),
        tier0_llr=0.5,
        changepoint_latched=False,
        requested_action_latched=False,
        factorial_action=None,
        factorial_hazard=None,
        sdtg_stage=None,
        cscf_risk_score=0.4,
        cscf_tier=cscf_tier,
        tier1_score=score,
        tier1_llr=0.9 if calibrated else None,
        tier1_calibrated=calibrated,
        tier1_model_sha256=SHA if score is not None else None,
        tier1_unavailable_reason=reason,
    )


def test_shadow_record_adapter():
    records = [
        _shadow_record(0, True, score=2.0, calibrated=True),
        _shadow_record(1, True, reason="no scorer configured"),
        _shadow_record(2, False),
    ]
    rows, excluded = gate_rows_from_shadow_records(
        records, [1, 0, 0],
        [BASE_TS, BASE_TS + 86400.0, BASE_TS + 2 * 86400.0],
        call_id="call-9", reviewed=[True, False, False],
    )
    assert len(rows) == 3
    assert rows[0].tier1_score == 2.0
    assert rows[0].tier1_llr == 0.9
    assert rows[0].scored_in_shadow is True
    assert rows[0].reviewed is True
    assert rows[1].tier1_score is None
    assert rows[1].triggered is True
    assert rows[2].tier1_score is None
    assert excluded == {"no scorer configured": 1, "pending": 1}
    with pytest.raises(ValueError, match="labels must align"):
        gate_rows_from_shadow_records(records, [1], [BASE_TS] * 3,
                                       call_id="call-9")
    with pytest.raises(ValueError, match="timestamps must align"):
        gate_rows_from_shadow_records(records, [1, 0, 0], [BASE_TS],
                                       call_id="call-9")


def _write_jsonl(tmp_path, rows, *, iso_timestamps=False):
    path = tmp_path / "gate.jsonl"
    lines = []
    for row in rows:
        data = row.to_dict()
        if iso_timestamps:
            from datetime import datetime, timezone
            data["timestamp_sec"] = datetime.fromtimestamp(
                data["timestamp_sec"], tz=timezone.utc
            ).isoformat()
        lines.append(json.dumps(data))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _run_script(tmp_path, path, extra_args):
    result = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--input", str(path), *extra_args],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    return result


def test_script_pass_fail_and_incomplete(tmp_path):
    passing = _write_jsonl(tmp_path, _passing_rows())
    result = _run_script(
        tmp_path, passing,
        ["--tier1-threshold", "0", "--held-out"],
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report["verdict"] == "pass"

    failing_rows = _passing_rows()
    failing_rows = [
        GateWindow(
            call_id=row.call_id, window_index=row.window_index,
            timestamp_sec=row.timestamp_sec, label=row.label,
            triggered=True if row.label == 0 and row.window_index < 20
            else row.triggered,
            tier1_score=row.tier1_score, cscf_tier=row.cscf_tier,
            reviewed=row.reviewed, model_sha256=row.model_sha256,
        )
        for row in failing_rows
    ]
    failing = _write_jsonl(tmp_path, failing_rows)
    result = _run_script(
        tmp_path, failing,
        ["--tier1-threshold", "0", "--held-out"],
    )
    assert result.returncode == 2, result.stdout + result.stderr
    assert json.loads(result.stdout)["verdict"] == "fail"

    short = _write_jsonl(
        tmp_path,
        [_window(i, label=i % 2, triggered=True,
                 score=2.0 if i % 2 else -2.0, day_span=3)
         for i in range(120)],
    )
    result = _run_script(
        tmp_path, short,
        ["--tier1-threshold", "0", "--held-out"],
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert json.loads(result.stdout)["verdict"] == "incomplete"


def test_script_accepts_iso_timestamps_and_refuses_no_input(tmp_path):
    path = _write_jsonl(tmp_path, _passing_rows(), iso_timestamps=True)
    result = _run_script(
        tmp_path, path,
        ["--tier1-threshold", "0", "--held-out"],
    )
    assert result.returncode == 0, result.stdout + result.stderr

    result = subprocess.run(
        [sys.executable, str(SCRIPT_PATH)],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert result.returncode != 0

    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json}\n", encoding="utf-8")
    result = _run_script(tmp_path, bad, [])
    assert result.returncode == 1
    assert json.loads(result.stdout)["error"] == "invalid_input"
