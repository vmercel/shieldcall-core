"""Tau0 fitted from benign shadow traffic (ADR-020).

Tests use synthetic LLR distributions with known ground
truth, following the cascade and calibration test pattern.
No licensed ASVspoof data is touched, no model is
downloaded, and no live call is scored.
"""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from shieldcall.acoustic.cascade import CascadeDecision, CascadeTrigger
from shieldcall.acoustic.tau0 import (
    InsufficientShadowDataError,
    Tau0Row,
    evaluate_tau0,
    fit_tau0,
    rows_from_shadow_records,
)
from shieldcall.runtime.shadow import ShadowWindowRecord

ROOT = Path(__file__).resolve().parents[1]


def rows(llrs, label=0, cell="unknown", other=False, first=False):
    return [
        Tau0Row(
            tier0_llr=float(v),
            label=label,
            cell=cell,
            other_triggered=other,
            is_first_window=first,
        )
        for v in llrs
    ]


def test_order_statistic_threshold_hand_computed():
    # 5 benign windows, target 0.20: one LLR trigger allowed.
    # Descending LLRs [3, 2, 1, 0, -1]; tau0 is the value at
    # rank 1, so only 3 exceeds it.
    fit = fit_tau0(
        rows([3, 2, 1, 0, -1]) + rows([4, -5], label=1),
        target_trigger_rate=0.20,
        min_benign_windows=5,
        bootstrap_samples=0,
    )
    assert fit.tau0 == 2.0
    assert fit.benign_trigger_rate == pytest.approx(0.20)
    assert fit.tau0_only_rate == pytest.approx(0.20)
    assert fit.spoof_tier0_recall == pytest.approx(0.5)
    assert fit.feasible is True


def test_zero_allowance_takes_max_llr():
    fit = fit_tau0(
        rows([3, 2, 1, 0, -1]),
        target_trigger_rate=0.01,
        min_benign_windows=5,
        bootstrap_samples=0,
    )
    assert fit.tau0 == 3.0
    assert fit.benign_trigger_rate == 0.0


def test_ties_can_only_undershoot_the_target():
    # Rank 2 of [2, 2, 2, 1, 0] is 2, and no window exceeds
    # 2, so the realised rate is 0, below the 0.40 target.
    # Ties must never overshoot.
    fit = fit_tau0(
        rows([2, 2, 2, 1, 0]),
        target_trigger_rate=0.40,
        min_benign_windows=5,
        bootstrap_samples=0,
    )
    assert fit.tau0 == 2.0
    assert fit.benign_trigger_rate == 0.0
    assert fit.benign_trigger_rate <= 0.40


def test_other_reasons_consume_the_budget():
    # 20 benign windows, 2 already triggered on other reasons
    # at low LLRs. Other rate 0.10 leaves 0.05, one LLR
    # trigger allowed: tau0 is the second-highest free LLR.
    benign = rows([0, 1], other=True) + rows(range(2, 20))
    fit = fit_tau0(
        benign,
        target_trigger_rate=0.15,
        min_benign_windows=20,
        bootstrap_samples=0,
    )
    assert fit.tau0 == 18.0
    assert fit.other_trigger_rate == pytest.approx(0.10)
    assert fit.benign_trigger_rate == pytest.approx(0.15)


def test_first_windows_charged_against_the_budget():
    benign = rows([0, 1], first=True) + rows(range(2, 10))
    fit = fit_tau0(
        benign,
        target_trigger_rate=0.20,
        min_benign_windows=10,
        bootstrap_samples=0,
    )
    assert fit.other_trigger_rate == pytest.approx(0.20)
    # No budget remains, so tau0 sits at the highest free
    # LLR and only the first windows trigger.
    assert fit.tau0 == 9.0
    assert fit.benign_trigger_rate == pytest.approx(0.20)


def test_infeasible_when_other_reasons_exceed_target():
    benign = rows([-9, -8, -7], other=True) + rows(range(7))
    fit = fit_tau0(
        benign,
        target_trigger_rate=0.15,
        min_benign_windows=10,
        bootstrap_samples=0,
    )
    assert fit.feasible is False
    assert fit.tau0 is None
    assert fit.benign_trigger_rate is None
    assert fit.other_trigger_rate == pytest.approx(0.30)
    assert fit.tau0_for("unknown") is None


def test_insufficient_benign_windows_refuses_a_threshold():
    with pytest.raises(InsufficientShadowDataError) as excinfo:
        fit_tau0(rows(range(49)), bootstrap_samples=0)
    assert "49" in str(excinfo.value)
    assert "50" in str(excinfo.value)
    with pytest.raises(InsufficientShadowDataError):
        fit_tau0(rows([1, 2], label=1) + rows([0.5]), bootstrap_samples=0)


def test_invalid_rows_rejected():
    with pytest.raises(ValueError):
        fit_tau0([Tau0Row(tier0_llr=math.inf, label=0)])
    with pytest.raises(ValueError):
        fit_tau0(rows([0.0], label=2))
    with pytest.raises(ValueError):
        fit_tau0([])
    with pytest.raises(ValueError):
        fit_tau0(rows(range(5)), target_trigger_rate=0.0, min_benign_windows=5)
    with pytest.raises(ValueError):
        fit_tau0(rows(range(5)), target_trigger_rate=1.5, min_benign_windows=5)


def test_per_cell_fit_and_pooled_fallback():
    cell_a = rows(range(60), cell="a")
    cell_b = rows(range(100, 110), cell="b")
    fit = fit_tau0(
        cell_a + cell_b,
        target_trigger_rate=0.15,
        min_benign_windows=50,
        bootstrap_samples=0,
    )
    assert "b" in fit.fallback_cells
    assert fit.cells["b"].fallback is True
    assert fit.cells["b"].tau0 == fit.tau0
    assert fit.cells["a"].fallback is False
    assert fit.cells["a"].tau0 is not None
    assert fit.tau0_for("b") == fit.tau0
    assert fit.tau0_for("never-seen") == fit.tau0


def test_per_cell_infeasibility_does_not_hide_a_feasible_cell():
    cell_a = rows(range(60), cell="a")
    cell_a = [Tau0Row(r.tier0_llr, r.label, r.cell, True) for r in cell_a[:12]] + cell_a[12:]
    cell_b = rows(range(60), cell="b")
    fit = fit_tau0(
        cell_a + cell_b,
        target_trigger_rate=0.15,
        min_benign_windows=50,
        bootstrap_samples=0,
    )
    assert fit.feasible is True
    assert fit.cells["a"].feasible is False
    assert fit.cells["a"].tau0 is None
    assert fit.cells["b"].feasible is True
    assert fit.cells["b"].tau0 is not None


def test_bootstrap_interval_bounds_the_rate_and_is_seeded():
    benign = rows(range(100))
    first = fit_tau0(
        benign, min_benign_windows=50, bootstrap_samples=50, bootstrap_seed=7
    )
    second = fit_tau0(
        benign, min_benign_windows=50, bootstrap_samples=50, bootstrap_seed=7
    )
    assert first.bootstrap_ci_low == second.bootstrap_ci_low
    assert first.bootstrap_ci_high == second.bootstrap_ci_high
    assert first.bootstrap_ci_low <= first.benign_trigger_rate <= first.bootstrap_ci_high
    assert first.bootstrap_ci_low <= first.bootstrap_ci_high
    unbootstrapped = fit_tau0(benign, min_benign_windows=50, bootstrap_samples=0)
    assert unbootstrapped.bootstrap_ci_low is None
    assert unbootstrapped.bootstrap_ci_high is None


def test_evaluate_on_held_out_rows():
    held_out = rows(range(20)) + rows([10, -10], label=1)
    evaluation = evaluate_tau0(held_out, 15.0, target_trigger_rate=0.15)
    assert evaluation.n_benign == 20
    assert evaluation.benign_trigger_rate == pytest.approx(4 / 20)
    assert evaluation.spoof_tier0_recall == pytest.approx(0.0)
    assert evaluation.spoof_tier0_miss_rate == pytest.approx(1.0)
    assert evaluation.passes_target is False


def test_evaluate_mapping_requires_a_threshold_for_every_cell():
    held_out = rows(range(10), cell="pstn") + rows(range(10), cell="g711")
    with pytest.raises(ValueError) as excinfo:
        evaluate_tau0(held_out, {"pstn": 5.0})
    assert "g711" in str(excinfo.value)
    evaluation = evaluate_tau0(
        held_out, {"pstn": 5.0}, pooled_tau0=5.0, target_trigger_rate=0.5
    )
    assert evaluation.passes_target is True


def test_evaluate_benign_only_export_is_usable():
    evaluation = evaluate_tau0(rows(range(10)), 5.0)
    assert evaluation.spoof_tier0_recall is None
    assert evaluation.spoof_tier0_miss_rate is None
    assert evaluation.n_spoof == 0


def _record(window_index, tier0_llr, reasons):
    decision = CascadeDecision(
        window_index=window_index,
        triggered=bool(reasons),
        reasons=frozenset(reasons),
        tier0_llr=tier0_llr,
        changepoint="changepoint" in reasons,
        requested_action="requested_action" in reasons,
        audit_draw=0.5,
        audit_triggered="random_audit" in reasons,
    )
    return ShadowWindowRecord(
        window_index=window_index,
        start_sec=0.0,
        end_sec=2.0,
        decision=decision,
        tier0_llr=tier0_llr,
        changepoint_latched="changepoint" in reasons,
        requested_action_latched="requested_action" in reasons,
        factorial_action=None,
        factorial_hazard=None,
        sdtg_stage=None,
        cscf_risk_score=None,
        cscf_tier=None,
    )


def test_rows_from_shadow_records_derive_flags():
    records = [
        _record(1, 1.5, {"changepoint"}),
        _record(0, -0.5, {"first_window"}),
        _record(2, 2.5, set()),
        _record(3, 0.0, {"random_audit"}),
    ]
    converted = rows_from_shadow_records(
        records, [0, 0, 1, 0], cell=["pstn", "pstn", "pstn", "pstn"]
    )
    assert [r.other_triggered for r in converted] == [True, False, False, True]
    assert [r.is_first_window for r in converted] == [False, True, False, False]
    assert [r.tier0_llr for r in converted] == [1.5, -0.5, 2.5, 0.0]
    assert [r.label for r in converted] == [0, 0, 1, 0]
    assert all(r.cell == "pstn" for r in converted)


def test_rows_from_shadow_records_length_mismatch_raises():
    with pytest.raises(ValueError):
        rows_from_shadow_records([_record(0, 0.0, set())], [0, 1])
    with pytest.raises(ValueError):
        rows_from_shadow_records(
            [_record(0, 0.0, set()), _record(1, 0.0, set())],
            [0, 0],
            cell=["a"],
        )


def test_script_refuses_to_run_without_input():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "fit_tau0.py")],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert result.returncode != 0
    assert "--input" in result.stderr


def test_script_fits_a_labelled_export(tmp_path):
    export = tmp_path / "shadow.jsonl"
    lines = [
        {"tier0_llr": float(v), "label": 0, "cell": "pstn"}
        for v in range(60)
    ] + [{"tier0_llr": 70.0, "label": 1, "cell": "pstn"}]
    export.write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "fit_tau0.py"),
            "--input",
            str(export),
            "--bootstrap-samples",
            "20",
            "--bootstrap-seed",
            "3",
        ],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report["feasible"] is True
    assert report["tau0"] is not None
    assert report["adopted"] is False
    assert report["n_benign"] == 60


def test_script_reports_infeasible_with_exit_two(tmp_path):
    export = tmp_path / "shadow.jsonl"
    lines = [
        {
            "tier0_llr": float(v),
            "label": 0,
            "cell": "pstn",
            "other_triggered": v < 20,
        }
        for v in range(60)
    ]
    export.write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "fit_tau0.py"),
            "--input",
            str(export),
            "--bootstrap-samples",
            "0",
        ],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert result.returncode == 2, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report["feasible"] is False
    assert report["tau0"] is None
