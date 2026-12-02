"""Per-cell Tier 1 calibration on held-out window scores (ADR-023).

Tests use synthetic scores with known ground truth, following
the calibration, tau0, and windowed Tier 1 test pattern. No
licensed ASVspoof data is touched, no model is downloaded,
and no live call is scored.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from shieldcall.eval.tier1_calibration import (
    CellCalibration,
    InsufficientCalibrationDataError,
    Tier1Calibration,
    apply_calibration,
    evaluate_tier1_calibration,
    fit_tier1_calibration,
)
from shieldcall.eval.windowed_tier1 import WindowScoreRow
from shieldcall.fusion.calibration import PerCellCalibrator

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "fit_windowed_calibration.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location(
        "fit_windowed_calibration", SCRIPT_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _shifted_rows(prefix, seed, cell, shift, n_calls_per_class=10, windows_per_call=6):
    """Scores from N(-1.25, 1) bona fide / N(+1.25, 1) spoof, shifted by ``shift``.

    The true LLR of a draw ``x`` is ``2.5 * (x - shift)``: the
    fitted map for the cell should recover a slope near 2.5
    and an intercept near ``-2.5 * shift``. The shifts are
    moderate (+1 / -1 across the two cells), the size at
    which a pooled map stays informative: with far larger
    shifts the pooled fit collapses and its actDCF
    saturates at the ceiling in every cell, leaving no
    spread for the criterion to narrow.
    """
    rng = np.random.RandomState(seed)
    rows = []
    for label, mean in ((0, -1.25), (1, 1.25)):
        for call in range(n_calls_per_class):
            call_id = f"{prefix}-{cell}-{label}-{call}"
            for window_index in range(windows_per_call):
                rows.append(
                    WindowScoreRow(
                        call_id=call_id,
                        window_index=window_index,
                        label=label,
                        score=float(rng.normal(mean + shift, 1.0)),
                        cell=cell,
                        model_sha256="model-sha",
                    )
                )
    return rows


def _fit_and_eval_rows():
    fit = _shifted_rows("fit", 0, "cell-a", 1.0) + _shifted_rows(
        "fit", 2, "cell-b", -1.0
    )
    evaluation = _shifted_rows("eval", 1, "cell-a", 1.0) + _shifted_rows(
        "eval", 3, "cell-b", -1.0
    )
    return fit, evaluation


def test_fit_recovers_cell_shifts_and_pooled_fallback():
    fit_rows, _ = _fit_and_eval_rows()
    # A low-support cell earns no map of its own.
    fit_rows = fit_rows + _shifted_rows(
        "fit", 4, "rare", 1.5, n_calls_per_class=1, windows_per_call=5
    )
    fit = fit_tier1_calibration(fit_rows)
    assert fit.maps["cell-a"][0] == pytest.approx(2.5, abs=0.5)
    assert fit.maps["cell-a"][1] == pytest.approx(-2.5, abs=0.8)
    assert fit.maps["cell-b"][0] == pytest.approx(2.5, abs=0.5)
    assert fit.maps["cell-b"][1] == pytest.approx(2.5, abs=0.8)
    assert "rare" in fit.fallback_cells
    assert fit.maps["rare"] == fit.pooled
    assert fit.cells["rare"].fallback is True
    assert fit.cells["cell-a"].fallback is False
    # The fitted maps minimise Cllr in-sample, so the fitted
    # pooled Cllr cannot exceed the uninformative value 1.0.
    assert 0.0 <= fit.fit_cllr <= 1.0 + 1e-9
    assert fit.n_windows == len(fit_rows)
    assert fit.model_sha256 == "model-sha"


def test_fit_refuses_empty_and_single_class():
    with pytest.raises(InsufficientCalibrationDataError):
        fit_tier1_calibration([])
    single = _shifted_rows("fit", 0, "cell-a", 0.0)
    single = [row for row in single if row.label == 0]
    with pytest.raises(InsufficientCalibrationDataError, match="single-class"):
        fit_tier1_calibration(single)


def test_fit_refuses_precalibrated_duplicate_and_mixed_model_rows():
    fit_rows, _ = _fit_and_eval_rows()
    precalibrated = [
        WindowScoreRow(
            call_id="x",
            window_index=0,
            label=0,
            score=-1.0,
            llr=-2.0,
            cell="cell-a",
        )
    ]
    with pytest.raises(ValueError, match="already carry a fitted LLR"):
        fit_tier1_calibration(fit_rows + precalibrated)
    duplicated = fit_rows + [fit_rows[0]]
    with pytest.raises(ValueError, match="repeat window"):
        fit_tier1_calibration(duplicated)
    mixed = [
        WindowScoreRow(
            call_id="other-0",
            window_index=0,
            label=0,
            score=-1.0,
            cell="cell-a",
            model_sha256="other-sha",
        )
    ]
    with pytest.raises(ValueError, match="different model files"):
        fit_tier1_calibration(fit_rows + mixed)


def test_apply_calibration_preserves_fields_and_refuses_precalibrated():
    fit_rows, eval_rows = _fit_and_eval_rows()
    fit = fit_tier1_calibration(fit_rows)
    row = eval_rows[0]
    calibrated = apply_calibration([row], fit)
    assert calibrated[0].llr == pytest.approx(
        fit.maps[row.cell][0] * row.score + fit.maps[row.cell][1]
    )
    assert calibrated[0].call_id == row.call_id
    assert calibrated[0].label == row.label
    assert calibrated[0].cell == row.cell
    assert calibrated[0].model_sha256 == row.model_sha256
    assert row.llr is None
    with pytest.raises(ValueError, match="already carry a fitted LLR"):
        apply_calibration(calibrated, fit)


def test_evaluate_refuses_call_overlap_naming_the_call():
    fit_rows, eval_rows = _fit_and_eval_rows()
    overlapping = [eval_rows[0]] + fit_rows
    with pytest.raises(ValueError, match="share 1 calls"):
        evaluate_tier1_calibration(overlapping, eval_rows, n_boot=0)
    with pytest.raises(ValueError, match=eval_rows[0].call_id):
        evaluate_tier1_calibration(fit_rows + [eval_rows[0]], eval_rows, n_boot=0)


def test_evaluate_refuses_model_mismatch():
    fit_rows, eval_rows = _fit_and_eval_rows()
    mismatched = [
        WindowScoreRow(
            call_id=row.call_id,
            window_index=row.window_index,
            label=row.label,
            score=row.score,
            cell=row.cell,
            model_sha256="other-sha",
        )
        for row in eval_rows
    ]
    with pytest.raises(ValueError, match="different model files"):
        evaluate_tier1_calibration(fit_rows, mismatched, n_boot=0)


def test_evaluate_held_out_spread_narrows_and_criterion_met():
    fit_rows, eval_rows = _fit_and_eval_rows()
    evaluation = evaluate_tier1_calibration(fit_rows, eval_rows, n_boot=0)
    assert evaluation.call_disjoint is True
    assert evaluation.held_out_from_training is False
    assert evaluation.held_out["calibrated"] is True
    assert evaluation.uncalibrated["pooled"]["act_dcf"] is None
    assert evaluation.uncalibrated["pooled"]["cllr"] is None
    per_cell_spread = evaluation.held_out["actdcf_spread"]
    pooled_spread = evaluation.pooled_only["actdcf_spread"]
    assert per_cell_spread is not None and pooled_spread is not None
    assert per_cell_spread < pooled_spread
    assert evaluation.spread_reduction == pytest.approx(
        (pooled_spread - per_cell_spread) / pooled_spread
    )
    assert evaluation.spread_reduction >= 0.20
    assert evaluation.pooled_min_dcf_delta <= 1e-12
    assert evaluation.criterion_met is True
    assert (
        evaluation.held_out["pooled"]["cllr"]
        < evaluation.pooled_only["pooled"]["cllr"]
    )
    if evaluation.pooled_actdcf_gap_to_mindcf is not None:
        assert evaluation.pooled_actdcf_within_10pct_of_mindcf == (
            evaluation.pooled_actdcf_gap_to_mindcf <= 0.10
        )


def test_evaluate_criterion_none_with_one_cell():
    fit_rows = _shifted_rows("fit", 0, "only", 0.0)
    eval_rows = _shifted_rows("eval", 1, "only", 0.0)
    evaluation = evaluate_tier1_calibration(fit_rows, eval_rows, n_boot=0)
    assert evaluation.spread_reduction is None
    assert evaluation.criterion_met is None


def test_calibrator_serialisation_round_trip_and_tamper_rejection():
    fit_rows, _ = _fit_and_eval_rows()
    fit = fit_tier1_calibration(fit_rows)
    calibrator = fit.to_calibrator()
    restored = PerCellCalibrator.from_dict(calibrator.to_dict())
    for cell in ("cell-a", "cell-b", "unknown"):
        assert restored.llr(cell, 1.5) == pytest.approx(calibrator.llr(cell, 1.5))
    assert restored.fallback_cells == calibrator.fallback_cells
    assert restored.min_class_count == calibrator.min_class_count
    tampered = calibrator.to_dict()
    tampered["maps"]["cell-a"] = [0.0, 0.0]
    tampered["fallback_cells"] = ["cell-a"]
    with pytest.raises(ValueError, match="fallback cell"):
        PerCellCalibrator.from_dict(tampered)
    broken = calibrator.to_dict()
    broken["pooled"] = [float("inf"), 0.0]
    with pytest.raises(ValueError, match="finite"):
        PerCellCalibrator.from_dict(broken)


def test_tier1_calibration_serialisation_round_trip():
    fit_rows, _ = _fit_and_eval_rows()
    fit = fit_tier1_calibration(fit_rows)
    restored = Tier1Calibration.from_dict(fit.to_dict())
    assert restored.maps == fit.maps
    assert restored.pooled == fit.pooled
    assert restored.fallback_cells == fit.fallback_cells
    assert restored.cells == fit.cells
    assert restored.llr("cell-b", 2.0) == pytest.approx(fit.llr("cell-b", 2.0))
    assert CellCalibration.from_dict(fit.cells["cell-a"].to_dict()) == fit.cells["cell-a"]


def _write_rows(path, rows):
    path.write_text(
        "".join(json.dumps(row.to_dict()) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_script_end_to_end(tmp_path, capsys):
    module = _load_script_module()
    fit_rows, eval_rows = _fit_and_eval_rows()
    fit_path = tmp_path / "fit.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    _write_rows(fit_path, fit_rows)
    _write_rows(eval_path, eval_rows)
    report_path = tmp_path / "report.json"
    maps_path = tmp_path / "maps.json"
    code = module.main(
        [
            "--fit",
            str(fit_path),
            "--eval",
            str(eval_path),
            "--bootstrap-samples",
            "0",
            "--held-out-attested",
            "--output",
            str(report_path),
            "--calibration-out",
            str(maps_path),
        ]
    )
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["criterion_met"] is True
    assert report["adopted"] is False
    assert report["held_out_from_training"] is True
    assert report["call_disjoint"] is True
    assert json.loads(report_path.read_text()) == report
    saved = Tier1Calibration.from_dict(json.loads(maps_path.read_text()))
    assert saved.maps["cell-b"][1] == pytest.approx(2.5, abs=0.8)


def test_script_overlap_writes_no_files(tmp_path, capsys):
    module = _load_script_module()
    fit_rows, eval_rows = _fit_and_eval_rows()
    fit_path = tmp_path / "fit.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    _write_rows(fit_path, fit_rows + [eval_rows[0]])
    _write_rows(eval_path, eval_rows)
    report_path = tmp_path / "report.json"
    maps_path = tmp_path / "maps.json"
    code = module.main(
        [
            "--fit",
            str(fit_path),
            "--eval",
            str(eval_path),
            "--bootstrap-samples",
            "0",
            "--output",
            str(report_path),
            "--calibration-out",
            str(maps_path),
        ]
    )
    assert code == 1
    out = json.loads(capsys.readouterr().out)
    assert out["error"] == "invalid_input"
    assert not report_path.exists()
    assert not maps_path.exists()


def test_script_rejects_malformed_rows(tmp_path, capsys):
    module = _load_script_module()
    fit_path = tmp_path / "fit.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    fit_path.write_text('{"call_id": "x", "label": 7}\n', encoding="utf-8")
    _write_rows(eval_path, _shifted_rows("eval", 1, "cell-a", 0.0))
    code = module.main(
        ["--fit", str(fit_path), "--eval", str(eval_path), "--bootstrap-samples", "0"]
    )
    assert code == 1
    out = json.loads(capsys.readouterr().out)
    assert out["error"] == "invalid_input"
