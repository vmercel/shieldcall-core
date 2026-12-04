"""Adopting a fitted calibration in the shadow observer (ADR-025).

Tests use synthetic scores with known ground truth,
following the shadow-wiring and calibration test
patterns. No licensed ASVspoof data is touched, no
model is downloaded, and no live call is scored. No
fitted map in these tests is a real calibration: the
maps are explicit small numbers chosen so the expected
LLR is arithmetic, not a fitted claim.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from shieldcall import PipelineConfig, ShieldCallPipeline
from shieldcall.acoustic.cascade import Tier1Result
from shieldcall.eval.shadow_gate import gate_rows_from_shadow_records
from shieldcall.eval.tier1_calibration import (
    fit_tier1_calibration,
    load_tier1_calibrator,
    tier1_calibrator_from_dict,
)
from shieldcall.eval.windowed_tier1 import WindowScoreRow, rows_from_shadow_records
from shieldcall.fusion.calibration import PerCellCalibrator
from shieldcall.runtime.shadow import (
    DEFAULT_CELL,
    TIER1_CALIBRATION_NONE,
    TIER1_CALIBRATION_SCORER,
    TIER1_CALIBRATION_SHADOW,
    ShadowConfig,
    ShadowObserver,
    ShadowWindowRecord,
)
from shieldcall.acoustic.cascade import CascadeDecision


def _explicit_calibrator():
    """Maps chosen for arithmetic, not fitted: pstn 2x - 1,
    clean 1x + 0.5, pooled 0x + 1."""
    return PerCellCalibrator.from_dict(
        {
            "min_class_count": 20,
            "pooled": [0.0, 1.0],
            "maps": {
                "pstn": [2.0, -1.0],
                "clean": [1.0, 0.5],
            },
            "fallback_cells": [],
        }
    )


class _FakeScorer:
    """Tier 1 stand-in returning a fixed uncalibrated score."""

    def __init__(self, score=0.75):
        self.score = score
        self.calls = 0

    def score_window(self, samples, sample_rate):
        self.calls += 1
        return Tier1Result(
            score=self.score,
            llr=None,
            calibrated=False,
            window_sec=float(len(samples) / sample_rate),
            model_sha256="fake-sha",
            backbone="fake",
            layers=(1, 2, 3, 4),
        )


class _CalibratedScorer(_FakeScorer):
    """Tier 1 stand-in returning a scorer-calibrated LLR."""

    def score_window(self, samples, sample_rate):
        self.calls += 1
        return Tier1Result(
            score=self.score,
            llr=9.0,
            calibrated=True,
            window_sec=float(len(samples) / sample_rate),
            model_sha256="fake-sha",
            backbone="fake",
            layers=(1, 2, 3, 4),
        )


class _RecordingCalibrator:
    """Calibrator wrapper counting every llr call."""

    def __init__(self, calibrator):
        self._calibrator = calibrator
        self.seen = []

    def llr(self, cell, score):
        self.seen.append((cell, score))
        return self._calibrator.llr(cell, score)


class _FailingCalibrator:
    def llr(self, cell, score):
        raise RuntimeError("maps file is corrupt")


class _InfiniteCalibrator:
    def llr(self, cell, score):
        return float("inf")


def _feed_window(observer, cell=None, n_hops=10, hop_samples=80, t0=0.0):
    """Feed one 0.1 s window of speech hops; return the record."""
    record = None
    for i in range(n_hops):
        hop = np.full(hop_samples, 0.1, dtype=np.float32)
        record = observer.observe_frame(
            hop, True, t0 + i * 0.01, 1.0, False, None, cell=cell
        )
    return record


def _observer(calibrator=None, **config_kwargs):
    config = ShadowConfig(window_sec=0.1, sample_rate=8000, seed=7, **config_kwargs)
    return ShadowObserver(config, tier1_scorer=_FakeScorer(), tier1_calibrator=calibrator)


# ------------------------------------------------------------- loader


def test_loader_accepts_direct_calibrator_format(tmp_path):
    path = tmp_path / "maps.json"
    path.write_text(json.dumps(_explicit_calibrator().to_dict()), encoding="utf-8")
    loaded = load_tier1_calibrator(path)
    assert loaded.llr("pstn", 0.75) == pytest.approx(0.5)
    assert loaded.llr("unknown", 0.75) == pytest.approx(1.0)


def test_loader_accepts_tier1_calibration_report_format(tmp_path):
    rows = []
    for cell in ("cell-a", "cell-b"):
        for label, mean in ((0, -1.0), (1, 1.0)):
            for call in range(2):
                for window_index in range(3):
                    rows.append(
                        WindowScoreRow(
                            call_id=f"{cell}-{label}-{call}",
                            window_index=window_index,
                            label=label,
                            score=float(mean),
                            cell=cell,
                            model_sha256="model-sha",
                        )
                    )
    fit = fit_tier1_calibration(rows, min_class_count=20)
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(fit.to_dict()), encoding="utf-8")
    loaded = load_tier1_calibrator(path)
    assert loaded.llr("cell-a", 0.5) == pytest.approx(fit.llr("cell-a", 0.5))


def test_loader_accepts_dict_with_calibrator_key():
    calibrator = tier1_calibrator_from_dict(
        {"calibrator": _explicit_calibrator().to_dict()}
    )
    assert calibrator.llr("clean", 0.75) == pytest.approx(1.25)


def test_loader_refuses_missing_malformed_and_tampered(tmp_path):
    with pytest.raises(ValueError, match="cannot read"):
        load_tier1_calibrator(tmp_path / "missing.json")
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_tier1_calibrator(bad_json)
    tampered = _explicit_calibrator().to_dict()
    tampered["maps"]["pstn"] = [5.0, 5.0]
    tampered["fallback_cells"] = ["pstn"]
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="refused"):
        load_tier1_calibrator(tampered_path)
    with pytest.raises(ValueError):
        tier1_calibrator_from_dict(["not", "a", "mapping"])


# ------------------------------------------------------------- observer


def test_observer_applies_fitted_calibration_per_window_cell():
    observer = _observer(calibrator=_explicit_calibrator())
    try:
        _feed_window(observer, cell="pstn", t0=0.0)
        _feed_window(observer, cell="clean", t0=0.2)
        _feed_window(observer, cell=None, t0=0.4)
        assert observer.drain_shadow()
        windows = observer.windows
        assert [w.cell for w in windows] == ["pstn", "clean", DEFAULT_CELL]
        assert windows[0].tier1_llr == pytest.approx(0.5)
        assert windows[1].tier1_llr == pytest.approx(1.25)
        assert windows[2].tier1_llr == pytest.approx(1.0)
        for window in windows:
            assert window.tier1_calibrated is True
            assert window.tier1_calibration_source == TIER1_CALIBRATION_SHADOW
            assert window.tier1_calibration_error is None
            assert window.tier1_score == pytest.approx(0.75)
    finally:
        observer.close()


def test_observer_default_cell_is_used_without_per_window_cell():
    observer = _observer(
        calibrator=_explicit_calibrator(), default_cell="pstn"
    )
    try:
        _feed_window(observer, cell=None, t0=0.0)
        assert observer.drain_shadow()
        window = observer.windows[0]
        assert window.cell == "pstn"
        assert window.tier1_llr == pytest.approx(0.5)
    finally:
        observer.close()


def test_set_tier1_calibrator_installs_after_construction():
    observer = _observer()
    observer.set_tier1_calibrator(_explicit_calibrator())
    try:
        _feed_window(observer, cell="clean", t0=0.0)
        assert observer.drain_shadow()
        window = observer.windows[0]
        assert window.tier1_calibrated is True
        assert window.tier1_llr == pytest.approx(1.25)
    finally:
        observer.close()


def test_scorer_calibrated_result_is_never_calibrated_twice():
    recording = _RecordingCalibrator(_explicit_calibrator())
    config = ShadowConfig(window_sec=0.1, sample_rate=8000, seed=7)
    observer = ShadowObserver(
        config,
        tier1_scorer=_CalibratedScorer(),
        tier1_calibrator=recording,
    )
    try:
        _feed_window(observer, cell="pstn", t0=0.0)
        assert observer.drain_shadow()
        window = observer.windows[0]
        assert window.tier1_llr == pytest.approx(9.0)
        assert window.tier1_calibrated is True
        assert window.tier1_calibration_source == TIER1_CALIBRATION_SCORER
        assert recording.seen == []
    finally:
        observer.close()


def test_no_calibrator_leaves_records_uncalibrated():
    observer = _observer()
    try:
        _feed_window(observer, cell="pstn", t0=0.0)
        assert observer.drain_shadow()
        window = observer.windows[0]
        assert window.cell == "pstn"
        assert window.tier1_llr is None
        assert window.tier1_calibrated is False
        assert window.tier1_calibration_source == TIER1_CALIBRATION_NONE
        assert window.tier1_calibration_error is None
    finally:
        observer.close()


def test_failing_calibrator_keeps_score_uncalibrated():
    observer = _observer(calibrator=_FailingCalibrator())
    try:
        _feed_window(observer, cell="pstn", t0=0.0)
        assert observer.drain_shadow()
        window = observer.windows[0]
        assert window.tier1_score == pytest.approx(0.75)
        assert window.tier1_llr is None
        assert window.tier1_calibrated is False
        assert window.tier1_calibration_source == TIER1_CALIBRATION_NONE
        assert window.tier1_calibration_error is not None
    finally:
        observer.close()


def test_non_finite_calibrator_llr_is_refused():
    observer = _observer(calibrator=_InfiniteCalibrator())
    try:
        _feed_window(observer, cell="pstn", t0=0.0)
        assert observer.drain_shadow()
        window = observer.windows[0]
        assert window.tier1_llr is None
        assert window.tier1_calibrated is False
        assert "non-finite" in (window.tier1_calibration_error or "")
    finally:
        observer.close()


def test_empty_cell_is_refused():
    with pytest.raises(ValueError):
        ShadowConfig(default_cell="  ")
    observer = _observer()
    try:
        with pytest.raises(ValueError):
            _feed_window(observer, cell=" ")
    finally:
        observer.close()


# ------------------------------------------------------------- pipeline


def test_pipeline_refuses_bad_calibration_path_at_construction(tmp_path):
    with pytest.raises(ValueError, match="missing.json"):
        ShieldCallPipeline(
            config=PipelineConfig(
                shadow_tier1_calibration_path=str(tmp_path / "missing.json")
            )
        )


def test_pipeline_wires_calibration_and_cell_to_shadow(tmp_path):
    path = tmp_path / "maps.json"
    path.write_text(json.dumps(_explicit_calibrator().to_dict()), encoding="utf-8")
    pipe = ShieldCallPipeline(
        config=PipelineConfig(
            shadow_tier1_calibration_path=str(path), shadow_cell="pstn"
        )
    )
    try:
        assert pipe.shadow is not None
        assert pipe.shadow._tier1_calibrator is not None
        assert pipe.shadow.config.default_cell == "pstn"
        assert pipe.shadow._tier1_calibrator.llr("pstn", 0.75) == pytest.approx(0.5)
    finally:
        pipe.close()
    pipe = ShieldCallPipeline(config=PipelineConfig())
    try:
        assert pipe.shadow is not None
        assert pipe.shadow._tier1_calibrator is None
        assert pipe.shadow.config.default_cell == DEFAULT_CELL
    finally:
        pipe.close()


# ------------------------------------------------------------- adapters


def _shadow_record(window_index, cell, score=1.5, llr=0.5):
    return ShadowWindowRecord(
        window_index=window_index,
        start_sec=float(window_index * 2),
        end_sec=float(window_index * 2 + 2),
        decision=CascadeDecision(
            window_index=window_index,
            triggered=True,
            reasons=frozenset({"first_window"}),
            tier0_llr=0.0,
            changepoint=False,
            requested_action=False,
            audit_draw=0.5,
            audit_triggered=False,
        ),
        tier0_llr=0.0,
        changepoint_latched=False,
        requested_action_latched=False,
        factorial_action=None,
        factorial_hazard=None,
        sdtg_stage=None,
        cscf_risk_score=None,
        cscf_tier=None,
        cell=cell,
        tier1_score=score,
        tier1_llr=llr,
        tier1_calibrated=True,
        tier1_model_sha256="sha",
    )


def test_adapters_read_record_cell_when_no_cells_supplied():
    records = [_shadow_record(0, "pstn"), _shadow_record(1, "clean")]
    rows, excluded = rows_from_shadow_records(records, [1, 0], call_id="call-1")
    assert excluded == {}
    assert [row.cell for row in rows] == ["pstn", "clean"]
    assert [row.llr for row in rows] == [0.5, 0.5]
    gate_rows, _ = gate_rows_from_shadow_records(
        records, [1, 0], [1000.0, 1001.0], call_id="call-1"
    )
    assert [row.cell for row in gate_rows] == ["pstn", "clean"]
    # An explicitly supplied cells argument still wins.
    rows, _ = rows_from_shadow_records(
        records, [1, 0], call_id="call-1", cells="clean"
    )
    assert [row.cell for row in rows] == ["clean", "clean"]
