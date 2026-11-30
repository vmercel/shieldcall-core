"""Windowed Tier 1 re-measurement (ADR-021, TDD v2.0 section 6.5).

Tests use synthetic scores and synthetic audio with known
ground truth, following the cascade, calibration, and tau0
test pattern. No licensed ASVspoof data is touched, no
model is downloaded, and no live call is scored. The real
Tier 1 scorer is exercised only through an injected
embedding function, plus a fail-closed check where torch
is absent.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from shieldcall.acoustic.cascade import (
    CascadeDecision,
    Phase8Tier1Scorer,
)
from shieldcall.eval.windowed_tier1 import (
    InsufficientWindowDataError,
    WindowScoreRow,
    measure_windowed,
    rows_from_shadow_records,
)
from shieldcall.runtime.shadow import ShadowWindowRecord

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "measure_windowed_tier1.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location(
        "measure_windowed_tier1", SCRIPT_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rows(specs, cell="unknown"):
    """specs: list of (call_id, label, score, llr)."""
    return [
        WindowScoreRow(
            call_id=call_id,
            window_index=i,
            label=label,
            score=score,
            llr=llr,
            cell=cell,
        )
        for i, (call_id, label, score, llr) in enumerate(specs)
    ]


def _separated_rows():
    return _rows(
        [
            ("a", 0, -3.0, None),
            ("a", 0, -4.0, None),
            ("b", 1, 3.0, None),
            ("b", 1, 4.0, None),
        ]
    )


# ---------------------------------------------------------------- evaluator


def test_perfect_separation_gives_zero_eer_uncalibrated():
    report = measure_windowed(_separated_rows(), n_boot=0)
    assert report["pooled"]["eer"] == pytest.approx(0.0)
    assert report["pooled"]["min_dcf"] == pytest.approx(0.0)
    assert report["calibrated"] is False
    assert report["calibration"] == "uncalibrated scores"
    assert report["pooled"]["act_dcf"] is None
    assert report["pooled"]["cllr"] is None
    assert report["pooled"]["cllr_min"] is None
    assert report["n_windows"] == 4
    assert report["n_calls"] == 2


def test_chance_scores_give_half_eer():
    # Identical overlapping score sets for both classes:
    # no threshold separates them, so EER is 0.5.
    rows = _rows(
        [
            ("a", 0, 0.0, None),
            ("a", 0, 2.0, None),
            ("b", 1, 0.0, None),
            ("b", 1, 2.0, None),
        ]
    )
    report = measure_windowed(rows, n_boot=0)
    assert report["pooled"]["eer"] == pytest.approx(0.5)


def test_calibrated_rows_report_actdcf_and_cllr():
    rows = _rows(
        [
            ("a", 0, -3.0, -3.0),
            ("a", 0, -4.0, -4.0),
            ("b", 1, 3.0, 3.0),
            ("b", 1, 4.0, 4.0),
        ]
    )
    report = measure_windowed(rows, n_boot=0)
    assert report["calibrated"] is True
    assert report["pooled"]["act_dcf"] is not None
    assert report["pooled"]["cllr"] is not None
    assert report["pooled"]["cllr_min"] is not None
    assert report["pooled"]["cllr_min"] <= report["pooled"]["cllr"]
    assert report["pooled"]["eer"] == pytest.approx(0.0)


def test_mixed_calibrated_rows_are_refused():
    rows = _rows(
        [
            ("a", 0, -3.0, -3.0),
            ("a", 0, -4.0, None),
            ("b", 1, 3.0, 3.0),
            ("b", 1, 4.0, 4.0),
        ]
    )
    with pytest.raises(ValueError, match="mixed calibrated"):
        measure_windowed(rows)


def test_empty_and_single_class_inputs_are_refused():
    with pytest.raises(InsufficientWindowDataError, match="no window rows"):
        measure_windowed([])
    rows = _rows([("a", 0, -3.0, None), ("a", 0, -4.0, None)])
    with pytest.raises(InsufficientWindowDataError, match="single-class"):
        measure_windowed(rows)


def test_single_class_cell_carries_none_metrics():
    rows = _rows(
        [
            ("a", 0, -3.0, None),
            ("b", 1, 3.0, None),
            ("b", 1, 4.0, None),
        ],
        cell="pstn",
    )
    rows[0] = WindowScoreRow(
        call_id="a", window_index=0, label=0, score=-3.0, cell="g722"
    )
    report = measure_windowed(rows, n_boot=0)
    assert report["cells"]["g722"]["eer"] is None
    assert report["pooled"]["eer"] == pytest.approx(0.0)
    assert report["actdcf_spread"] is None


def test_mixed_model_provenance_is_refused():
    rows = _separated_rows()
    rows[0] = WindowScoreRow(
        call_id="a", window_index=0, label=0, score=-3.0, model_sha256="aaa"
    )
    rows[2] = WindowScoreRow(
        call_id="b", window_index=2, label=1, score=3.0, model_sha256="bbb"
    )
    with pytest.raises(ValueError, match="different model files"):
        measure_windowed(rows)


def test_call_weighted_view_differs_from_window_weighted():
    # One bona fide call contributes 10 windows, 2 of them
    # high-scoring; one spoof call contributes 2 mid windows.
    # Window-weighted, the 2 high bona fide windows cost
    # EER; call-weighted, the bona fide call mean stays low.
    specs = []
    for i in range(8):
        specs.append(("a", 0, -3.0, None))
    specs += [("a", 0, 3.0, None), ("a", 0, 3.0, None)]
    specs += [("b", 1, 1.0, None), ("b", 1, 1.0, None)]
    report = measure_windowed(_rows(specs), n_boot=0)
    assert report["pooled"]["eer"] == pytest.approx(0.1)
    assert report["call_weighted"]["eer"] == pytest.approx(0.0)
    assert report["call_weighted"]["n_calls"] == 2


def test_row_round_trip():
    row = WindowScoreRow(
        call_id="call-1",
        window_index=2,
        label=1,
        score=1.25,
        llr=1.1,
        cell="pstn",
        clip_score=0.9,
        model_sha256="deadbeef",
    )
    assert WindowScoreRow.from_dict(row.to_dict()) == row


def test_row_validation():
    with pytest.raises(ValueError):
        WindowScoreRow(call_id="a", window_index=0, label=2, score=0.0)
    with pytest.raises(ValueError):
        WindowScoreRow(call_id="a", window_index=0, label=0, score=float("nan"))
    with pytest.raises(ValueError):
        WindowScoreRow(call_id="", window_index=0, label=0, score=0.0)


# ------------------------------------------------------- clip comparison


def test_clip_comparison_pairs_by_call():
    rows = _rows(
        [
            ("a", 0, -3.0, None),
            ("a", 0, -4.0, None),
            ("b", 1, 3.0, None),
            ("b", 1, 4.0, None),
        ]
    )
    rows = [
        WindowScoreRow(
            call_id=r.call_id,
            window_index=r.window_index,
            label=r.label,
            score=r.score,
            clip_score=-2.0 if r.label == 0 else 2.0,
        )
        for r in rows
    ]
    report = measure_windowed(rows, n_boot=0)
    comparison = report["clip_comparison"]
    assert comparison["n_calls_windowed"] == 2
    assert comparison["n_calls_compared"] == 2
    assert comparison["metrics"]["eer"] == pytest.approx(0.0)
    assert comparison["metrics"]["calibrated"] is False


def test_clip_comparison_reports_subset_counts():
    rows = _rows(
        [
            ("a", 0, -3.0, None),
            ("b", 1, 3.0, None),
            ("c", 0, -2.0, None),
        ]
    )
    rows[0] = WindowScoreRow(
        call_id="a", window_index=0, label=0, score=-3.0, clip_score=-2.0
    )
    rows[1] = WindowScoreRow(
        call_id="b", window_index=1, label=1, score=3.0, clip_score=2.0
    )
    report = measure_windowed(rows, n_boot=0)
    comparison = report["clip_comparison"]
    assert comparison["n_calls_windowed"] == 3
    assert comparison["n_calls_compared"] == 2


def test_inconsistent_clip_values_are_refused():
    rows = _rows(
        [
            ("a", 0, -3.0, None),
            ("a", 0, -4.0, None),
            ("b", 1, 3.0, None),
            ("b", 1, 4.0, None),
        ]
    )
    rows[0] = WindowScoreRow(
        call_id="a", window_index=0, label=0, score=-3.0, clip_score=-2.0
    )
    rows[1] = WindowScoreRow(
        call_id="a", window_index=1, label=0, score=-4.0, clip_score=-1.0
    )
    with pytest.raises(ValueError, match="inconsistent clip values"):
        measure_windowed(rows)


# ------------------------------------------------------- shadow adapter


def _shadow_record(window_index, score=None, llr=None, calibrated=False, reason=None, dropped=False):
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
        tier1_score=score,
        tier1_llr=llr,
        tier1_calibrated=calibrated,
        tier1_model_sha256="sha" if score is not None else None,
        tier1_unavailable_reason=reason,
        tier1_dropped=dropped,
    )


def test_shadow_records_adapt_with_exclusion_reasons():
    records = [
        _shadow_record(0, score=1.5),
        _shadow_record(1, score=-1.0),
        _shadow_record(2, reason="no scorer configured"),
        _shadow_record(3),
        _shadow_record(4, reason="queue full; window dropped", dropped=True),
    ]
    rows, excluded = rows_from_shadow_records(
        records, [1, 0, 1, 0, 1], call_id="call-9"
    )
    assert len(rows) == 2
    assert rows[0].call_id == "call-9"
    assert rows[0].label == 1
    assert excluded["no scorer configured"] == 1
    assert excluded["pending"] == 1
    assert excluded["queue full; window dropped"] == 1


def test_shadow_record_length_mismatch_raises():
    with pytest.raises(ValueError, match="labels must align"):
        rows_from_shadow_records([_shadow_record(0, score=1.0)], [1, 0], call_id="c")


def test_shadow_calibrated_record_carries_llr():
    records = [_shadow_record(0, score=1.5, llr=1.2, calibrated=True)]
    rows, _ = rows_from_shadow_records(records, [1], call_id="c")
    assert rows[0].llr == pytest.approx(1.2)
    records = [_shadow_record(0, score=1.5, llr=1.2, calibrated=False)]
    rows, _ = rows_from_shadow_records(records, [1], call_id="c")
    assert rows[0].llr is None


# ------------------------------------------------------------------- script


def _gated_clip(path: Path, seconds: float, amplitude: float) -> None:
    sr = 8000
    n = int(seconds * sr)
    t = np.arange(n, dtype=np.float32) / sr
    env = ((np.arange(n) % sr) < int(0.6 * sr)).astype(np.float32)
    audio = (amplitude * np.sin(2 * np.pi * 440 * t) * env).astype(np.float32)
    wavfile.write(str(path), sr, (audio * 32767).astype(np.int16))


class _StubResult:
    def __init__(self, score, sha="stub-sha"):
        self.score = score
        self.llr = None
        self.calibrated = False
        self.model_sha256 = sha


class _StubScorer:
    def score_window(self, samples, sample_rate):
        return _StubResult(float(20.0 * np.mean(np.abs(samples)) - 3.0))


def _write_manifest(tmp_path: Path, entries) -> Path:
    manifest = tmp_path / "manifest.jsonl"
    with open(manifest, "w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry) + "\n")
    return manifest


def test_script_scores_synthetic_clips_end_to_end(tmp_path):
    module = _load_script_module()
    bona = tmp_path / "bona.wav"
    spoof = tmp_path / "spoof.wav"
    _gated_clip(bona, 12.0, 0.2)
    _gated_clip(spoof, 12.0, 0.6)
    manifest = _write_manifest(
        tmp_path,
        [
            {"path": str(bona), "label": 0, "cell": "pstn"},
            {"path": str(spoof), "label": 1, "cell": "pstn"},
        ],
    )
    entries = module.load_manifest(manifest)
    rows, stats = module.score_manifest(entries, scorer_factory=lambda: _StubScorer())
    assert len(rows) == 6
    assert stats["n_clips_scored"] == 2
    assert stats["zero_window_calls"] == []
    assert stats["dropped_partial_samples"] > 0
    assert stats["model_sha256"] == "stub-sha"
    bona_scores = [r.score for r in rows if r.label == 0]
    spoof_scores = [r.score for r in rows if r.label == 1]
    assert max(bona_scores) < min(spoof_scores)
    report = measure_windowed(rows, n_boot=0)
    assert report["pooled"]["eer"] == pytest.approx(0.0)


def test_script_counts_zero_window_calls(tmp_path):
    module = _load_script_module()
    short = tmp_path / "short.wav"
    long = tmp_path / "long.wav"
    _gated_clip(short, 1.5, 0.4)
    _gated_clip(long, 12.0, 0.4)
    manifest = _write_manifest(
        tmp_path,
        [
            {"path": str(short), "label": 0},
            {"path": str(long), "label": 1},
        ],
    )
    entries = module.load_manifest(manifest)
    rows, stats = module.score_manifest(entries, scorer_factory=lambda: _StubScorer())
    assert stats["zero_window_calls"] == [str(short)]
    assert all(r.call_id == str(long) for r in rows)
    assert len(rows) == 3


def _write_fake_model(path, kind="lr"):
    payload = {
        "m_kind": np.array(kind),
        "m_layers": np.array([1, 2, 3, 4]),
        "m_mu": np.zeros(6144, dtype=np.float32),
        "m_sd": np.ones(6144, dtype=np.float32),
        "m_w": np.full(6144, 0.001, dtype=np.float32),
        "m_b": np.array(0.5, dtype=np.float32),
        "meta": np.array(json.dumps({"backbone": "w2v2-base"})),
    }
    np.savez(path, **payload)
    return path


def _row_embed(value):
    def embed(samples16k):
        rows = np.empty((5, 1536), dtype=np.float64)
        for i in range(5):
            rows[i, :] = float(i) * value
        return rows

    return embed


def test_real_scorer_path_with_injected_embedding(tmp_path):
    module = _load_script_module()
    model = _write_fake_model(tmp_path / "model8.npz")
    clip = tmp_path / "clip.wav"
    _gated_clip(clip, 12.0, 0.4)
    manifest = _write_manifest(tmp_path, [{"path": str(clip), "label": 0}])
    entries = module.load_manifest(manifest)
    scorer = Phase8Tier1Scorer(str(model), embed_fn=_row_embed(1.0))
    rows, stats = module.score_manifest(entries, scorer_factory=lambda: scorer)
    assert len(rows) == 3
    assert stats["model_sha256"] == scorer.model_sha256
    assert all(np.isfinite(r.score) for r in rows)


def test_script_cli_succeeds_with_fake_scorer(tmp_path, capsys, monkeypatch):
    module = _load_script_module()
    bona = tmp_path / "bona.wav"
    spoof = tmp_path / "spoof.wav"
    _gated_clip(bona, 12.0, 0.2)
    _gated_clip(spoof, 12.0, 0.6)
    manifest = _write_manifest(
        tmp_path,
        [
            {"path": str(bona), "label": 0},
            {"path": str(spoof), "label": 1},
        ],
    )
    rows_out = tmp_path / "rows.jsonl"

    class _FakeScorer:
        def __init__(self, model_path):
            self.model_path = model_path

        def score_window(self, samples, sample_rate):
            return _StubResult(float(20.0 * np.mean(np.abs(samples)) - 3.0))

    monkeypatch.setattr(module, "Phase8Tier1Scorer", _FakeScorer)
    code = module.main(
        [
            "--input",
            str(manifest),
            "--model",
            str(tmp_path / "model8.npz"),
            "--rows-out",
            str(rows_out),
            "--bootstrap-samples",
            "0",
        ]
    )
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["measurement"]["pooled"]["eer"] == pytest.approx(0.0)
    assert out["manifest"]["n_clips"] == 2
    assert out["framing"]["vad"].startswith("StreamingVAD")
    written = [json.loads(line) for line in rows_out.read_text().splitlines()]
    assert len(written) == 6
    assert WindowScoreRow.from_dict(written[0]).label in (0, 1)


def test_script_cli_fails_closed_without_torch(tmp_path, capsys):
    module = _load_script_module()
    clip = tmp_path / "clip.wav"
    _gated_clip(clip, 12.0, 0.4)
    manifest = _write_manifest(tmp_path, [{"path": str(clip), "label": 0}])
    rows_out = tmp_path / "rows.jsonl"
    code = module.main(
        [
            "--input",
            str(manifest),
            "--model",
            str(ROOT / "phases" / "phase8" / "model8.npz"),
            "--rows-out",
            str(rows_out),
        ]
    )
    assert code == 1
    out = json.loads(capsys.readouterr().out)
    assert out["error"] == "tier1_unavailable"
    assert not rows_out.exists()


def test_script_cli_rejects_malformed_manifest(tmp_path, capsys):
    module = _load_script_module()
    manifest = tmp_path / "bad.jsonl"
    manifest.write_text('{"path": "x.wav", "label": 7}\n', encoding="utf-8")
    rows_out = tmp_path / "rows.jsonl"
    code = module.main(
        [
            "--input",
            str(manifest),
            "--model",
            str(ROOT / "phases" / "phase8" / "model8.npz"),
            "--rows-out",
            str(rows_out),
        ]
    )
    assert code == 1
    out = json.loads(capsys.readouterr().out)
    assert out["error"] == "invalid_input"
    assert not rows_out.exists()


def test_script_cli_reports_insufficient_data(tmp_path, capsys, monkeypatch):
    module = _load_script_module()
    clip = tmp_path / "bona.wav"
    _gated_clip(clip, 12.0, 0.2)
    manifest = _write_manifest(tmp_path, [{"path": str(clip), "label": 0}])

    class _FakeScorer:
        def __init__(self, model_path):
            self.model_path = model_path

        def score_window(self, samples, sample_rate):
            return _StubResult(0.0)

    monkeypatch.setattr(module, "Phase8Tier1Scorer", _FakeScorer)
    code = module.main(
        [
            "--input",
            str(manifest),
            "--model",
            str(tmp_path / "model8.npz"),
            "--bootstrap-samples",
            "0",
        ]
    )
    assert code == 1
    out = json.loads(capsys.readouterr().out)
    assert out["error"] == "insufficient_window_data"
    assert out["n_windows"] == 3
    assert out["n_calls"] == 1
