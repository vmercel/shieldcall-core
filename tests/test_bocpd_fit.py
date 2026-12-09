"""BOCPD hyperparameter fitting on labelled splice sets (ADR-030).

Ground truth is synthetic data with known change points,
so every expected value below is derived, not asserted
from the code under test. Nothing here touches licensed
ASVspoof data, and no model is downloaded: the fitting
procedure scores synthetic joint streams through the
existing detector and evaluator, and no fitted value is
adopted, because no labelled splice set exists yet.
"""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from shieldcall.acoustic.bocpd import BocpdConfig
from shieldcall.eval.bocpd import (
    DEFAULT_FIT_CHANGE_WINDOWS,
    DEFAULT_FIT_HAZARDS,
    DEFAULT_FIT_PRIOR_STRENGTHS,
    BocpdSequence,
    InsufficientBocpdDataError,
    config_to_dict,
    evaluate_bocpd_fit,
    fit_bocpd,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "fit_bocpd.py"

SMALL_GRID = {
    "hazards": (0.01, 0.05),
    "change_windows": (1, 2),
    "prior_strengths": (1.0,),
}


def _unchanged_observations(n=16):
    return tuple(
        (-1.0 + 0.05 * math.sin(i), 0.95 + 0.01 * math.cos(i)) for i in range(n)
    )


def _spliced_observations(n=16, cut=8):
    observations = []
    for i in range(n):
        if i < cut:
            observations.append((-1.0 + 0.05 * math.sin(i), 0.95 + 0.01 * math.cos(i)))
        else:
            observations.append((1.5 + 0.05 * math.sin(i), 0.2 + 0.01 * math.cos(i)))
    return tuple(observations)


def _sequences(count, label, prefix, n=16):
    maker = _unchanged_observations if label == 0 else _spliced_observations
    return [
        BocpdSequence(label, maker(n), f"{prefix}-{i}") for i in range(count)
    ]


def _fit_set(count=4):
    return _sequences(count, 0, "fit-unchanged") + _sequences(
        count, 1, "fit-spliced"
    )


def _eval_set(count=4):
    return _sequences(count, 0, "eval-unchanged") + _sequences(
        count, 1, "eval-spliced"
    )


# ---------------------------------------------------------------------- fit


def test_fit_and_held_out_pass_on_separated_synthetic_sets():
    evaluation = evaluate_bocpd_fit(
        _fit_set(),
        _eval_set(),
        min_per_class=4,
        **SMALL_GRID,
    )
    assert evaluation.fit.best_report.auc == pytest.approx(1.0)
    assert evaluation.held_out.auc == pytest.approx(1.0)
    assert evaluation.criterion_met is True
    assert evaluation.held_out_auc_minus_default_auc == pytest.approx(0.0)
    assert evaluation.held_out.n_spliced == 4
    assert evaluation.held_out.n_unchanged == 4
    assert evaluation.held_out_from_training is False
    assert evaluation.fit.best_config.prior_kappa == pytest.approx(1.0)
    assert evaluation.fit.best_config.prior_alpha == pytest.approx(1.0)


def test_fit_carries_the_held_out_attestation_verbatim():
    evaluation = evaluate_bocpd_fit(
        _fit_set(),
        _eval_set(),
        min_per_class=4,
        held_out_from_training=True,
        **SMALL_GRID,
    )
    assert evaluation.held_out_from_training is True


def test_default_grid_runs_forty_eight_configurations():
    fit = fit_bocpd(_fit_set(3), min_per_class=3)
    assert len(fit.candidates) == len(DEFAULT_FIT_HAZARDS) * len(
        DEFAULT_FIT_CHANGE_WINDOWS
    ) * len(DEFAULT_FIT_PRIOR_STRENGTHS)
    assert len(fit.candidates) == 48
    assert fit.best_report.auc == pytest.approx(1.0)
    assert fit.hazards == DEFAULT_FIT_HAZARDS
    assert fit.change_windows == DEFAULT_FIT_CHANGE_WINDOWS
    assert fit.prior_strengths == DEFAULT_FIT_PRIOR_STRENGTHS


def test_candidates_are_ordered_best_first():
    fit = fit_bocpd(_fit_set(), min_per_class=4, **SMALL_GRID)
    aucs = [c.report.auc for c in fit.candidates]
    assert aucs == sorted(aucs, reverse=True)
    assert fit.best_config == fit.candidates[0].config
    assert fit.best_report == fit.candidates[0].report


def test_default_report_is_scored_on_the_same_fit_set():
    fit = fit_bocpd(_fit_set(), min_per_class=4, **SMALL_GRID)
    default_candidate = next(
        c for c in fit.candidates if c.config == BocpdConfig()
    )
    assert fit.default_config == BocpdConfig()
    assert fit.default_report == default_candidate.report


def test_tie_break_returns_the_adr024_defaults_on_perfect_separation():
    fit = fit_bocpd(
        _fit_set(),
        hazards=(0.01, 0.05),
        change_windows=(1, 2),
        prior_strengths=(0.5, 1.0),
        min_per_class=4,
    )
    assert fit.best_config == BocpdConfig()


def test_fitted_config_carries_the_chosen_prior_strength_twice():
    fit = fit_bocpd(
        _fit_set(),
        hazards=(0.01,),
        change_windows=(2,),
        prior_strengths=(2.0,),
        min_per_class=4,
    )
    assert fit.best_config.prior_kappa == pytest.approx(2.0)
    assert fit.best_config.prior_alpha == pytest.approx(2.0)
    assert config_to_dict(fit.best_config)["prior_kappa"] == pytest.approx(2.0)


def test_grid_validation_and_duplicate_removal():
    fit = fit_bocpd(
        _fit_set(),
        hazards=(0.01, 0.01, 0.05),
        change_windows=(2, 2),
        prior_strengths=(1.0,),
        min_per_class=4,
    )
    assert fit.hazards == (0.01, 0.05)
    assert fit.change_windows == (2,)
    assert len(fit.candidates) == 2
    for kwargs in (
        {"hazards": ()},
        {"hazards": (0.0,)},
        {"hazards": (1.0,)},
        {"hazards": (float("nan"),)},
        {"change_windows": ()},
        {"change_windows": (-1,)},
        {"change_windows": (1.5,)},
        {"change_windows": (True,)},
        {"prior_strengths": ()},
        {"prior_strengths": (0.0,)},
        {"prior_strengths": (-1.0,)},
    ):
        grid = dict(SMALL_GRID)
        grid.update(kwargs)
        with pytest.raises(ValueError):
            fit_bocpd(_fit_set(), min_per_class=4, **grid)
    with pytest.raises(ValueError):
        fit_bocpd(_fit_set(), min_per_class=0, **SMALL_GRID)
    with pytest.raises(ValueError):
        fit_bocpd(_fit_set(), min_per_class=4, threshold=1.5, **SMALL_GRID)


def test_too_short_sequences_are_excluded_once_for_the_whole_grid():
    # Length 3 is at the largest window (3) in this grid, so
    # it is excluded even though window 1 could score it.
    short = [
        BocpdSequence(0, _unchanged_observations(3), "short-unchanged"),
        BocpdSequence(1, _spliced_observations(3), "short-spliced"),
    ]
    fit = fit_bocpd(
        _fit_set() + short,
        hazards=(0.01,),
        change_windows=(1, 3),
        prior_strengths=(1.0,),
        min_per_class=4,
    )
    assert fit.n_sequences == 10
    assert fit.n_too_short == 2
    assert fit.n_evaluable == 8
    assert fit.n_spliced == 4
    assert fit.n_unchanged == 4
    for candidate in fit.candidates:
        assert candidate.report.n_sequences == 8
        assert candidate.report.n_too_short == 0


def test_fit_refuses_insufficient_and_single_class_sets():
    with pytest.raises(InsufficientBocpdDataError):
        fit_bocpd([], **SMALL_GRID)
    with pytest.raises(InsufficientBocpdDataError):
        fit_bocpd(_sequences(4, 0, "only-unchanged"), min_per_class=4, **SMALL_GRID)
    # The default minimum is 20 per class: four per class is not enough.
    with pytest.raises(InsufficientBocpdDataError):
        fit_bocpd(_fit_set(), **SMALL_GRID)
    # Every sequence too short for the largest window (2) in the
    # small grid: nothing evaluable.
    with pytest.raises(InsufficientBocpdDataError):
        fit_bocpd(
            _sequences(4, 0, "u", n=2) + _sequences(4, 1, "s", n=2),
            min_per_class=4,
            **SMALL_GRID,
        )


def test_fit_and_evaluation_overlap_is_refused_by_sequence_id():
    shared = _fit_set()
    with pytest.raises(ValueError, match="share 8 sequence ids"):
        evaluate_bocpd_fit(shared, shared, min_per_class=4, **SMALL_GRID)
    partial = _eval_set()
    partial[0] = BocpdSequence(
        partial[0].label, partial[0].observations, "fit-unchanged-0"
    )
    with pytest.raises(ValueError, match="fit-unchanged-0"):
        evaluate_bocpd_fit(_fit_set(), partial, min_per_class=4, **SMALL_GRID)


def test_unnamed_sequences_are_refused_for_the_held_out_claim():
    unnamed_fit = [
        BocpdSequence(s.label, s.observations, "") for s in _fit_set()
    ]
    with pytest.raises(ValueError, match="no sequence_id"):
        evaluate_bocpd_fit(unnamed_fit, _eval_set(), min_per_class=4, **SMALL_GRID)


def test_mixed_observation_dimensions_are_refused():
    mixed = _fit_set()
    mixed[0] = BocpdSequence(0, tuple((*o, 0.1) for o in mixed[0].observations), "wide-0")
    with pytest.raises(ValueError, match="mix observation dimensions"):
        fit_bocpd(mixed, min_per_class=4, **SMALL_GRID)
    with pytest.raises(ValueError, match="mix observation dimensions"):
        evaluate_bocpd_fit(_fit_set(), mixed, min_per_class=4, **SMALL_GRID)


def test_fit_report_is_json_serialisable():
    evaluation = evaluate_bocpd_fit(
        _fit_set(), _eval_set(), min_per_class=4, **SMALL_GRID
    )
    text = json.dumps(evaluation.to_dict(), sort_keys=True)
    report = json.loads(text)
    assert report["criterion_met"] is True
    assert report["fit"]["best_config"]["hazard"] == pytest.approx(
        evaluation.fit.best_config.hazard
    )


# ------------------------------------------------------------------- script


def _write_export(path, sequences):
    lines = [
        {
            "label": s.label,
            "sequence_id": s.sequence_id,
            "observations": [list(o) for o in s.observations],
        }
        for s in sequences
    ]
    path.write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")


def test_script_fits_a_labelled_export(tmp_path):
    fit_path = tmp_path / "fit.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    _write_export(fit_path, _fit_set())
    _write_export(eval_path, _eval_set())
    output_path = tmp_path / "report.json"
    config_path = tmp_path / "config.json"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--fit",
            str(fit_path),
            "--eval",
            str(eval_path),
            "--hazards",
            "0.01,0.05",
            "--change-windows",
            "1,2",
            "--prior-strengths",
            "1.0",
            "--min-per-class",
            "4",
            "--held-out-attested",
            "--output",
            str(output_path),
            "--config-out",
            str(config_path),
        ],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report["criterion_met"] is True
    assert report["adopted"] is False
    assert report["held_out_from_training"] is True
    assert json.loads(output_path.read_text(encoding="utf-8")) == report
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert config["adopted"] is False
    assert config["held_out_auc"] == pytest.approx(1.0)
    assert config["config"]["prior_kappa"] == pytest.approx(1.0)


def test_script_reports_insufficient_with_exit_one_and_writes_nothing(tmp_path):
    fit_path = tmp_path / "fit.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    _write_export(fit_path, _sequences(2, 0, "fit-u"))
    _write_export(eval_path, _sequences(2, 1, "eval-s"))
    output_path = tmp_path / "report.json"
    config_path = tmp_path / "config.json"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--fit",
            str(fit_path),
            "--eval",
            str(eval_path),
            "--min-per-class",
            "4",
            "--output",
            str(output_path),
            "--config-out",
            str(config_path),
        ],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert json.loads(result.stdout)["error"] == "insufficient_bocpd_data"
    assert not output_path.exists()
    assert not config_path.exists()


def test_script_refuses_to_run_without_both_files():
    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert result.returncode != 0
    assert "--fit" in result.stderr
    assert "--eval" in result.stderr


def test_script_rejects_malformed_grid_and_input(tmp_path):
    fit_path = tmp_path / "fit.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    _write_export(fit_path, _fit_set())
    _write_export(eval_path, _eval_set())
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--fit",
            str(fit_path),
            "--eval",
            str(eval_path),
            "--hazards",
            "0.01,banana",
            "--min-per-class",
            "4",
        ],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert result.returncode == 1
    assert json.loads(result.stdout)["error"] == "invalid_input"
    bad_path = tmp_path / "bad.jsonl"
    bad_path.write_text("{not json}\n", encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--fit",
            str(bad_path),
            "--eval",
            str(eval_path),
            "--min-per-class",
            "4",
        ],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert result.returncode == 1
    assert json.loads(result.stdout)["error"] == "invalid_input"
