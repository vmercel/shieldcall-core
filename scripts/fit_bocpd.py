#!/usr/bin/env python3
"""Fit BOCPD hyperparameters on labelled splice exports (ADR-030).

Reads two JSONL files, one labelled call per line, in the
``evaluate_bocpd.py`` format:

    {"label": 1, "sequence_id": "call-001",
     "observations": [[-1.2, 0.95], [-1.0, 0.93], [1.8, 0.2]]}

``label`` is 1 for a spliced call (a voice change inside
the call) and 0 for a call with no change, assigned by
the operator from labelled splice traffic. Each
observation is one joint vector per step, in call order:
(Tier 0 LLR, voice-continuity kappa) in the TDD use.
``sequence_id`` is required: the two files must be
disjoint by id, or the held-out claim is false.

The script generates no data: it refuses to run without
both files, and there is no synthetic-data mode. Exit
codes: 0 when the fit and held-out evaluation ran, 1
for insufficient, overlapping, or malformed input. Exit
0 means the procedure ran, not that BOCPD passes or
that the fitted values are adopted: adoption is the
operator's decision, on this held-out evidence, applied
as an explicit ``BocpdConfig``. No default in the
codebase moves from this script's output, and no report
or config file is written on failure.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shieldcall.acoustic.bocpd import BocpdConfig  # noqa: E402
from shieldcall.eval.bocpd import (  # noqa: E402
    BocpdSequence,
    InsufficientBocpdDataError,
    config_to_dict,
    evaluate_bocpd_fit,
)


def load_sequences(path: Path):
    """Load and validate labelled sequences from a JSONL export."""
    sequences = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line_number}: not valid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"line {line_number}: expected a JSON object")
            try:
                label = int(record["label"])
                raw = record["observations"]
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"line {line_number}: needs an integer label and observations"
                ) from exc
            if not isinstance(raw, list) or not raw:
                raise ValueError(f"line {line_number}: observations must be a non-empty list")
            observations = []
            for observation in raw:
                if not isinstance(observation, list) or not observation:
                    raise ValueError(
                        f"line {line_number}: each observation must be a non-empty list"
                    )
                observations.append(tuple(float(v) for v in observation))
            sequences.append(
                BocpdSequence(
                    label=label,
                    observations=tuple(observations),
                    sequence_id=str(record.get("sequence_id", "") or ""),
                )
            )
    return sequences


def _comma_floats(text: str, *, what: str):
    values = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        try:
            values.append(float(part))
        except ValueError as exc:
            raise ValueError(f"{what} must be comma-separated numbers: {text!r}") from exc
    if not values:
        raise ValueError(f"{what} must name at least one value")
    return values


def _comma_ints(text: str, *, what: str):
    values = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        try:
            values.append(int(part))
        except ValueError as exc:
            raise ValueError(f"{what} must be comma-separated integers: {text!r}") from exc
    if not values:
        raise ValueError(f"{what} must name at least one value")
    return values


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit BOCPD hyperparameters and evaluate them on held-out splice sequences."
    )
    parser.add_argument(
        "--fit",
        required=True,
        help="JSONL export of labelled splice sequences to fit on (required; no data is generated)",
    )
    parser.add_argument(
        "--eval",
        required=True,
        help="JSONL export of labelled splice sequences to evaluate on, disjoint by sequence_id from --fit (required)",
    )
    parser.add_argument(
        "--hazards",
        default="0.005,0.01,0.02,0.05",
        help="comma-separated hazard grid (default 0.005,0.01,0.02,0.05, ADR-030)",
    )
    parser.add_argument(
        "--change-windows",
        default="1,2,3",
        help="comma-separated change-window grid in steps (default 1,2,3, ADR-030)",
    )
    parser.add_argument(
        "--prior-strengths",
        default="0.5,1.0,2.0,5.0",
        help="comma-separated prior-strength grid (default 0.5,1.0,2.0,5.0, ADR-030)",
    )
    parser.add_argument(
        "--min-per-class",
        type=int,
        default=20,
        help="minimum sequences of each class per set (default 20, ADR-030)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="detection threshold on the per-call score (default 0.5)",
    )
    parser.add_argument(
        "--held-out-attested",
        action="store_true",
        help="operator attests both sets are held out from backbone training data",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="optional file to write the JSON report to, in addition to stdout",
    )
    parser.add_argument(
        "--config-out",
        default=None,
        help="optional file to write the fitted configuration to as JSON",
    )
    args = parser.parse_args(argv)
    try:
        hazards = _comma_floats(args.hazards, what="--hazards")
        change_windows = _comma_ints(args.change_windows, what="--change-windows")
        prior_strengths = _comma_floats(args.prior_strengths, what="--prior-strengths")
        fit_sequences = load_sequences(Path(args.fit))
        eval_sequences = load_sequences(Path(args.eval))
        evaluation = evaluate_bocpd_fit(
            fit_sequences,
            eval_sequences,
            hazards=hazards,
            change_windows=change_windows,
            prior_strengths=prior_strengths,
            min_per_class=int(args.min_per_class),
            threshold=float(args.threshold),
            held_out_from_training=bool(args.held_out_attested),
        )
    except InsufficientBocpdDataError as exc:
        print(json.dumps({"error": "insufficient_bocpd_data", "detail": str(exc)}))
        return 1
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": "invalid_input", "detail": str(exc)}))
        return 1
    report = evaluation.to_dict()
    report["adopted"] = False
    report["note"] = (
        "Procedure output only. Adopt the fitted configuration only on "
        "this held-out evidence, as an explicit BocpdConfig; no default "
        "moves from this script, and BOCPD replaces the CUSUM "
        "change-point source only when the held-out AUC reaches 0.75."
    )
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    if args.config_out:
        config_text = json.dumps(
            {
                "config": config_to_dict(evaluation.fit.best_config),
                "fit_auc": evaluation.fit.best_report.auc,
                "held_out_auc": evaluation.held_out.auc,
                "criterion_met": evaluation.criterion_met,
                "adopted": False,
            },
            indent=2,
            sort_keys=True,
        )
        Path(args.config_out).write_text(config_text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
