#!/usr/bin/env python3
"""Fit and evaluate per-cell Tier 1 calibration on held-out window rows (ADR-023).

Reads two JSONL files of ``WindowScoreRow`` objects in the
``to_dict`` format the ADR-021 script writes with
``--rows-out``: ``--fit`` and ``--eval``. One labelled
window per line:

    {"call_id": "clip-001", "window_index": 0, "label": 0,
     "score": -1.25, "llr": null, "cell": "pstn",
     "clip_score": null, "clip_llr": null, "model_sha256": null}

``label`` is 0 for bona fide, 1 for spoof, assigned by the
operator. Rows must carry uncalibrated scores only
(``llr`` null): rows that already carry a fitted LLR are
refused, since a second map over the first map's output
would double-calibrate. The two files must be disjoint by
call; an overlap is refused, naming the calls.

``--held-out-attested`` records the operator's attestation
that both sets are held out from the data the scorer was
trained on. The script cannot verify that from the rows;
without the flag the report carries False.

The script generates no data: it refuses to run without
both files, and there is no synthetic-data mode. Exit
codes: 0 when the fit and evaluation ran, 1 for
insufficient, overlapping, or malformed input. Exit 0
means the procedure ran, not that the maps are adopted:
adoption is the operator's decision, on this held-out
evidence plus the shadow gate, applied as an explicit
calibrator to the scorer. No default in the codebase
moves from this script's output, and no report or maps
file is written on failure.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shieldcall.eval.tier1_calibration import (  # noqa: E402
    InsufficientCalibrationDataError,
    evaluate_tier1_calibration,
)
from shieldcall.eval.windowed_tier1 import (  # noqa: E402
    InsufficientWindowDataError,
    WindowScoreRow,
)


def load_rows(path: Path):
    """Load and validate labelled window rows from a JSONL export."""
    rows = []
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
                rows.append(WindowScoreRow.from_dict(record))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"line {line_number}: {exc}") from exc
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit per-cell Tier 1 calibration and evaluate it on held-out window rows."
    )
    parser.add_argument(
        "--fit",
        required=True,
        help="JSONL export of labelled window rows to fit on (required; no data is generated)",
    )
    parser.add_argument(
        "--eval",
        required=True,
        help="JSONL export of labelled window rows to evaluate on, disjoint by call from --fit (required)",
    )
    parser.add_argument(
        "--min-class-count",
        type=int,
        default=20,
        help="minimum trials of each class per cell to earn its own map (default 20, ADR-005)",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=200,
        help="bootstrap resamples for the EER interval (default 200, 0 disables)",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=0,
        help="seed for the bootstrap resamples (default 0)",
    )
    parser.add_argument(
        "--held-out-attested",
        action="store_true",
        help="operator attests both sets are held out from scorer training data",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="optional file to write the JSON report to, in addition to stdout",
    )
    parser.add_argument(
        "--calibration-out",
        default=None,
        help="optional file to write the fitted calibration maps to as JSON",
    )
    args = parser.parse_args(argv)
    try:
        fit_rows = load_rows(Path(args.fit))
        eval_rows = load_rows(Path(args.eval))
        evaluation = evaluate_tier1_calibration(
            fit_rows,
            eval_rows,
            min_class_count=int(args.min_class_count),
            n_boot=int(args.bootstrap_samples),
            seed=int(args.bootstrap_seed),
            held_out_from_training=bool(args.held_out_attested),
        )
    except InsufficientCalibrationDataError as exc:
        print(json.dumps({"error": "insufficient_calibration_data", "detail": str(exc)}))
        return 1
    except InsufficientWindowDataError as exc:
        print(json.dumps({"error": "insufficient_window_data", "detail": str(exc)}))
        return 1
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": "invalid_input", "detail": str(exc)}))
        return 1
    report = evaluation.to_dict()
    report["adopted"] = False
    report["note"] = (
        "Procedure output only. Adopt the fitted maps only on "
        "this held-out evidence plus the shadow gate, as an "
        "explicit calibrator to the scorer; no default moves."
    )
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    if args.calibration_out:
        maps_text = json.dumps(
            evaluation.fit.to_dict(), indent=2, sort_keys=True
        )
        Path(args.calibration_out).write_text(maps_text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
