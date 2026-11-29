#!/usr/bin/env python3
"""Fit tau0 from a labelled benign shadow export (ADR-020).

Reads a JSONL file, one labelled shadow window per line:

    {"tier0_llr": -1.25, "label": 0, "cell": "pstn",
     "other_triggered": false, "is_first_window": false}

``label`` is 0 for bona fide, 1 for spoof, assigned by the
operator from labelled shadow traffic. ``other_triggered``
covers the change-point, requested-action, and random-audit
reasons; ``is_first_window`` marks window index 0 of a call.
Both default to false when absent, which understates the
true trigger rate for exports that cannot identify them;
the fit report states the flags it was given. ``cell``
defaults to "unknown".

The script generates no data: it refuses to run without
``--input``, and there is no synthetic-data mode. Exit
codes: 0 for a feasible fit, 2 when the fit is infeasible
(the report is still printed, so the other-reason rate
blocking adoption is visible), 1 for insufficient data
or malformed input. Exit 0 means the estimator ran, not
that the threshold is adopted: adoption is the operator's
decision, on held-out evidence, applied as a
``CascadeConfig`` / ``ShadowConfig`` value. No default in
the codebase moves from this script's output.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shieldcall.acoustic.tau0 import (  # noqa: E402
    InsufficientShadowDataError,
    Tau0Row,
    fit_tau0,
)


def load_rows(path: Path):
    """Load and validate labelled rows from a JSONL export."""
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
                tier0_llr = float(record["tier0_llr"])
                label = int(record["label"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"line {line_number}: needs numeric tier0_llr and label"
                ) from exc
            rows.append(
                Tau0Row(
                    tier0_llr=tier0_llr,
                    label=label,
                    cell=str(record.get("cell", "unknown") or "unknown"),
                    other_triggered=bool(record.get("other_triggered", False)),
                    is_first_window=bool(record.get("is_first_window", False)),
                )
            )
    return rows


def fit_report(fit) -> dict:
    """Serialisable report for one Tau0Fit, with sets as lists."""
    report = asdict(fit)
    report["fallback_cells"] = sorted(fit.fallback_cells)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit the cascade tau0 from labelled benign shadow windows."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="JSONL export of labelled shadow windows (required; no data is generated)",
    )
    parser.add_argument(
        "--target",
        type=float,
        default=0.15,
        help="benign trigger-rate target (default 0.15, TDD Table 31)",
    )
    parser.add_argument(
        "--min-benign",
        type=int,
        default=50,
        help="minimum benign windows for the pooled fit (default 50)",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=200,
        help="bootstrap resamples for the trigger-rate interval (default 200, 0 disables)",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=None,
        help="seed for the bootstrap resamples, for reproducible offline runs",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="optional file to write the JSON report to, in addition to stdout",
    )
    args = parser.parse_args(argv)
    try:
        rows = load_rows(Path(args.input))
        fit = fit_tau0(
            rows,
            target_trigger_rate=args.target,
            min_benign_windows=args.min_benign,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
        )
    except InsufficientShadowDataError as exc:
        print(json.dumps({"error": "insufficient_shadow_data", "detail": str(exc)}))
        return 1
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": "invalid_input", "detail": str(exc)}))
        return 1
    report = fit_report(fit)
    report["adopted"] = False
    report["note"] = (
        "Estimator output only. Adopt tau0 only on held-out evidence, "
        "as a CascadeConfig/ShadowConfig value; no default moves."
    )
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    return 0 if fit.feasible else 2


if __name__ == "__main__":
    raise SystemExit(main())
