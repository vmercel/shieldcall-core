#!/usr/bin/env python3
"""Run the seven-day shadow gate G7 over a labelled export (ADR-022).

Reads a JSONL file, one labelled shadow window per line:

    {"call_id": "call-1", "window_index": 0,
     "timestamp_sec": 1761955200, "label": 0, "triggered": true,
     "tier1_score": -2.1, "cscf_tier": "SAFE", "reviewed": false,
     "cell": "pstn", "model_sha256": "ab12...",
     "scored_in_shadow": false}

``timestamp_sec`` may also be an ISO 8601 string. ``label``
is 0 for bona fide, 1 for spoof, assigned by the operator.
``tier1_score`` is the Tier 1 score for the window; the
cascade check needs one on every window, including windows
the cascade did not trigger, so a pure live-shadow export
(with scores only on triggered windows) reports incomplete
until an offline re-score supplies the rest. ``reviewed``
attests that a human reviewed the window; it is required
only on windows that disagree with CSCF. ``cscf_tier``,
``cell``, ``model_sha256``, ``tier1_llr`` /
``tier1_calibrated``, and ``tier1_unavailable_reason``
are optional, with the defaults of ``GateWindow``.

The script generates no data: it refuses to run without
``--input``, and there is no synthetic-data mode. The Tier
1 threshold comes from ``--tier1-threshold``; without it
the cascade and disagreement checks report incomplete.
``--held-out`` is the operator's attestation that the
export is held out from the tau0 and calibration fits
it judges. Exit codes: 0 when the gate passes, 2 when
it fails on complete evidence, 1 when the verdict is
incomplete or the input is invalid. Exit 0 means the
gate passed, not that anything is promoted: promotion
needs G1 to G6 and G8 plus a human sign-off, and no
default in the codebase moves from this script's output.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shieldcall.eval.shadow_gate import (  # noqa: E402
    GateWindow,
    evaluate_shadow_gate,
)


def parse_timestamp(value, line_number: int) -> float:
    """Accept epoch seconds or an ISO 8601 timestamp string."""
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(
                f"line {line_number}: timestamp_sec is not an ISO 8601 "
                f"timestamp: {value!r}"
            ) from exc
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    raise ValueError(
        f"line {line_number}: timestamp_sec must be epoch seconds "
        f"or an ISO 8601 string, got {type(value).__name__}"
    )


def load_windows(path: Path):
    """Load and validate labelled gate windows from a JSONL export."""
    windows = []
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
            if "timestamp_sec" not in record:
                raise ValueError(f"line {line_number}: missing timestamp_sec")
            record = dict(record)
            record["timestamp_sec"] = parse_timestamp(
                record["timestamp_sec"], line_number
            )
            try:
                windows.append(GateWindow.from_dict(record))
            except ValueError as exc:
                raise ValueError(f"line {line_number}: {exc}") from exc
    return windows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the seven-day shadow gate G7 over a labelled export."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="JSONL export of labelled shadow windows (required; no data is generated)",
    )
    parser.add_argument(
        "--tier1-threshold",
        type=float,
        default=None,
        help="Tier 1 operating threshold for the cascade and disagreement checks",
    )
    parser.add_argument(
        "--held-out",
        action="store_true",
        help="attest the export is held out from the fits it judges",
    )
    parser.add_argument(
        "--tau0",
        type=float,
        default=None,
        help="tau0 value in force during the run, reported verbatim when given",
    )
    parser.add_argument(
        "--min-scored-windows",
        type=int,
        default=100,
        help="minimum scored windows for a verdict (default 100, ADR-022)",
    )
    parser.add_argument(
        "--min-scored-per-class",
        type=int,
        default=20,
        help="minimum scored windows per class (default 20, ADR-022)",
    )
    parser.add_argument(
        "--max-triggered-unscored",
        type=float,
        default=0.20,
        help="largest triggered-but-unscored fraction allowed (default 0.20)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="optional file to write the JSON report to, in addition to stdout",
    )
    args = parser.parse_args(argv)
    try:
        windows = load_windows(Path(args.input))
        report = evaluate_shadow_gate(
            windows,
            tier1_threshold=args.tier1_threshold,
            held_out=args.held_out,
            tau0=args.tau0,
            min_scored_windows=args.min_scored_windows,
            min_scored_per_class=args.min_scored_per_class,
            max_triggered_unscored_fraction=args.max_triggered_unscored,
        )
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": "invalid_input", "detail": str(exc)}))
        return 1
    text = json.dumps(report.to_dict(), indent=2, sort_keys=True)
    print(text)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    if report.verdict == "pass":
        return 0
    if report.verdict == "fail":
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
