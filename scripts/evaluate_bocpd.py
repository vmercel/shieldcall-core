#!/usr/bin/env python3
"""Evaluate BOCPD handoff detection on a labelled splice export (ADR-024).

Reads a JSONL file, one labelled call per line:

    {"label": 1, "sequence_id": "call-001",
     "observations": [[-1.2, 0.95], [-1.0, 0.93], [1.8, 0.2]]}

``label`` is 1 for a spliced call (a voice change inside
the call) and 0 for a call with no change, assigned by
the operator from labelled splice traffic. Each
observation is one joint vector per step, in call order:
(Tier 0 LLR, voice-continuity kappa) in the TDD use.
``sequence_id`` is optional and is carried verbatim.

The script generates no data: it refuses to run without
``--input``, and there is no synthetic-data mode. Exit
codes: 0 for a completed evaluation, 1 for insufficient
data or malformed input. Exit 0 means the evaluator ran,
not that BOCPD passes: passing is the AUC of at least
0.75 in the report, and a failing AUC keeps CUSUM as the
change-point source. No default in the codebase moves
from this script's output.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shieldcall.acoustic.bocpd import BocpdConfig  # noqa: E402
from shieldcall.eval.bocpd import (  # noqa: E402
    BocpdSequence,
    InsufficientBocpdDataError,
    evaluate_bocpd,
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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate BOCPD handoff detection on labelled splice sequences."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="JSONL export of labelled splice sequences (required; no data is generated)",
    )
    parser.add_argument(
        "--hazard",
        type=float,
        default=0.01,
        help="BOCPD hazard per step (default 0.01, ADR-024 parameter)",
    )
    parser.add_argument(
        "--change-window",
        type=int,
        default=2,
        help="change window w in steps (default 2, ADR-024 parameter)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="detection threshold on the per-call score (default 0.5)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="optional file to write the JSON report to, in addition to stdout",
    )
    args = parser.parse_args(argv)
    try:
        sequences = load_sequences(Path(args.input))
        config = BocpdConfig(hazard=args.hazard, change_window=args.change_window)
        report = evaluate_bocpd(sequences, config, threshold=args.threshold)
    except InsufficientBocpdDataError as exc:
        print(json.dumps({"error": "insufficient_bocpd_data", "detail": str(exc)}))
        return 1
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": "invalid_input", "detail": str(exc)}))
        return 1
    data = asdict(report)
    data["adopted"] = False
    data["note"] = (
        "Evaluator output only. BOCPD replaces the CUSUM change-point "
        "source only when the AUC reaches 0.75 on held-out splice sets; "
        "no default moves from this script."
    )
    text = json.dumps(data, indent=2, sort_keys=True)
    print(text)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
