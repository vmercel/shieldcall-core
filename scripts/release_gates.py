#!/usr/bin/env python3
"""Operator CLI for the release gates G1 to G8 (ADR-042).

  release_gates.py template
  release_gates.py evaluate evidence.json
  release_gates.py evaluate -

`template` prints an empty evidence document. Fill it from
the frozen suite and the named procedures, never by typing
numbers from memory. `evaluate` judges the evidence against
TDD Table 22 and prints every gate's verdict and reasons.
Exit codes: 0 releasable (all gates pass plus human
sign-off), 1 not releasable, 2 malformed evidence or usage.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shieldcall.governance.release_gates import (  # noqa: E402
    ReleaseGateError,
    evaluate_release,
    evidence_template,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("template", help="print an empty evidence document")
    evaluate = sub.add_parser("evaluate", help="judge an evidence document")
    evaluate.add_argument("evidence", help="evidence JSON file, or - for stdin")
    args = parser.parse_args(argv)

    if args.command == "template":
        print(json.dumps(evidence_template(), indent=2))
        return 0

    try:
        text = (
            sys.stdin.read()
            if args.evidence == "-"
            else Path(args.evidence).read_text()
        )
        report = evaluate_release(json.loads(text))
    except (OSError, json.JSONDecodeError, ReleaseGateError) as exc:
        print(f"malformed evidence: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.releasable else 1


if __name__ == "__main__":
    raise SystemExit(main())
