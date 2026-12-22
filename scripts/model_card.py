#!/usr/bin/env python3
"""Operator CLI for the model card (ADR-043, TDD 11.3).

  model_card.py validate [card.json]
  model_card.py render [card.json] [--output MODEL_CARD.md]
  model_card.py check [card.json] [MODEL_CARD.md]

Defaults are the checked-in docs/model_card.json and
docs/MODEL_CARD.md. `validate` lists completeness problems;
`render` refuses an incomplete card; `check` fails when the
rendered file has drifted from the JSON. Exit codes: 0 ok,
1 incomplete or drifted, 2 malformed data or usage.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shieldcall.governance.model_card import (  # noqa: E402
    ModelCardError,
    render_model_card,
    validate_model_card,
)

DEFAULT_CARD = ROOT / "docs" / "model_card.json"
DEFAULT_RENDERED = ROOT / "docs" / "MODEL_CARD.md"


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate", help="list completeness problems")
    validate.add_argument("card", nargs="?", type=Path,
                          default=DEFAULT_CARD)
    render = sub.add_parser("render", help="render a complete card")
    render.add_argument("card", nargs="?", type=Path,
                        default=DEFAULT_CARD)
    render.add_argument("--output", type=Path, default=None,
                        help="write here instead of stdout")
    check = sub.add_parser("check", help="rendered file matches the JSON")
    check.add_argument("card", nargs="?", type=Path,
                       default=DEFAULT_CARD)
    check.add_argument("rendered", nargs="?", type=Path,
                       default=DEFAULT_RENDERED)
    args = parser.parse_args(argv)

    try:
        card = _load(args.card)
        if args.command == "validate":
            problems = validate_model_card(card)
            for problem in problems:
                print(problem)
            if problems:
                return 1
            print("model card complete")
            return 0
        rendered = render_model_card(card)
        if args.command == "render":
            if args.output is None:
                print(rendered, end="")
            else:
                args.output.write_text(rendered)
            return 0
        if args.rendered.read_text() != rendered:
            print(f"{args.rendered} has drifted from {args.card}; "
                  "re-render it", file=sys.stderr)
            return 1
        print("model card render is current")
        return 0
    except (OSError, json.JSONDecodeError, ModelCardError) as exc:
        print(f"malformed model card: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
