#!/usr/bin/env python3
"""Operator CLI for signed risk events (ADR-041).

  signed_events.py keygen
  signed_events.py verify --public-key-b64 <key> envelope.json
  signed_events.py verify --public-key-b64 <key> --session <id> -

`keygen` prints a fresh Ed25519 seed, public key, and key id.
The seed is a secret: it goes in the worker environment as
SHIELDCALL_EVENT_SIGNING_KEY_B64 and is never committed. The
public key is what the app pins out of band; it is never
served by the detector API, because a key fetched over the
same channel as the events authenticates nothing.

`verify` checks one signed-event envelope (JSON file, or -
for stdin) against the pinned public key and prints the
reasoned decision. Exit codes: 0 allowed, 1 refused or bad
request, 2 usage errors.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shieldcall.governance.signed_events import (  # noqa: E402
    EventSigner,
    EventVerifier,
    SignedEventError,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("keygen", help="print a fresh seed, public key, and key id")
    verify = sub.add_parser("verify", help="verify one signed-event envelope")
    verify.add_argument("--public-key-b64", required=True)
    verify.add_argument("--session", default=None, help="expected session id")
    verify.add_argument("envelope", help="envelope JSON file, or - for stdin")
    args = parser.parse_args(argv)

    if args.command == "keygen":
        signer, seed = EventSigner.generate()
        print(f"seed_b64 (SECRET, worker env only): {base64.b64encode(seed).decode()}")
        print(
            "public_key_b64 (pin in the app): "
            f"{base64.b64encode(signer.public_key_bytes).decode()}"
        )
        print(f"key_id: {signer.key_id}")
        return 0

    try:
        public_key = base64.b64decode(args.public_key_b64, validate=True)
    except (binascii.Error, ValueError):
        print("error: --public-key-b64 is not valid base64", file=sys.stderr)
        return 1
    try:
        text = (
            sys.stdin.read()
            if args.envelope == "-"
            else Path(args.envelope).read_text(encoding="utf-8")
        )
        envelope = json.loads(text)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: cannot read envelope: {exc}", file=sys.stderr)
        return 1
    try:
        verifier = EventVerifier.from_public_keys([public_key])
    except SignedEventError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    decision = verifier.verify(envelope, expected_session_id=args.session)
    print(f"{'allowed' if decision.allowed else 'refused'} ({decision.reason})")
    return 0 if decision.allowed else 1


if __name__ == "__main__":
    raise SystemExit(main())
