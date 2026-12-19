#!/usr/bin/env python3
"""Operator CLI for the consent ledger (ADR-040).

Grant, revoke, validate, and list consent records without
writing code. The database path comes from --db or
SHIELDCALL_CONSENT_DB_PATH, the same variable the serving
layer reads to enforce consent on the in-app ingest route.

  consent_ledger.py --db consent.db grant \\
      --subject-kind app_account --subject-id user-123 \\
      --jurisdiction US-NY --scope acoustic+language
  consent_ledger.py --db consent.db validate <consent_ref>
  consent_ledger.py --db consent.db revoke <consent_ref> --reason "..."
  consent_ledger.py --db consent.db list [--subject-id user-123]

`grant` prints the new consent_ref; that ref is what the
client puts in its session-open message. Exit codes: 0 on
success (for validate, only when the decision allows), 1 on
a refused validation or a bad request, 2 on usage errors.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shieldcall.governance.consent import (  # noqa: E402
    SCOPES,
    SUBJECT_KINDS,
    ConsentLedger,
    ConsentLedgerError,
    consent_db_path_from_env,
)


def _format_record(record) -> str:
    state = "revoked" if record.revoked_at is not None else "active"
    return (
        f"{record.consent_ref}  {state}  {record.subject_kind}:"
        f"{record.subject_id}  {record.jurisdiction}  {record.scope}"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db",
        default=None,
        help="ledger database path (default: SHIELDCALL_CONSENT_DB_PATH)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    grant = sub.add_parser("grant", help="record a new authorization")
    grant.add_argument("--subject-kind", choices=SUBJECT_KINDS, required=True)
    grant.add_argument("--subject-id", required=True)
    grant.add_argument("--jurisdiction", required=True)
    grant.add_argument("--scope", choices=SCOPES, required=True)
    grant.add_argument(
        "--expires-at",
        type=float,
        default=None,
        help="expiry as epoch seconds (default: no expiry)",
    )

    revoke = sub.add_parser("revoke", help="withdraw a consent")
    revoke.add_argument("consent_ref")
    revoke.add_argument("--reason", default="")

    validate = sub.add_parser("validate", help="check a presented ref")
    validate.add_argument("consent_ref")
    validate.add_argument("--required-scope", choices=SCOPES, default="acoustic")

    listing = sub.add_parser("list", help="list records, oldest first")
    listing.add_argument("--subject-id", default=None)

    args = parser.parse_args(argv)
    db_path = args.db or consent_db_path_from_env()
    if not db_path:
        parser.error("no ledger path: pass --db or set SHIELDCALL_CONSENT_DB_PATH")

    try:
        ledger = ConsentLedger(db_path)
    except ConsentLedgerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    try:
        if args.command == "grant":
            try:
                record = ledger.grant(
                    subject_kind=args.subject_kind,
                    subject_id=args.subject_id,
                    jurisdiction=args.jurisdiction,
                    scope=args.scope,
                    expires_at=args.expires_at,
                )
            except ValueError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 1
            print(record.consent_ref)
            return 0
        if args.command == "revoke":
            try:
                revoked = ledger.revoke(args.consent_ref, reason=args.reason)
            except KeyError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 1
            print("revoked" if revoked else "already revoked")
            return 0
        if args.command == "validate":
            decision = ledger.validate(
                args.consent_ref, required_scope=args.required_scope
            )
            print(f"{'allowed' if decision.allowed else 'refused'} ({decision.reason})")
            return 0 if decision.allowed else 1
        if args.command == "list":
            for record in ledger.list_records(subject_id=args.subject_id):
                print(_format_record(record))
            return 0
    except ConsentLedgerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        ledger.close()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
