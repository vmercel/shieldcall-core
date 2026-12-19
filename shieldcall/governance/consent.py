"""Consent ledger (TDD v2.0 sections 4 and 14.2, ADR-040).

Records who authorized analysis, for which numbers or app
accounts, in which jurisdiction, and with what scope (acoustic
only, or acoustic and language). Adapters query it at session
open (TB1): without a valid record no session exists, so there
is nothing to fork into. Revocation takes effect at the next
validation, which is the next session open.

Fail behavior: validation never fails open. A missing, unknown,
revoked, expired, or scope-insufficient ref is a refused
decision with a reason code. A store that cannot be reached
raises ConsentLedgerError; callers must treat "cannot check"
as "not authorized", the same contract as the quota store.

The subject is stored as supplied, because the ledger's job is
to answer "who authorized this" for audit, revocation, and
deletion requests. That makes the database file personal
data: it stays on the operator's host and is never served.

Stdlib only (sqlite3), following the quota store's pattern:
WAL journal mode, busy timeout, one lock, fail closed on open.

Env:
  SHIELDCALL_CONSENT_DB_PATH   Path to the SQLite file. The
                               serving layer reads it to decide
                               whether the in-app ingest route
                               enforces consent at hello time;
                               unset means no ledger (ADR-015
                               behaviour). The value ":memory:"
                               is honored (tests).
"""

from __future__ import annotations

import os
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

__all__ = [
    "SCOPE_ACOUSTIC",
    "SCOPE_ACOUSTIC_LANGUAGE",
    "SUBJECT_APP_ACCOUNT",
    "SUBJECT_NUMBER",
    "ConsentDecision",
    "ConsentLedger",
    "ConsentLedgerError",
    "ConsentRecord",
    "consent_db_path_from_env",
    "scope_covers",
]

SCOPE_ACOUSTIC = "acoustic"
SCOPE_ACOUSTIC_LANGUAGE = "acoustic+language"
SCOPES = (SCOPE_ACOUSTIC, SCOPE_ACOUSTIC_LANGUAGE)

SUBJECT_APP_ACCOUNT = "app_account"
SUBJECT_NUMBER = "number"
SUBJECT_KINDS = (SUBJECT_APP_ACCOUNT, SUBJECT_NUMBER)

# Refusal reason codes. "ok" is the only allowed one.
REASON_OK = "ok"
REASON_MISSING_REF = "missing_ref"
REASON_UNKNOWN_REF = "unknown_ref"
REASON_REVOKED = "revoked"
REASON_EXPIRED = "expired"
REASON_SCOPE_INSUFFICIENT = "scope_insufficient"


class ConsentLedgerError(Exception):
    """The consent ledger could not serve a request.

    Callers must treat this as "authorization unknown": refuse
    the session open, never proceed unvalidated.
    """


@dataclass(frozen=True)
class ConsentRecord:
    consent_ref: str
    subject_kind: str
    subject_id: str
    jurisdiction: str
    scope: str
    granted_at: float
    expires_at: Optional[float]
    revoked_at: Optional[float]
    revoke_reason: Optional[str]


@dataclass(frozen=True)
class ConsentDecision:
    allowed: bool
    reason: str
    record: Optional[ConsentRecord]


def scope_covers(granted: str, required: str) -> bool:
    """True when a granted scope covers a required scope.

    acoustic+language covers acoustic; acoustic covers only
    acoustic. Unknown values cover nothing.
    """
    if granted == SCOPE_ACOUSTIC_LANGUAGE:
        return required in SCOPES
    if granted == SCOPE_ACOUSTIC:
        return required == SCOPE_ACOUSTIC
    return False


def consent_db_path_from_env() -> Optional[str]:
    """The configured ledger path, or None when enforcement is off."""
    raw = os.environ.get("SHIELDCALL_CONSENT_DB_PATH", "").strip()
    return raw or None


_COLUMNS = (
    "consent_ref, subject_kind, subject_id, jurisdiction, scope, "
    "granted_at, expires_at, revoked_at, revoke_reason"
)


def _row_to_record(row) -> ConsentRecord:
    return ConsentRecord(
        consent_ref=row[0],
        subject_kind=row[1],
        subject_id=row[2],
        jurisdiction=row[3],
        scope=row[4],
        granted_at=float(row[5]),
        expires_at=None if row[6] is None else float(row[6]),
        revoked_at=None if row[7] is None else float(row[7]),
        revoke_reason=row[8],
    )


class ConsentLedger:
    """Consent records on SQLite. Grant fields are immutable;
    revocation is the only mutation, so each row is its own
    audit trail."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._lock = threading.Lock()
        try:
            if db_path == ":memory:":
                conn = sqlite3.connect(":memory:", check_same_thread=False)
            else:
                path = Path(db_path).expanduser()
                path.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(str(path), check_same_thread=False, timeout=5.0)
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute(
                """CREATE TABLE IF NOT EXISTS consent_records (
                    consent_ref TEXT PRIMARY KEY,
                    subject_kind TEXT NOT NULL,
                    subject_id TEXT NOT NULL,
                    jurisdiction TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    granted_at REAL NOT NULL,
                    expires_at REAL,
                    revoked_at REAL,
                    revoke_reason TEXT
                )"""
            )
            conn.commit()
        except (sqlite3.Error, OSError) as exc:
            raise ConsentLedgerError(
                f"cannot open consent database at {db_path!r}: {exc}"
            ) from exc
        self._conn = conn

    def grant(
        self,
        subject_kind: str,
        subject_id: str,
        jurisdiction: str,
        scope: str,
        expires_at: Optional[float] = None,
        now: Optional[float] = None,
    ) -> ConsentRecord:
        """Record a new authorization and return it, with its
        generated consent_ref. The ref is what the client puts
        in its session-open message."""
        if subject_kind not in SUBJECT_KINDS:
            raise ValueError(
                f"subject_kind must be one of {SUBJECT_KINDS}, got {subject_kind!r}"
            )
        if scope not in SCOPES:
            raise ValueError(f"scope must be one of {SCOPES}, got {scope!r}")
        subject_id = (subject_id or "").strip()
        jurisdiction = (jurisdiction or "").strip()
        if not subject_id:
            raise ValueError("subject_id is required")
        if not jurisdiction:
            raise ValueError("jurisdiction is required")
        granted_at = time.time() if now is None else float(now)
        if expires_at is not None and float(expires_at) <= granted_at:
            raise ValueError("expires_at must be after the grant time")
        record = ConsentRecord(
            consent_ref=secrets.token_hex(16),
            subject_kind=subject_kind,
            subject_id=subject_id,
            jurisdiction=jurisdiction,
            scope=scope,
            granted_at=granted_at,
            expires_at=None if expires_at is None else float(expires_at),
            revoked_at=None,
            revoke_reason=None,
        )
        with self._lock:
            try:
                self._conn.execute(
                    f"INSERT INTO consent_records ({_COLUMNS}) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        record.consent_ref,
                        record.subject_kind,
                        record.subject_id,
                        record.jurisdiction,
                        record.scope,
                        record.granted_at,
                        record.expires_at,
                        record.revoked_at,
                        record.revoke_reason,
                    ),
                )
                self._conn.commit()
            except sqlite3.Error as exc:
                self._conn.rollback()
                raise ConsentLedgerError(f"consent grant failed: {exc}") from exc
        return record

    def get(self, consent_ref: str) -> Optional[ConsentRecord]:
        with self._lock:
            try:
                row = self._conn.execute(
                    f"SELECT {_COLUMNS} FROM consent_records WHERE consent_ref = ?",
                    (consent_ref,),
                ).fetchone()
            except sqlite3.Error as exc:
                raise ConsentLedgerError(f"consent lookup failed: {exc}") from exc
        return None if row is None else _row_to_record(row)

    def validate(
        self,
        consent_ref: Optional[str],
        required_scope: str = SCOPE_ACOUSTIC,
        now: Optional[float] = None,
    ) -> ConsentDecision:
        """Decide whether a presented ref authorizes a session.

        Never raises for a bad ref; raises ConsentLedgerError
        only when the store itself cannot be reached, which
        callers must treat as a refusal.
        """
        if required_scope not in SCOPES:
            raise ValueError(
                f"required_scope must be one of {SCOPES}, got {required_scope!r}"
            )
        if not consent_ref or not str(consent_ref).strip():
            return ConsentDecision(False, REASON_MISSING_REF, None)
        record = self.get(str(consent_ref).strip())
        if record is None:
            return ConsentDecision(False, REASON_UNKNOWN_REF, None)
        if record.revoked_at is not None:
            return ConsentDecision(False, REASON_REVOKED, record)
        t = time.time() if now is None else float(now)
        if record.expires_at is not None and t >= record.expires_at:
            return ConsentDecision(False, REASON_EXPIRED, record)
        if not scope_covers(record.scope, required_scope):
            return ConsentDecision(False, REASON_SCOPE_INSUFFICIENT, record)
        return ConsentDecision(True, REASON_OK, record)

    def revoke(
        self,
        consent_ref: str,
        reason: str = "",
        now: Optional[float] = None,
    ) -> bool:
        """Withdraw a consent. Takes effect at the next
        validation (the next session open). Returns True when
        this call revoked it, False when it was already revoked.
        Raises KeyError for an unknown ref, so an operator typo
        cannot look like a successful revocation.

        Note (ADR-040): TDD section 14.2 also requires deleting
        the user's feedback labels from the L3 buffer. No such
        buffer exists in the code yet; this method is the hook
        to call into it when it does.
        """
        revoked_at = time.time() if now is None else float(now)
        with self._lock:
            try:
                row = self._conn.execute(
                    "SELECT revoked_at FROM consent_records WHERE consent_ref = ?",
                    (consent_ref,),
                ).fetchone()
                if row is None:
                    raise KeyError(f"unknown consent_ref {consent_ref!r}")
                if row[0] is not None:
                    return False
                self._conn.execute(
                    "UPDATE consent_records SET revoked_at = ?, revoke_reason = ? "
                    "WHERE consent_ref = ?",
                    (revoked_at, reason.strip() or None, consent_ref),
                )
                self._conn.commit()
            except sqlite3.Error as exc:
                self._conn.rollback()
                raise ConsentLedgerError(f"consent revoke failed: {exc}") from exc
        return True

    def list_records(self, subject_id: Optional[str] = None) -> List[ConsentRecord]:
        """All records, oldest first, optionally for one subject.
        Operator/audit use; never served over the API."""
        with self._lock:
            try:
                if subject_id is None:
                    rows = self._conn.execute(
                        f"SELECT {_COLUMNS} FROM consent_records "
                        "ORDER BY granted_at, consent_ref"
                    ).fetchall()
                else:
                    rows = self._conn.execute(
                        f"SELECT {_COLUMNS} FROM consent_records "
                        "WHERE subject_id = ? ORDER BY granted_at, consent_ref",
                        (subject_id,),
                    ).fetchall()
            except sqlite3.Error as exc:
                raise ConsentLedgerError(f"consent list failed: {exc}") from exc
        return [_row_to_record(row) for row in rows]

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass
