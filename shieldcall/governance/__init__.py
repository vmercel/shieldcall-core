"""Governance plane (TDD v2.0 section 3, P5): consent ledger,
and in later slices signed events, release gates, model card.
"""

from .consent import (
    SCOPE_ACOUSTIC,
    SCOPE_ACOUSTIC_LANGUAGE,
    SUBJECT_APP_ACCOUNT,
    SUBJECT_NUMBER,
    ConsentDecision,
    ConsentLedger,
    ConsentLedgerError,
    ConsentRecord,
)

__all__ = [
    "SCOPE_ACOUSTIC",
    "SCOPE_ACOUSTIC_LANGUAGE",
    "SUBJECT_APP_ACCOUNT",
    "SUBJECT_NUMBER",
    "ConsentDecision",
    "ConsentLedger",
    "ConsentLedgerError",
    "ConsentRecord",
]
