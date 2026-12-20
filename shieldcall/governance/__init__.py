"""Governance plane (TDD v2.0 section 3, P5): consent ledger,
signed events, and in later slices release gates, model card.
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
from .signed_events import (
    EventProvenance,
    EventSigner,
    EventVerifier,
    RiskEvent,
    SignedEventError,
    SignedRiskEvent,
    Tier,
    VerifyDecision,
    should_emit,
    signer_config_from_env,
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
    "EventProvenance",
    "EventSigner",
    "EventVerifier",
    "RiskEvent",
    "SignedEventError",
    "SignedRiskEvent",
    "Tier",
    "VerifyDecision",
    "should_emit",
    "signer_config_from_env",
]
