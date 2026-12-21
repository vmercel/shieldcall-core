"""Governance plane (TDD v2.0 section 3, P5): consent ledger,
signed events, release gates, and in a later slice the model card.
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
from .release_gates import (
    GateResult,
    ReleaseGateError,
    ReleaseReport,
    evaluate_release,
    evidence_template,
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
    "GateResult",
    "ReleaseGateError",
    "ReleaseReport",
    "EventSigner",
    "EventVerifier",
    "RiskEvent",
    "SignedEventError",
    "SignedRiskEvent",
    "Tier",
    "VerifyDecision",
    "evaluate_release",
    "evidence_template",
    "should_emit",
    "signer_config_from_env",
]
