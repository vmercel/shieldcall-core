"""Governance plane (TDD v2.0 section 3, P5): consent ledger,
signed events, release gates, and the model card.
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
from .model_card import (
    ModelCardError,
    model_card_updated,
    render_model_card,
    validate_model_card,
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
    "ModelCardError",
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
    "model_card_updated",
    "render_model_card",
    "validate_model_card",
    "evidence_template",
    "should_emit",
    "signer_config_from_env",
]
