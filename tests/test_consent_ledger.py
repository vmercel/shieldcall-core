"""Consent ledger (ADR-040, TDD sections 4 and 14.2).

Covers the ledger itself (grant, validate, revoke, expiry,
scope), the in-app adapter gate when a ledger is supplied,
and the /v1/ingest/inapp route turning enforcement on via
SHIELDCALL_CONSENT_DB_PATH. The no-ledger behaviour is the
ADR-015 behaviour and is locked in here too.
"""

from __future__ import annotations

import numpy as np
import pytest

from shieldcall.governance.consent import (
    SCOPE_ACOUSTIC,
    SCOPE_ACOUSTIC_LANGUAGE,
    ConsentLedger,
    ConsentLedgerError,
    scope_covers,
)
from shieldcall.ingest.inapp import InAppError, InAppMediaStream

CALL_ID = "consent-call-1"
NOW = 1_700_000_000.0


class StubDecoder:
    def decode(self, packet: bytes):
        return np.full(160, 0.5, dtype=np.float32)

    def close(self):
        pass


def _ledger(tmp_path=None):
    if tmp_path is None:
        return ConsentLedger(":memory:")
    return ConsentLedger(str(tmp_path / "consent.db"))


def _grant(ledger, scope=SCOPE_ACOUSTIC_LANGUAGE, **kwargs):
    kwargs.setdefault("subject_kind", "app_account")
    kwargs.setdefault("subject_id", "user-123")
    kwargs.setdefault("jurisdiction", "US-NY")
    kwargs.setdefault("now", NOW)
    return ledger.grant(scope=scope, **kwargs)


def _hello(**extra):
    msg = {
        "type": "hello",
        "codec": "opus",
        "sample_rate": 48000,
        "channels": 1,
        "track": "far-end",
    }
    msg.update(extra)
    return msg


# -- scope ordering -------------------------------------------------------


def test_scope_covers():
    assert scope_covers(SCOPE_ACOUSTIC_LANGUAGE, SCOPE_ACOUSTIC)
    assert scope_covers(SCOPE_ACOUSTIC_LANGUAGE, SCOPE_ACOUSTIC_LANGUAGE)
    assert scope_covers(SCOPE_ACOUSTIC, SCOPE_ACOUSTIC)
    assert not scope_covers(SCOPE_ACOUSTIC, SCOPE_ACOUSTIC_LANGUAGE)
    assert not scope_covers("everything", SCOPE_ACOUSTIC)
    assert not scope_covers(SCOPE_ACOUSTIC, "everything")


# -- grant and validate ---------------------------------------------------


def test_grant_then_validate_allows():
    ledger = _ledger()
    record = _grant(ledger)
    assert record.consent_ref
    decision = ledger.validate(record.consent_ref, now=NOW + 60)
    assert decision.allowed and decision.reason == "ok"
    assert decision.record.subject_id == "user-123"
    assert decision.record.jurisdiction == "US-NY"


def test_acoustic_only_refused_for_language():
    ledger = _ledger()
    record = _grant(ledger, scope=SCOPE_ACOUSTIC)
    assert ledger.validate(record.consent_ref, SCOPE_ACOUSTIC, now=NOW).allowed
    decision = ledger.validate(record.consent_ref, SCOPE_ACOUSTIC_LANGUAGE, now=NOW)
    assert not decision.allowed
    assert decision.reason == "scope_insufficient"


@pytest.mark.parametrize("ref", [None, "", "   "])
def test_missing_ref_refused(ref):
    decision = _ledger().validate(ref, now=NOW)
    assert not decision.allowed and decision.reason == "missing_ref"


def test_unknown_ref_refused():
    decision = _ledger().validate("no-such-ref", now=NOW)
    assert not decision.allowed and decision.reason == "unknown_ref"


def test_expired_ref_refused():
    ledger = _ledger()
    record = _grant(ledger, expires_at=NOW + 3600)
    assert ledger.validate(record.consent_ref, now=NOW + 3599).allowed
    decision = ledger.validate(record.consent_ref, now=NOW + 3600)
    assert not decision.allowed and decision.reason == "expired"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"scope": "everything"},
        {"subject_kind": "device"},
        {"subject_id": "  "},
        {"jurisdiction": ""},
        {"expires_at": NOW - 1},
    ],
)
def test_grant_refuses_bad_fields(kwargs):
    ledger = _ledger()
    with pytest.raises(ValueError):
        _grant(ledger, **kwargs)


def test_validate_refuses_unknown_required_scope():
    with pytest.raises(ValueError):
        _ledger().validate("x", required_scope="everything", now=NOW)


def test_duplicate_subject_grants_coexist():
    ledger = _ledger()
    first = _grant(ledger)
    second = _grant(ledger, scope=SCOPE_ACOUSTIC)
    assert first.consent_ref != second.consent_ref
    assert ledger.validate(first.consent_ref, now=NOW).allowed
    assert ledger.validate(second.consent_ref, now=NOW).allowed
    assert len(ledger.list_records(subject_id="user-123")) == 2
    assert len(ledger.list_records(subject_id="someone-else")) == 0


# -- revocation -----------------------------------------------------------


def test_revocation_effective_at_next_validation():
    ledger = _ledger()
    record = _grant(ledger)
    assert ledger.validate(record.consent_ref, now=NOW).allowed
    assert ledger.revoke(record.consent_ref, reason="user withdrew", now=NOW + 10)
    decision = ledger.validate(record.consent_ref, now=NOW + 11)
    assert not decision.allowed and decision.reason == "revoked"
    assert decision.record.revoke_reason == "user withdrew"


def test_revoke_is_idempotent_and_unknown_ref_raises():
    ledger = _ledger()
    record = _grant(ledger)
    assert ledger.revoke(record.consent_ref, now=NOW)
    assert not ledger.revoke(record.consent_ref, now=NOW + 1)
    with pytest.raises(KeyError):
        ledger.revoke("no-such-ref", now=NOW)


# -- persistence ----------------------------------------------------------


def test_records_survive_reopen(tmp_path):
    ledger = _ledger(tmp_path)
    record = _grant(ledger)
    ledger.close()
    reopened = _ledger(tmp_path)
    assert reopened.validate(record.consent_ref, now=NOW).allowed
    reopened.close()


def test_unopenable_path_raises(tmp_path):
    # A directory where the database file should be.
    with pytest.raises(ConsentLedgerError):
        ConsentLedger(str(tmp_path))


# -- adapter gate ---------------------------------------------------------


def _stream(ledger=None):
    return InAppMediaStream(
        call_id=CALL_ID, decoder=StubDecoder(), consent_ledger=ledger
    )


def test_adapter_accepts_valid_consent_and_keeps_scope():
    ledger = _ledger()
    record = _grant(ledger, scope=SCOPE_ACOUSTIC)
    stream = _stream(ledger)
    stream.handle_message(_hello(consent_ref=record.consent_ref))
    assert stream.is_started
    assert stream.consent_ref == record.consent_ref
    assert stream.consent_scope == SCOPE_ACOUSTIC


@pytest.mark.parametrize("extra", [{}, {"consent_ref": ""}, {"consent_ref": "nope"}])
def test_adapter_refuses_hello_without_valid_consent(extra):
    stream = _stream(_ledger())
    with pytest.raises(InAppError, match="consent"):
        stream.handle_message(_hello(**extra))
    assert not stream.is_started


def test_adapter_refuses_revoked_consent():
    ledger = _ledger()
    record = _grant(ledger)
    ledger.revoke(record.consent_ref)
    stream = _stream(ledger)
    with pytest.raises(InAppError, match="revoked"):
        stream.handle_message(_hello(consent_ref=record.consent_ref))
    assert not stream.is_started


def test_adapter_without_ledger_keeps_adr015_behaviour():
    # No ledger: consent_ref recorded, never validated, and the
    # scope stays None so nothing downstream mistakes the
    # recording for a check.
    stream = _stream(None)
    stream.handle_message(_hello(consent_ref="anything"))
    assert stream.is_started
    assert stream.consent_ref == "anything"
    assert stream.consent_scope is None


def test_adapter_refuses_when_ledger_unreachable():
    class BrokenLedger:
        def validate(self, *args, **kwargs):
            raise ConsentLedgerError("store down")

    stream = _stream(BrokenLedger())
    with pytest.raises(InAppError, match="consent check unavailable"):
        stream.handle_message(_hello(consent_ref="x"))
    assert not stream.is_started


# -- route ----------------------------------------------------------------

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

from shieldcall.pipeline import PipelineConfig  # noqa: E402
from shieldcall.runtime.runtime import SidecarRuntime  # noqa: E402
from shieldcall.serve.http_app import create_app  # noqa: E402

ROUTE_CALL_ID = "bbbbbbbb-cccc-dddd-eeee-0123456789ab"


def _client():
    cfg = PipelineConfig(channel=None)
    rt = SidecarRuntime(max_calls=4, pipeline_config=cfg)
    return TestClient(create_app(rt)), rt


def _route_close_code(c, url, send=None):
    with pytest.raises(WebSocketDisconnect) as excinfo:
        with c.websocket_connect(url) as ws:
            if send is not None:
                ws.send_json(send)
            ws.receive_json()
            ws.receive_json()
    return excinfo.value.code


def test_route_enforces_consent_when_env_set(monkeypatch, tmp_path):
    db_path = str(tmp_path / "consent.db")
    ledger = ConsentLedger(db_path)
    record = _grant(ledger)
    ledger.close()
    monkeypatch.setenv("SHIELDCALL_CONSENT_DB_PATH", db_path)
    c, _ = _client()
    c.post("/v1/calls", json={"call_id": ROUTE_CALL_ID})
    url = f"/v1/ingest/inapp?call_id={ROUTE_CALL_ID}"
    # No consent_ref: hello refused, stream never starts.
    assert _route_close_code(c, url, send=_hello()) == 4400
    # Unknown ref: same.
    assert _route_close_code(c, url, send=_hello(consent_ref="nope")) == 4400
    # Granted ref: hello accepted, stop closes cleanly. The
    # near-end leg needs no decoder, so this runs without
    # libopus.
    with c.websocket_connect(url) as ws:
        ws.send_json(
            _hello(track="near-end", consent_ref=record.consent_ref)
        )
        ws.send_json({"type": "stop"})
        ws.receive_json()
        with pytest.raises(WebSocketDisconnect) as excinfo:
            ws.receive_json()
        assert excinfo.value.code == 1000
    c.delete(f"/v1/calls/{ROUTE_CALL_ID}")


def test_route_refuses_connection_when_ledger_unopenable(monkeypatch, tmp_path):
    # Configured path is a directory: the ledger cannot open,
    # and the route must refuse rather than serve gateless.
    # Twice, so a cached failure cannot degrade to no ledger.
    monkeypatch.setenv("SHIELDCALL_CONSENT_DB_PATH", str(tmp_path))
    c, _ = _client()
    c.post("/v1/calls", json={"call_id": ROUTE_CALL_ID})
    url = f"/v1/ingest/inapp?call_id={ROUTE_CALL_ID}"
    for _ in range(2):
        with pytest.raises(WebSocketDisconnect) as excinfo:
            with c.websocket_connect(url) as ws:
                ws.receive_json()
        assert excinfo.value.code == 4503
    c.delete(f"/v1/calls/{ROUTE_CALL_ID}")
