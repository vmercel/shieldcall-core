"""Twilio adapter wired to the consent ledger (ADR-044).

Covers the adapter gate (consent_ref in start.customParameters,
validated at start when a ledger is supplied, recorded only
without one) and the /v1/ingest/twilio route turning enforcement
on via SHIELDCALL_CONSENT_DB_PATH, including the fail-closed
4503 when the configured ledger cannot be opened.
"""

from __future__ import annotations

import base64

import pytest

from shieldcall.governance.consent import (
    SCOPE_ACOUSTIC,
    ConsentLedger,
    ConsentLedgerError,
)
from shieldcall.ingest.twilio import TwilioError, TwilioMediaStream

CALL_ID = "CA11111111111111111111111111111111"
STREAM_SID = "MZ22222222222222222222222222222222"
NOW = 1_700_000_000.0
SILENCE_20MS = base64.b64encode(bytes([0xFF]) * 160).decode("ascii")


def _ledger():
    return ConsentLedger(":memory:")


def _grant(ledger, scope=SCOPE_ACOUSTIC, **kwargs):
    kwargs.setdefault("subject_kind", "number")
    kwargs.setdefault("subject_id", "+15551234567")
    kwargs.setdefault("jurisdiction", "US-NY")
    kwargs.setdefault("now", NOW)
    return ledger.grant(scope=scope, **kwargs)


def _connected():
    return {"event": "connected", "protocol": "Call", "version": "1.0.0"}


def _start(params=None):
    start = {
        "accountSid": "AC33333333333333333333333333333333",
        "streamSid": STREAM_SID,
        "callSid": CALL_ID,
        "tracks": ["inbound"],
        "mediaFormat": {
            "encoding": "audio/x-mulaw",
            "sampleRate": 8000,
            "channels": 1,
        },
    }
    if params is not None:
        start["customParameters"] = params
    return {
        "event": "start",
        "sequenceNumber": "1",
        "start": start,
        "streamSid": STREAM_SID,
    }


def _media():
    return {
        "event": "media",
        "sequenceNumber": "3",
        "media": {
            "track": "inbound",
            "chunk": "1",
            "timestamp": "0",
            "payload": SILENCE_20MS,
        },
        "streamSid": STREAM_SID,
    }


def _stop():
    return {
        "event": "stop",
        "stop": {"callSid": CALL_ID},
        "streamSid": STREAM_SID,
    }


# -- adapter ---------------------------------------------------------------


def test_valid_consent_ref_accepted_and_scope_kept():
    ledger = _ledger()
    record = _grant(ledger)
    stream = TwilioMediaStream(CALL_ID, consent_ledger=ledger)
    stream.handle_message(_connected())
    stream.handle_message(_start({"consent_ref": record.consent_ref}))
    assert stream.is_started
    assert stream.consent_ref == record.consent_ref
    assert stream.consent_scope == SCOPE_ACOUSTIC
    # Media flows after a consented start.
    frames = stream.handle_message(_media())
    assert len(frames) == 2


@pytest.mark.parametrize(
    "params",
    [None, {}, {"consent_ref": ""}, {"consent_ref": "nope"}],
)
def test_start_refused_without_valid_consent(params):
    stream = TwilioMediaStream(CALL_ID, consent_ledger=_ledger())
    stream.handle_message(_connected())
    with pytest.raises(TwilioError, match="consent"):
        stream.handle_message(_start(params))
    assert not stream.is_started
    assert stream.consent_ref is None
    assert stream.consent_scope is None
    # No session exists to fork into: media after the refusal is
    # refused as media-before-start and produces no frames.
    with pytest.raises(TwilioError, match="before start"):
        stream.handle_message(_media())
    assert stream.stats()["frames"] == 0


def test_start_refused_for_revoked_consent():
    ledger = _ledger()
    record = _grant(ledger)
    ledger.revoke(record.consent_ref)
    stream = TwilioMediaStream(CALL_ID, consent_ledger=ledger)
    with pytest.raises(TwilioError, match="revoked"):
        stream.handle_message(_start({"consent_ref": record.consent_ref}))
    assert not stream.is_started


def test_start_refused_when_ledger_unreachable():
    class BrokenLedger:
        def validate(self, *args, **kwargs):
            raise ConsentLedgerError("store down")

    stream = TwilioMediaStream(CALL_ID, consent_ledger=BrokenLedger())
    with pytest.raises(TwilioError, match="consent check unavailable"):
        stream.handle_message(_start({"consent_ref": "x"}))
    assert not stream.is_started


@pytest.mark.parametrize(
    "params",
    ["consent_ref=abc", ["consent_ref"], {"consent_ref": 42}],
)
def test_malformed_custom_parameters_refused(params):
    # Refused as a protocol error with or without a ledger: a
    # broken operator integration must not pass silently in the
    # recorded-only state either.
    for ledger in (None, _ledger()):
        stream = TwilioMediaStream(CALL_ID, consent_ledger=ledger)
        with pytest.raises(TwilioError, match="customParameters|consent_ref"):
            stream.handle_message(_start(params))
        assert not stream.is_started


def test_without_ledger_ref_recorded_not_validated():
    stream = TwilioMediaStream(CALL_ID)
    stream.handle_message(_start({"consent_ref": "anything"}))
    assert stream.is_started
    assert stream.consent_ref == "anything"
    # Scope stays None: the recording is not a check.
    assert stream.consent_scope is None


def test_without_ledger_no_parameters_still_starts():
    # ADR-008 behaviour: existing integrations send no consent
    # parameter and keep working while enforcement is off.
    stream = TwilioMediaStream(CALL_ID)
    stream.handle_message(_start())
    assert stream.is_started
    assert stream.consent_ref is None
    assert stream.consent_scope is None


def test_unrelated_custom_parameters_ignored_not_stored():
    ledger = _ledger()
    record = _grant(ledger)
    stream = TwilioMediaStream(CALL_ID, consent_ledger=ledger)
    stream.handle_message(
        _start({"consent_ref": record.consent_ref, "campaign": "spring"})
    )
    assert stream.is_started
    # Only the ref is kept; the rest of the operator's object is
    # not retained on the stream.
    assert not hasattr(stream, "custom_parameters")
    assert "spring" not in repr(vars(stream))


# -- route -----------------------------------------------------------------

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

from shieldcall.pipeline import PipelineConfig  # noqa: E402
from shieldcall.runtime.runtime import SidecarRuntime  # noqa: E402
from shieldcall.serve.http_app import create_app  # noqa: E402


def _client():
    cfg = PipelineConfig(channel=None)
    rt = SidecarRuntime(max_calls=4, pipeline_config=cfg)
    return TestClient(create_app(rt)), rt


def _route_close_code(c, url, sends):
    with pytest.raises(WebSocketDisconnect) as excinfo:
        with c.websocket_connect(url) as ws:
            for msg in sends:
                ws.send_json(msg)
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
    c.post("/v1/calls", json={"call_id": CALL_ID})
    url = f"/v1/ingest/twilio?call_id={CALL_ID}"
    # No consent_ref: start refused, stream never starts.
    assert _route_close_code(c, url, [_connected(), _start({})]) == 4400
    # Unknown ref: same.
    assert (
        _route_close_code(c, url, [_connected(), _start({"consent_ref": "nope"})])
        == 4400
    )
    # Granted ref: start accepted, media answered, stop closes
    # cleanly.
    with c.websocket_connect(url) as ws:
        ws.send_json(_connected())
        ws.send_json(_start({"consent_ref": record.consent_ref}))
        ws.send_json(_media())
        ws.receive_json()
        ws.send_json(_stop())
        ws.receive_json()
        with pytest.raises(WebSocketDisconnect) as excinfo:
            ws.receive_json()
        assert excinfo.value.code == 1000
    c.delete(f"/v1/calls/{CALL_ID}")


def test_route_refuses_connection_when_ledger_unopenable(monkeypatch, tmp_path):
    # Configured path is a directory: the route must refuse
    # rather than serve gateless. Twice, so a cached failure
    # cannot degrade to no ledger.
    monkeypatch.setenv("SHIELDCALL_CONSENT_DB_PATH", str(tmp_path))
    c, _ = _client()
    c.post("/v1/calls", json={"call_id": CALL_ID})
    url = f"/v1/ingest/twilio?call_id={CALL_ID}"
    for _ in range(2):
        with pytest.raises(WebSocketDisconnect) as excinfo:
            with c.websocket_connect(url) as ws:
                ws.receive_json()
        assert excinfo.value.code == 4503
    c.delete(f"/v1/calls/{CALL_ID}")


def test_route_without_env_keeps_adr008_behaviour(monkeypatch):
    monkeypatch.delenv("SHIELDCALL_CONSENT_DB_PATH", raising=False)
    c, _ = _client()
    c.post("/v1/calls", json={"call_id": CALL_ID})
    url = f"/v1/ingest/twilio?call_id={CALL_ID}"
    with c.websocket_connect(url) as ws:
        ws.send_json(_connected())
        ws.send_json(_start({}))
        ws.send_json(_media())
        ws.receive_json()
        ws.send_json(_stop())
        ws.receive_json()
        with pytest.raises(WebSocketDisconnect) as excinfo:
            ws.receive_json()
        assert excinfo.value.code == 1000
    c.delete(f"/v1/calls/{CALL_ID}")
