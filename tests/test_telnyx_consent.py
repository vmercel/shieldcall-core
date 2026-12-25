"""Telnyx adapter wired to the consent ledger (ADR-046).

Covers the adapter gate (consent_ref in start.custom_parameters,
validated at start when a ledger is supplied and bound to a number
on the call, recorded only without one) and the
/v1/ingest/telnyx route turning enforcement on via
SHIELDCALL_CONSENT_DB_PATH, including the fail-closed 4503 when
the configured ledger cannot be opened.
"""

from __future__ import annotations

import base64

import pytest

from shieldcall.governance.consent import (
    SCOPE_ACOUSTIC,
    ConsentLedger,
    ConsentLedgerError,
)
from shieldcall.ingest.telnyx import TelnyxError, TelnyxMediaStream

CALL_ID = "v2:T02llQxIyaRkhfRKxgAP8nY511EhFLizdvdUKJiSw8d6A9BborherQ"
STREAM_ID = "32DE0DEA-53CB-4B21-89A4-9E1819C043BC"
FROM_NUMBER = "+13122010094"
TO_NUMBER = "+13122123456"
NOW = 1_700_000_000.0
SILENCE_20MS = base64.b64encode(bytes([0xFF]) * 160).decode("ascii")


def _ledger():
    return ConsentLedger(":memory:")


def _grant(ledger, scope=SCOPE_ACOUSTIC, **kwargs):
    kwargs.setdefault("subject_kind", "number")
    kwargs.setdefault("subject_id", TO_NUMBER)
    kwargs.setdefault("jurisdiction", "US-IL")
    kwargs.setdefault("now", NOW)
    return ledger.grant(scope=scope, **kwargs)


def _connected():
    return {"event": "connected", "version": "1.0.0"}


def _start(params=None, from_number=FROM_NUMBER, to_number=TO_NUMBER):
    start = {
        "user_id": "3E6F995F-85F7-4705-9741-53B116D28237",
        "call_control_id": CALL_ID,
        "call_session_id": "ff55a038-6f5d-11ef-9692-02420aeffb1f",
        "from": from_number,
        "to": to_number,
        "tags": ["TAG1"],
        "client_state": "aGF2ZSBhIG5pY2UgZGF5ID1d",
        "media_format": {
            "encoding": "PCMU",
            "sample_rate": 8000,
            "channels": 1,
        },
    }
    if params is not None:
        start["custom_parameters"] = params
    return {
        "event": "start",
        "sequence_number": "1",
        "start": start,
        "stream_id": STREAM_ID,
    }


def _media():
    return {
        "event": "media",
        "sequence_number": "4",
        "media": {
            "track": "inbound",
            "chunk": "1",
            "timestamp": "0",
            "payload": SILENCE_20MS,
        },
        "stream_id": STREAM_ID,
    }


def _stop():
    return {
        "event": "stop",
        "sequence_number": "5",
        "stop": {"call_control_id": CALL_ID},
        "stream_id": STREAM_ID,
    }


# -- adapter ---------------------------------------------------------------


@pytest.mark.parametrize(
    "params_for",
    [
        lambda ref: {"consent_ref": ref},
        lambda ref: [{"name": "consent_ref", "value": ref}],
    ],
)
def test_valid_consent_ref_accepted_and_scope_kept(params_for):
    ledger = _ledger()
    record = _grant(ledger)
    stream = TelnyxMediaStream(CALL_ID, consent_ledger=ledger)
    stream.handle_message(_connected())
    stream.handle_message(_start(params_for(record.consent_ref)))
    assert stream.is_started
    assert stream.consent_ref == record.consent_ref
    assert stream.consent_scope == SCOPE_ACOUSTIC
    # Media flows after a consented start.
    frames = stream.handle_message(_media())
    assert len(frames) == 2


@pytest.mark.parametrize("subject_id", [FROM_NUMBER, TO_NUMBER])
def test_record_bound_to_either_leg(subject_id):
    ledger = _ledger()
    record = _grant(ledger, subject_id=subject_id)
    stream = TelnyxMediaStream(CALL_ID, consent_ledger=ledger)
    stream.handle_message(_start({"consent_ref": record.consent_ref}))
    assert stream.is_started


def test_number_formatting_differences_tolerated():
    ledger = _ledger()
    record = _grant(ledger, subject_id="+1 (312) 212-3456")
    stream = TelnyxMediaStream(CALL_ID, consent_ledger=ledger)
    stream.handle_message(_start({"consent_ref": record.consent_ref}))
    assert stream.is_started


@pytest.mark.parametrize(
    "params",
    [None, {}, {"consent_ref": ""}, {"consent_ref": "nope"}, []],
)
def test_start_refused_without_valid_consent(params):
    stream = TelnyxMediaStream(CALL_ID, consent_ledger=_ledger())
    stream.handle_message(_connected())
    with pytest.raises(TelnyxError, match="consent"):
        stream.handle_message(_start(params))
    assert not stream.is_started
    assert stream.consent_ref is None
    assert stream.consent_scope is None
    # No session exists to fork into: media after the refusal is
    # refused as media-before-start and produces no frames.
    with pytest.raises(TelnyxError, match="before start"):
        stream.handle_message(_media())
    assert stream.stats()["frames"] == 0


def test_start_refused_for_revoked_consent():
    ledger = _ledger()
    record = _grant(ledger)
    ledger.revoke(record.consent_ref)
    stream = TelnyxMediaStream(CALL_ID, consent_ledger=ledger)
    with pytest.raises(TelnyxError, match="revoked"):
        stream.handle_message(_start({"consent_ref": record.consent_ref}))
    assert not stream.is_started


def test_valid_ref_for_number_not_on_call_refused():
    # The binding Twilio could not make (ADR-044): Telnyx start
    # carries both numbers, so one person's ref on another
    # person's call opens nothing.
    ledger = _ledger()
    record = _grant(ledger, subject_id="+15551234567")
    stream = TelnyxMediaStream(CALL_ID, consent_ledger=ledger)
    with pytest.raises(TelnyxError, match="subject_mismatch"):
        stream.handle_message(_start({"consent_ref": record.consent_ref}))
    assert not stream.is_started
    with pytest.raises(TelnyxError, match="before start"):
        stream.handle_message(_media())


def test_app_account_record_refused():
    # Nothing in a Telnyx start can bind an app account.
    ledger = _ledger()
    record = _grant(
        ledger, subject_kind="app_account", subject_id="user-123"
    )
    stream = TelnyxMediaStream(CALL_ID, consent_ledger=ledger)
    with pytest.raises(TelnyxError, match="subject_mismatch"):
        stream.handle_message(_start({"consent_ref": record.consent_ref}))
    assert not stream.is_started


def test_start_without_numbers_refused_with_ledger():
    ledger = _ledger()
    record = _grant(ledger)
    stream = TelnyxMediaStream(CALL_ID, consent_ledger=ledger)
    with pytest.raises(TelnyxError, match="subject_mismatch"):
        stream.handle_message(
            _start(
                {"consent_ref": record.consent_ref},
                from_number=None,
                to_number=None,
            )
        )
    assert not stream.is_started


def test_national_format_does_not_match_e164_record():
    ledger = _ledger()
    record = _grant(ledger)
    stream = TelnyxMediaStream(CALL_ID, consent_ledger=ledger)
    with pytest.raises(TelnyxError, match="subject_mismatch"):
        stream.handle_message(
            _start(
                {"consent_ref": record.consent_ref},
                from_number="3122010094",
                to_number="3122123456",
            )
        )
    assert not stream.is_started


def test_start_refused_when_ledger_unreachable():
    class BrokenLedger:
        def validate(self, *args, **kwargs):
            raise ConsentLedgerError("store down")

    stream = TelnyxMediaStream(CALL_ID, consent_ledger=BrokenLedger())
    with pytest.raises(TelnyxError, match="consent check unavailable"):
        stream.handle_message(_start({"consent_ref": "x"}))
    assert not stream.is_started


@pytest.mark.parametrize(
    "params",
    [
        "consent_ref=abc",
        {"consent_ref": 42},
        [{"name": "consent_ref", "value": 42}],
        [{"name": "consent_ref"}],
        ["consent_ref"],
        [
            {"name": "consent_ref", "value": "a"},
            {"name": "consent_ref", "value": "b"},
        ],
    ],
)
def test_malformed_custom_parameters_refused(params):
    # Refused as a protocol error with or without a ledger: a
    # broken operator integration must not pass silently in the
    # recorded-only state either.
    for ledger in (None, _ledger()):
        stream = TelnyxMediaStream(CALL_ID, consent_ledger=ledger)
        with pytest.raises(TelnyxError, match="custom_parameters|consent_ref"):
            stream.handle_message(_start(params))
        assert not stream.is_started


def test_without_ledger_ref_recorded_not_validated():
    stream = TelnyxMediaStream(CALL_ID)
    stream.handle_message(_start({"consent_ref": "anything"}))
    assert stream.is_started
    assert stream.consent_ref == "anything"
    # Scope stays None: the recording is not a check.
    assert stream.consent_scope is None


def test_without_ledger_no_parameters_still_starts():
    # ADR-011 behaviour: existing integrations send no consent
    # parameter and keep working while enforcement is off.
    stream = TelnyxMediaStream(CALL_ID)
    stream.handle_message(_start())
    assert stream.is_started
    assert stream.consent_ref is None
    assert stream.consent_scope is None


def test_unrelated_custom_parameters_ignored_not_stored():
    ledger = _ledger()
    record = _grant(ledger)
    stream = TelnyxMediaStream(CALL_ID, consent_ledger=ledger)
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
    url = f"/v1/ingest/telnyx?call_id={CALL_ID}"
    # No consent_ref: start refused, stream never starts.
    assert _route_close_code(c, url, [_connected(), _start({})]) == 4400
    # Unknown ref: same.
    assert (
        _route_close_code(c, url, [_connected(), _start({"consent_ref": "nope"})])
        == 4400
    )
    # Granted, leg-bound ref: start accepted, media answered,
    # stop closes cleanly. Two media payloads, as in the Telnyx
    # route test: one 20 ms payload does not fill the pipeline's
    # 25 ms analysis window.
    with c.websocket_connect(url) as ws:
        ws.send_json(_connected())
        ws.send_json(_start({"consent_ref": record.consent_ref}))
        ws.send_json(_media())
        ws.receive_json()
        ws.send_json(
            {
                "event": "media",
                "sequence_number": "5",
                "media": {
                    "track": "inbound",
                    "chunk": "2",
                    "timestamp": "160",
                    "payload": SILENCE_20MS,
                },
                "stream_id": STREAM_ID,
            }
        )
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
    url = f"/v1/ingest/telnyx?call_id={CALL_ID}"
    for _ in range(2):
        with pytest.raises(WebSocketDisconnect) as excinfo:
            with c.websocket_connect(url) as ws:
                ws.receive_json()
        assert excinfo.value.code == 4503
    c.delete(f"/v1/calls/{CALL_ID}")


def test_route_without_env_keeps_adr011_behaviour(monkeypatch):
    monkeypatch.delenv("SHIELDCALL_CONSENT_DB_PATH", raising=False)
    c, _ = _client()
    c.post("/v1/calls", json={"call_id": CALL_ID})
    url = f"/v1/ingest/telnyx?call_id={CALL_ID}"
    with c.websocket_connect(url) as ws:
        ws.send_json(_connected())
        ws.send_json(_start({}))
        ws.send_json(_media())
        ws.receive_json()
        ws.send_json(
            {
                "event": "media",
                "sequence_number": "5",
                "media": {
                    "track": "inbound",
                    "chunk": "2",
                    "timestamp": "160",
                    "payload": SILENCE_20MS,
                },
                "stream_id": STREAM_ID,
            }
        )
        ws.receive_json()
        ws.send_json(_stop())
        ws.receive_json()
        with pytest.raises(WebSocketDisconnect) as excinfo:
            ws.receive_json()
        assert excinfo.value.code == 1000
    c.delete(f"/v1/calls/{CALL_ID}")
