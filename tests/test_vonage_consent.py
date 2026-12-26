"""Vonage adapter wired to the consent ledger (ADR-047).

Covers the adapter gate (consent_ref as an NCCO header flattened
into websocket:connected, validated at connected when a ledger
is supplied, re-validated on reconnect, recorded only without
one) and the /v1/ingest/vonage route turning enforcement on via
SHIELDCALL_CONSENT_DB_PATH, including the fail-closed 4503 when
the configured ledger cannot be opened.
"""

from __future__ import annotations

import struct

import pytest

from shieldcall.governance.consent import (
    SCOPE_ACOUSTIC,
    SCOPE_ACOUSTIC_LANGUAGE,
    ConsentLedger,
    ConsentLedgerError,
)
from shieldcall.ingest.vonage import VonageError, VonageMediaStream

CALL_ID = "aaaaaaaa-bbbb-cccc-dddd-0123456789ab"
NOW = 1_700_000_000.0
# 20 ms of L16 silence at 8 kHz: 160 samples, 320 bytes.
SILENCE_20MS = struct.pack("<160h", *([0] * 160))


def _ledger():
    return ConsentLedger(":memory:")


def _grant(ledger, scope=SCOPE_ACOUSTIC, **kwargs):
    kwargs.setdefault("subject_kind", "number")
    kwargs.setdefault("subject_id", "+13122123456")
    kwargs.setdefault("jurisdiction", "US-IL")
    kwargs.setdefault("now", NOW)
    return ledger.grant(scope=scope, **kwargs)


def _connected(**extra):
    msg = {"event": "websocket:connected", "content-type": "audio/l16;rate=8000"}
    msg.update(extra)
    return msg


# -- adapter ---------------------------------------------------------------


def test_valid_consent_ref_accepted_and_scope_kept():
    ledger = _ledger()
    record = _grant(ledger)
    stream = VonageMediaStream(CALL_ID, consent_ledger=ledger)
    stream.handle_message(_connected(consent_ref=record.consent_ref))
    assert stream.is_started
    assert stream.consent_ref == record.consent_ref
    assert stream.consent_scope == SCOPE_ACOUSTIC
    # Audio flows after a consented connected.
    frames = stream.handle_audio(SILENCE_20MS)
    assert len(frames) == 2


def test_acoustic_language_scope_kept():
    ledger = _ledger()
    record = _grant(ledger, scope=SCOPE_ACOUSTIC_LANGUAGE)
    stream = VonageMediaStream(CALL_ID, consent_ledger=ledger)
    stream.handle_message(_connected(consent_ref=record.consent_ref))
    assert stream.consent_scope == SCOPE_ACOUSTIC_LANGUAGE


@pytest.mark.parametrize("extra", [{}, {"consent_ref": ""}, {"consent_ref": "nope"}])
def test_connected_refused_without_valid_consent(extra):
    stream = VonageMediaStream(CALL_ID, consent_ledger=_ledger())
    with pytest.raises(VonageError, match="consent"):
        stream.handle_message(_connected(**extra))
    assert not stream.is_started
    assert stream.consent_ref is None
    assert stream.consent_scope is None
    # No session exists to fork into: audio after the refusal is
    # refused as audio-before-connected and produces no frames.
    with pytest.raises(VonageError, match="before websocket:connected"):
        stream.handle_audio(SILENCE_20MS)
    assert stream.stats()["frames"] == 0


def test_connected_refused_for_revoked_consent():
    ledger = _ledger()
    record = _grant(ledger)
    ledger.revoke(record.consent_ref)
    stream = VonageMediaStream(CALL_ID, consent_ledger=ledger)
    with pytest.raises(VonageError, match="revoked"):
        stream.handle_message(_connected(consent_ref=record.consent_ref))
    assert not stream.is_started


def test_connected_refused_for_expired_consent():
    ledger = _ledger()
    record = _grant(ledger, expires_at=NOW + 60)
    stream = VonageMediaStream(CALL_ID, consent_ledger=ledger)
    with pytest.raises(VonageError, match="expired"):
        stream.handle_message(_connected(consent_ref=record.consent_ref))
    assert not stream.is_started


def test_connected_refused_when_ledger_unreachable():
    class BrokenLedger:
        def validate(self, *args, **kwargs):
            raise ConsentLedgerError("store down")

    stream = VonageMediaStream(CALL_ID, consent_ledger=BrokenLedger())
    with pytest.raises(VonageError, match="consent check unavailable"):
        stream.handle_message(_connected(consent_ref="x"))
    assert not stream.is_started


@pytest.mark.parametrize("bad_ref", [42, ["abc"], {"ref": "abc"}, True])
def test_non_string_consent_ref_refused(bad_ref):
    # Refused as a protocol error with or without a ledger: a
    # broken operator integration must not pass silently in the
    # recorded-only state either.
    for ledger in (None, _ledger()):
        stream = VonageMediaStream(CALL_ID, consent_ledger=ledger)
        with pytest.raises(VonageError, match="consent_ref"):
            stream.handle_message(_connected(consent_ref=bad_ref))
        assert not stream.is_started


def test_without_ledger_ref_recorded_not_validated():
    stream = VonageMediaStream(CALL_ID)
    stream.handle_message(_connected(consent_ref="anything"))
    assert stream.is_started
    assert stream.consent_ref == "anything"
    # Scope stays None: the recording is not a check.
    assert stream.consent_scope is None


def test_without_ledger_no_headers_still_starts():
    # ADR-012 behaviour: existing integrations send no consent
    # header and keep working while enforcement is off.
    stream = VonageMediaStream(CALL_ID)
    stream.handle_message(_connected())
    assert stream.is_started
    assert stream.consent_ref is None
    assert stream.consent_scope is None


def test_consent_ref_kept_out_of_headers_dict():
    ledger = _ledger()
    record = _grant(ledger)
    stream = VonageMediaStream(CALL_ID, consent_ledger=ledger)
    stream.handle_message(
        _connected(consent_ref=record.consent_ref, **{"caller-id": "447700900123"})
    )
    assert stream.is_started
    # Other headers keep their ADR-012 audit recording; the ref
    # lives only on consent_ref, not in the generic dict.
    assert stream.headers == {"caller-id": "447700900123"}


# -- reconnect -------------------------------------------------------------


def test_fresh_instance_reconnect_connected_validated():
    # The route creates a fresh instance per connection, so a
    # reconnect normally arrives as the first connected message,
    # carrying reconnect_attempt. It is a new session open and
    # is gated the same way.
    ledger = _ledger()
    record = _grant(ledger)
    stream = VonageMediaStream(CALL_ID, consent_ledger=ledger)
    stream.handle_message(
        _connected(consent_ref=record.consent_ref, reconnect_attempt=1)
    )
    assert stream.is_started
    frames = stream.handle_audio(SILENCE_20MS)
    assert frames[0].discontinuous is True

    refused = VonageMediaStream(CALL_ID, consent_ledger=ledger)
    with pytest.raises(VonageError, match="consent"):
        refused.handle_message(_connected(reconnect_attempt=1))
    assert not refused.is_started


def test_reconnect_same_ref_revalidated_and_accepted():
    ledger = _ledger()
    record = _grant(ledger)
    stream = VonageMediaStream(CALL_ID, consent_ledger=ledger)
    stream.handle_message(_connected(consent_ref=record.consent_ref))
    stream.handle_audio(SILENCE_20MS)
    stream.handle_message(
        _connected(consent_ref=record.consent_ref, reconnect_attempt=1)
    )
    assert stream.is_started
    assert not stream.is_finished
    assert stream.stats()["reconnects"] == 1
    assert stream.consent_ref == record.consent_ref


def test_reconnect_after_revocation_refused_and_stream_finished():
    # Revocation takes effect at the next session open
    # (TDD 14.2), and a reconnect is one. The stream finishes
    # rather than scoring further audio under a record that no
    # longer holds.
    ledger = _ledger()
    record = _grant(ledger)
    stream = VonageMediaStream(CALL_ID, consent_ledger=ledger)
    stream.handle_message(_connected(consent_ref=record.consent_ref))
    stream.handle_audio(SILENCE_20MS)
    ledger.revoke(record.consent_ref)
    with pytest.raises(VonageError, match="revoked"):
        stream.handle_message(
            _connected(consent_ref=record.consent_ref, reconnect_attempt=1)
        )
    assert stream.is_finished
    with pytest.raises(VonageError, match="after the stream finished"):
        stream.handle_audio(SILENCE_20MS)


@pytest.mark.parametrize("with_ledger", [True, False])
def test_reconnect_with_changed_ref_refused(with_ledger):
    # The NCCO headers are fixed for the call: a reconnect
    # presenting another record, even a valid one, is not the
    # session that was opened.
    ledger = _ledger()
    first = _grant(ledger)
    second = _grant(ledger, subject_id="+15551234567")
    stream = VonageMediaStream(
        CALL_ID, consent_ledger=ledger if with_ledger else None
    )
    stream.handle_message(_connected(consent_ref=first.consent_ref))
    with pytest.raises(VonageError, match="consent_ref changed"):
        stream.handle_message(
            _connected(consent_ref=second.consent_ref, reconnect_attempt=1)
        )
    assert stream.is_finished


@pytest.mark.parametrize("with_ledger", [True, False])
def test_reconnect_with_dropped_ref_refused(with_ledger):
    ledger = _ledger()
    record = _grant(ledger)
    stream = VonageMediaStream(
        CALL_ID, consent_ledger=ledger if with_ledger else None
    )
    stream.handle_message(_connected(consent_ref=record.consent_ref))
    with pytest.raises(VonageError, match="consent_ref changed"):
        stream.handle_message(_connected(reconnect_attempt=1))
    assert stream.is_finished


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


def _route_close_code(c, url, send):
    # The route sends an error JSON before closing with 4400, so
    # the first receive returns that JSON and only the second
    # raises WebSocketDisconnect.
    with pytest.raises(WebSocketDisconnect) as excinfo:
        with c.websocket_connect(url) as ws:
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
    c.post("/v1/calls", json={"call_id": CALL_ID})
    url = f"/v1/ingest/vonage?call_id={CALL_ID}"
    # No consent_ref: connected refused, stream never starts.
    assert _route_close_code(c, url, _connected()) == 4400
    # Unknown ref: same.
    assert _route_close_code(c, url, _connected(consent_ref="nope")) == 4400
    # Granted ref: connected accepted, audio answered.
    with c.websocket_connect(url) as ws:
        ws.send_json(_connected(consent_ref=record.consent_ref))
        ws.send_bytes(SILENCE_20MS)
        ev = ws.receive_json()
        assert ev["type"] == "event"
        assert ev["call_id"] == CALL_ID
    c.delete(f"/v1/calls/{CALL_ID}")


def test_route_refuses_connection_when_ledger_unopenable(monkeypatch, tmp_path):
    # Configured path is a directory: the route must refuse
    # rather than serve gateless. Twice, so a cached failure
    # cannot degrade to no ledger.
    monkeypatch.setenv("SHIELDCALL_CONSENT_DB_PATH", str(tmp_path))
    c, _ = _client()
    c.post("/v1/calls", json={"call_id": CALL_ID})
    url = f"/v1/ingest/vonage?call_id={CALL_ID}"
    for _ in range(2):
        with pytest.raises(WebSocketDisconnect) as excinfo:
            with c.websocket_connect(url) as ws:
                ws.receive_json()
        assert excinfo.value.code == 4503
    c.delete(f"/v1/calls/{CALL_ID}")


def test_route_without_env_keeps_adr012_behaviour(monkeypatch):
    monkeypatch.delenv("SHIELDCALL_CONSENT_DB_PATH", raising=False)
    c, _ = _client()
    c.post("/v1/calls", json={"call_id": CALL_ID})
    url = f"/v1/ingest/vonage?call_id={CALL_ID}"
    with c.websocket_connect(url) as ws:
        ws.send_json(_connected())
        ws.send_bytes(SILENCE_20MS)
        ev = ws.receive_json()
        assert ev["type"] == "event"
        assert ev["call_id"] == CALL_ID
    c.delete(f"/v1/calls/{CALL_ID}")
