"""FreeSWITCH adapter wired to the consent ledger (ADR-050).

Covers the adapter gate (consent_ref in the metadata object,
validated at the first text frame when a ledger is supplied,
recorded only without one, later text frames never re-checked)
and the /v1/ingest/freeswitch route turning enforcement on via
SHIELDCALL_CONSENT_DB_PATH, including the fail-closed 4503 when
the configured ledger cannot be opened.
"""

from __future__ import annotations

import json
import struct

import pytest

from shieldcall.governance.consent import (
    SCOPE_ACOUSTIC,
    SCOPE_ACOUSTIC_LANGUAGE,
    ConsentLedger,
    ConsentLedgerError,
)
from shieldcall.ingest.freeswitch import FreeSwitchError, FreeSwitchMediaStream

CALL_ID = "aaaaaaaa-bbbb-cccc-dddd-0123456789ab"
NOW = 1_700_000_000.0
# 20 ms of L16 silence at 8 kHz mono: 160 samples, 320 bytes.
SILENCE_20MS = struct.pack("<160h", *([0] * 160))


def _ledger():
    return ConsentLedger(":memory:")


def _grant(ledger, scope=SCOPE_ACOUSTIC, **kwargs):
    kwargs.setdefault("subject_kind", "number")
    kwargs.setdefault("subject_id", "+13122123456")
    kwargs.setdefault("jurisdiction", "US-IL")
    kwargs.setdefault("now", NOW)
    return ledger.grant(scope=scope, **kwargs)


def _metadata(**extra):
    msg = {"sample_rate": 8000, "mix_type": "mono"}
    msg.update(extra)
    return json.dumps(msg)


# -- adapter ---------------------------------------------------------------


def test_valid_consent_ref_accepted_and_scope_kept():
    ledger = _ledger()
    record = _grant(ledger)
    stream = FreeSwitchMediaStream(CALL_ID, consent_ledger=ledger)
    stream.handle_text(_metadata(consent_ref=record.consent_ref))
    assert stream.is_started
    assert stream.consent_ref == record.consent_ref
    assert stream.consent_scope == SCOPE_ACOUSTIC
    # Audio flows after a consented metadata frame.
    frames = stream.handle_audio(SILENCE_20MS)
    assert len(frames) == 2


def test_acoustic_language_scope_kept():
    ledger = _ledger()
    record = _grant(ledger, scope=SCOPE_ACOUSTIC_LANGUAGE)
    stream = FreeSwitchMediaStream(CALL_ID, consent_ledger=ledger)
    stream.handle_text(_metadata(consent_ref=record.consent_ref))
    assert stream.consent_scope == SCOPE_ACOUSTIC_LANGUAGE


@pytest.mark.parametrize("extra", [{}, {"consent_ref": ""}, {"consent_ref": "nope"}])
def test_metadata_refused_without_valid_consent(extra):
    stream = FreeSwitchMediaStream(CALL_ID, consent_ledger=_ledger())
    with pytest.raises(FreeSwitchError, match="consent"):
        stream.handle_text(_metadata(**extra))
    assert not stream.is_started
    assert stream.consent_ref is None
    assert stream.consent_scope is None
    assert stream.metadata == {}
    # No session exists to fork into: audio after the refusal is
    # refused as audio before metadata and produces no frames.
    with pytest.raises(FreeSwitchError, match="before the metadata"):
        stream.handle_audio(SILENCE_20MS)
    assert stream.stats()["frames"] == 0


def test_metadata_refused_for_revoked_consent():
    ledger = _ledger()
    record = _grant(ledger)
    ledger.revoke(record.consent_ref)
    stream = FreeSwitchMediaStream(CALL_ID, consent_ledger=ledger)
    with pytest.raises(FreeSwitchError, match="revoked"):
        stream.handle_text(_metadata(consent_ref=record.consent_ref))
    assert not stream.is_started


def test_metadata_refused_for_expired_consent():
    ledger = _ledger()
    record = _grant(ledger, expires_at=NOW + 60)
    stream = FreeSwitchMediaStream(CALL_ID, consent_ledger=ledger)
    with pytest.raises(FreeSwitchError, match="expired"):
        stream.handle_text(_metadata(consent_ref=record.consent_ref))
    assert not stream.is_started


def test_metadata_refused_when_ledger_unreachable():
    class BrokenLedger:
        def validate(self, *args, **kwargs):
            raise ConsentLedgerError("store down")

    stream = FreeSwitchMediaStream(CALL_ID, consent_ledger=BrokenLedger())
    with pytest.raises(FreeSwitchError, match="consent check unavailable"):
        stream.handle_text(_metadata(consent_ref="x"))
    assert not stream.is_started


@pytest.mark.parametrize("bad_ref", [42, ["abc"], {"ref": "abc"}, True])
def test_non_string_consent_ref_refused(bad_ref):
    # Refused as a protocol error with or without a ledger: a
    # broken operator integration must not pass silently in the
    # recorded-only state either.
    for ledger in (None, _ledger()):
        stream = FreeSwitchMediaStream(CALL_ID, consent_ledger=ledger)
        with pytest.raises(FreeSwitchError, match="consent_ref"):
            stream.handle_text(_metadata(consent_ref=bad_ref))
        assert not stream.is_started


def test_without_ledger_ref_recorded_not_validated():
    stream = FreeSwitchMediaStream(CALL_ID)
    stream.handle_text(_metadata(consent_ref="anything"))
    assert stream.is_started
    assert stream.consent_ref == "anything"
    # Scope stays None: the recording is not a check.
    assert stream.consent_scope is None


def test_without_ledger_no_ref_still_starts():
    # ADR-014 behaviour: existing integrations send no consent
    # ref and keep working while enforcement is off.
    stream = FreeSwitchMediaStream(CALL_ID)
    stream.handle_text(_metadata())
    assert stream.is_started
    assert stream.consent_ref is None
    assert stream.consent_scope is None


def test_consent_ref_kept_out_of_metadata_dict():
    ledger = _ledger()
    record = _grant(ledger)
    stream = FreeSwitchMediaStream(CALL_ID, consent_ledger=ledger)
    stream.handle_text(
        _metadata(consent_ref=record.consent_ref, caller="447700900123")
    )
    assert stream.is_started
    # Other fields keep their ADR-014 audit recording; the ref
    # lives only on consent_ref, not in the generic dict.
    assert stream.metadata == {
        "sample_rate": 8000,
        "mix_type": "mono",
        "caller": "447700900123",
    }


def test_refused_metadata_then_corrected_frame_accepted():
    # A refused frame moves no state, so the same instance can
    # still be opened by a corrected metadata frame.
    ledger = _ledger()
    record = _grant(ledger)
    stream = FreeSwitchMediaStream(CALL_ID, consent_ledger=ledger)
    with pytest.raises(FreeSwitchError, match="consent"):
        stream.handle_text(_metadata())
    stream.handle_text(_metadata(consent_ref=record.consent_ref))
    assert stream.is_started
    assert stream.consent_ref == record.consent_ref


# -- later frames and the next fork start ----------------------------------


def test_revocation_after_open_not_rechecked_until_next_fork():
    # Revocation takes effect at the next session open
    # (TDD 14.2). Later text frames have no defined shape and are
    # never parsed, so one carrying a different consent_ref is
    # ignored and the live stream keeps flowing; the next fork
    # start, a fresh instance, is refused.
    ledger = _ledger()
    record = _grant(ledger)
    stream = FreeSwitchMediaStream(CALL_ID, consent_ledger=ledger)
    stream.handle_text(_metadata(consent_ref=record.consent_ref))
    stream.handle_audio(SILENCE_20MS)
    ledger.revoke(record.consent_ref)
    stream.handle_text(json.dumps({"consent_ref": "something-else"}))
    assert stream.consent_ref == record.consent_ref
    assert len(stream.handle_audio(SILENCE_20MS)) == 2

    refused = FreeSwitchMediaStream(CALL_ID, consent_ledger=ledger)
    with pytest.raises(FreeSwitchError, match="revoked"):
        refused.handle_text(_metadata(consent_ref=record.consent_ref))
    assert not refused.is_started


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


def _route_close_code(c, url, send_text):
    # The route sends nothing back (ADR-014 item 10), so the
    # first receive raises WebSocketDisconnect directly.
    with pytest.raises(WebSocketDisconnect) as excinfo:
        with c.websocket_connect(url) as ws:
            ws.send_text(send_text)
            ws.receive_json()
    return excinfo.value.code


def test_route_enforces_consent_when_env_set(monkeypatch, tmp_path):
    db_path = str(tmp_path / "consent.db")
    ledger = ConsentLedger(db_path)
    record = _grant(ledger)
    ledger.close()
    monkeypatch.setenv("SHIELDCALL_CONSENT_DB_PATH", db_path)
    c, rt = _client()
    c.post("/v1/calls", json={"call_id": CALL_ID})
    url = f"/v1/ingest/freeswitch?call_id={CALL_ID}"
    # No consent_ref: metadata refused, stream never starts.
    assert _route_close_code(c, url, _metadata()) == 4400
    # Unknown ref: same.
    assert _route_close_code(c, url, _metadata(consent_ref="nope")) == 4400
    sess = rt.get_call(CALL_ID)
    assert sess is not None
    assert sess.frames == 0
    # Granted ref: metadata accepted, audio flows into the session.
    with c.websocket_connect(url) as ws:
        ws.send_text(_metadata(consent_ref=record.consent_ref))
        ws.send_bytes(SILENCE_20MS)
        ws.send_bytes(SILENCE_20MS)
    assert sess.frames > 0
    c.delete(f"/v1/calls/{CALL_ID}")


def test_route_refuses_connection_when_ledger_unopenable(monkeypatch, tmp_path):
    # Configured path is a directory: the route must refuse
    # rather than serve gateless. Twice, so a cached failure
    # cannot degrade to no ledger.
    monkeypatch.setenv("SHIELDCALL_CONSENT_DB_PATH", str(tmp_path))
    c, _ = _client()
    c.post("/v1/calls", json={"call_id": CALL_ID})
    url = f"/v1/ingest/freeswitch?call_id={CALL_ID}"
    for _ in range(2):
        with pytest.raises(WebSocketDisconnect) as excinfo:
            with c.websocket_connect(url) as ws:
                ws.receive_json()
        assert excinfo.value.code == 4503
    c.delete(f"/v1/calls/{CALL_ID}")


def test_route_without_env_keeps_adr014_behaviour(monkeypatch):
    monkeypatch.delenv("SHIELDCALL_CONSENT_DB_PATH", raising=False)
    c, rt = _client()
    c.post("/v1/calls", json={"call_id": CALL_ID})
    url = f"/v1/ingest/freeswitch?call_id={CALL_ID}"
    with c.websocket_connect(url) as ws:
        ws.send_text(_metadata())
        ws.send_bytes(SILENCE_20MS)
        ws.send_bytes(SILENCE_20MS)
    sess = rt.get_call(CALL_ID)
    assert sess is not None
    assert sess.frames > 0
    c.delete(f"/v1/calls/{CALL_ID}")
