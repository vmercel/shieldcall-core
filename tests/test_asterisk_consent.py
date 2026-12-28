"""Asterisk adapter wired to the consent ledger (ADR-048).

Covers the adapter gate (consent_ref presented by the operator at
construction, because RTP carries no operator parameter object;
validated at construction when a ledger is supplied, re-validated
at the first datagram, recorded only without one), the UDP
listener, and attach_asterisk_listener turning enforcement on via
SHIELDCALL_CONSENT_DB_PATH, including the fail-closed refusal when
the configured ledger cannot be opened.
"""

from __future__ import annotations

import asyncio
import struct

import numpy as np
import pytest

from shieldcall.governance.consent import (
    SCOPE_ACOUSTIC,
    SCOPE_ACOUSTIC_LANGUAGE,
    ConsentLedger,
    ConsentLedgerError,
)
from shieldcall.ingest.asterisk import AsteriskError, AsteriskRtpStream
from shieldcall.ingest.g711 import _MULAW_TABLE
from shieldcall.pipeline import PipelineConfig
from shieldcall.runtime.runtime import SidecarRuntime
from shieldcall.serve.asterisk_udp import (
    AsteriskUdpListener,
    attach_asterisk_listener,
)

CALL_ID = "ext-13094"
SSRC = 0x12345678
NOW = 1_700_000_000.0


def _ledger():
    return ConsentLedger(":memory:")


def _grant(ledger, scope=SCOPE_ACOUSTIC, **kwargs):
    kwargs.setdefault("subject_kind", "number")
    kwargs.setdefault("subject_id", "+13122123456")
    kwargs.setdefault("jurisdiction", "US-IL")
    kwargs.setdefault("now", NOW)
    return ledger.grant(scope=scope, **kwargs)


def _packet(seq: int, ts: int, n: int = 160) -> bytes:
    t = np.arange(n) / 8000.0
    samples = (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    flat = samples.astype(np.float64).ravel()
    idx = np.argmin(
        np.abs(_MULAW_TABLE.astype(np.float64)[None, :] - flat[:, None]), axis=1
    )
    payload = idx.astype(np.uint8).tobytes()
    return struct.pack(">BBHII", 0x80, 0, seq & 0xFFFF, ts & 0xFFFFFFFF, SSRC) + payload


# -- adapter ---------------------------------------------------------------


def test_valid_consent_ref_accepted_and_scope_kept():
    ledger = _ledger()
    record = _grant(ledger)
    stream = AsteriskRtpStream(
        CALL_ID, consent_ref=record.consent_ref, consent_ledger=ledger
    )
    assert stream.consent_ref == record.consent_ref
    assert stream.consent_scope == SCOPE_ACOUSTIC
    # Audio flows from the first datagram.
    frames = stream.handle_datagram(_packet(0, 0))
    assert len(frames) == 2
    assert stream.is_started


def test_acoustic_language_scope_kept():
    ledger = _ledger()
    record = _grant(ledger, scope=SCOPE_ACOUSTIC_LANGUAGE)
    stream = AsteriskRtpStream(
        CALL_ID, consent_ref=record.consent_ref, consent_ledger=ledger
    )
    assert stream.consent_scope == SCOPE_ACOUSTIC_LANGUAGE


@pytest.mark.parametrize("ref", [None, "", "nope"])
def test_construction_refused_without_valid_consent(ref):
    # Construction is the session open: no stream object is handed
    # out, so no listener exists and no port is bound.
    with pytest.raises(AsteriskError, match="consent"):
        AsteriskRtpStream(CALL_ID, consent_ref=ref, consent_ledger=_ledger())


def test_construction_refused_for_revoked_consent():
    ledger = _ledger()
    record = _grant(ledger)
    ledger.revoke(record.consent_ref)
    with pytest.raises(AsteriskError, match="revoked"):
        AsteriskRtpStream(
            CALL_ID, consent_ref=record.consent_ref, consent_ledger=ledger
        )


def test_construction_refused_for_expired_consent():
    ledger = _ledger()
    record = _grant(ledger, expires_at=NOW + 60)
    with pytest.raises(AsteriskError, match="expired"):
        AsteriskRtpStream(
            CALL_ID, consent_ref=record.consent_ref, consent_ledger=ledger
        )


def test_construction_refused_when_ledger_unreachable():
    class BrokenLedger:
        def validate(self, *args, **kwargs):
            raise ConsentLedgerError("store down")

    with pytest.raises(AsteriskError, match="consent check unavailable"):
        AsteriskRtpStream(CALL_ID, consent_ref="x", consent_ledger=BrokenLedger())


@pytest.mark.parametrize("bad_ref", [42, ["abc"], {"ref": "abc"}, True])
def test_non_string_consent_ref_refused(bad_ref):
    # Refused at construction with or without a ledger: a broken
    # operator integration must not pass silently in the
    # recorded-only state either.
    for ledger in (None, _ledger()):
        with pytest.raises(AsteriskError, match="consent_ref"):
            AsteriskRtpStream(
                CALL_ID, consent_ref=bad_ref, consent_ledger=ledger
            )


def test_without_ledger_ref_recorded_not_validated():
    stream = AsteriskRtpStream(CALL_ID, consent_ref="anything")
    assert stream.consent_ref == "anything"
    # Scope stays None: the recording is not a check.
    assert stream.consent_scope is None
    assert len(stream.handle_datagram(_packet(0, 0))) == 2


def test_without_ledger_no_ref_still_starts():
    # ADR-009 behaviour: existing integrations present no ref and
    # keep working while enforcement is off.
    stream = AsteriskRtpStream(CALL_ID)
    assert stream.consent_ref is None
    assert stream.consent_scope is None
    assert len(stream.handle_datagram(_packet(0, 0))) == 2


# -- first-datagram re-validation ------------------------------------------


def test_revocation_before_first_datagram_refused():
    # The operator attaches the listener, then creates the
    # External Media channel. A revocation in that gap is refused
    # at the first datagram, before any frame is produced, and
    # the stream stops rather than scoring later datagrams.
    ledger = _ledger()
    record = _grant(ledger)
    stream = AsteriskRtpStream(
        CALL_ID, consent_ref=record.consent_ref, consent_ledger=ledger
    )
    ledger.revoke(record.consent_ref)
    with pytest.raises(AsteriskError, match="revoked"):
        stream.handle_datagram(_packet(0, 0))
    assert not stream.is_started
    assert stream.is_stopped
    assert stream.stats()["frames"] == 0
    with pytest.raises(AsteriskError, match="after stop"):
        stream.handle_datagram(_packet(1, 160))


def test_revocation_after_first_datagram_takes_effect_next_open():
    # Mid-stream revocation does not stop this session: TDD 14.2
    # puts the effect at the next session open, as on every other
    # adapter. The next construction with the same ref is refused.
    ledger = _ledger()
    record = _grant(ledger)
    stream = AsteriskRtpStream(
        CALL_ID, consent_ref=record.consent_ref, consent_ledger=ledger
    )
    assert len(stream.handle_datagram(_packet(0, 0))) == 2
    ledger.revoke(record.consent_ref)
    assert len(stream.handle_datagram(_packet(1, 160))) == 2
    with pytest.raises(AsteriskError, match="revoked"):
        AsteriskRtpStream(
            CALL_ID, consent_ref=record.consent_ref, consent_ledger=ledger
        )


# -- listener ---------------------------------------------------------------


def test_listener_construction_refused_without_valid_consent():
    with pytest.raises(AsteriskError, match="consent"):
        AsteriskUdpListener(CALL_ID, host="127.0.0.1", consent_ledger=_ledger())


def test_listener_with_valid_consent_delivers_frames():
    ledger = _ledger()
    record = _grant(ledger)
    received = []

    async def run():
        listener = AsteriskUdpListener(
            CALL_ID,
            host="127.0.0.1",
            port=0,
            on_frames=lambda call_id, frames, accounting=None: received.extend(frames),
            consent_ref=record.consent_ref,
            consent_ledger=ledger,
        )
        await listener.start()
        try:
            listener.datagram_received(_packet(0, 0), ("127.0.0.1", 50000))
        finally:
            listener.stop()
        return listener

    listener = asyncio.run(run())
    assert len(received) == 2
    assert listener.stream.consent_scope == SCOPE_ACOUSTIC


def test_listener_revocation_before_first_datagram_closes_socket():
    ledger = _ledger()
    record = _grant(ledger)
    received = []

    async def run():
        listener = AsteriskUdpListener(
            CALL_ID,
            host="127.0.0.1",
            port=0,
            on_frames=lambda call_id, frames, accounting=None: received.extend(frames),
            consent_ref=record.consent_ref,
            consent_ledger=ledger,
        )
        await listener.start()
        ledger.revoke(record.consent_ref)
        listener.datagram_received(_packet(0, 0), ("127.0.0.1", 50000))
        # A later datagram must not be processed either.
        listener.datagram_received(_packet(1, 160), ("127.0.0.1", 50000))
        listener.stop()
        return listener

    listener = asyncio.run(run())
    assert isinstance(listener.error, AsteriskError)
    assert "revoked" in str(listener.error)
    assert not listener.is_running
    assert received == []
    assert listener.stats()["frames"] == 0


# -- attach -----------------------------------------------------------------


def _runtime():
    rt = SidecarRuntime(max_calls=4, pipeline_config=PipelineConfig(channel=None))
    rt.open_call(CALL_ID)
    return rt


def test_attach_enforces_consent_when_env_set(monkeypatch, tmp_path):
    db_path = str(tmp_path / "consent.db")
    ledger = ConsentLedger(db_path)
    record = _grant(ledger)
    ledger.close()
    monkeypatch.setenv("SHIELDCALL_CONSENT_DB_PATH", db_path)
    rt = _runtime()

    async def refused(**kwargs):
        with pytest.raises(AsteriskError, match="consent"):
            await attach_asterisk_listener(rt, CALL_ID, host="127.0.0.1", **kwargs)

    # No consent_ref: construction refused, no port bound.
    asyncio.run(refused())
    # Unknown ref: same.
    asyncio.run(refused(consent_ref="nope"))
    # Passing no ledger does not turn off environment enforcement.
    asyncio.run(refused(consent_ledger=None))

    async def accepted():
        listener = await attach_asterisk_listener(
            rt, CALL_ID, host="127.0.0.1", port=0, consent_ref=record.consent_ref
        )
        try:
            listener.datagram_received(_packet(0, 0), ("127.0.0.1", 50000))
            return listener
        finally:
            listener.stop()

    listener = asyncio.run(accepted())
    assert listener.stats()["frames"] == 2
    assert listener.stream.consent_scope == SCOPE_ACOUSTIC


def test_attach_sees_revocation_through_second_ledger_instance(
    monkeypatch, tmp_path
):
    # The attach resolver caches its own instance on the configured
    # file. A revocation written through another instance on the
    # same file must be seen at the first datagram.
    db_path = str(tmp_path / "consent.db")
    ledger = ConsentLedger(db_path)
    record = _grant(ledger)
    monkeypatch.setenv("SHIELDCALL_CONSENT_DB_PATH", db_path)
    rt = _runtime()

    async def run():
        listener = await attach_asterisk_listener(
            rt, CALL_ID, host="127.0.0.1", port=0, consent_ref=record.consent_ref
        )
        ledger.revoke(record.consent_ref)
        listener.datagram_received(_packet(0, 0), ("127.0.0.1", 50000))
        listener.stop()
        return listener

    listener = asyncio.run(run())
    ledger.close()
    assert isinstance(listener.error, AsteriskError)
    assert "revoked" in str(listener.error)
    assert listener.stats()["frames"] == 0


def test_attach_refuses_when_ledger_unopenable(monkeypatch, tmp_path):
    # Configured path is a directory: the attach must refuse
    # rather than serve gateless. Twice, so a cached failure
    # cannot degrade to no ledger.
    monkeypatch.setenv("SHIELDCALL_CONSENT_DB_PATH", str(tmp_path))
    rt = _runtime()

    async def run():
        for _ in range(2):
            with pytest.raises(ConsentLedgerError):
                await attach_asterisk_listener(rt, CALL_ID, host="127.0.0.1")

    asyncio.run(run())


def test_attach_without_env_keeps_adr009_behaviour(monkeypatch):
    monkeypatch.delenv("SHIELDCALL_CONSENT_DB_PATH", raising=False)
    rt = _runtime()

    async def run():
        listener = await attach_asterisk_listener(
            rt, CALL_ID, host="127.0.0.1", port=0
        )
        try:
            listener.datagram_received(_packet(0, 0), ("127.0.0.1", 50000))
            return listener
        finally:
            listener.stop()

    listener = asyncio.run(run())
    assert listener.stats()["frames"] == 2
    assert listener.stream.consent_ref is None
    assert listener.stream.consent_scope is None
