"""SIPREC adapter wired to the consent ledger (ADR-049).

Covers the handler gate (consent ref presented by the SRC in an
X-ShieldCall-Consent-Ref header on the initial INVITE; refused
with 403, or 503 when the ledger cannot be reached, before any
session, dialog, or RTP port exists; not re-validated on
re-INVITE; recorded only without a ledger), the SIP listener,
and attach_siprec_listener turning enforcement on via
SHIELDCALL_CONSENT_DB_PATH, including the fail-closed refusal
when the configured ledger cannot be opened.
"""

from __future__ import annotations

import asyncio

import pytest

from shieldcall.governance.consent import (
    SCOPE_ACOUSTIC,
    SCOPE_ACOUSTIC_LANGUAGE,
    ConsentLedger,
    ConsentLedgerError,
)
from shieldcall.ingest.siprec import SiprecRecordingSession, SiprecSipHandler
from shieldcall.pipeline import PipelineConfig
from shieldcall.runtime.runtime import SidecarRuntime
from shieldcall.serve.siprec_sip import SiprecSipListener, attach_siprec_listener
from test_siprec import SESSION_ID
from test_siprec_sip import BOB_AOR, SRC_IP, SRC_PORT, SRS_IP, _sip_request

NOW = 1_700_000_000.0


def _ledger():
    return ConsentLedger(":memory:")


def _grant(ledger, scope=SCOPE_ACOUSTIC, **kwargs):
    kwargs.setdefault("subject_kind", "number")
    kwargs.setdefault("subject_id", "+13122123456")
    kwargs.setdefault("jurisdiction", "US-IL")
    return ledger.grant(scope=scope, **kwargs)


def _handler(consent_ledger=None):
    ports = iter([40000, 40002, 40004, 40006, 40008, 40010])
    allocated: list[int] = []

    def allocate() -> int:
        port = next(ports)
        allocated.append(port)
        return port

    started: list[SiprecRecordingSession] = []
    ended: list[SiprecRecordingSession] = []
    handler = SiprecSipHandler(
        host=SRS_IP,
        sip_port=5060,
        scored_aor=BOB_AOR,
        port_allocator=allocate,
        on_session_started=started.append,
        on_session_ended=ended.append,
        consent_ledger=consent_ledger,
    )
    handler.started = started  # type: ignore[attr-defined]
    handler.ended = ended  # type: ignore[attr-defined]
    handler.allocated = allocated  # type: ignore[attr-defined]
    return handler


def _invite(ref: str | None = None, **kwargs) -> str:
    extra = f"X-ShieldCall-Consent-Ref: {ref}" if ref is not None else ""
    return _sip_request(extra_headers=extra, **kwargs)


# -- handler gate --------------------------------------------------------


def test_valid_consent_ref_accepted_and_scope_kept():
    ledger = _ledger()
    record = _grant(ledger)
    handler = _handler(consent_ledger=ledger)
    response = handler.handle_request(_invite(record.consent_ref), SRC_IP)
    assert response is not None
    assert response.startswith("SIP/2.0 200 OK")
    # The ref is never echoed back to the SRC.
    assert record.consent_ref not in response
    assert len(handler.started) == 1
    session = handler.started[0]
    assert session.call_id == SESSION_ID
    assert session.consent_ref == record.consent_ref
    assert session.consent_scope == SCOPE_ACOUSTIC


def test_acoustic_language_scope_kept():
    ledger = _ledger()
    record = _grant(ledger, scope=SCOPE_ACOUSTIC_LANGUAGE)
    handler = _handler(consent_ledger=ledger)
    response = handler.handle_request(_invite(record.consent_ref), SRC_IP)
    assert response is not None and response.startswith("SIP/2.0 200 OK")
    assert handler.started[0].consent_scope == SCOPE_ACOUSTIC_LANGUAGE


@pytest.mark.parametrize(
    "ref,reason",
    [
        (None, "missing_ref"),
        ("", "missing_ref"),
        ("0" * 32, "unknown_ref"),
    ],
)
def test_refused_refs_create_nothing(ref, reason):
    handler = _handler(consent_ledger=_ledger())
    response = handler.handle_request(_invite(ref), SRC_IP)
    assert response is not None
    assert response.startswith("SIP/2.0 403 Forbidden")
    assert reason in response
    # No session, no dialog, no port: nothing to fork into.
    assert handler.started == []
    assert handler.allocated == []
    bye = handler.handle_request(
        _sip_request(method="BYE", cseq=2, sdp=None, metadata=None), SRC_IP
    )
    assert bye is not None and bye.startswith("SIP/2.0 481")


def test_revoked_ref_refused_then_valid_retry_on_same_call_id():
    ledger = _ledger()
    record = _grant(ledger)
    ledger.revoke(record.consent_ref, reason="withdrawn")
    handler = _handler(consent_ledger=ledger)
    response = handler.handle_request(_invite(record.consent_ref), SRC_IP)
    assert response is not None
    assert response.startswith("SIP/2.0 403 Forbidden")
    assert "revoked" in response
    assert handler.started == [] and handler.allocated == []
    # The refusal consumed no dialog: a fresh grant on the
    # same Call-ID is a new session open and is accepted.
    fresh = _grant(ledger)
    retry = handler.handle_request(_invite(fresh.consent_ref, cseq=2), SRC_IP)
    assert retry is not None and retry.startswith("SIP/2.0 200 OK")
    assert len(handler.started) == 1


def test_expired_ref_refused():
    ledger = _ledger()
    record = _grant(ledger, now=NOW, expires_at=NOW + 60)
    handler = _handler(consent_ledger=ledger)
    response = handler.handle_request(_invite(record.consent_ref), SRC_IP)
    assert response is not None
    assert response.startswith("SIP/2.0 403 Forbidden")
    assert "expired" in response
    assert handler.started == [] and handler.allocated == []


def test_unreachable_ledger_refused_with_503():
    class BrokenLedger:
        def validate(self, *args, **kwargs):
            raise ConsentLedgerError("store gone")

    handler = _handler(consent_ledger=BrokenLedger())
    response = handler.handle_request(_invite("a" * 32), SRC_IP)
    assert response is not None
    assert response.startswith("SIP/2.0 503 Service Unavailable")
    assert handler.started == [] and handler.allocated == []


def test_revocation_after_open_applies_at_next_session_open():
    ledger = _ledger()
    record = _grant(ledger)
    handler = _handler(consent_ledger=ledger)
    response = handler.handle_request(_invite(record.consent_ref), SRC_IP)
    assert response is not None and response.startswith("SIP/2.0 200 OK")
    ledger.revoke(record.consent_ref, reason="withdrawn")
    # A re-INVITE is the same session, not a new session
    # open: not re-validated, and a dropped header is fine.
    reinvite = handler.handle_request(_invite(None, cseq=2), SRC_IP)
    assert reinvite is not None and reinvite.startswith("SIP/2.0 200 OK")
    assert len(handler.started) == 1
    bye = handler.handle_request(
        _sip_request(method="BYE", cseq=3, sdp=None, metadata=None), SRC_IP
    )
    assert bye is not None and bye.startswith("SIP/2.0 200 OK")
    # The next initial INVITE, even reusing the Call-ID, is
    # a new session open and sees the revocation.
    again = handler.handle_request(_invite(record.consent_ref, cseq=4), SRC_IP)
    assert again is not None
    assert again.startswith("SIP/2.0 403 Forbidden")
    assert "revoked" in again
    assert len(handler.started) == 1


def test_without_ledger_ref_recorded_not_validated():
    handler = _handler()
    response = handler.handle_request(_invite("not-a-real-ref"), SRC_IP)
    assert response is not None and response.startswith("SIP/2.0 200 OK")
    session = handler.started[0]
    assert session.consent_ref == "not-a-real-ref"
    # Recorded, not checked: scope stays None.
    assert session.consent_scope is None


def test_without_ledger_no_ref_still_accepted():
    handler = _handler()
    response = handler.handle_request(_invite(None), SRC_IP)
    assert response is not None and response.startswith("SIP/2.0 200 OK")
    assert handler.started[0].consent_ref is None
    assert handler.started[0].consent_scope is None


# -- listener + attach ---------------------------------------------------


class _FakeTransport:
    """Captures sendto instead of using a real UDP socket."""

    def __init__(self) -> None:
        self.sent: list[tuple[bytes, tuple[str, int]]] = []

    def sendto(self, data: bytes, addr: tuple[str, int]) -> None:
        self.sent.append((data, addr))

    def close(self) -> None:
        pass

    def is_closing(self) -> bool:
        return False


def _runtime() -> SidecarRuntime:
    return SidecarRuntime(max_calls=4, pipeline_config=PipelineConfig(channel=None))


def test_attach_enforces_consent_from_env(tmp_path, monkeypatch):
    db_path = str(tmp_path / "consent.db")
    monkeypatch.setenv("SHIELDCALL_CONSENT_DB_PATH", db_path)
    record = _grant(ConsentLedger(db_path))
    rt = _runtime()

    async def run():
        listener = await attach_siprec_listener(
            rt,
            scored_aor=BOB_AOR,
            advertise_host=SRS_IP,
            host="127.0.0.1",
            sip_port=0,
            rtp_port_range=(40300, 40309),
            allowed_srcs={SRC_IP},
        )
        fake = _FakeTransport()
        listener.transport = fake  # type: ignore[assignment]
        try:
            # No ref: refused, no runtime call, no media.
            listener.datagram_received(_invite(None).encode(), (SRC_IP, SRC_PORT))
            await asyncio.sleep(0.05)
            assert fake.sent[-1][0].decode().startswith("SIP/2.0 403 Forbidden")
            assert rt.get_call(SESSION_ID) is None
            assert listener.stats()["sessions"] == 0
            assert listener.stats()["rtp_listeners"] == 0
            # Granted ref: session opens and the call exists.
            listener.datagram_received(
                _invite(record.consent_ref, cseq=2).encode(), (SRC_IP, SRC_PORT)
            )
            await asyncio.sleep(0.05)
            assert fake.sent[-1][0].decode().startswith("SIP/2.0 200 OK")
            assert rt.get_call(SESSION_ID) is not None
            assert listener.stats()["sessions"] == 1
        finally:
            listener.stop()

    asyncio.run(run())


def test_attach_refuses_when_configured_ledger_cannot_open(tmp_path, monkeypatch):
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory")
    monkeypatch.setenv(
        "SHIELDCALL_CONSENT_DB_PATH", str(blocker / "consent.db")
    )
    rt = _runtime()

    async def run():
        # Twice: a failed open is not cached as "no ledger".
        for _ in range(2):
            with pytest.raises(ConsentLedgerError):
                await attach_siprec_listener(
                    rt,
                    scored_aor=BOB_AOR,
                    advertise_host=SRS_IP,
                    host="127.0.0.1",
                    sip_port=0,
                    allowed_srcs={SRC_IP},
                )

    asyncio.run(run())


def test_attach_without_env_keeps_adr010_behaviour(monkeypatch):
    monkeypatch.delenv("SHIELDCALL_CONSENT_DB_PATH", raising=False)
    rt = _runtime()

    async def run():
        listener = await attach_siprec_listener(
            rt,
            scored_aor=BOB_AOR,
            advertise_host=SRS_IP,
            host="127.0.0.1",
            sip_port=0,
            rtp_port_range=(40310, 40319),
            allowed_srcs={SRC_IP},
        )
        fake = _FakeTransport()
        listener.transport = fake  # type: ignore[assignment]
        try:
            listener.datagram_received(_invite(None).encode(), (SRC_IP, SRC_PORT))
            await asyncio.sleep(0.05)
            assert fake.sent[-1][0].decode().startswith("SIP/2.0 200 OK")
            assert rt.get_call(SESSION_ID) is not None
        finally:
            listener.stop()

    asyncio.run(run())


def test_listener_takes_ledger_explicitly():
    # The listener itself reads no environment; a ledger
    # passed in is handed to the handler.
    ledger = _ledger()
    listener = SiprecSipListener(
        scored_aor=BOB_AOR,
        advertise_host=SRS_IP,
        host="127.0.0.1",
        sip_port=0,
        allowed_srcs={SRC_IP},
        consent_ledger=ledger,
    )
    fake = _FakeTransport()
    listener.transport = fake  # type: ignore[assignment]
    listener.datagram_received(_invite(None).encode(), (SRC_IP, SRC_PORT))
    assert fake.sent[-1][0].decode().startswith("SIP/2.0 403 Forbidden")
    assert listener.stats()["sessions"] == 0
