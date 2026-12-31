"""Amazon Connect adapter wired to the consent ledger (ADR-051).

Covers the adapter gate (consent_ref presented at construction,
validated there and again at the first fragment when a ledger is
supplied, recorded only without one, later fragments never
re-checked) and the /v1/ingest/amazon-connect route turning
enforcement on via SHIELDCALL_CONSENT_DB_PATH, reading the ref
from the X-ShieldCall-Consent-Ref header on the first fragment
POST, including the fail-closed 503 when the configured ledger
cannot be opened. The fragment builder is a compact copy of the
one in tests/test_amazon_connect_route.py.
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
from shieldcall.ingest.amazon_connect import (
    AmazonConnectConsentError,
    AmazonConnectError,
    AmazonConnectStream,
)

CALL_ID = "d111f871-5fe7-40b1-b5f7-6b67060de0c2"
CLUSTER_TC = 1726677688724
NOW = 1_700_000_000.0


def _ledger():
    return ConsentLedger(":memory:")


def _grant(ledger, scope=SCOPE_ACOUSTIC, **kwargs):
    kwargs.setdefault("subject_kind", "number")
    kwargs.setdefault("subject_id", "+13122123456")
    kwargs.setdefault("jurisdiction", "US-IL")
    kwargs.setdefault("now", NOW)
    return ledger.grant(scope=scope, **kwargs)


# -- minimal EBML fragment builder -----------------------------------------


def _size_vint(n: int) -> bytes:
    for length in range(1, 9):
        if n < (1 << (7 * length)) - 1:
            return ((1 << (7 * length)) + n).to_bytes(length, "big")
    raise ValueError("size too large")


def _el(element_id: int, payload: bytes, id_len: int = 1) -> bytes:
    return element_id.to_bytes(id_len, "big") + _size_vint(len(payload)) + payload


def _uint(element_id: int, value: int, id_len: int = 1) -> bytes:
    return _el(
        element_id, value.to_bytes(max(1, (value.bit_length() + 7) // 8), "big"), id_len
    )


def _str(element_id: int, value: str, id_len: int = 1) -> bytes:
    return _el(element_id, value.encode("utf-8"), id_len)


def _simple_block(track: int, relative_ms: int, n_samples: int) -> bytes:
    payload = bytes([0x80 | track]) + struct.pack(">h", relative_ms) + b"\x00"
    payload += struct.pack(f"<{n_samples}h", *([0] * n_samples))
    return _el(0xA3, payload)


def _track_entry(number: int, name: str) -> bytes:
    body = (
        _uint(0xD7, number)
        + _uint(0x73C5, number, id_len=2)
        + _uint(0x83, 2)
        + _str(0x536E, name, id_len=2)
        + _str(0x86, "A_AAC")
    )
    return _el(0xAE, body)


def _simple_tag(name: str, value: str) -> bytes:
    body = _str(0x45A3, name, id_len=2) + _str(0x4487, value, id_len=2)
    return _el(0x67C8, body, id_len=2)


def _fragment(blocks, contact_id=CALL_ID):
    ebml = _el(0x1A45DFA3, _str(0x4282, "matroska", id_len=2), id_len=4)
    tracks = _el(
        0x1654AE6B,
        _track_entry(1, "AUDIO_FROM_CUSTOMER") + _track_entry(2, "AUDIO_TO_CUSTOMER"),
        id_len=4,
    )
    tags_body = b""
    for name, value in (
        ("MimeType", "audio/L16;rate=8000;channels=1;"),
        ("ContactId", contact_id),
        ("AWS_KINESISVIDEO_FRAGMENT_NUMBER", "9134"),
    ):
        tags_body += _el(
            0x1254C367, _el(0x7373, _simple_tag(name, value), id_len=2), id_len=4
        )
    cluster_body = _uint(0xE7, CLUSTER_TC)
    for track, relative_ms, n_samples in blocks:
        cluster_body += _simple_block(track, relative_ms, n_samples)
    cluster = _el(0x1F43B675, cluster_body, id_len=4)
    segment = _el(0x18538067, tracks + tags_body + cluster, id_len=4)
    return ebml + segment


# -- adapter ---------------------------------------------------------------


def test_valid_consent_ref_accepted_and_scope_kept():
    ledger = _ledger()
    record = _grant(ledger)
    stream = AmazonConnectStream(
        CALL_ID, consent_ref=record.consent_ref, consent_ledger=ledger
    )
    assert stream.consent_ref == record.consent_ref
    assert stream.consent_scope == SCOPE_ACOUSTIC
    # Audio flows after a consented construction: 160 inbound
    # samples are two 10 ms frames.
    frames = stream.feed_fragment(_fragment([(1, 0, 160)]))
    assert len(frames) == 2
    assert all(f.track == "inbound" for f in frames)


def test_acoustic_language_scope_kept():
    ledger = _ledger()
    record = _grant(ledger, scope=SCOPE_ACOUSTIC_LANGUAGE)
    stream = AmazonConnectStream(
        CALL_ID, consent_ref=record.consent_ref, consent_ledger=ledger
    )
    assert stream.consent_scope == SCOPE_ACOUSTIC_LANGUAGE


@pytest.mark.parametrize("ref", [None, "", "nope-secret-ref"])
def test_construction_refused_without_valid_consent(ref):
    # No stream object is handed out, so no fragment can be fed:
    # there is nothing to fork into.
    with pytest.raises(AmazonConnectConsentError, match="consent") as excinfo:
        AmazonConnectStream(CALL_ID, consent_ref=ref, consent_ledger=_ledger())
    assert not excinfo.value.unavailable
    # The presented ref value never appears in the refusal.
    if ref:
        assert ref not in str(excinfo.value)


def test_construction_refused_for_revoked_consent():
    ledger = _ledger()
    record = _grant(ledger)
    ledger.revoke(record.consent_ref)
    with pytest.raises(AmazonConnectConsentError, match="revoked"):
        AmazonConnectStream(
            CALL_ID, consent_ref=record.consent_ref, consent_ledger=ledger
        )


def test_construction_refused_for_expired_consent():
    ledger = _ledger()
    record = _grant(ledger, expires_at=NOW + 60)
    with pytest.raises(AmazonConnectConsentError, match="expired"):
        AmazonConnectStream(
            CALL_ID, consent_ref=record.consent_ref, consent_ledger=ledger
        )


def test_construction_refused_when_ledger_unreachable():
    class BrokenLedger:
        def validate(self, *args, **kwargs):
            raise ConsentLedgerError("store down")

    with pytest.raises(
        AmazonConnectConsentError, match="consent check unavailable"
    ) as excinfo:
        AmazonConnectStream(
            CALL_ID, consent_ref="x", consent_ledger=BrokenLedger()
        )
    assert excinfo.value.unavailable


@pytest.mark.parametrize("bad_ref", [42, ["abc"], {"ref": "abc"}, True])
def test_non_string_consent_ref_refused(bad_ref):
    # Refused as a protocol error with or without a ledger: a
    # broken consumer integration must not pass silently in the
    # recorded-only state either.
    for ledger in (None, _ledger()):
        with pytest.raises(AmazonConnectError, match="consent_ref"):
            AmazonConnectStream(CALL_ID, consent_ref=bad_ref, consent_ledger=ledger)


def test_without_ledger_ref_recorded_not_validated():
    stream = AmazonConnectStream(CALL_ID, consent_ref="anything")
    assert stream.consent_ref == "anything"
    # Scope stays None: the recording is not a check.
    assert stream.consent_scope is None
    assert len(stream.feed_fragment(_fragment([(1, 0, 160)]))) == 2


def test_without_ledger_no_ref_still_starts():
    # ADR-013 behaviour: existing consumers present no consent
    # ref and keep working while enforcement is off.
    stream = AmazonConnectStream(CALL_ID)
    assert stream.consent_ref is None
    assert stream.consent_scope is None
    assert len(stream.feed_fragment(_fragment([(1, 0, 160)]))) == 2


# -- first fragment and later fragments -------------------------------------


def test_revocation_before_first_fragment_refused_terminally():
    # Construction and the first fragment are not the same
    # moment: the consumer opens the call, then starts pulling
    # GetMedia. A revocation in that gap is refused at the
    # first fragment, before any frame is produced, and the
    # stream is finished so no later fragment is scored under
    # the dead record.
    ledger = _ledger()
    record = _grant(ledger)
    stream = AmazonConnectStream(
        CALL_ID, consent_ref=record.consent_ref, consent_ledger=ledger
    )
    ledger.revoke(record.consent_ref)
    with pytest.raises(AmazonConnectConsentError, match="revoked"):
        stream.feed_fragment(_fragment([(1, 0, 160)]))
    assert stream.is_finished
    assert stream.stats()["frames"] == 0
    with pytest.raises(AmazonConnectError, match="finished"):
        stream.feed_fragment(_fragment([(1, 0, 160)]))


def test_malformed_first_fragment_does_not_open_session():
    # A malformed fragment produces no frames and does not open
    # the session, so the next fragment is consent-checked
    # again: a revocation after the malformed fragment still
    # refuses the first real audio.
    ledger = _ledger()
    record = _grant(ledger)
    stream = AmazonConnectStream(
        CALL_ID, consent_ref=record.consent_ref, consent_ledger=ledger
    )
    with pytest.raises(AmazonConnectError):
        stream.feed_fragment(b"this is not an MKV fragment")
    assert not stream.is_finished
    ledger.revoke(record.consent_ref)
    with pytest.raises(AmazonConnectConsentError, match="revoked"):
        stream.feed_fragment(_fragment([(1, 0, 160)]))
    assert stream.stats()["frames"] == 0


def test_revocation_after_open_not_rechecked_until_next_session():
    # Revocation takes effect at the next session open
    # (TDD 14.2). Once a fragment has been fed, later fragments
    # are not re-checked and the live stream keeps flowing; the
    # next session, a fresh instance, is refused.
    ledger = _ledger()
    record = _grant(ledger)
    stream = AmazonConnectStream(
        CALL_ID, consent_ref=record.consent_ref, consent_ledger=ledger
    )
    assert len(stream.feed_fragment(_fragment([(1, 0, 160)]))) == 2
    ledger.revoke(record.consent_ref)
    assert len(stream.feed_fragment(_fragment([(1, 20, 160)]))) == 2

    with pytest.raises(AmazonConnectConsentError, match="revoked"):
        AmazonConnectStream(
            CALL_ID, consent_ref=record.consent_ref, consent_ledger=ledger
        )


# -- route -----------------------------------------------------------------

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from shieldcall.pipeline import PipelineConfig  # noqa: E402
from shieldcall.runtime.runtime import SidecarRuntime  # noqa: E402
from shieldcall.serve.http_app import create_app  # noqa: E402


def _client():
    cfg = PipelineConfig(channel=None)
    rt = SidecarRuntime(max_calls=4, pipeline_config=cfg)
    return TestClient(create_app(rt)), rt


def _url(call_id=CALL_ID):
    return f"/v1/ingest/amazon-connect?call_id={call_id}"


def test_route_enforces_consent_when_env_set(monkeypatch, tmp_path):
    db_path = str(tmp_path / "consent.db")
    ledger = ConsentLedger(db_path)
    record = _grant(ledger)
    ledger.close()
    monkeypatch.setenv("SHIELDCALL_CONSENT_DB_PATH", db_path)
    c, rt = _client()
    c.post("/v1/calls", json={"call_id": CALL_ID})
    body = _fragment([(1, 0, 160)])
    # No header: refused at session open, nothing cached.
    assert c.post(_url(), content=body).status_code == 403
    # Unknown ref: same, and the ref is not echoed back.
    resp = c.post(
        _url(), content=body, headers={"X-ShieldCall-Consent-Ref": "nope-secret"}
    )
    assert resp.status_code == 403
    assert "nope-secret" not in resp.text
    sess = rt.get_call(CALL_ID)
    assert sess is not None
    assert sess.frames == 0
    # Granted ref on a retry: the refusals cached no stream, so
    # the same first fragment is accepted and audio flows.
    resp = c.post(
        _url(),
        content=body,
        headers={"X-ShieldCall-Consent-Ref": record.consent_ref},
    )
    assert resp.status_code == 200
    assert resp.json()["frames"] == 2
    # Later POSTs are the same session: no header needed, and a
    # different ref header is ignored.
    resp = c.post(
        _url(),
        content=_fragment([(1, 20, 160)]),
        headers={"X-ShieldCall-Consent-Ref": "something-else"},
    )
    assert resp.status_code == 200
    # Revocation after open does not stop the live session...
    ledger = ConsentLedger(db_path)
    ledger.revoke(record.consent_ref)
    ledger.close()
    resp = c.post(_url(), content=_fragment([(1, 40, 160)]))
    assert resp.status_code == 200
    c.delete(f"/v1/calls/{CALL_ID}")
    # ...but the next session open for the same call is refused.
    c.post("/v1/calls", json={"call_id": CALL_ID})
    resp = c.post(
        _url(),
        content=body,
        headers={"X-ShieldCall-Consent-Ref": record.consent_ref},
    )
    assert resp.status_code == 403
    c.delete(f"/v1/calls/{CALL_ID}")


def test_route_refuses_when_ledger_unopenable(monkeypatch, tmp_path):
    # Configured path is a directory: the route must refuse
    # rather than serve gateless. Twice, so a cached failure
    # cannot degrade to no ledger.
    monkeypatch.setenv("SHIELDCALL_CONSENT_DB_PATH", str(tmp_path))
    c, rt = _client()
    c.post("/v1/calls", json={"call_id": CALL_ID})
    for _ in range(2):
        resp = c.post(_url(), content=_fragment([(1, 0, 160)]))
        assert resp.status_code == 503
    sess = rt.get_call(CALL_ID)
    assert sess is not None
    assert sess.frames == 0
    c.delete(f"/v1/calls/{CALL_ID}")


def test_route_without_env_keeps_adr013_behaviour(monkeypatch):
    monkeypatch.delenv("SHIELDCALL_CONSENT_DB_PATH", raising=False)
    c, rt = _client()
    c.post("/v1/calls", json={"call_id": CALL_ID})
    resp = c.post(_url(), content=_fragment([(1, 0, 160)]))
    assert resp.status_code == 200
    assert resp.json()["frames"] == 2
    c.delete(f"/v1/calls/{CALL_ID}")
