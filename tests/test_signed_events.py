"""Signed risk events (ADR-041, TDD 13.1, threat A9).

A warning the app cannot authenticate can be forged or
replayed by anyone who can reach the client. These tests lock
the contract: canonical bytes, Ed25519 sign/verify through the
JSON envelope, distinct refusal reasons, replay watermark,
emission policy, fail-closed environment configuration, and
the opt-in route wiring.
"""

from __future__ import annotations

import base64
import copy

import pytest

from shieldcall.governance.signed_events import (
    EventSigner,
    EventVerifier,
    RiskEvent,
    SignedEventError,
    Tier,
    key_id_for,
    should_emit,
    signer_config_from_env,
)

SEED = bytes(range(32))
OTHER_SEED = bytes(range(32, 64))


def _event(**overrides):
    fields = dict(
        session_id="call-1",
        media_ts_us=1_500_000,
        tier=Tier.SUSPICIOUS,
        p_threat=0.5,
        lo=0.4,
        hi=0.6,
        p_voice=0.7,
        p_script=0.3,
        severity=0.0,
        stage=2,
        requested_action="",
        tactics=("urgency",),
        belief=(0.8, 0.08, 0.05, 0.04, 0.03),
        action="monitor",
        explanation_id="",
        channel_cell="pstn_nb",
        model_hash="sha256:abc",
        lexicon_lock="lex-1",
        calib_version="cal-1",
    )
    fields.update(overrides)
    return RiskEvent(**fields)


def _signer():
    return EventSigner(SEED)


def _verifier(signer=None):
    signer = signer or _signer()
    return EventVerifier.from_public_keys([signer.public_key_bytes])


# -- canonical bytes and round trip ------------------------------------


def test_canonical_bytes_deterministic_and_field_sensitive():
    event = _event()
    assert event.canonical_bytes() == _event().canonical_bytes()
    for overrides in (
        {"session_id": "call-2"},
        {"media_ts_us": 1_500_001},
        {"tier": Tier.HIGH_RISK},
        {"p_threat": 0.51},
        {"tactics": ("urgency", "secrecy")},
        {"belief": (0.7, 0.1, 0.1, 0.05, 0.05)},
        {"model_hash": "sha256:def"},
        {"action": "warn"},
    ):
        assert _event(**overrides).canonical_bytes() != event.canonical_bytes()


def test_sign_verify_round_trip_through_json_envelope():
    signer = _signer()
    envelope = signer.sign(_event()).to_dict()
    assert envelope["alg"] == "Ed25519"
    assert envelope["key_id"] == signer.key_id
    decision = _verifier(signer).verify(envelope, expected_session_id="call-1")
    assert decision.allowed and decision.reason == "ok"
    assert decision.event == _event()


def test_float32_normalisation_keeps_json_and_bytes_agreeing():
    event = _event(p_threat=0.123456789)
    envelope = _signer().sign(event).to_dict()
    assert envelope["event"]["p_threat"] == event.p_threat
    assert _verifier().verify(envelope).allowed


# -- tampering and refusal reasons --------------------------------------


@pytest.mark.parametrize(
    "mutate",
    [
        lambda e: e["event"].update(tier="HIGH_RISK"),
        lambda e: e["event"].update(p_threat=0.99),
        lambda e: e["event"].update(session_id="call-2"),
        lambda e: e["event"].update(model_hash="sha256:forged"),
        lambda e: e["event"].update(action="warn"),
        lambda e: e["event"].update(media_ts_us=9_000_000),
    ],
)
def test_tampered_envelope_fails_as_bad_signature(mutate):
    envelope = _signer().sign(_event()).to_dict()
    mutate(envelope)
    decision = _verifier().verify(envelope)
    assert not decision.allowed and decision.reason == "bad_signature"


def test_unknown_key_and_wrong_pinned_key_refused_distinctly():
    envelope = _signer().sign(_event()).to_dict()
    other = EventSigner(OTHER_SEED)
    decision = _verifier(other).verify(envelope)
    assert not decision.allowed and decision.reason == "unknown_key"
    # Same key id claimed, different key pinned under it: the
    # verifier refuses to construct rather than mis-verify.
    with pytest.raises(SignedEventError):
        EventVerifier({envelope["key_id"]: other.public_key_bytes})


def test_malformed_envelopes_refused_without_raising():
    verifier = _verifier()
    good = _signer().sign(_event()).to_dict()
    for bad in (
        None,
        "not an envelope",
        {},
        {**good, "alg": "none"},
        {**good, "signature": "!!!"},
        {**good, "signature": base64.b64encode(b"short").decode()},
        {**good, "event": {**good["event"], "tier": "PANIC"}},
        {**good, "event": {**good["event"], "p_threat": 2.0}},
        {**good, "event": {k: v for k, v in good["event"].items() if k != "lo"}},
    ):
        decision = verifier.verify(copy.deepcopy(bad))
        assert not decision.allowed and decision.reason == "malformed", bad


def test_wrong_session_refused():
    envelope = _signer().sign(_event()).to_dict()
    decision = _verifier().verify(envelope, expected_session_id="call-2")
    assert not decision.allowed and decision.reason == "wrong_session"


# -- replay watermark ----------------------------------------------------


def test_replay_and_stale_events_refused():
    signer = _signer()
    verifier = _verifier(signer)
    first = signer.sign(_event(media_ts_us=2_000_000)).to_dict()
    assert verifier.verify(first).allowed
    replay = verifier.verify(first)
    assert not replay.allowed and replay.reason == "stale_or_replay"
    older = signer.sign(_event(media_ts_us=1_000_000)).to_dict()
    assert verifier.verify(older).reason == "stale_or_replay"
    newer = signer.sign(_event(media_ts_us=3_000_000)).to_dict()
    assert verifier.verify(newer).allowed
    # A different session has its own watermark.
    other = signer.sign(
        _event(session_id="call-2", media_ts_us=500_000)
    ).to_dict()
    assert verifier.verify(other).allowed


def test_forged_future_event_does_not_advance_watermark():
    signer = _signer()
    verifier = _verifier(signer)
    forged = signer.sign(_event(media_ts_us=99_000_000)).to_dict()
    forged["event"]["tier"] = "HIGH_RISK"
    assert verifier.verify(forged).reason == "bad_signature"
    real = signer.sign(_event(media_ts_us=2_000_000)).to_dict()
    assert verifier.verify(real).allowed


# -- construction validation ---------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"session_id": ""},
        {"media_ts_us": -1},
        {"media_ts_us": 1.5},
        {"tier": "PANIC"},
        {"p_threat": 1.01},
        {"p_voice": float("nan")},
        {"lo": 0.7, "hi": 0.6},
        {"stage": -1},
        {"belief": (0.5, 1.5)},
        {"tactics": ("",)},
        {"model_hash": ""},
        {"lexicon_lock": "  "},
        {"calib_version": ""},
    ],
)
def test_invalid_event_construction_refused(overrides):
    with pytest.raises(ValueError):
        _event(**overrides)


def test_bad_seed_refused():
    with pytest.raises(SignedEventError):
        EventSigner(b"short")


# -- emission policy -------------------------------------------------------


def test_should_emit_policy():
    previous = _event(media_ts_us=1_000_000)
    assert should_emit(None, previous)
    assert should_emit(previous, _event(media_ts_us=1_100_000),
                       last_emit_media_ts_us=None)
    # No change, inside the heartbeat window: no emit.
    assert not should_emit(
        previous, _event(media_ts_us=1_500_000), last_emit_media_ts_us=1_000_000
    )
    # Heartbeat at one second of media time.
    assert should_emit(
        previous, _event(media_ts_us=2_000_000), last_emit_media_ts_us=1_000_000
    )
    # Tier and action changes emit immediately.
    assert should_emit(
        previous,
        _event(media_ts_us=1_100_000, tier=Tier.HIGH_RISK),
        last_emit_media_ts_us=1_000_000,
    )
    assert should_emit(
        previous,
        _event(media_ts_us=1_100_000, action="warn"),
        last_emit_media_ts_us=1_000_000,
    )
    # Probability move above 0.05 emits; at or below does not.
    assert should_emit(
        previous,
        _event(media_ts_us=1_100_000, p_threat=0.56),
        last_emit_media_ts_us=1_000_000,
    )
    assert not should_emit(
        previous,
        _event(media_ts_us=1_100_000, p_threat=0.54),
        last_emit_media_ts_us=1_000_000,
    )


# -- environment configuration ---------------------------------------------


def _env(**overrides):
    env = {
        "SHIELDCALL_EVENT_SIGNING_KEY_B64": base64.b64encode(SEED).decode(),
        "SHIELDCALL_MODEL_HASH": "sha256:abc",
        "SHIELDCALL_LEXICON_LOCK": "lex-1",
        "SHIELDCALL_CALIB_VERSION": "cal-1",
    }
    env.update(overrides)
    return env


def test_env_unset_means_no_signing():
    assert signer_config_from_env({}) is None


def test_env_full_configuration_builds_signer_and_provenance():
    signer, provenance = signer_config_from_env(_env())
    assert signer.key_id == key_id_for(signer.public_key_bytes)
    assert provenance.model_hash == "sha256:abc"


@pytest.mark.parametrize(
    "env",
    [
        _env(SHIELDCALL_MODEL_HASH=""),
        _env(SHIELDCALL_LEXICON_LOCK=""),
        _env(SHIELDCALL_CALIB_VERSION=""),
        _env(SHIELDCALL_EVENT_SIGNING_KEY_B64=""),
        _env(SHIELDCALL_EVENT_SIGNING_KEY_B64="!!!"),
        _env(
            SHIELDCALL_EVENT_SIGNING_KEY_B64=base64.b64encode(b"short").decode()
        ),
    ],
)
def test_env_partial_or_bad_configuration_refuses(env):
    with pytest.raises(SignedEventError):
        signer_config_from_env(env)


# -- route wiring ------------------------------------------------------------


def _client():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from shieldcall.pipeline import PipelineConfig
    from shieldcall.runtime.runtime import SidecarRuntime
    from shieldcall.serve.http_app import create_app

    rt = SidecarRuntime(max_calls=4, pipeline_config=PipelineConfig(channel=None))
    return TestClient(create_app(rt))


def _clear_signing_env(monkeypatch):
    for name in (
        "SHIELDCALL_EVENT_SIGNING_KEY_B64",
        "SHIELDCALL_MODEL_HASH",
        "SHIELDCALL_LEXICON_LOCK",
        "SHIELDCALL_CALIB_VERSION",
    ):
        monkeypatch.delenv(name, raising=False)


def _stream_event(client, call_id):
    import math
    import struct

    client.post("/v1/calls", json={"call_id": call_id})
    # One second of 200 Hz tone: enough frames for a fused
    # verdict, which is what gets signed.
    pcm = b"".join(
        struct.pack("<h", int(8000 * math.sin(2 * math.pi * 200 * i / 8000)))
        for i in range(8000)
    )
    with client.websocket_connect(f"/v1/calls/{call_id}/stream") as ws:
        ws.send_json(
            {
                "type": "audio",
                "sr": 8000,
                "pcm_s16le_b64": base64.b64encode(pcm).decode(),
            }
        )
        return ws.receive_json()


def test_route_emits_no_signed_event_when_unconfigured(monkeypatch):
    _clear_signing_env(monkeypatch)
    client = _client()
    assert client.get("/health").json()["signed_events"] == {
        "configured": False,
        "key_id": None,
    }
    event = _stream_event(client, "unsigned-call")
    assert event["type"] == "event"
    assert "signed_event" not in event


def test_route_emits_verifiable_signed_event_when_configured(monkeypatch):
    _clear_signing_env(monkeypatch)
    for name, value in _env().items():
        monkeypatch.setenv(name, value)
    client = _client()
    health = client.get("/health").json()["signed_events"]
    assert health["configured"] is True
    assert health["key_id"] == _signer().key_id
    event = _stream_event(client, "signed-call")
    envelope = event["signed_event"]
    assert envelope["event"]["session_id"] == "signed-call"
    assert envelope["event"]["model_hash"] == "sha256:abc"
    decision = _verifier().verify(envelope, expected_session_id="signed-call")
    assert decision.allowed, decision.reason
    # The unsigned mirror fields still ride along for the lab UI.
    assert event["tier"] == envelope["event"]["tier"]


def test_route_refuses_to_boot_on_partial_configuration(monkeypatch):
    _clear_signing_env(monkeypatch)
    monkeypatch.setenv(
        "SHIELDCALL_EVENT_SIGNING_KEY_B64", base64.b64encode(SEED).decode()
    )
    with pytest.raises(RuntimeError, match="Signed-event"):
        _client()
