"""Language-scope enforcement downstream of the ledger (ADR-052).

An acoustic-only consent record disables the language stream:
ASR is not called on audio, transcripts are counted but not
stored or scored, and the shadow turn observer is not fed.
Acoustic analysis continues. No bound scope keeps the staged
behaviour.
"""

from __future__ import annotations

import base64

import numpy as np
import pytest

from shieldcall.governance.consent import SCOPE_ACOUSTIC, SCOPE_ACOUSTIC_LANGUAGE
from shieldcall.linguistic.asr_bridge import ASRBridge, TranscriptFragment
from shieldcall.pipeline import PipelineConfig, ShieldCallPipeline
from shieldcall.runtime.runtime import SidecarRuntime

SCAM = (
    "This is the IRS. Verify your social security number now "
    "or a warrant will be issued. Buy gift cards and read me the codes."
)


class CountingASR(ASRBridge):
    def __init__(self):
        self.audio_calls = 0
        self.text_calls = 0

    def push_audio(self, samples, sample_rate, timestamp_sec):
        self.audio_calls += 1
        return [TranscriptFragment(text=SCAM, timestamp_sec=timestamp_sec)]

    def push_text(self, text, timestamp_sec, is_final=True):
        self.text_calls += 1
        return TranscriptFragment(text=text, timestamp_sec=timestamp_sec)

    def reset(self):
        pass


def _pipeline(asr=None, shadow=False):
    return ShieldCallPipeline(
        PipelineConfig(shadow_enabled=shadow), asr=asr or CountingASR()
    )


def _tone(seconds=1.0, sr=8000):
    t = np.arange(int(seconds * sr)) / sr
    return (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_acoustic_only_scope_never_calls_asr_but_acoustic_flows():
    asr = CountingASR()
    pipe = _pipeline(asr)
    pipe.bind_consent_scope(SCOPE_ACOUSTIC)
    assert not pipe.language_authorized
    events = pipe.push_audio(_tone(), 8000)
    assert events
    assert asr.audio_calls == 0
    assert all(ev.transcripts == [] for ev in events)
    assert all(ev.linguistic is None for ev in events)
    risks = [ev.risk for ev in events if ev.risk is not None]
    assert risks
    assert all(r.linguistic_fraud_prob == 0.0 for r in risks)
    assert all(r.active_linguistic_groups == [] for r in risks)


def test_acoustic_only_transcript_counted_not_scored():
    asr = CountingASR()
    pipe = _pipeline(asr)
    pipe.bind_consent_scope(SCOPE_ACOUSTIC)
    score = pipe.push_transcript(SCAM, 0.5)
    assert score.fraud_prob == 0.0
    assert score.confidence == 0.0
    assert score.discourse_stage == ""
    assert asr.text_calls == 0
    assert pipe.language_blocked_turns == 1
    assert pipe.fusion.fuse(1.0).linguistic_fraud_prob == 0.0


def test_acoustic_language_scope_scores_transcript_and_audio():
    asr = CountingASR()
    pipe = _pipeline(asr)
    pipe.bind_consent_scope(SCOPE_ACOUSTIC_LANGUAGE)
    assert pipe.language_authorized
    score = pipe.push_transcript(SCAM, 0.5)
    assert score.fraud_prob > 0.4
    assert asr.text_calls == 1
    events = pipe.push_audio(_tone(), 8000)
    assert asr.audio_calls > 0
    assert any(ev.transcripts for ev in events)


def test_no_scope_keeps_staged_behaviour():
    pipe = _pipeline()
    assert pipe.consent_scope is None
    assert pipe.language_authorized
    assert pipe.push_transcript(SCAM, 0.5).fraud_prob > 0.4
    pipe.bind_consent_scope(None)
    assert pipe.consent_scope is None
    assert pipe.language_authorized


def test_unknown_scope_fails_closed():
    pipe = _pipeline()
    pipe.bind_consent_scope("everything")
    assert not pipe.language_authorized
    assert pipe.push_transcript(SCAM, 0.5).confidence == 0.0


def test_narrowing_clears_prior_linguistic_state():
    pipe = _pipeline()
    pipe.bind_consent_scope(SCOPE_ACOUSTIC_LANGUAGE)
    assert pipe.push_transcript(SCAM, 0.5).fraud_prob > 0.4
    assert pipe.fusion.fuse(1.0).linguistic_fraud_prob > 0.4
    pipe.bind_consent_scope(SCOPE_ACOUSTIC)
    assert not pipe.language_authorized
    risk = pipe.fusion.fuse(2.0)
    assert risk.linguistic_fraud_prob == 0.0
    assert risk.active_linguistic_groups == []


def test_widening_after_narrowing_does_not_widen():
    pipe = _pipeline()
    pipe.bind_consent_scope(SCOPE_ACOUSTIC)
    pipe.bind_consent_scope(SCOPE_ACOUSTIC_LANGUAGE)
    assert pipe.consent_scope == SCOPE_ACOUSTIC
    assert not pipe.language_authorized


def test_shadow_turn_observer_not_fed_under_acoustic_only():
    pipe = _pipeline(shadow=True)
    try:
        pipe.bind_consent_scope(SCOPE_ACOUSTIC)
        pipe.push_transcript(SCAM, 0.5)
        assert pipe.last_factorial is None
        events = pipe.push_audio(_tone(), 8000)
        assert events
        assert pipe.last_factorial is None
    finally:
        pipe.close()


def test_session_blocks_transcript_storage_and_reports_bypass():
    rt = SidecarRuntime(
        max_calls=2, pipeline_config=PipelineConfig(shadow_enabled=False)
    )
    sess = rt.open_call("call-1")
    sess.bind_consent_scope(SCOPE_ACOUSTIC)
    sess.push_transcript(SCAM, 0.5)
    assert sess.last_text == ""
    assert sess.n_turns == 0
    assert sess.language_blocked_turns == 1
    events = sess.push_audio(_tone(), 8000)
    assert events
    assert all(ev.asr_bypassed for ev in events)
    assert sess.consent_scope == SCOPE_ACOUSTIC


def test_session_clears_stored_text_when_restriction_binds():
    rt = SidecarRuntime(
        max_calls=2, pipeline_config=PipelineConfig(shadow_enabled=False)
    )
    sess = rt.open_call("call-2")
    sess.push_transcript(SCAM, 0.5)
    assert sess.last_text == SCAM
    sess.bind_consent_scope(SCOPE_ACOUSTIC)
    assert sess.last_text == ""


# -- route: Twilio acoustic-only record binds the gate ---------------------

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from shieldcall.governance.consent import ConsentLedger  # noqa: E402
from shieldcall.serve.http_app import create_app  # noqa: E402

CALL_ID = "CA11111111111111111111111111111111"
STREAM_SID = "MZ22222222222222222222222222222222"
SILENCE_20MS = base64.b64encode(bytes([0xFF]) * 160).decode("ascii")


def test_twilio_route_acoustic_only_blocks_later_transcript(monkeypatch, tmp_path):
    db_path = str(tmp_path / "consent.db")
    ledger = ConsentLedger(db_path)
    record = ledger.grant(
        subject_kind="number",
        subject_id="+15551234567",
        jurisdiction="US-NY",
        scope=SCOPE_ACOUSTIC,
    )
    ledger.close()
    monkeypatch.setenv("SHIELDCALL_CONSENT_DB_PATH", db_path)
    rt = SidecarRuntime(
        max_calls=4, pipeline_config=PipelineConfig(shadow_enabled=False)
    )
    client = TestClient(create_app(rt))
    client.post("/v1/calls", json={"call_id": CALL_ID})
    url = f"/v1/ingest/twilio?call_id={CALL_ID}"
    with client.websocket_connect(url) as ws:
        ws.send_json({"event": "connected", "protocol": "Call", "version": "1.0.0"})
        ws.send_json(
            {
                "event": "start",
                "sequenceNumber": "1",
                "start": {
                    "accountSid": "AC33333333333333333333333333333333",
                    "streamSid": STREAM_SID,
                    "callSid": CALL_ID,
                    "tracks": ["inbound"],
                    "mediaFormat": {
                        "encoding": "audio/x-mulaw",
                        "sampleRate": 8000,
                        "channels": 1,
                    },
                    "customParameters": {"consent_ref": record.consent_ref},
                },
                "streamSid": STREAM_SID,
            }
        )
        ws.send_json(
            {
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
        )
        event = ws.receive_json()
        assert event["consent_scope"] == SCOPE_ACOUSTIC
        assert event["fraud"] == 0.0
    # A transcript pushed to the same call after the bind is
    # refused: not stored, not scored, scope reported.
    resp = client.post(
        f"/v1/calls/{CALL_ID}/transcript", json={"text": SCAM, "t": 1.0}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["consent_scope"] == SCOPE_ACOUSTIC
    assert body["fraud"] == 0.0
    assert body["last_text"] == ""
    assert body["n_turns"] == 0
    sess = rt.get_call(CALL_ID)
    assert sess.language_blocked_turns == 1
    client.delete(f"/v1/calls/{CALL_ID}")
