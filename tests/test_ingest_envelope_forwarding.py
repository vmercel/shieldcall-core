"""Ingest envelope forwarding into the pipeline (ADR-027).

Covers the ADR-026 follow-up: adapters record the codec and
rate their protocol pinned on every MediaFrame, and
CallSession.push_frames notes that envelope into the Channel
Passport before pushing the audio. Packet-gap counts are NOT
forwarded (no adapter exposes a uniform expected-packet
total), and no test here claims a loss rate. No licensed
ASVspoof data is touched, no model is downloaded, and no
live call is scored.
"""

from __future__ import annotations

import base64
import json
import struct

import numpy as np
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from shieldcall.ingest.amazon_connect import AmazonConnectStream
from shieldcall.ingest.asterisk import AsteriskRtpStream
from shieldcall.ingest.frame import FRAME_SAMPLES_8K, MediaFrame
from shieldcall.ingest.freeswitch import FreeSwitchMediaStream
from shieldcall.ingest.siprec import SiprecRtpStream
from shieldcall.ingest.telnyx import TelnyxMediaStream
from shieldcall.ingest.twilio import TwilioMediaStream
from shieldcall.ingest.vonage import VonageMediaStream
from shieldcall.pipeline import PipelineConfig
from shieldcall.runtime.runtime import SidecarRuntime
from shieldcall.serve.http_app import create_app
from test_amazon_connect_ingest import _fragment

CALL_ID = "CA11111111111111111111111111111111"


def _frames(samples, codec="", rate=0, n_frames=1):
    """Synthetic frames at 8 kHz, split into 10 ms pieces."""
    out = []
    chunks = np.array_split(np.asarray(samples, dtype=np.float32), n_frames)
    for i, chunk in enumerate(chunks):
        out.append(
            MediaFrame(
                call_id=CALL_ID,
                stream_sid="",
                track="inbound",
                seq=i,
                t_sec=i * 0.01,
                samples=np.asarray(chunk, dtype=np.float32),
                sample_rate=8000,
                source="test",
                source_codec=codec,
                source_rate=rate,
            )
        )
    return out


def _burst(seconds=0.5, sr=8000, seed=0):
    t = np.arange(int(seconds * sr)) / sr
    burst = ((t % 0.3) < 0.2).astype(float)
    voiced = sum(np.sin(2.0 * np.pi * 120 * k * t) / (k**0.7) for k in range(1, 60))
    voiced = voiced / np.max(np.abs(voiced)) * 0.5
    rng = np.random.RandomState(seed)
    return (voiced * burst + rng.randn(len(t)) * 0.005).astype(np.float32)


def _session():
    rt = SidecarRuntime(
        max_calls=4, pipeline_config=PipelineConfig(channel=None)
    )
    return rt, rt.open_call(CALL_ID)


# -- adapter provenance -----------------------------------------------------


def test_twilio_frames_carry_pcmu_at_8k():
    stream = TwilioMediaStream(CALL_ID)
    stream.handle_message({"event": "connected", "protocol": "Call", "version": "1.0.0"})
    stream.handle_message(
        {
            "event": "start",
            "sequenceNumber": "1",
            "start": {
                "streamSid": "MZ1",
                "callSid": CALL_ID,
                "tracks": ["inbound"],
                "mediaFormat": {
                    "encoding": "audio/x-mulaw",
                    "sampleRate": 8000,
                    "channels": 1,
                },
            },
            "streamSid": "MZ1",
        }
    )
    frames = stream.handle_message(
        {
            "event": "media",
            "sequenceNumber": "3",
            "media": {
                "track": "inbound",
                "chunk": "1",
                "timestamp": "0",
                "payload": base64.b64encode(bytes([0xFF]) * 160).decode("ascii"),
            },
            "streamSid": "MZ1",
        }
    )
    assert len(frames) == 2
    for frame in frames:
        assert frame.source_codec == "PCMU"
        assert frame.source_rate == 8000
        assert frame.sample_rate == 8000


def test_telnyx_frames_carry_the_start_encoding():
    stream = TelnyxMediaStream(CALL_ID)
    stream.handle_message({"event": "connected", "version": "1.0.0"})
    stream.handle_message(
        {
            "event": "start",
            "sequence_number": "1",
            "start": {
                "call_control_id": CALL_ID,
                "media_format": {"encoding": "PCMA", "sample_rate": 8000, "channels": 1},
            },
            "stream_id": "stream-1",
        }
    )
    frames = stream.handle_message(
        {
            "event": "media",
            "sequence_number": "4",
            "media": {
                "track": "inbound",
                "chunk": "1",
                "timestamp": "0",
                "payload": base64.b64encode(bytes([0xD5]) * 160).decode("ascii"),
            },
            "stream_id": "stream-1",
        }
    )
    assert len(frames) == 2
    for frame in frames:
        assert frame.source_codec == "PCMA"
        assert frame.source_rate == 8000


def test_vonage_frames_carry_l16_at_8k():
    stream = VonageMediaStream(CALL_ID)
    stream.handle_message(
        {"event": "websocket:connected", "content-type": "audio/l16;rate=8000"}
    )
    frames = stream.handle_audio(struct.pack("<160h", *([0] * 160)))
    assert len(frames) == 2
    for frame in frames:
        assert frame.source_codec == "L16"
        assert frame.source_rate == 8000


def test_freeswitch_frames_carry_rate_but_no_codec():
    stream = FreeSwitchMediaStream(CALL_ID)
    stream.handle_text(json.dumps({"sample_rate": 8000, "mix_type": "mono"}))
    frames = stream.handle_audio(struct.pack("<160h", *([0] * 160)))
    assert len(frames) == 2
    for frame in frames:
        assert frame.source_codec == ""
        assert frame.source_rate == 8000


def test_amazon_connect_frames_carry_l16_at_8k():
    stream = AmazonConnectStream(call_id=CALL_ID)
    frames = stream.feed_fragment(
        _fragment([(1, 0, [0] * 160)], contact_id=CALL_ID)
    )
    inbound = [f for f in frames if f.track == "inbound"]
    assert len(inbound) == 2
    for frame in inbound:
        assert frame.source_codec == "L16"
        assert frame.source_rate == 8000


def _rtp_packet(seq, ts, payload, pt=0, ssrc=0x1234):
    header = struct.pack(">BBHII", 0x80, pt & 0x7F, seq & 0xFFFF, ts & 0xFFFFFFFF, ssrc)
    return header + payload


def test_asterisk_frames_carry_pcmu_and_alaw_frames_carry_pcma():
    for fmt, codec, pt in (("ulaw", "PCMU", 0), ("alaw", "PCMA", 8)):
        stream = AsteriskRtpStream(CALL_ID, format=fmt)
        frames = stream.handle_datagram(
            _rtp_packet(0, 0, bytes([0xFF]) * 160, pt=pt)
        )
        assert len(frames) == 2
        for frame in frames:
            assert frame.source_codec == codec
            assert frame.source_rate == 8000


def test_siprec_frames_carry_the_negotiated_codec():
    stream = SiprecRtpStream(CALL_ID, "1", "inbound", 8, stream_id="s1")
    frames = stream.handle_datagram(_rtp_packet(0, 0, bytes([0xD5]) * 160, pt=8))
    assert len(frames) == 2
    for frame in frames:
        assert frame.source_codec == "PCMA"
        assert frame.source_rate == 8000


# -- session seam ------------------------------------------------------------


def test_push_frames_notes_envelope_before_the_audio():
    rt, sess = _session()
    frames = _frames(_burst(), codec="PCMU", rate=8000, n_frames=50)
    sess.push_frames(frames)
    passport = sess.pipeline.last_passport
    assert passport is not None
    assert passport.declared_codec == "PCMU"
    assert passport.declared_rate == 8000
    assert passport.cell == "narrowband_g711"
    assert passport.loss_observed is False
    rt.close_call(CALL_ID)


def test_push_frames_first_known_frame_wins_and_unknown_stays_unknown():
    rt, sess = _session()
    unknown = _frames(_burst(), n_frames=25)
    known = _frames(_burst(), codec="opus", rate=48000, n_frames=25)
    sess.push_frames(unknown + known)
    passport = sess.pipeline.last_passport
    assert passport is not None
    assert passport.declared_codec == "opus"
    assert passport.declared_rate == 48000
    rt.close_call(CALL_ID)

    _, sess2 = _session()
    sess2.push_frames(_frames(_burst(), n_frames=50))
    passport = sess2.pipeline.last_passport
    assert passport is not None
    assert passport.declared_codec is None
    assert passport.declared_rate is None
    rt.close_call(CALL_ID)


def test_push_frames_empty_batch_is_a_noop():
    _, sess = _session()
    assert sess.push_frames([]) == []
    assert sess.frames == 0
    assert sess.pipeline.last_passport is None


def test_push_frames_closed_and_shed_match_push_audio():
    rt, sess = _session()
    sess.close()
    with pytest.raises(RuntimeError, match="is closed"):
        sess.push_frames(_frames(np.zeros(80, dtype=np.float32)))

    rt2 = SidecarRuntime(max_calls=1, pipeline_config=PipelineConfig(channel=None))
    rt2.open_call("first")
    shed = rt2.open_call("second")
    assert shed.shed is True
    events = shed.push_frames(_frames(_burst(), codec="PCMU", rate=8000, n_frames=50))
    assert len(events) == 1 and events[0].shed is True
    assert shed.pipeline.last_passport is None


def test_push_frames_leaves_cscf_risk_identical():
    def risks(push):
        rt, sess = _session()
        events = push(sess)
        out = [
            float(ev.pipeline.risk.risk_score)
            for ev in events
            if ev.pipeline is not None and ev.pipeline.risk is not None
        ]
        rt.close_call(CALL_ID)
        return out

    audio = _burst()
    via_audio = risks(lambda s: s.push_audio(audio, 8000))
    frames = _frames(audio, codec="PCMU", rate=8000, n_frames=50)
    via_frames = risks(lambda s: s.push_frames(frames))
    assert via_frames == via_audio
    assert via_frames


# -- route end to end --------------------------------------------------------


def _twilio_client():
    cfg = PipelineConfig(channel=None)
    rt = SidecarRuntime(max_calls=4, pipeline_config=cfg)
    return TestClient(create_app(rt)), rt


def _twilio_start():
    return {
        "event": "start",
        "sequenceNumber": "1",
        "start": {
            "streamSid": "MZ1",
            "callSid": CALL_ID,
            "tracks": ["inbound"],
            "mediaFormat": {
                "encoding": "audio/x-mulaw",
                "sampleRate": 8000,
                "channels": 1,
            },
        },
        "streamSid": "MZ1",
    }


def _twilio_media(chunk, timestamp_ms):
    return {
        "event": "media",
        "sequenceNumber": str(chunk + 2),
        "media": {
            "track": "inbound",
            "chunk": str(chunk),
            "timestamp": str(timestamp_ms),
            "payload": base64.b64encode(bytes([0xFF]) * 160).decode("ascii"),
        },
        "streamSid": "MZ1",
    }


def test_twilio_route_forwards_envelope_to_the_passport():
    c, rt = _twilio_client()
    c.post("/v1/calls", json={"call_id": CALL_ID})
    with c.websocket_connect(f"/v1/ingest/twilio?call_id={CALL_ID}") as ws:
        ws.send_json({"event": "connected", "protocol": "Call", "version": "1.0.0"})
        ws.send_json(_twilio_start())
        # 25 x 20 ms = 500 ms: one full passport window.
        for chunk in range(1, 26):
            ws.send_json(_twilio_media(chunk, (chunk - 1) * 20))
            ws.receive_json()
    sess = rt.get_call(CALL_ID)
    assert sess is not None
    passport = sess.pipeline.last_passport
    assert passport is not None
    assert passport.declared_codec == "PCMU"
    assert passport.declared_rate == 8000
    assert passport.cell == "narrowband_g711"
    # ADR-028: packet accounting makes the loss rate observed
    # (0.0 on this clean stream) where ADR-027 left it
    # unobserved; the counts, not the absence, are reported.
    assert passport.loss_observed is True
    assert passport.loss_rate == 0.0
    c.delete(f"/v1/calls/{CALL_ID}")
