"""Per-adapter packet accounting for the Channel Passport (ADR-028).

Each adapter whose protocol gives the scored leg a packet
denominator exposes its expected/lost delta through
take_packet_accounting(); the session seam forwards it into
the passport's loss rate. Adapters with no denominator return
None. No licensed ASVspoof data is touched, no model is
downloaded, and no live call is scored.
"""

from __future__ import annotations

import base64
import json
import struct

import numpy as np
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from shieldcall.ingest.accounting import PacketAccounting
from shieldcall.ingest.amazon_connect import AmazonConnectStream
from shieldcall.ingest.asterisk import AsteriskRtpStream
from shieldcall.ingest.frame import FRAME_SAMPLES_8K, MediaFrame
from shieldcall.ingest.freeswitch import FreeSwitchMediaStream
from shieldcall.ingest.inapp import InAppMediaStream
from shieldcall.ingest.siprec import SiprecRtpStream
from shieldcall.ingest.telnyx import TelnyxMediaStream
from shieldcall.ingest.twilio import TwilioMediaStream
from shieldcall.ingest.vonage import VonageMediaStream
from shieldcall.pipeline import PipelineConfig
from shieldcall.runtime.runtime import SidecarRuntime
from shieldcall.serve.http_app import create_app
from test_amazon_connect_ingest import _fragment

CALL_ID = "CA11111111111111111111111111111111"


# -- accounting shape -----------------------------------------------------


def test_accounting_refuses_negative_and_overfull_counts():
    with pytest.raises(ValueError, match="must not be negative"):
        PacketAccounting(total=-1, lost=0)
    with pytest.raises(ValueError, match="must not be negative"):
        PacketAccounting(total=5, lost=-1)
    with pytest.raises(ValueError, match="exceeds total"):
        PacketAccounting(total=2, lost=3)
    with pytest.raises(ValueError, match="exceeds total"):
        PacketAccounting(total=2, lost=1, concealed=2)
    with pytest.raises(TypeError, match="must be an int"):
        PacketAccounting(total=True, lost=0)


def test_accounting_loss_rate():
    assert PacketAccounting(total=4, lost=1).loss_rate == 0.25
    assert PacketAccounting(total=4, lost=1, concealed=1).loss_rate == 0.5
    assert PacketAccounting(total=0, lost=0).loss_rate == 0.0


# -- Twilio -----------------------------------------------------------------


def _twilio_stream(tracks=("inbound",)):
    stream = TwilioMediaStream(CALL_ID)
    stream.handle_message({"event": "connected", "protocol": "Call", "version": "1.0.0"})
    stream.handle_message(
        {
            "event": "start",
            "sequenceNumber": "1",
            "start": {
                "streamSid": "MZ1",
                "callSid": CALL_ID,
                "tracks": list(tracks),
                "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000, "channels": 1},
            },
            "streamSid": "MZ1",
        }
    )
    return stream


def _twilio_media(chunk, timestamp_ms, track="inbound"):
    return {
        "event": "media",
        "sequenceNumber": str(chunk + 2),
        "media": {
            "track": track,
            "chunk": str(chunk),
            "timestamp": str(timestamp_ms),
            "payload": base64.b64encode(bytes([0xFF]) * 160).decode("ascii"),
        },
        "streamSid": "MZ1",
    }


def test_twilio_clean_stream_counts_received_only():
    stream = _twilio_stream()
    stream.handle_message(_twilio_media(1, 0))
    stream.handle_message(_twilio_media(2, 20))
    assert stream.take_packet_accounting() == PacketAccounting(total=2, lost=0)
    assert stream.take_packet_accounting() is None
    assert stream.stats()["lost_packets"] == 0


def test_twilio_whole_payload_gap_counts_lost_and_expected():
    stream = _twilio_stream()
    stream.handle_message(_twilio_media(1, 0))
    assert stream.take_packet_accounting() == PacketAccounting(total=1, lost=0)
    # Timestamp jumps 40 ms: one whole 20 ms payload never arrived.
    stream.handle_message(_twilio_media(2, 40))
    assert stream.take_packet_accounting() == PacketAccounting(total=2, lost=1)
    assert stream.stats()["lost_packets"] == 1


def test_twilio_sub_payload_gap_counts_no_lost_packet():
    stream = _twilio_stream()
    stream.handle_message(_twilio_media(1, 0))
    stream.take_packet_accounting()
    # 10 ms jump: less than one payload; no packet is invented.
    stream.handle_message(_twilio_media(2, 30))
    assert stream.take_packet_accounting() == PacketAccounting(total=1, lost=0)


def test_twilio_duplicate_and_other_track_contribute_nothing():
    stream = _twilio_stream(tracks=("inbound", "outbound"))
    stream.handle_message(_twilio_media(1, 0, track="outbound"))
    assert stream.take_packet_accounting() is None
    stream.handle_message(_twilio_media(1, 0))
    stream.handle_message(_twilio_media(1, 0))  # duplicate chunk + timestamp
    assert stream.take_packet_accounting() == PacketAccounting(total=1, lost=0)


# -- Telnyx -----------------------------------------------------------------


def _telnyx_stream():
    stream = TelnyxMediaStream(CALL_ID)
    stream.handle_message({"event": "connected", "version": "1.0.0"})
    stream.handle_message(
        {
            "event": "start",
            "sequence_number": "1",
            "start": {
                "user_id": "u1",
                "call_control_id": CALL_ID,
                "call_session_id": "s1",
                "from": "+10000000000",
                "to": "+10000000001",
                "media_format": {"encoding": "PCMU", "sample_rate": 8000, "channels": 1},
            },
            "stream_id": "ST1",
        }
    )
    return stream


def _telnyx_media(chunk, timestamp, track="inbound"):
    return {
        "event": "media",
        "sequence_number": str(chunk + 3),
        "media": {
            "track": track,
            "chunk": str(chunk),
            "timestamp": str(timestamp),
            "payload": base64.b64encode(bytes([0xFF]) * 160).decode("ascii"),
        },
        "stream_id": "ST1",
    }


def test_telnyx_timestamp_gap_counts_whole_payloads():
    stream = _telnyx_stream()
    stream.handle_message(_telnyx_media(1, 0))
    assert stream.take_packet_accounting() == PacketAccounting(total=1, lost=0)
    # RTP timestamp jumps 320 samples: one whole payload lost.
    stream.handle_message(_telnyx_media(2, 320))
    assert stream.take_packet_accounting() == PacketAccounting(total=2, lost=1)


def test_telnyx_chunk_gap_alone_counts_nothing_lost():
    stream = _telnyx_stream()
    stream.handle_message(_telnyx_media(1, 0))
    stream.take_packet_accounting()
    # Chunk jumps 1 -> 3 with contiguous timestamps: the shared
    # counter cannot say which leg lost media, so no lost count.
    stream.handle_message(_telnyx_media(3, 160))
    assert stream.stats()["chunk_gaps"] == 1
    assert stream.take_packet_accounting() == PacketAccounting(total=1, lost=0)


def test_telnyx_other_track_contributes_nothing():
    stream = _telnyx_stream()
    stream.handle_message(_telnyx_media(1, 0, track="outbound"))
    assert stream.take_packet_accounting() is None


# -- RTP (Asterisk / SIPREC) --------------------------------------------------


def _rtp(seq, ts, payload, ssrc=0x12345678, pt=0):
    b0 = 0x80
    b1 = pt & 0x7F
    return struct.pack(">BBHII", b0, b1, seq & 0xFFFF, ts & 0xFFFFFFFF, ssrc) + payload


def test_rtp_sequence_jump_counts_lost_packets():
    stream = AsteriskRtpStream(CALL_ID)
    stream.handle_datagram(_rtp(0, 0, bytes([0xFF]) * 160))
    assert stream.take_packet_accounting() == PacketAccounting(total=1, lost=0)
    stream.handle_datagram(_rtp(3, 480, bytes([0xFF]) * 160))
    assert stream.take_packet_accounting() == PacketAccounting(total=3, lost=2)
    assert stream.stats()["lost_packets"] == 2


def test_rtp_timestamp_only_gap_counts_no_lost_packet():
    stream = AsteriskRtpStream(CALL_ID)
    stream.handle_datagram(_rtp(0, 0, bytes([0xFF]) * 160))
    stream.take_packet_accounting()
    # Sequence continuous, clock jumps past the payload end: a
    # gap the sequence number did not see, not packet loss.
    stream.handle_datagram(_rtp(1, 400, bytes([0xFF]) * 160))
    assert stream.stats()["gaps"] == 1
    assert stream.take_packet_accounting() == PacketAccounting(total=1, lost=0)


def test_rtp_duplicate_counts_once():
    stream = AsteriskRtpStream(CALL_ID)
    stream.handle_datagram(_rtp(0, 0, bytes([0xFF]) * 160))
    assert stream.handle_datagram(_rtp(0, 0, bytes([0xFF]) * 160)) == []
    assert stream.take_packet_accounting() == PacketAccounting(total=1, lost=0)


def test_siprec_ssrc_repin_counts_no_lost_packet():
    stream = SiprecRtpStream(CALL_ID, "1", "inbound", 0, stream_id="s1")
    stream.handle_datagram(_rtp(0, 0, bytes([0xFF]) * 160, ssrc=0x1111))
    stream.take_packet_accounting()
    # New SSRC, new epoch: the re-pinned packet counts as
    # received, with no lost count across the reset.
    stream.handle_datagram(_rtp(5, 800, bytes([0xFF]) * 160, ssrc=0x2222))
    assert stream.stats()["ssrc_repinned"] == 1
    assert stream.take_packet_accounting() == PacketAccounting(total=1, lost=0)


# -- In-app -------------------------------------------------------------------


class _StubDecoder:
    """Returns 160 constant samples per packet, like the ADR-015 tests."""

    def __init__(self):
        self.closed = False

    def decode(self, packet):
        return np.full(160, 0.5, dtype=np.float32)

    def close(self):
        self.closed = True


def _inapp_stream(track="far-end"):
    stream = InAppMediaStream(call_id=CALL_ID, decoder=_StubDecoder())
    stream.handle_message(
        {
            "type": "hello",
            "codec": "opus",
            "sample_rate": 48000,
            "channels": 1,
            "track": track,
        }
    )
    return stream


def _inapp_media(seq, timestamp):
    return {
        "type": "media",
        "seq": seq,
        "timestamp": timestamp,
        "payload": base64.b64encode(b"\x01\x02\x03").decode("ascii"),
    }


def test_inapp_timestamp_jump_with_continuous_sequence_counts_no_loss():
    stream = _inapp_stream()
    stream.handle_message(_inapp_media(0, 0))
    stream.handle_message(_inapp_media(1, 4800))  # 100 ms jump, seq continuous
    assert stream.take_packet_accounting() == PacketAccounting(total=2, lost=0)


def test_inapp_sequence_gap_flushed_counts_lost_packets():
    stream = _inapp_stream()
    stream.handle_message(_inapp_media(0, 0))
    # seq 2 arrives 100 ms past the anchor: the reorder window
    # expires, seq 1 is counted lost, seq 2 is appended.
    stream.handle_message(_inapp_media(2, 4800))
    assert stream.stats()["lost_packets"] == 1
    assert stream.take_packet_accounting() == PacketAccounting(total=3, lost=1)


def test_inapp_near_end_stream_returns_no_accounting():
    stream = _inapp_stream(track="near-end")
    stream.handle_message(_inapp_media(0, 0))
    stream.handle_message(_inapp_media(5, 4800))
    assert stream.stats()["lost_packets"] == 4
    assert stream.take_packet_accounting() is None


# -- No-denominator adapters ----------------------------------------------------


def test_vonage_returns_no_accounting():
    stream = VonageMediaStream(call_id=CALL_ID)
    stream.handle_message(
        {"event": "websocket:connected", "content-type": "audio/l16;rate=8000"}
    )
    stream.handle_audio(struct.pack("<160h", *([0] * 160)))
    assert stream.take_packet_accounting() is None


def test_freeswitch_returns_no_accounting():
    stream = FreeSwitchMediaStream(CALL_ID)
    stream.handle_text(json.dumps({"sample_rate": 8000, "mix_type": "mono"}))
    stream.handle_audio(struct.pack("<160h", *([0] * 160)))
    assert stream.take_packet_accounting() is None


def test_amazon_connect_returns_no_accounting():
    stream = AmazonConnectStream(call_id=CALL_ID)
    blocks = [(1, 0, [0] * 160)]
    stream.feed_fragment(_fragment(blocks, contact_id=CALL_ID))
    assert stream.take_packet_accounting() is None


# -- Session seam ---------------------------------------------------------------


def _burst(seconds=0.5, sr=8000, seed=0):
    t = np.arange(int(seconds * sr)) / sr
    burst = ((t % 0.3) < 0.2).astype(float)
    voiced = sum(np.sin(2.0 * np.pi * 120 * k * t) / (k**0.7) for k in range(1, 60))
    voiced = voiced / np.max(np.abs(voiced)) * 0.5
    rng = np.random.RandomState(seed)
    return (voiced * burst + rng.randn(len(t)) * 0.005).astype(np.float32)


def _frames(samples, codec="", rate=0, n_frames=1):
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


def _session():
    rt = SidecarRuntime(max_calls=4, pipeline_config=PipelineConfig(channel=None))
    return rt, rt.open_call(CALL_ID)


def test_push_frames_notes_accounting_before_the_audio():
    rt, sess = _session()
    frames = _frames(_burst(), codec="PCMU", rate=8000, n_frames=50)
    sess.push_frames(frames, PacketAccounting(total=26, lost=1))
    passport = sess.pipeline.last_passport
    assert passport is not None
    assert passport.loss_observed is True
    assert passport.loss_rate == pytest.approx(1 / 26)
    assert passport.cell == "narrowband_g711"
    rt.close_call(CALL_ID)


def test_push_frames_accounting_only_batch_notes_without_frames():
    rt, sess = _session()
    assert sess.push_frames([], PacketAccounting(total=5, lost=1)) == []
    sess.push_audio(_burst(), 8000)
    passport = sess.pipeline.last_passport
    assert passport is not None
    assert passport.loss_observed is True
    assert passport.loss_rate == pytest.approx(1 / 5)
    rt.close_call(CALL_ID)


def test_push_frames_accounting_preserves_closed_and_shed_behaviour():
    rt, sess = _session()
    sess.close()
    with pytest.raises(RuntimeError, match="is closed"):
        sess.push_frames(
            _frames(np.zeros(80, dtype=np.float32)),
            PacketAccounting(total=1, lost=0),
        )

    rt2 = SidecarRuntime(max_calls=1, pipeline_config=PipelineConfig(channel=None))
    rt2.open_call("first")
    shed = rt2.open_call("second")
    assert shed.shed is True
    events = shed.push_frames(
        _frames(_burst(), codec="PCMU", rate=8000, n_frames=50),
        PacketAccounting(total=26, lost=1),
    )
    assert len(events) == 1 and events[0].shed is True
    assert shed.pipeline.last_passport is None


def test_push_frames_accounting_leaves_cscf_risk_identical():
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
    frames = _frames(audio, codec="PCMU", rate=8000, n_frames=50)
    plain = risks(lambda s: s.push_frames(frames))
    accounted = risks(
        lambda s: s.push_frames(frames, PacketAccounting(total=26, lost=1))
    )
    assert accounted == plain
    assert plain


# -- Route end to end -------------------------------------------------------------


def test_twilio_route_forwards_accounting_to_the_passport():
    cfg = PipelineConfig(channel=None)
    rt = SidecarRuntime(max_calls=4, pipeline_config=cfg)
    client = TestClient(create_app(rt))
    client.post("/v1/calls", json={"call_id": CALL_ID})
    with client.websocket_connect(f"/v1/ingest/twilio?call_id={CALL_ID}") as ws:
        ws.send_json({"event": "connected", "protocol": "Call", "version": "1.0.0"})
        ws.send_json(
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
        # 25 x 20 ms with one whole payload skipped at chunk 13:
        # 25 received, 1 lost, over one 500 ms passport window.
        for chunk in range(1, 26):
            timestamp = (chunk - 1) * 20 + (20 if chunk >= 13 else 0)
            ws.send_json(
                {
                    "event": "media",
                    "sequenceNumber": str(chunk + 2),
                    "media": {
                        "track": "inbound",
                        "chunk": str(chunk),
                        "timestamp": str(timestamp),
                        "payload": base64.b64encode(bytes([0xFF]) * 160).decode("ascii"),
                    },
                    "streamSid": "MZ1",
                }
            )
            ws.receive_json()
    sess = rt.get_call(CALL_ID)
    assert sess is not None
    passport = sess.pipeline.last_passport
    assert passport is not None
    assert passport.declared_codec == "PCMU"
    assert passport.loss_observed is True
    assert passport.loss_rate == pytest.approx(1 / 26)
    client.delete(f"/v1/calls/{CALL_ID}")
