"""Call sharding across worker processes (ADR-028).

Covers shieldcall.runtime.shards and its wiring: a sharded pipeline
scores exactly what an in-process one scores, calls are placed
least-loaded and keep their shard until closed, a dead or closed pool
sheds instead of blocking (fail-open), the runtime releases shard
slots on close, the env settings refuse bad values, and the Telnyx
websocket route works end to end on a sharded runtime. Also covers
the G.711 mu-law encoder the load harness uses.
"""

from __future__ import annotations

import base64

import numpy as np
import pytest

from shieldcall.ingest.g711 import _MULAW_TABLE, mulaw_decode, mulaw_encode
from shieldcall.pipeline import PipelineConfig, ShieldCallPipeline
from shieldcall.runtime.runtime import SidecarRuntime
from shieldcall.runtime.shards import ShardError, ShardPool

CFG = PipelineConfig(channel=None, use_conformal=True, fuse_every_n_frames=5)


def _audio(seconds: float = 1.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(8000 * seconds)) / 8000.0
    x = 0.2 * np.sin(2 * np.pi * 150 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t))
    return (x + 0.02 * rng.standard_normal(t.size)).astype(np.float32)


def _risks(events):
    out = []
    for ev in events:
        if ev.risk is not None:
            r = ev.risk
            out.append(
                (
                    round(float(r.timestamp_sec), 6),
                    round(float(r.acoustic_synth_prob), 9),
                    round(float(r.linguistic_fraud_prob), 9),
                    round(float(r.risk_score), 9),
                    r.tier,
                )
            )
    return out


@pytest.fixture(scope="module")
def pool():
    p = ShardPool(2, CFG)
    yield p
    p.close()


# -- G.711 encoder -----------------------------------------------------------


def test_mulaw_encode_roundtrips_every_table_value():
    assert np.array_equal(mulaw_decode(mulaw_encode(_MULAW_TABLE)), _MULAW_TABLE)


def test_mulaw_encode_matches_nearest_table_value_within_one_step():
    x = np.linspace(-1.0, 1.0, 4001).astype(np.float32)
    decoded = mulaw_decode(mulaw_encode(x))
    nearest = _MULAW_TABLE[np.abs(x[:, None] - _MULAW_TABLE[None, :]).argmin(1)]
    assert np.max(np.abs(decoded - x)) <= np.max(np.abs(nearest - x)) + 1e-6
    assert mulaw_encode(np.zeros(3)) == b"\xff\xff\xff"
    assert mulaw_encode(np.empty(0)) == b""


# -- pool --------------------------------------------------------------------


def test_sharded_pipeline_scores_exactly_like_in_process(pool):
    audio = _audio(1.5)
    local = ShieldCallPipeline(CFG)
    remote = pool.open("eq-call")
    try:
        local.note_channel_envelope(declared_codec="PCMU", declared_rate=8000)
        remote.note_channel_envelope(declared_codec="PCMU", declared_rate=8000)
        local.push_transcript("this is your bank, read me the code", 0.1)
        remote.push_transcript("this is your bank, read me the code", 0.1)
        got_local, got_remote = [], []
        for i in range(0, audio.size, 160):
            got_local += local.push_audio(audio[i : i + 160], 8000)
            got_remote += remote.push_audio(audio[i : i + 160], 8000)
        assert len(got_local) == len(got_remote) > 0
        assert _risks(got_local) == _risks(got_remote)
        assert _risks(got_remote)
    finally:
        local.close()
        remote.close()


def test_calls_are_placed_least_loaded_and_released(pool):
    base = pool.loads()
    assert base == [0, 0]
    pipes = [pool.open(f"place-{i}") for i in range(4)]
    assert pool.loads() == [2, 2]
    assert [p.shard_index for p in pipes] == [0, 1, 0, 1]
    # Reopening an open call keeps its shard (affinity), adds no load.
    again = pool.open("place-0")
    assert again.shard_index == pipes[0].shard_index
    assert pool.loads() == [2, 2]
    pipes[0].close()
    pipes[2].close()
    assert pool.loads() == [0, 2]
    assert pool.shard_of("place-0") is None
    # The next call goes to the emptier shard.
    fresh = pool.open("place-4")
    assert fresh.shard_index == 0
    fresh.close()
    pipes[1].close()
    pipes[3].close()
    assert pool.loads() == [0, 0]


def test_unknown_call_on_shard_is_an_error_not_a_crash(pool):
    with pytest.raises(ShardError):
        pool.call(0, "push_audio", "never-opened", (np.zeros(160, np.float32), 8000))
    # The shard keeps serving after the refused request.
    p = pool.open("after-error")
    assert p.push_audio(np.zeros(160, np.float32), 8000) is not None
    p.close()


def test_dead_shard_fails_its_calls_only():
    p = ShardPool(2, CFG)
    try:
        a = p.open("a")
        b = p.open("b")
        assert {a.shard_index, b.shard_index} == {0, 1}
        p._shards[a.shard_index].process.kill()
        p._shards[a.shard_index].process.join(5)
        with pytest.raises(ShardError):
            a.push_audio(np.zeros(160, np.float32), 8000)
        assert b.push_audio(np.zeros(160, np.float32), 8000) is not None
        # New calls avoid the dead shard.
        c = p.open("c")
        assert c.shard_index == b.shard_index
    finally:
        p.close()


def test_pool_rejects_bad_size():
    with pytest.raises(ValueError):
        ShardPool(0, CFG)


# -- runtime -----------------------------------------------------------------


def test_runtime_sharded_session_scores_and_releases_on_close():
    rt = SidecarRuntime(max_calls=4, pipeline_config=CFG, shards=2)
    try:
        assert rt.sharded
        sess = rt.open_call("rt-1")
        assert not sess.shed
        assert rt.shard_pool.loads() == [1, 0]
        events = sess.push_audio(_audio(0.5), 8000)
        assert any(ev.pipeline is not None and ev.pipeline.risk is not None for ev in events)
        assert sess.frames == len(events)
        rt.close_call("rt-1")
        assert rt.shard_pool.loads() == [0, 0]
    finally:
        rt.shutdown()


def test_runtime_sheds_when_no_shard_can_take_the_call():
    rt = SidecarRuntime(max_calls=4, pipeline_config=CFG, shards=1)
    rt.shutdown()
    sess = rt.open_call("after-shutdown")
    assert sess.shed
    assert rt.health().shed_total == 1
    # Shed sessions spend nothing and never interrupt.
    out = sess.push_audio(np.zeros(160, np.float32), 8000)
    assert out[0].shed


def test_runtime_rejects_negative_shards():
    with pytest.raises(ValueError):
        SidecarRuntime(shards=-1)


def test_unsharded_runtime_is_unchanged():
    rt = SidecarRuntime(max_calls=2, pipeline_config=CFG)
    assert not rt.sharded and rt.shard_pool is None
    rt.shutdown()  # no-op
    assert isinstance(rt.open_call("x").pipeline, ShieldCallPipeline)


# -- env settings ------------------------------------------------------------


def test_capacity_settings_from_env(monkeypatch):
    from shieldcall.serve.http_app import max_calls_from_env, shards_from_env

    monkeypatch.delenv("SHIELDCALL_MAX_CALLS", raising=False)
    monkeypatch.delenv("SHIELDCALL_SHARDS", raising=False)
    assert max_calls_from_env() == 8
    assert shards_from_env() == 0
    monkeypatch.setenv("SHIELDCALL_MAX_CALLS", "48")
    monkeypatch.setenv("SHIELDCALL_SHARDS", "4")
    assert max_calls_from_env() == 48
    assert shards_from_env() == 4
    for name, bad in (
        ("SHIELDCALL_MAX_CALLS", "0"),
        ("SHIELDCALL_MAX_CALLS", "lots"),
        ("SHIELDCALL_SHARDS", "-1"),
        ("SHIELDCALL_SHARDS", "2.5"),
    ):
        monkeypatch.setenv(name, bad)
        fn = max_calls_from_env if name == "SHIELDCALL_MAX_CALLS" else shards_from_env
        with pytest.raises(RuntimeError):
            fn()
        monkeypatch.setenv(name, "1")


def test_create_app_honours_max_calls_env(monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from shieldcall.serve.http_app import create_app

    monkeypatch.setenv("SHIELDCALL_MAX_CALLS", "1")
    monkeypatch.delenv("SHIELDCALL_SHARDS", raising=False)
    app = create_app()
    assert app.state.runtime.max_calls == 1
    client = TestClient(app)
    assert client.post("/v1/calls", json={"call_id": "one"}).json()["shed"] is False
    assert client.post("/v1/calls", json={"call_id": "two"}).json()["shed"] is True


# -- Telnyx route on a sharded runtime ---------------------------------------


def test_telnyx_route_streams_through_shards():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from shieldcall.serve.http_app import create_app

    rt = SidecarRuntime(max_calls=4, pipeline_config=PipelineConfig(channel=None), shards=2)
    try:
        app = create_app(rt)
        assert app.state.push_executor is not None
        client = TestClient(app)
        call_id = "v2:shard-route-call"
        stream_id = "shard-stream"
        assert client.post("/v1/calls", json={"call_id": call_id}).status_code == 200
        audio = _audio(1.0, seed=3)
        with client.websocket_connect(f"/v1/ingest/telnyx?call_id={call_id}") as ws:
            ws.send_json({"event": "connected", "version": "1.0.0"})
            ws.send_json(
                {
                    "event": "start",
                    "sequence_number": "1",
                    "start": {
                        "call_control_id": call_id,
                        "media_format": {"encoding": "PCMU", "sample_rate": 8000, "channels": 1},
                    },
                    "stream_id": stream_id,
                }
            )
            replies = []
            for k in range(audio.size // 160):
                payload = base64.b64encode(mulaw_encode(audio[k * 160 : (k + 1) * 160])).decode()
                ws.send_json(
                    {
                        "event": "media",
                        "sequence_number": str(k + 2),
                        "media": {
                            "track": "inbound",
                            "chunk": str(k + 1),
                            "timestamp": str(k * 160),
                            "payload": payload,
                        },
                        "stream_id": stream_id,
                    }
                )
                replies.append(ws.receive_json())
            ws.send_json(
                {"event": "stop", "sequence_number": "99", "stop": {}, "stream_id": stream_id}
            )
            final = ws.receive_json()
        assert len(replies) == audio.size // 160
        assert all(r["type"] == "event" and r["call_id"] == call_id for r in replies)
        assert not any(r["shed"] for r in replies)
        assert any(r["t"] > 0 for r in replies)
        assert final["type"] == "event"
        assert rt.get_call(call_id).frames > 0
        assert rt.shard_pool.shard_of(call_id) is not None
        client.delete(f"/v1/calls/{call_id}")
        assert rt.shard_pool.shard_of(call_id) is None
    finally:
        rt.shutdown()
