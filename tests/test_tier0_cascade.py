"""Experimental Tier 0 cascade in the pipeline (ROADMAP D.1).

Off by default and then frame-for-frame identical to before. On, it
skips feature extraction on non-speech, fully scores one speech frame
in every ``cascade_probe_every`` and holds that score between probes,
and wakes to full-rate scoring on a high probe score, a CUSUM alarm,
a requested-action language stage, and during warmup. Held scores
never feed CUSUM or the coverage tracker.
"""

from __future__ import annotations

import numpy as np
import pytest

from shieldcall.pipeline import PipelineConfig, ShieldCallPipeline


def _speech(seconds: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(8000 * seconds)) / 8000.0
    f0 = 140 + 20 * np.sin(2 * np.pi * 0.5 * t)
    phase = 2 * np.pi * np.cumsum(f0) / 8000
    x = sum(np.sin(k * phase) / k for k in range(1, 12))
    env = (np.sin(2 * np.pi * 3 * t) > -0.3).astype(float)
    return (0.2 * x * env + 0.01 * rng.standard_normal(t.size)).astype(np.float32)


def _run(cfg: PipelineConfig, audio: np.ndarray, transcript=None):
    pipe = ShieldCallPipeline(cfg)
    events = []
    for i in range(0, audio.size - 159, 160):
        if transcript and abs(i / 8000 - transcript[1]) < 1e-9:
            for text in transcript[0]:
                pipe.push_transcript(text, transcript[1])
        events += pipe.push_audio(audio[i : i + 160], 8000)
    pipe.close()
    return pipe, events


def _cfg(**kw):
    base = dict(channel=None, fuse_every_n_frames=5, shadow_audit_seed=1)
    base.update(kw)
    return PipelineConfig(**base)


def test_off_by_default_and_counts_nothing():
    pipe, events = _run(_cfg(), _speech(1.0))
    assert PipelineConfig().acoustic_cascade is False
    assert pipe.cascade_stats()["frames"] == 0
    assert all(ev.acoustic is not None for ev in events)


def test_screens_speech_and_skips_silence():
    audio = np.concatenate([_speech(3.0), np.zeros(8000, np.float32), _speech(3.0, 1)])
    cfg = _cfg(
        acoustic_cascade=True,
        cascade_wake_prob=1.01,
        cascade_warmup_sec=0.0,
        cascade_wake_on_cusum=False,
    )
    pipe, events = _run(cfg, audio)
    st = pipe.cascade_stats()
    assert st["frames"] == len(events)
    assert 0 < st["speech_frames"] < st["frames"]
    # One in four speech frames scored (never woken, no warmup).
    assert st["scored_frames"] == pytest.approx(st["speech_frames"] / 4, abs=2)
    assert st["held_frames"] == st["speech_frames"] - st["scored_frames"]
    assert st["wakes"] == 0
    for ev in events:
        if not ev.acoustic.is_speech:
            assert ev.acoustic.synthetic_prob == 0.0


def test_held_frames_repeat_the_last_probe_score():
    cfg = _cfg(
        acoustic_cascade=True,
        cascade_wake_prob=1.01,
        cascade_warmup_sec=0.0,
        cascade_wake_on_cusum=False,
    )
    _, events = _run(cfg, _speech(2.0))
    speech = [ev.acoustic for ev in events if ev.acoustic.is_speech]
    # Within each probe period the probability is constant.
    for i in range(1, len(speech)):
        if speech[i].embedding is speech[i - 1].embedding:
            assert speech[i].synthetic_prob == speech[i - 1].synthetic_prob
    assert len({a.synthetic_prob for a in speech}) <= len(speech) // 4 + 2


def test_wakes_on_high_probe_score_and_scores_every_frame():
    cfg = _cfg(acoustic_cascade=True, cascade_wake_prob=0.0, cascade_warmup_sec=0.0)
    pipe, _ = _run(cfg, _speech(3.0))
    st = pipe.cascade_stats()
    assert st["wakes"] >= 1
    # Only the frames before the first wake (it needs 3 scores in the
    # window, probed one in four) are held; after it, every frame scores.
    assert st["held_frames"] <= 3 * cfg.cascade_probe_every
    assert st["scored_frames"] >= st["speech_frames"] - 3 * cfg.cascade_probe_every


def test_cusum_wake_can_be_switched_off():
    on = _cfg(acoustic_cascade=True, cascade_wake_prob=1.01, cascade_warmup_sec=0.0)
    off = _cfg(
        acoustic_cascade=True,
        cascade_wake_prob=1.01,
        cascade_warmup_sec=0.0,
        cascade_wake_on_cusum=False,
    )
    audio = _speech(4.0)
    p_on, _ = _run(on, audio)
    p_off, _ = _run(off, audio)
    assert p_off.cascade_stats()["wakes"] == 0
    assert p_on.cascade_stats()["scored_frames"] >= p_off.cascade_stats()["scored_frames"]


def test_warmup_scores_every_speech_frame():
    cfg = _cfg(acoustic_cascade=True, cascade_wake_prob=1.01, cascade_warmup_sec=10.0)
    pipe, _ = _run(cfg, _speech(2.0))
    st = pipe.cascade_stats()
    assert st["scored_frames"] == st["speech_frames"]
    assert st["awake_frames"] == st["speech_frames"]


def test_requested_action_stage_wakes_the_cascade():
    cfg = _cfg(
        acoustic_cascade=True,
        cascade_wake_prob=1.01,
        cascade_warmup_sec=0.0,
        cascade_wake_on_cusum=False,
    )
    from shieldcall.eval.corpora.independent_scripts import independent_scripts

    # The first four turns of ind_s01 end at the PAYMENT stage.
    script = next(x for x in independent_scripts() if x.script_id == "ind_s01")
    turns = [t for _, t in script.turns[:4]]
    quiet, _ = _run(cfg, _speech(4.0))
    pipe, _ = _run(cfg, _speech(4.0), transcript=(turns, 1.0))
    assert pipe._casc_stage == "PAYMENT"
    assert pipe.cascade_stats()["awake_frames"] > quiet.cascade_stats()["awake_frames"]
    assert pipe.cascade_stats()["scored_frames"] > quiet.cascade_stats()["scored_frames"]


def test_reset_clears_cascade_state():
    cfg = _cfg(acoustic_cascade=True)
    pipe = ShieldCallPipeline(cfg)
    audio = _speech(1.0)
    for i in range(0, audio.size - 159, 160):
        pipe.push_audio(audio[i : i + 160], 8000)
    assert pipe.cascade_stats()["frames"] > 0
    pipe.reset()
    assert pipe.cascade_stats()["frames"] == 0
    pipe.close()


def test_cascade_env_settings(monkeypatch):
    from shieldcall.serve.http_app import cascade_settings_from_env

    monkeypatch.delenv("SHIELDCALL_ACOUSTIC_CASCADE", raising=False)
    assert cascade_settings_from_env() == {}
    monkeypatch.setenv("SHIELDCALL_ACOUSTIC_CASCADE", "1")
    monkeypatch.setenv("SHIELDCALL_CASCADE_WAKE_PROB", "0.8")
    monkeypatch.setenv("SHIELDCALL_CASCADE_PROBE_EVERY", "3")
    monkeypatch.setenv("SHIELDCALL_CASCADE_WAKE_ON_CUSUM", "0")
    assert cascade_settings_from_env() == {
        "acoustic_cascade": True,
        "cascade_probe_every": 3,
        "cascade_wake_prob": 0.8,
        "cascade_wake_on_cusum": False,
    }
    monkeypatch.setenv("SHIELDCALL_CASCADE_WAKE_PROB", "2")
    with pytest.raises(RuntimeError):
        cascade_settings_from_env()
    monkeypatch.setenv("SHIELDCALL_CASCADE_WAKE_PROB", "0.8")
    monkeypatch.setenv("SHIELDCALL_ACOUSTIC_CASCADE", "maybe")
    with pytest.raises(RuntimeError):
        cascade_settings_from_env()
