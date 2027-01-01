"""Tests for harness logic: scenario building, warn rule, metrics math.

No ASVspoof audio and no model training here. Fake scorers and fake
meta rows only, so the tests run in seconds anywhere.

    ../../shieldcall/shieldcall-core/.venv/bin/python test_harness.py
    (also runs under pytest if it is installed)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import harness
from harness import (ChunkResult, Scenario, Segment, WarnConfig,
                     aggregate_metrics, chunk_ground_truth, mulaw_encode,
                     scenario_metrics)


def seg(caller, attack="bonafide", t0=0.0, t1=4.0):
    return Segment(utt="LA_E_0000001", speaker="LA_0001", attack=attack,
                   attack_family="bonafide" if caller == "bona_fide" else "TTS",
                   caller_type=caller, codec_path="twilio_mulaw_8k",
                   intent_label="not_measured", source_path="/nonexistent.flac",
                   cache_split="test", cache_index=0, t_start=t0, t_end=t1)


def result(sid, idx, t0, truth, prob, warn_started=False, warn_active=False):
    return ChunkResult(scenario_id=sid, chunk_index=idx, t_start=t0,
                       t_end=t0 + 0.5, ground_truth=truth, prob_spoof=prob,
                       smoothed=prob, warn_active=warn_active,
                       warn_started=warn_started,
                       abstain_reason="" if prob is not None else "low_energy",
                       score_ms=1.0)


# --------------------------------------------------------------- scenarios
def test_attack_family_map():
    assert harness.ATTACK_FAMILY["A08"] == "TTS"
    assert harness.ATTACK_FAMILY["A17"] == "VC"
    assert harness.ATTACK_FAMILY["A13"] == "TTS_VC"
    assert harness.ATTACK_FAMILY["bonafide"] == "bonafide"


def test_pick_is_deterministic_and_unique():
    rows = [{"utt": f"U{i}", "attack": "A08", "speaker": "S", "path": "p"}
            for i in range(20)]
    used = set()
    a = harness.pick(rows, "A08", 3, seed=5, used=used)
    b = harness.pick(rows, "A08", 3, seed=5, used=used)
    assert len({r["utt"] for _, r in a + b}) == 6  # no reuse across picks
    used2 = set()
    c = harness.pick(rows, "A08", 3, seed=5, used=used2)
    assert [r["utt"] for _, r in a] == [r["utt"] for _, r in c]
    try:
        harness.pick(rows, "A19", 1, seed=5, used=set())
        raise AssertionError("pick should have raised")
    except ValueError:
        pass


def test_ground_truth_switch_and_mixed():
    sc = Scenario("s", "mid_call_switch", "d", "script",
                  [seg("bona_fide", t0=0.0, t1=4.0),
                   seg("spoof", "A10", t0=4.4, t1=8.4)], gap_sec=0.4)
    assert sc.fake_start_sec == 4.4
    assert sc.ground_truth_at(2.0) == "bona_fide"
    assert sc.ground_truth_at(4.2) == "gap"
    assert sc.ground_truth_at(6.0) == "spoof"
    assert chunk_ground_truth(sc, 3.75, 4.75) == "mixed"
    assert chunk_ground_truth(sc, 4.0, 4.5) == "spoof"
    assert chunk_ground_truth(sc, 4.0, 4.4) == "gap"


def test_mulaw_roundtrip_through_adapter_table():
    from shieldcall.ingest.g711 import mulaw_decode
    x = np.linspace(-0.9, 0.9, 8000)
    back = mulaw_decode(mulaw_encode(x))
    assert np.max(np.abs(back - x)) < 0.02
    assert abs(float(mulaw_decode(mulaw_encode(np.zeros(4)))[0])) < 0.001


# ---------------------------------------------------------------- metrics
def test_metrics_math():
    sc = Scenario("s", "mid_call_switch", "d", "script",
                  [seg("bona_fide", t0=0.0, t1=3600.0),
                   seg("spoof", "A10", t0=3600.0, t1=3610.0)])
    results = [
        result("s", 0, 0.0, "bona_fide", 0.9, warn_started=True),
        result("s", 1, 0.5, "bona_fide", None),
        result("s", 2, 3600.0, "spoof", 0.9),
        result("s", 3, 3602.0, "spoof", 0.9, warn_started=True),
    ]
    m = scenario_metrics(sc, results)
    assert m["false_warns"] == 1 and m["true_warns"] == 1
    assert m["warn_precision"] == 0.5
    assert m["false_warns_per_bona_hour"] == 1.0  # 1 false in 1 bona hour
    assert m["time_to_warn_sec"] == 2.5           # warn chunk ends 3602.5
    assert m["abstention_rate_speech"] == 0.25
    agg = aggregate_metrics([m, m])
    assert agg["false_warns"] == 2
    assert agg["false_warns_per_bona_hour"] == 1.0
    assert agg["spoof_scenarios_warned"] == "2/2"
    assert agg["time_to_warn_sec_median"] == 2.5


def test_metrics_no_warn_no_fake():
    sc = Scenario("b", "bona_fide_only", "d", "script",
                  [seg("bona_fide", t0=0.0, t1=10.0)])
    m = scenario_metrics(sc, [result("b", 0, 0.0, "bona_fide", 0.1)])
    assert m["warn_precision"] is None
    assert m["time_to_warn_sec"] is None
    assert m["false_warns_per_bona_hour"] == 0.0


# ------------------------------------------------------------- warn rule
class ScriptedScorer:
    name = "scripted"
    def __init__(self, probs):
        self.probs = probs
    def reset(self, call_id):
        self.i = 0
    def score_chunk(self, chunk):
        p = self.probs[min(self.i, len(self.probs) - 1)]
        self.i += 1
        if p is None:
            return {"prob_spoof": None, "abstain_reason": "low_energy"}
        return {"prob_spoof": p}


def test_warn_rule_confirm_and_rearm():
    # 6 seconds of fake audio at 16k, fed direct, scripted scores.
    sc = Scenario("w", "spoof_only", "d", "script",
                  [seg("spoof", "A08", t0=0.0, t1=6.0)], gap_sec=0.0)
    orig = harness.build_call_audio
    harness.build_call_audio = lambda s: np.zeros(6 * 16000)
    probs = [0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9]
    try:
        out = harness.run_scenario(sc, ScriptedScorer(probs),
                                   feed="direct_16k", warn=WarnConfig())
    finally:
        harness.build_call_audio = orig
    starts = [r.chunk_index for r in out if r.warn_started]
    # EMA: .9, .9 -> warn at chunk 1. Then decays under 0.40, rearms.
    # Rises again and warns a second time. Two separate warn events.
    assert len(starts) == 2
    assert starts[0] == 1
    assert starts[1] > starts[0] + 2


def test_abstain_chunks_do_not_warn():
    sc = Scenario("w", "spoof_only", "d", "script",
                  [seg("spoof", "A08", t0=0.0, t1=2.0)], gap_sec=0.0)
    orig = harness.build_call_audio
    harness.build_call_audio = lambda s: np.zeros(2 * 16000)
    try:
        out = harness.run_scenario(sc, ScriptedScorer([None] * 4),
                                   feed="direct_16k")
    finally:
        harness.build_call_audio = orig
    assert all(r.prob_spoof is None for r in out)
    assert not any(r.warn_started for r in out)


def test_twilio_loopback_feed_shapes():
    sc = Scenario("t", "bona_fide_only", "d", "script",
                  [seg("bona_fide", t0=0.0, t1=3.0)], gap_sec=0.0)
    audio = (0.3 * np.sin(2 * np.pi * 200 * np.arange(3 * 16000) / 16000))
    chunks = harness.feed_twilio_loopback(sc, audio)
    assert len(chunks) == 6                      # 3 s in 0.5 s chunks
    assert all(c.sample_rate == 8000 for c in chunks)
    assert all(len(c.samples) == 4000 for c in chunks)
    assert chunks[0].t_start == 0.0 and chunks[-1].t_end == 3.0
    assert chunks[0].rms > 0.1                   # tone survived mu-law


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
