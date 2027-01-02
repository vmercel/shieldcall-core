"""Frozen v9 warn policy, ported from loop/field test_policy.py."""
import os
import sys

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "scripts", "fieldtest"))

from policy import (AccumulatorPolicy, EmaPolicy, evaluate_calls,
                    make_policy)

FROZEN_SPEC = {"family": "or", "acc_family": "accumulator_scaled",
               "warn_t": 3.25, "ema_threshold": 0.8,
               "scorer": "v2safe_w2", "abstain_band": None}


def test_ema_matches_harness_shape():
    p = EmaPolicy(0.80)
    assert p.update(0.9)[0] is False
    assert p.update(0.9)[0] is True
    assert p.update(0.9)[0] is False
    for _ in range(6):
        p.update(0.0)
    assert p.warn_active is False


def test_accumulator_warn_and_rearm():
    p = AccumulatorPolicy(2.0)
    assert p.update(0.9)[0] is False
    assert p.update(0.9)[0] is True
    assert p.update(0.9)[0] is False
    for _ in range(10):
        p.update(0.05)
    assert p.warn_active is False
    assert p.s >= -1.0


def test_accumulator_abstain_holds_state():
    p = AccumulatorPolicy(2.0)
    p.update(0.9)
    s = p.s
    started, _active, val = p.update(None)
    assert started is False and val == s


def test_evaluate_counts():
    calls = [
        {"call_id": "a", "call_type": "switch", "bona_sec": 4.0,
         "fake_start_sec": 4.0},
        {"call_id": "b", "call_type": "bona_only", "bona_sec": 8.0,
         "fake_start_sec": None},
    ]
    chunks = {
        "a": [{"t_end": 0.5, "truth": "bona_fide", "prob": 0.1},
              {"t_end": 4.5, "truth": "spoof", "prob": 0.9},
              {"t_end": 5.0, "truth": "spoof", "prob": 0.9},
              {"t_end": 5.5, "truth": "spoof", "prob": 0.9}],
        "b": [{"t_end": 0.5, "truth": "bona_fide", "prob": 0.1},
              {"t_end": 1.0, "truth": "bona_fide", "prob": 0.1}],
    }
    r = evaluate_calls(calls, chunks,
                       {"family": "ema", "threshold": 0.65})
    assert r["spoof_warned"] == 1 and r["false_warns"] == 0
    assert r["median_ttw_sec"] == 1.5


def test_frozen_or_policy_warns_on_strong_chunks():
    p = make_policy(FROZEN_SPEC)
    assert p.update(0.98)[0] is False
    started, active, _state = p.update(0.98)
    assert started is True and active is True


def test_frozen_or_policy_quiet_on_bona_chunks():
    p = make_policy(FROZEN_SPEC)
    for _ in range(20):
        started, active, _state = p.update(0.05)
        assert started is False and active is False
