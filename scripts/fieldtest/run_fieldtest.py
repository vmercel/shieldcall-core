"""Run the full field test set and save results csv/json.

    ./run_fieldtest.sh [--scorer baseline|pipeline|module:Class]
                       [--feed twilio_loopback|direct_16k] [--pace 1.0]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import harness
import scorers

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer", default="frozen_v9",
                    help="frozen_v9 (default, frozen policy), baseline, "
                         "pipeline, or module.path:ClassName")
    ap.add_argument("--feed", default="twilio_loopback",
                    choices=list(harness.FEEDS))
    ap.add_argument("--pace", type=float, default=0.0)
    ap.add_argument("--warn-threshold", type=float, default=0.80,
                    help="EMA warn threshold. Default 0.80 belongs to "
                         "the baseline scorer. Use 0.68 for the sprint 2 "
                         "SSL scorer with its Platt map (ADR-056).")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    args = ap.parse_args()

    policy_spec = None
    if args.scorer == "frozen_v9":
        from field_scorer import frozen_policy_spec
        policy_spec = frozen_policy_spec()
    scorer = scorers.load_scorer(args.scorer)
    scenarios = harness.build_scenarios()
    all_results = {}
    t0 = time.time()
    for sc in scenarios:
        results = harness.run_scenario(
            sc, scorer, feed=args.feed, pace=args.pace,
            warn=harness.WarnConfig(threshold=args.warn_threshold),
            policy_spec=policy_spec)
        all_results[sc.scenario_id] = results
        m = harness.scenario_metrics(sc, results)
        print(f"{sc.scenario_id:24s} dur {m['duration_sec']:5.1f}s "
              f"warns {m['warn_events']} true {m['true_warns']} "
              f"false {m['false_warns']} ttw {m['time_to_warn_sec']} "
              f"abstain {m['abstention_rate_speech']}")
    wall = time.time() - t0
    audio_sec = sum(s.duration_sec for s in scenarios)
    meta = {
        "scorer": getattr(scorer, "name", args.scorer),
        "scorer_spec": args.scorer,
        "feed": args.feed,
        "pace": args.pace,
        "chunk_sec": harness.CHUNK_SEC,
        "warn_rule": ("frozen v9 OR policy: scaled accumulator warn 3.25 "
                      "or EMA 0.80 confirm 2 (ADR-057)"
                      if policy_spec is not None else
                      f"EMA alpha 0.5 >= {args.warn_threshold:.2f} for 2 "
                      "consecutive chunks, rearm below 0.40 for 2 chunks"),
        "warn_policy_spec": policy_spec,
        "constructed_calls": True,
        "data": "ASVspoof 2019 LA test split utterances, unseen attacks",
        "audio_sec": round(audio_sec, 1),
        "wall_sec": round(wall, 1),
        "real_time_factor": round(wall / audio_sec, 3),
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
    }
    if hasattr(scorer, "calib_chunk_auc"):
        meta["baseline_calib_chunk_auc_dev_wire"] = scorer.calib_chunk_auc
    out = harness.write_results(args.out, scenarios, all_results, meta)
    print()
    print(json.dumps(out["aggregate"], indent=1))
    print(f"audio {audio_sec:.1f}s wall {wall:.1f}s "
          f"RTF {wall / audio_sec:.3f} on {os.cpu_count()} CPUs")
    print(f"results in {args.out}: scenarios.json metrics.json "
          "metrics.csv chunks.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
