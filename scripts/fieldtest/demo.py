"""One-command Malik demo.

    cd scripts/fieldtest && ./run_demo.sh

Runs eight short constructed calls (real only, TTS fake, VC fake,
mid-call real-to-fake switches, codec degraded, short speech,
long real call), about two minutes of audio, prints a live score dial per
0.5 s chunk, warn events as they fire, and a final metrics table.
Audio goes through the Twilio Media Streams loopback adapter: wire
JSON in, canonical frames out, no socket, no credential, no carrier.
Constructed calls from real ASVspoof utterances. Not real calls.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import harness
import scorers

DEMO_IDS = ["bona_fide_only", "spoof_tts_only", "spoof_vc_only",
            "switch_real_to_fake", "switch_real_to_fake_vc",
            "codec_degraded", "short_caller_speech", "long_bona_fide"]


def dial(prob) -> str:
    if prob is None:
        return "[" + " " * 20 + "] abstain"
    filled = int(round(prob * 20))
    return "[" + "#" * filled + "-" * (20 - filled) + f"] {prob:.2f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer", default="frozen_v9",
                    help="frozen_v9 (default, frozen policy), baseline, "
                         "pipeline, or module.path:ClassName")
    ap.add_argument("--feed", default="twilio_loopback",
                    choices=list(harness.FEEDS))
    ap.add_argument("--pace", type=float, default=0.0,
                    help="1.0 = real-time pace, 0 = as fast as possible")
    ap.add_argument("--full", action="store_true",
                    help="run all scenarios, not just the demo set")
    ap.add_argument("--warn-threshold", type=float, default=0.80,
                    help="EMA warn threshold. Default 0.80 belongs to "
                         "the baseline scorer. Use 0.68 for the sprint 2 "
                         "SSL scorer with its Platt map (ADR-056).")
    args = ap.parse_args()

    policy_spec = None
    if args.scorer == "frozen_v9":
        from field_scorer import frozen_policy_spec
        policy_spec = frozen_policy_spec()
    print("ShieldCall field test demo (constructed calls, known ground truth)")
    if policy_spec is not None:
        print(f"feed: {args.feed} | scorer: {args.scorer} | chunk: 0.5s | "
              "warn: frozen v9 OR policy, scaled accumulator warn 3.25 "
              "or EMA 0.80 confirm 2 (ADR-057)")
    else:
        print(f"feed: {args.feed} | scorer: {args.scorer} | chunk: 0.5s | "
              f"warn: smoothed score >= {args.warn_threshold:.2f} for 2 chunks")
    print("Audio is real ASVspoof 2019 LA speech stitched into calls.")
    print("No live carrier, no real call centre. See README for limits.")
    print()

    scorer = scorers.load_scorer(args.scorer)
    if hasattr(scorer, "calib_chunk_auc"):
        print(f"baseline calibration: chunk AUC {scorer.calib_chunk_auc:.3f} "
              "on dev audio through the same wire path")
        print()

    scenarios = harness.build_scenarios()
    if not args.full:
        scenarios = [s for s in scenarios if s.scenario_id in DEMO_IDS]

    all_results = {}
    t0 = time.time()
    for sc in scenarios:
        # Build once to print ground truth times before scoring.
        harness.build_call_audio(sc)
        print(f"=== {sc.scenario_id} ({sc.kind}) ===")
        print(sc.description)
        for seg in sc.segments:
            print(f"  {seg.t_start:5.1f}-{seg.t_end:5.1f}s  "
                  f"{seg.caller_type:9s} {seg.attack:8s} "
                  f"{seg.attack_family:8s} {seg.utt}  codec: {seg.codec_path}")
        print(f"  intent script label: {sc.intent_script} "
              "(label only, ASVspoof has no transcripts)")

        def show(r: harness.ChunkResult):
            tag = ""
            if r.warn_started:
                tag = "  *** WARN ***"
            elif r.warn_active:
                tag = "  (warn active)"
            if policy_spec is not None:
                print(f"  t={r.t_start:5.1f}s truth={r.ground_truth:9s} "
                      f"{dial(r.prob_spoof)} state="
                      f"{'--' if r.smoothed is None else format(r.smoothed, '.3f')}"
                      f"{tag}")
            else:
                prob = r.smoothed if r.smoothed is not None else r.prob_spoof
                print(f"  t={r.t_start:5.1f}s truth={r.ground_truth:9s} "
                      f"{dial(prob)} raw="
                      f"{'--' if r.prob_spoof is None else format(r.prob_spoof, '.2f')}"
                      f"{tag}")

        results = harness.run_scenario(
            sc, scorer, feed=args.feed, pace=args.pace, on_chunk=show,
            warn=harness.WarnConfig(threshold=args.warn_threshold),
            policy_spec=policy_spec)
        all_results[sc.scenario_id] = results
        m = harness.scenario_metrics(sc, results)
        print(f"  -> warns {m['warn_events']} (true {m['true_warns']}, "
              f"false {m['false_warns']}), "
              f"time to warn {m['time_to_warn_sec']}, "
              f"abstention {m['abstention_rate_speech']}")
        print()

    wall = time.time() - t0
    audio_sec = sum(s.duration_sec for s in scenarios)
    rows = [harness.scenario_metrics(s, all_results[s.scenario_id])
            for s in scenarios]
    agg = harness.aggregate_metrics(rows)
    print("=== final metrics ===")
    print(f"{'scenario':24s} {'dur':>5s} {'warns':>5s} {'true':>4s} "
          f"{'false':>5s} {'ttw_s':>6s} {'abstain':>7s}")
    for r in rows:
        ttw = "-" if r["time_to_warn_sec"] is None else f"{r['time_to_warn_sec']:.1f}"
        print(f"{r['scenario_id']:24s} {r['duration_sec']:5.1f} "
              f"{r['warn_events']:5d} {r['true_warns']:4d} "
              f"{r['false_warns']:5d} {ttw:>6s} "
              f"{r['abstention_rate_speech']:7.2f}")
    print()
    print(f"aggregate: false warns per bona fide hour "
          f"{agg['false_warns_per_bona_hour']} "
          f"({agg['false_warns']} false in {agg['bona_fide_sec']}s bona fide), "
          f"warn precision {agg['warn_precision']}, "
          f"abstention {agg['abstention_rate_speech']}, "
          f"spoof scenarios warned {agg['spoof_scenarios_warned']}, "
          f"median time to warn {agg['time_to_warn_sec_median']}s")
    print(f"audio {audio_sec:.1f}s, wall {wall:.1f}s "
          f"(real-time factor {wall / audio_sec:.3f}), "
          f"mean chunk score time "
          f"{sum(r['mean_score_ms'] for r in rows) / len(rows):.1f} ms")
    print()
    print("Loopback proven: Twilio wire format -> adapter -> frames -> "
          "scorer -> warn rule, on real speech with known labels.")
    print("Not proven: live carrier, real call centre, real scam speech, "
          "intent detection, agent desktop alerting.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
