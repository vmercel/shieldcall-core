#!/usr/bin/env python3
"""Measure the false-challenge rate of the gated planner (ADR-032).

Runs the scripted evaluation always: the gated planner
against the class-conditional simulator, 200 runs per
hypothesis by default, 1000 scripted calls in total.
With ``--closed-loop`` it also runs the closed-loop
evaluation on pipeline scores: bona fide Mini
LibriSpeech clips with LPC-vocoded spoof audio and a
scorer trained on the same corpus, as in the
confirmatory upgrade suite. The closed-loop leg is
reported beside the scripted criterion, never pooled
with it and never the basis of the verdict: it is
small, and its numbers describe the whole stack, not
the gate alone.

The script generates no data and fits nothing. Exit
codes: 0 when the scripted TDD criterion is met, 2
when it is not met on complete scripted evidence, 1
when the run cannot be completed (bad arguments, or
speech data missing when ``--closed-loop`` was asked
for). Exit 0 means the criterion was measured as met
on this suite, not that the planner is promoted or
that the v1 figure was beaten on v1's inputs: the v1
inputs and code are not preserved in the repo, and
the TDD quotation is carried as the baseline, not
re-run. No default in the codebase moves from this
script's output. Without ``--output`` the JSON report
goes to stdout and no file is written.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shieldcall.eval.voi_gate import (  # noqa: E402
    V1_FALSE_CHALLENGE_N,
    V1_FALSE_CHALLENGE_RATE,
    judge_criterion,
    measure_closed_loop,
    measure_scripted,
)


def _closed_loop_leg(n_per_class: int) -> dict:
    from shieldcall.audio.channel import CodecProfile
    from shieldcall.eval.protocols import acoustic_protocol
    from shieldcall.eval.speech_data import speech_available

    if not speech_available():
        raise FileNotFoundError(
            "Mini LibriSpeech not found; run scripts/download_speech.py"
        )
    _, scorer, train, test, test_spoof = acoustic_protocol(
        n_train_speakers=8,
        n_test_speakers=8,
        utt_per_speaker=2,
        vocoders=("lpc",),
        profiles=(CodecProfile.CLEAN, CodecProfile.NARROWBAND),
        seed=0,
        include_hybrid=False,
    )
    measurement = measure_closed_loop(
        test,
        test_spoof["lpc"],
        n_per_class=n_per_class,
        acoustic_scorer=scorer,
    )
    criterion = judge_criterion(measurement)
    return {
        "measurement": measurement.to_dict(),
        "criterion_reported": criterion.to_dict(),
        "scorer": "acoustic_protocol LPC, 8 train / 8 test speakers, seed 0",
        "spoof": "LPC vocoder; bona fide clips are Mini LibriSpeech dev-clean-2",
        "note": (
            "Reported only. The closed-loop leg is small and describes "
            "planner plus pipeline; it is not the TDD criterion, which "
            "is judged on the scripted suite."
        ),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-per-class", type=int, default=200)
    parser.add_argument("--n-steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--closed-loop", action="store_true")
    parser.add_argument("--closed-loop-n-per-class", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.n_per_class < 1 or args.n_steps < 1 or args.closed_loop_n_per_class < 1:
        print("n-per-class, n-steps, and closed-loop-n-per-class must be >= 1", file=sys.stderr)
        return 1

    try:
        scripted = measure_scripted(
            n_per_class=args.n_per_class, n_steps=args.n_steps, seed=args.seed
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    criterion = judge_criterion(scripted)

    report: dict = {
        "v1_baseline_quoted": {
            "false_challenge": V1_FALSE_CHALLENGE_RATE,
            "n": V1_FALSE_CHALLENGE_N,
            "source": "TDD section 9.3; inputs and code not preserved, not re-run",
        },
        "scripted": scripted.to_dict(),
        "scripted_criterion": criterion.to_dict(),
        "closed_loop": None,
    }

    exit_code = 0 if criterion.met else 2
    if args.closed_loop:
        try:
            report["closed_loop"] = _closed_loop_leg(args.closed_loop_n_per_class)
        except FileNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        se = report["closed_loop"]["measurement"]["rows"]["agent"]["social_engineering"]
        print(
            "closed-loop: SE false-challenge "
            f"{se['false_challenge_k']}/{se['n']} = {se['false_challenge']:.2f} "
            f"(reported only, not the criterion)",
            file=sys.stderr,
        )

    text = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    se = criterion
    print(
        f"scripted: SE false-challenge {se.se_false_challenge_k}/{se.se_n} "
        f"= {se.se_false_challenge:.3f}, CI "
        f"[{se.se_false_challenge_ci[0]:.3f}, {se.se_false_challenge_ci[1]:.3f}], "
        f"criterion met={criterion.met}",
        file=sys.stderr,
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
