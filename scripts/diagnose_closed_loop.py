#!/usr/bin/env python3
"""Diagnose the closed-loop false challenges (ADR-033).

Runs the same acoustic protocol as the ADR-032
measurement script (8 train / 8 test speakers, 2
utterances, LPC vocoder, clean and narrowband
profiles, seed 0), traces every closed-loop
decision step, aggregates the traces, and adds a
scorer-only separation check over whole clips.
The report goes to stdout, or to --output when
given; no file is written without --output.

This script investigates only. It judges no
criterion, moves no default, and retunes
nothing. Exit 1 when the speech data is
missing or the arguments are bad, 0 when the
diagnosis completes. A diagnosis that finds
false challenges is a completed run, not a
failure: the finding is the report.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shieldcall.eval.closed_loop_diagnosis import (  # noqa: E402
    compare_likelihood_exponents,
    compare_lift_weights,
    diagnose_closed_loop,
    scorer_separation,
    summarize,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-per-class", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--compare-lift",
        action="store_true",
        help=(
            "also run the ADR-038 paired comparison: "
            "historical lift weight 0.65 against the "
            "adopted weight 0 on identical inputs"
        ),
    )
    parser.add_argument(
        "--compare-likelihood",
        action="store_true",
        help=(
            "also run the ADR-039 paired comparison: "
            "full likelihood (exponent 1.0) against "
            "square-root tempering (exponent 0.5) on "
            "identical inputs, judged on challenged "
            "counts"
        ),
    )
    args = parser.parse_args(argv)

    if args.n_per_class < 1:
        print("n-per-class must be >= 1", file=sys.stderr)
        return 1

    from shieldcall.audio.channel import CodecProfile
    from shieldcall.eval.protocols import acoustic_protocol
    from shieldcall.eval.speech_data import speech_available

    if not speech_available():
        print(
            "Mini LibriSpeech not found; run scripts/download_speech.py",
            file=sys.stderr,
        )
        return 1
    _, scorer, _train, test, test_spoof = acoustic_protocol(
        n_train_speakers=8,
        n_test_speakers=8,
        utt_per_speaker=2,
        vocoders=("lpc",),
        profiles=(CodecProfile.CLEAN, CodecProfile.NARROWBAND),
        seed=0,
        include_hybrid=False,
    )
    diagnosis = diagnose_closed_loop(
        test,
        test_spoof["lpc"],
        n_per_class=args.n_per_class,
        acoustic_scorer=scorer,
    )
    summary = summarize(diagnosis)
    comparison = None
    if args.compare_lift:
        comparison = compare_lift_weights(
            test,
            test_spoof["lpc"],
            n_per_class=args.n_per_class,
            acoustic_scorer=scorer,
        )
    tempering = None
    if args.compare_likelihood:
        tempering = compare_likelihood_exponents(
            test,
            test_spoof["lpc"],
            n_per_class=args.n_per_class,
            acoustic_scorer=scorer,
        )
    separation = scorer_separation(test, test_spoof["lpc"], scorer)
    report = {
        "diagnosis": diagnosis.to_dict(),
        "summary": summary.to_dict(),
        "scorer_separation": separation.to_dict(),
        "lift_comparison": (
            comparison.to_dict() if comparison is not None else None
        ),
        "tempering_comparison": (
            tempering.to_dict() if tempering is not None else None
        ),
        "scorer": "acoustic_protocol LPC, 8 train / 8 test speakers, seed 0",
        "spoof": "LPC vocoder; bona fide clips are Mini LibriSpeech dev-clean-2",
        "note": (
            "Investigation only (ADR-033). No criterion judged, "
            "no default moved, no gate retuned. The closed-loop "
            "suite is small and toy-scored; rates carry the "
            "suite size beside them."
        ),
    }
    text = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    for hypothesis, row in summary.by_hypothesis.items():
        print(
            f"{hypothesis}: challenged {row.challenged_k}/{row.n}, "
            f"median first challenge step "
            f"{row.median_first_challenge_step}, median synth at "
            f"challenge {row.median_synth_at_challenge}",
            file=sys.stderr,
        )
    if comparison is not None:
        for label, arm in (
            ("historical lift 0.65", comparison.historical),
            ("adopted weight 0", comparison.adopted),
        ):
            print(
                f"{label}: challenged {arm.challenged_total}/"
                f"{arm.runs_total}, on first speech step "
                f"{arm.challenged_on_first_speech_step}, within two "
                f"speech steps {arm.challenged_within_two_speech_steps}",
                file=sys.stderr,
            )
    if tempering is not None:
        for label, arm in (
            ("full likelihood 1.0", tempering.baseline),
            ("tempered 0.5", tempering.candidate),
        ):
            print(
                f"{label}: challenged {arm.challenged_total}/"
                f"{arm.runs_total}, human-voice "
                f"{arm.human_challenged}/{arm.human_runs}, "
                f"machine-voice {arm.machine_challenged}/"
                f"{arm.machine_runs}, median speech steps to "
                f"challenge {arm.median_speech_steps_to_challenge}",
                file=sys.stderr,
            )
        print(
            "ADR-039 acceptance test met: "
            f"{tempering.verdict.met} "
            f"(paired percepts identical: "
            f"{tempering.paired_max_synth_identical})",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
