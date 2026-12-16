#!/usr/bin/env python3
"""Measure the residual-lift ablation (ADR-035, ADR-036, ADR-037).

Fits the acoustic scorer exactly as the ADR-032 to
ADR-034 scripts do (8 train speakers, 2 utterances,
LPC vocoder, seed 0), decomposes every test clip,
then reports the same fuse rows with the fusion
residual lift removed, plus the pre-registered
ADR-035 acceptance test judged on this corpus.

--test-speakers defaults to 8, the ADR-035 protocol.
ADR-036 runs it at 18, every speaker in Mini
LibriSpeech dev-clean-2 the scorer was not fitted
on. The scorer fit never changes with the test size:
the training speakers are the same 8 at the same
seed, so a changed verdict is the test corpus, not
the fit. Speaker-level medians ride beside the
clip-level medians as a sensitivity check; the
registered verdict still comes from the clip level.

The report goes to stdout, or to --output when
given; no file is written without --output. This
script measures only. Since ADR-037 the production
default is weight 0, and lift-on rows are computed
at the historical 0.65 explicitly, so the comparison
is the same one ADR-035 registered.
Exit 1 when the speech data is missing, there are
not enough speakers, or the arguments are bad, 0
when the measurement completes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TRAIN_SPEAKERS = 8
UTT_PER_SPEAKER = 2


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--test-speakers",
        type=int,
        default=8,
        help=(
            "held-out test speakers (default 8, the "
            "ADR-035 protocol; 18 is every remaining "
            "speaker in dev-clean-2, ADR-036)"
        ),
    )
    args = parser.parse_args(argv)
    if args.test_speakers < 1:
        parser.error("--test-speakers must be at least 1")

    from shieldcall.eval.percept_amplification import decompose_corpus
    from shieldcall.eval.protocols import fit_acoustic_from_clips
    from shieldcall.eval.residual_lift_ablation import ablate_corpus
    from shieldcall.eval.speech_data import load_speaker_disjoint, speech_available
    from shieldcall.eval.vocoders import vocode

    if not speech_available():
        print(
            "Mini LibriSpeech not found; run scripts/download_speech.py",
            file=sys.stderr,
        )
        return 1
    try:
        train, test = load_speaker_disjoint(
            n_train_speakers=TRAIN_SPEAKERS,
            n_test_speakers=args.test_speakers,
            utt_per_speaker=UTT_PER_SPEAKER,
            min_seconds=1.2,
            max_seconds=4.0,
            seed=0,
        )
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    # The loader shuffles speakers at seed 0 and takes
    # the first 8 as training speakers whatever the
    # test size, and collects training clips first, so
    # the fit below is the ADR-035 fit exactly.
    sr = train[0].sample_rate
    train_spoof = [vocode(clip.audio, sr, "lpc") for clip in train]
    test_spoof = [vocode(clip.audio, sr, "lpc") for clip in test]
    scorer = fit_acoustic_from_clips(train, train_spoof, sr)

    clips, _summaries = decompose_corpus(test, test_spoof, scorer)
    result = ablate_corpus(clips)
    kinds = result["kinds"]
    verdict = result["verdict"]
    report = {
        "kinds": {kind: row.to_dict() for kind, row in kinds.items()},
        "acceptance": verdict.to_dict(),
        "protocol": {
            "train_speakers": TRAIN_SPEAKERS,
            "test_speakers_requested": args.test_speakers,
            "test_speakers": len({clip.speaker_id for clip in test}),
            "train_test_speaker_overlap": sorted(
                {clip.speaker_id for clip in train}
                & {clip.speaker_id for clip in test}
            ),
            "utt_per_speaker": UTT_PER_SPEAKER,
            "seed": 0,
        },
        "scorer": (
            "LPC protocol fit, 8 train speakers, "
            "2 utterances each, seed 0 (ADR-035 fit, "
            "unchanged by test size)"
        ),
        "spoof": "LPC vocoder; bona fide clips are Mini LibriSpeech dev-clean-2",
        "note": (
            "Measurement only (ADR-035, ADR-036). The verdict "
            "is the pre-registered ADR-035 acceptance test on "
            "clip-level medians; speaker-level medians are a "
            "sensitivity check. The spoof side is LPC, not "
            "real spoof audio, and the production default "
            "does not move in this measurement."
        ),
    }
    text = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    for kind, row in kinds.items():
        print(
            f"{kind}: n={row.n_clips} clips, {row.n_speakers} speakers, "
            f"median max effective "
            f"{row.median_max_effective_on} with lift, "
            f"{row.median_max_effective_off} without; median "
            f"effective {row.median_median_effective_on} with, "
            f"{row.median_median_effective_off} without",
            file=sys.stderr,
        )
    print(f"acceptance met on this corpus: {verdict.met}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
