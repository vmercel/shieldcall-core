#!/usr/bin/env python3
"""Measure the residual-lift ablation (ADR-035).

Fits the acoustic scorer exactly as the ADR-032 to
ADR-034 scripts do (8 train / 8 test speakers, 2
utterances, LPC vocoder, seed 0), decomposes every
test clip, then reports the same fuse rows with the
fusion residual lift removed, plus the pre-registered
ADR-035 acceptance test judged on this corpus.

The report goes to stdout, or to --output when
given; no file is written without --output. This
script measures only: the production default stays
at the historical lift weight whatever the verdict
on this small toy corpus. Exit 1 when the speech
data is missing or the arguments are bad, 0 when
the measurement completes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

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
    train, test = load_speaker_disjoint(
        n_train_speakers=8,
        n_test_speakers=8,
        utt_per_speaker=2,
        min_seconds=1.2,
        max_seconds=4.0,
        seed=0,
    )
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
        "scorer": "LPC protocol fit, 8 train / 8 test speakers, seed 0",
        "spoof": "LPC vocoder; bona fide clips are Mini LibriSpeech dev-clean-2",
        "note": (
            "Measurement only (ADR-035). The verdict is judged on "
            "this small toy corpus for the record; the production "
            "default moves only when the same acceptance test "
            "passes on a larger or real-spoof corpus."
        ),
    }
    text = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    for kind, row in kinds.items():
        print(
            f"{kind}: n={row.n_clips}, median max effective "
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
