#!/usr/bin/env python3
"""Decompose the percept amplification (ADR-034).

Fits the acoustic scorer exactly as the ADR-032/033
scripts do (8 train / 8 test speakers, 2 utterances,
LPC vocoder, seed 0; the scorer is fit on train bona
fide plus train LPC audio), then decomposes every test
clip stage by stage: whole-clip mean, frame scores on
the closed loop's 2.5 s truncation, and the pipeline
fuse rows with their peak blend and residual lift.
The report goes to stdout, or to --output when given;
no file is written without --output.

This script measures only. It judges no criterion,
moves no default, and retunes nothing. Exit 1 when
the speech data is missing or the arguments are bad,
0 when the decomposition completes.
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

    clips, summaries = decompose_corpus(test, test_spoof, scorer)
    report = {
        "summaries": {kind: row.to_dict() for kind, row in summaries.items()},
        "clips": [clip.to_dict() for clip in clips],
        "scorer": "LPC protocol fit, 8 train / 8 test speakers, seed 0",
        "spoof": "LPC vocoder; bona fide clips are Mini LibriSpeech dev-clean-2",
        "note": (
            "Measurement only (ADR-034). No criterion judged, "
            "no default moved, nothing retuned. The corpus is "
            "small and toy-scored; medians carry the clip count."
        ),
    }
    text = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    for kind, row in summaries.items():
        print(
            f"{kind}: n={row.n_clips}, median full-clip mean "
            f"{row.median_full_clip_mean}, median frame mean "
            f"{row.median_truncated_frame_mean}, median frame max "
            f"{row.median_truncated_frame_max}, median first-speech "
            f"effective {row.median_first_speech_effective}, median "
            f"max effective {row.median_max_effective}, max reported "
            f"diff {row.max_reported_diff}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
