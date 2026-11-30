#!/usr/bin/env python3
"""Re-measure Tier 1 on labelled 2 s windows (ADR-021).

Reads a JSONL manifest, one labelled clip per line:

    {"path": "clips/bona-001.wav", "label": 0, "cell": "pstn"}
    {"path": "clips/spoof-001.wav", "label": 1}

``label`` is 0 for bona fide, 1 for spoof, assigned by the
operator from labelled data. ``cell`` defaults to
``"unknown"``. Each clip is loaded at 8 kHz, framed at
25 ms with a 10 ms hop, gated by the standalone streaming
VAD, windowed into 2 s speech windows by the same
``WindowBuilder`` the cascade uses, and scored with a
``Phase8Tier1Scorer`` built from the ``--model`` file.
A partial trailing window is discarded and counted,
never scored short. The JSON report carries the ADR-021
evaluator output plus the framing, VAD, and provenance
that produced it.

The script generates no data: it refuses to run without
``--input`` and ``--model``, and there is no synthetic-data
mode. Exit codes: 0 when the measurement ran, 1 when
Tier 1 is unavailable, the data is insufficient, or the
input is malformed. No report and no rows file are
written on failure: a partial or empty result must not
look like a measurement. Exit 0 means the measurement
ran, not that any windowed accuracy claim is adopted:
adoption is the shadow gate's decision, on held-out
evidence. No default in the codebase moves from this
script's output.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shieldcall.acoustic.cascade import (  # noqa: E402
    CascadeConfig,
    CascadeWindow,
    Phase8Tier1Scorer,
    Tier1UnavailableError,
    WindowBuilder,
)
from shieldcall.audio.vad import StreamingVAD  # noqa: E402
from shieldcall.eval.speech_data import load_audio  # noqa: E402
from shieldcall.eval.windowed_tier1 import (  # noqa: E402
    InsufficientWindowDataError,
    WindowScoreRow,
    measure_windowed,
)

SAMPLE_RATE = 8000
FRAME_MS = 25.0
HOP_MS = 10.0


def load_manifest(path: Path) -> List[Tuple[Path, int, str]]:
    """Load and validate a labelled-clip manifest."""
    entries: List[Tuple[Path, int, str]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line_number}: not valid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"line {line_number}: expected a JSON object")
            try:
                clip_path = Path(str(record["path"]))
                label = int(record["label"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"line {line_number}: needs a path and a numeric label"
                ) from exc
            if label not in (0, 1):
                raise ValueError(f"line {line_number}: label must be 0 or 1")
            entries.append(
                (clip_path, label, str(record.get("cell") or "unknown"))
            )
    if not entries:
        raise ValueError("manifest holds no clips")
    return entries


def _windows_for_clip(
    audio: np.ndarray,
    sample_rate: int,
    config: CascadeConfig,
) -> Tuple[List[CascadeWindow], int]:
    """Split one clip into 2 s speech windows.

    Frames are 25 ms on a 10 ms hop; the newest hop of
    each speech frame advances the window, exactly as
    the ADR-018 shadow observer advances its windows
    from overlapping pipeline frames. The VAD here is
    the standalone streaming VAD, not the live path's
    acoustic speech decision, and the report says so.
    """
    builder = WindowBuilder(config)
    vad = StreamingVAD()
    frame_len = int(round(FRAME_MS * sample_rate / 1000.0))
    hop_len = int(round(HOP_MS * sample_rate / 1000.0))
    windows: List[CascadeWindow] = []
    start = 0
    while start + frame_len <= len(audio):
        frame = np.asarray(audio[start : start + frame_len], dtype=np.float32)
        is_speech = vad.decide(frame).is_speech
        hop = frame[-hop_len:]
        hop_t = (start + (frame_len - hop_len)) / sample_rate
        window = builder.add(hop, is_speech, hop_t)
        if window is not None:
            windows.append(window)
        start += hop_len
    dropped = builder.reset()
    return windows, dropped


def score_manifest(
    entries: Sequence[Tuple[Path, int, str]],
    scorer_factory: Callable[[], object],
    config: Optional[CascadeConfig] = None,
) -> Tuple[List[WindowScoreRow], dict]:
    """Score every manifest clip into window rows.

    The scorer is built lazily, on the first window, so
    a manifest whose clips yield no window never loads
    a model. The first ``Tier1UnavailableError`` from
    construction or scoring propagates: the caller
    writes no report and no rows. Rows carry no clip
    score: this script measures windows only, and the
    evaluator's clip comparison needs operator-supplied
    whole-clip scores, not scores this script invents
    by feeding a whole clip through the window scorer.
    """
    config = config or CascadeConfig(sample_rate=SAMPLE_RATE)
    scorer = None
    rows: List[WindowScoreRow] = []
    model_sha: Optional[str] = None
    zero_window_calls: List[str] = []
    dropped_partial_samples = 0
    for clip_path, label, cell in entries:
        audio, sr = load_audio(Path(clip_path), target_sr=SAMPLE_RATE)
        windows, dropped = _windows_for_clip(audio, sr, config)
        dropped_partial_samples += dropped
        if not windows:
            zero_window_calls.append(str(clip_path))
            continue
        if scorer is None:
            scorer = scorer_factory()
        for window in windows:
            result = scorer.score_window(window.samples, SAMPLE_RATE)  # type: ignore[union-attr]
            sha = getattr(result, "model_sha256", None)
            if model_sha is None:
                model_sha = sha
            elif sha is not None and sha != model_sha:
                raise ValueError("scorer changed model file mid-manifest")
            llr = None
            if getattr(result, "calibrated", False):
                llr = getattr(result, "llr", None)
            rows.append(
                WindowScoreRow(
                    call_id=str(clip_path),
                    window_index=int(window.window_index),
                    label=int(label),
                    score=float(result.score),
                    llr=None if llr is None else float(llr),
                    cell=str(cell),
                    model_sha256=model_sha,
                )
            )
    stats = {
        "n_clips": len(entries),
        "n_clips_scored": len(entries) - len(zero_window_calls),
        "zero_window_calls": sorted(zero_window_calls),
        "dropped_partial_samples": int(dropped_partial_samples),
        "model_sha256": model_sha,
    }
    return rows, stats


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Re-measure Tier 1 on labelled 2 s windows (ADR-021)."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="JSONL manifest of labelled clips (required; no data is generated)",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Phase 8 model file for the Tier 1 scorer (required)",
    )
    parser.add_argument(
        "--rows-out",
        default=None,
        help="optional file to write the scored window rows to as JSONL",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="optional file to write the JSON report to, in addition to stdout",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=200,
        help="bootstrap resamples for the EER interval (default 200, 0 disables)",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=0,
        help="seed for the bootstrap resamples (default 0)",
    )
    args = parser.parse_args(argv)

    def _report(payload: dict) -> int:
        text = json.dumps(payload, indent=2, sort_keys=True)
        print(text)
        if args.output:
            Path(args.output).write_text(text + "\n", encoding="utf-8")
        return 0

    try:
        entries = load_manifest(Path(args.input))
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": "invalid_input", "detail": str(exc)}))
        return 1
    try:
        rows, stats = score_manifest(
            entries,
            scorer_factory=lambda: Phase8Tier1Scorer(str(args.model)),
        )
    except Tier1UnavailableError as exc:
        print(json.dumps({"error": "tier1_unavailable", "detail": str(exc)}))
        return 1
    except (OSError, RuntimeError, ValueError) as exc:
        print(json.dumps({"error": "invalid_input", "detail": str(exc)}))
        return 1
    try:
        report = measure_windowed(
            rows,
            n_boot=int(args.bootstrap_samples),
            seed=int(args.bootstrap_seed),
        )
    except InsufficientWindowDataError as exc:
        payload = {
            "error": "insufficient_window_data",
            "detail": str(exc),
            "n_windows": len(rows),
            "n_calls": len({r.call_id for r in rows}),
            "zero_window_calls": stats["zero_window_calls"],
            "dropped_partial_samples": stats["dropped_partial_samples"],
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 1
    payload = {
        "framing": {
            "frame_ms": FRAME_MS,
            "hop_ms": HOP_MS,
            "sample_rate": SAMPLE_RATE,
            "vad": "StreamingVAD (standalone; not the live acoustic speech decision)",
            "window_sec": CascadeConfig(sample_rate=SAMPLE_RATE).window_sec,
        },
        "provenance": {
            "model_path": str(args.model),
            "model_sha256": stats["model_sha256"],
        },
        "manifest": stats,
        "measurement": report,
    }
    if args.rows_out:
        with open(args.rows_out, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row.to_dict(), sort_keys=True) + "\n")
    return _report(payload)


if __name__ == "__main__":
    raise SystemExit(main())
