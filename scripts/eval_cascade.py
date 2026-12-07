#!/usr/bin/env python3
"""Tier 0 cascade versus always-on scoring: accuracy, decisions, CPU.

Experiment for ROADMAP D.1. Runs the sidecar's pipeline configuration
twice on the same calls, once always-on (every frame fully scored, the
PR 2 baseline) and once with ``acoustic_cascade=True``, and compares:

- acoustic separation: AUC of the per-call mean synthetic probability,
  real speech versus LPC- and Griffin-Lim-vocoded copies of the same
  calls (the repository's own vocoder conditions);
- fused decisions: highest tier per call and the time of the first
  non-SAFE tier, with a benign or a scam script injected as
  transcript turns, so the money-request wake trigger is exercised;
- cost: pipeline CPU milliseconds per 20 ms packet, and the share of
  frames the cascade fully scored.

Bona fide audio: the Free Spoken Digit Dataset (6 speakers, 8 kHz,
CC BY-SA 4.0), clips concatenated per speaker into calls of about
20 s with short pauses, then passed through G.711 mu-law like a
phone call. This says whether the cascade keeps the always-on
scorer's answers at lower cost. It says nothing about how good the
Tier 0 scorer itself is (near chance on ASVspoof, Phase 2).

Usage:
    python scripts/eval_cascade.py --fsdd /path/to/fsdd/recordings
Writes docs/results/cascade_eval.json.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

import _repo  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
SR = 8000
PACKET = 160
TIER_RANK = {"SAFE": 0, "SUSPICIOUS": 1, "HIGH_RISK": 2}


def load_calls(fsdd: str, calls_per_speaker: int, clips_per_call: int) -> List[Tuple[str, np.ndarray]]:
    from scipy.io import wavfile

    from shieldcall.ingest.g711 import mulaw_decode, mulaw_encode

    by_speaker: Dict[str, List[str]] = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(fsdd, "*.wav"))):
        speaker = Path(path).stem.split("_")[1]
        by_speaker[speaker].append(path)
    rng = np.random.default_rng(0)
    calls = []
    for speaker in sorted(by_speaker):
        paths = list(by_speaker[speaker])
        rng.shuffle(paths)
        for c in range(calls_per_speaker):
            chunk = paths[c * clips_per_call : (c + 1) * clips_per_call]
            if len(chunk) < clips_per_call:
                break
            parts = []
            for p in chunk:
                sr, x = wavfile.read(p)
                if sr != SR:
                    continue
                x = x.astype(np.float32) / 32768.0
                parts.append(x)
                parts.append(np.zeros(int(SR * rng.uniform(0.15, 0.45)), np.float32))
            audio = np.concatenate(parts)
            audio = 0.25 * audio / (np.max(np.abs(audio)) + 1e-9)
            audio = audio + 0.002 * rng.standard_normal(audio.size).astype(np.float32)
            audio = mulaw_decode(mulaw_encode(audio))
            calls.append((f"{speaker}-{c}", audio))
    return calls


def spoof(audio: np.ndarray, kind: str) -> np.ndarray:
    from shieldcall.eval.vocoders import vocode
    from shieldcall.ingest.g711 import mulaw_decode, mulaw_encode

    y = vocode(audio.astype(np.float64), SR, kind)  # type: ignore[arg-type]
    y = y[: audio.size]
    y = 0.25 * y / (np.max(np.abs(y)) + 1e-9)
    return mulaw_decode(mulaw_encode(y.astype(np.float32)))


def run_one(job) -> Dict:
    call_id, audio_kind, text_kind, audio, script_turns, mode, cascade_kw = job
    cascade = mode != "always_on"
    from shieldcall.pipeline import PipelineConfig, ShieldCallPipeline

    cfg = PipelineConfig(
        channel=None,
        use_conformal=True,
        fuse_every_n_frames=5,
        shadow_audit_seed=1,
        acoustic_cascade=cascade,
        **(cascade_kw or {}),
    )
    pipe = ShieldCallPipeline(cfg)
    turns = list(script_turns or [])
    next_turn = 0
    speech_probs: List[float] = []
    max_tier = 0
    first_flag: Optional[float] = None
    max_risk = 0.0
    cpu = 0.0
    n_packets = 0
    for i in range(0, audio.size - PACKET + 1, PACKET):
        t = i / SR
        # Script turns arrive every 2 s from t = 2 s, as transcript text.
        while next_turn < len(turns) and t >= 2.0 + 2.0 * next_turn:
            c0 = time.process_time()
            pipe.push_transcript(turns[next_turn], t)
            cpu += time.process_time() - c0
            next_turn += 1
        c0 = time.process_time()
        events = pipe.push_audio(audio[i : i + PACKET], SR)
        cpu += time.process_time() - c0
        n_packets += 1
        for ev in events:
            if ev.acoustic is not None and ev.acoustic.is_speech:
                speech_probs.append(float(ev.acoustic.synthetic_prob))
            if ev.risk is not None:
                rank = TIER_RANK.get(ev.risk.tier, 0)
                max_tier = max(max_tier, rank)
                max_risk = max(max_risk, float(ev.risk.risk_score))
                if rank > 0 and first_flag is None:
                    first_flag = float(ev.risk.timestamp_sec)
    pipe.close()
    return {
        "call_id": call_id,
        "audio": audio_kind,
        "text": text_kind,
        "mode": mode,
        "mean_synth": float(np.mean(speech_probs)) if speech_probs else 0.0,
        "max_tier": max_tier,
        "max_risk": max_risk,
        "first_flag_sec": first_flag,
        "cpu_ms_per_packet": 1000.0 * cpu / max(n_packets, 1),
        "seconds": audio.size / SR,
        "cascade_stats": pipe.cascade_stats(),
    }


def auc(pos: List[float], neg: List[float]) -> float:
    from sklearn.metrics import roc_auc_score

    y = [1] * len(pos) + [0] * len(neg)
    return float(roc_auc_score(y, list(pos) + list(neg)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fsdd", required=True, help="folder of FSDD .wav recordings")
    ap.add_argument("--calls-per-speaker", type=int, default=3)
    ap.add_argument("--clips-per-call", type=int, default=30)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--fit-speakers", default="jackson,nicolas", help="speakers used only to set the wake threshold")
    ap.add_argument("--wake-quantiles", default="0.95")
    ap.add_argument("--probe-every", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "docs" / "results" / "cascade_eval.json"))
    args = ap.parse_args()

    from shieldcall.eval.corpora.independent_scripts import independent_scripts

    scripts = independent_scripts()
    scam = [[t for _, t in s.turns] for s in scripts if s.script_id.startswith("ind_s")]
    benign = [[t for _, t in s.turns] for s in scripts if s.script_id.startswith("ind_b")]

    calls = load_calls(args.fsdd, args.calls_per_speaker, args.clips_per_call)
    fit_speakers = set(args.fit_speakers.split(","))
    fit_calls = [(c, a) for c, a in calls if c.split("-")[0] in fit_speakers]
    calls = [(c, a) for c, a in calls if c.split("-")[0] not in fit_speakers]

    # Wake threshold from benign traffic only, on speakers held out
    # from every number below (ADR-016: trigger rate <= 0.15 on benign).
    from shieldcall.pipeline import PipelineConfig, ShieldCallPipeline

    # The wake statistic is the mean probability over the last 0.5 s of
    # scored speech frames; its benign distribution sets the threshold.
    rolling: List[float] = []
    for _, a in fit_calls:
        pipe = ShieldCallPipeline(PipelineConfig(channel=None, fuse_every_n_frames=5, shadow_audit_seed=1))
        recent: List[Tuple[float, float]] = []
        for i in range(0, a.size - PACKET + 1, PACKET):
            for ev in pipe.push_audio(a[i : i + PACKET], SR):
                ac = ev.acoustic
                if ac is not None and ac.is_speech:
                    recent.append((ac.timestamp_sec, float(ac.synthetic_prob)))
                    recent = [(t, p) for t, p in recent if t >= ac.timestamp_sec - 0.5]
                    if len(recent) >= 3:
                        rolling.append(float(np.mean([p for _, p in recent])))
        pipe.close()
    quantiles = [float(q) for q in args.wake_quantiles.split(",")]
    wake_probs = {q: float(np.quantile(rolling, q)) for q in quantiles}

    modes: Dict[str, Optional[Dict]] = {"always_on": None, "silence_skip_only": {"cascade_probe_every": 1}}
    for q, wp in wake_probs.items():
        modes[f"cascade_q{int(round(q * 100))}"] = {
            "cascade_probe_every": args.probe_every,
            "cascade_wake_prob": wp,
        }
        modes[f"duty_only_q{int(round(q * 100))}"] = {
            "cascade_probe_every": args.probe_every,
            "cascade_wake_prob": wp,
            "cascade_skip_silence": False,
        }
        modes[f"cascade_q{int(round(q * 100))}_no_cusum_wake"] = {
            "cascade_probe_every": args.probe_every,
            "cascade_wake_prob": wp,
            "cascade_wake_on_cusum": False,
        }
        modes[f"duty_only_q{int(round(q * 100))}_no_cusum_wake"] = {
            "cascade_probe_every": args.probe_every,
            "cascade_wake_prob": wp,
            "cascade_skip_silence": False,
            "cascade_wake_on_cusum": False,
        }

    jobs = []
    for k, (cid, audio) in enumerate(calls):
        variants = {"bona_fide": audio, "lpc": spoof(audio, "lpc"), "griffin_lim": spoof(audio, "griffin_lim")}
        for kind, a in variants.items():
            for mode, kw in modes.items():
                jobs.append((cid, kind, "none", a, None, mode, kw))
        for text_kind, pool in (("benign", benign), ("scam", scam)):
            turns = pool[k % len(pool)]
            for mode, kw in modes.items():
                jobs.append((cid, "bona_fide", text_kind, audio, turns, mode, kw))

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(run_one, jobs))
    wall = time.time() - t0

    def pick(audio: str, text: str, mode: str) -> List[Dict]:
        return sorted(
            (r for r in rows if r["audio"] == audio and r["text"] == text and r["mode"] == mode),
            key=lambda r: r["call_id"],
        )

    summary: Dict[str, Dict] = {}
    for mode in modes:
        bona = [r["mean_synth"] for r in pick("bona_fide", "none", mode)]
        lpc = [r["mean_synth"] for r in pick("lpc", "none", mode)]
        gl = [r["mean_synth"] for r in pick("griffin_lim", "none", mode)]
        all_rows = [r for r in rows if r["mode"] == mode]
        stats = defaultdict(int)
        for r in all_rows:
            for k2, v in r["cascade_stats"].items():
                stats[k2] += v
        summary[mode] = {
            "auc_lpc": round(auc(lpc, bona), 4),
            "auc_griffin_lim": round(auc(gl, bona), 4),
            "auc_pooled": round(auc(lpc + gl, bona + bona), 4),
            "cpu_ms_per_packet_mean": round(float(np.mean([r["cpu_ms_per_packet"] for r in all_rows])), 3),
            "scored_fraction_of_speech": (
                round(stats["scored_frames"] / stats["speech_frames"], 4) if stats["speech_frames"] else None
            ),
            "speech_fraction_of_frames": (
                round(stats["speech_frames"] / stats["frames"], 4) if stats["frames"] else None
            ),
        }
        for text_kind in ("benign", "scam"):
            rs = pick("bona_fide", text_kind, mode)
            flags = [r["first_flag_sec"] for r in rs if r["first_flag_sec"] is not None]
            summary[mode][f"{text_kind}_text"] = {
                "calls_flagged": sum(1 for r in rs if r["max_tier"] > 0),
                "calls_high_risk": sum(1 for r in rs if r["max_tier"] >= 2),
                "median_first_flag_sec": round(float(np.median(flags)), 2) if flags else None,
                "calls": len(rs),
            }
        if mode != "always_on":
            for label, rs in (("bona_fide", pick("bona_fide", "none", mode)), ("scam_text", pick("bona_fide", "scam", mode)), ("lpc", pick("lpc", "none", mode))):
                awake = sum(r["cascade_stats"]["awake_frames"] for r in rs)
                speech = sum(r["cascade_stats"]["speech_frames"] for r in rs)
                summary[mode][f"{label}_awake_fraction"] = round(awake / speech, 4) if speech else None

    agreement = {}
    for mode in modes:
        if mode == "always_on":
            continue
        agree = total = 0
        for audio_kind, text_kind in {(r["audio"], r["text"]) for r in rows}:
            for x, y in zip(pick(audio_kind, text_kind, "always_on"), pick(audio_kind, text_kind, mode)):
                total += 1
                agree += int(x["max_tier"] == y["max_tier"])
        agreement[mode] = f"{agree}/{total}"

    base = summary["always_on"]["cpu_ms_per_packet_mean"]
    out = {
        "date": time.strftime("%Y-%m-%d"),
        "data": {
            "bona_fide": "Free Spoken Digit Dataset, 8 kHz, CC BY-SA 4.0",
            "eval_calls": len(calls),
            "eval_speakers": sorted({c.split("-")[0] for c, _ in calls}),
            "threshold_fit_speakers": sorted(fit_speakers),
            "seconds_per_call_mean": round(float(np.mean([a.size / SR for _, a in calls])), 1),
            "spoofs": ["lpc", "griffin_lim"],
            "channel": "G.711 mu-law encode and decode",
            "scripts": "independent scripts (ind_b*, ind_s*) as transcript turns every 2 s",
        },
        "cascade_settings": {
            "probe_every": args.probe_every,
            "wake_statistic": "mean scored probability over the last 0.5 s, at least 3 scores",
            "wake_prob_by_benign_quantile": {str(q): round(v, 4) for q, v in wake_probs.items()},
            "hold_sec": 2.0,
            "warmup_sec": 1.0,
            "wake_stages": ["HARVEST", "PAYMENT"],
        },
        "summary": summary,
        "max_tier_agreement_with_always_on": agreement,
        "cpu_reduction_vs_always_on": {
            m: round(1.0 - summary[m]["cpu_ms_per_packet_mean"] / base, 4) for m in modes if m != "always_on"
        },
        "wall_seconds": round(wall, 1),
        "rows": rows,
        "note": (
            "Tier 0 is the repository scorer, near chance on ASVspoof (Phase 2); this "
            "measures whether the cascade keeps its answers at lower cost, not "
            "detection quality. Synthetic vocoders, not modern voice clones."
        ),
    }
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("cascade_settings", "summary", "max_tier_agreement_with_always_on", "cpu_reduction_vs_always_on", "wall_seconds")}, indent=2))
    print(f"Wrote {dest}")


if __name__ == "__main__":
    main()
