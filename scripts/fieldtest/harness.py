"""Call-centre field test harness for ShieldCall.

Builds constructed calls from real ASVspoof 2019 LA utterances, feeds the
audio chunk by chunk through a loopback ingest adapter (Twilio Media
Streams wire format, no socket, no credential), scores each chunk with a
pluggable scorer, applies a fixed warn rule, and computes field metrics.

Constructed calls are not real calls. Every scenario says so in its
ground truth. See README.md for the format and the honest limits.
"""
from __future__ import annotations

import base64
import csv
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

CORE_ROOT = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", ".."))
# ASVspoof feature cache from the Dec 24 rebuild. Point
# SHIELDCALL_ASVSPOOF_CACHE at a cache with *_meta.csv files.
CACHE_ROOT = os.environ.get(
    "SHIELDCALL_ASVSPOOF_CACHE",
    os.path.expanduser(
        "~/workspace/ieee-sp-alignment-tta-real-audio/data/cache"))
if CORE_ROOT not in sys.path:
    sys.path.insert(0, CORE_ROOT)

# Attack family per ASVspoof 2019 LA README, as recorded in
# shieldcall-core/docs/results/BENCHMARK_PHASE1_2.md for A07-A19.
# A01-A04 are TTS and A05-A06 are VC in the same README.
ATTACK_FAMILY = {
    "bonafide": "bonafide",
    "A01": "TTS", "A02": "TTS", "A03": "TTS", "A04": "TTS",
    "A05": "VC", "A06": "VC",
    "A07": "TTS", "A08": "TTS", "A09": "TTS", "A10": "TTS",
    "A11": "TTS", "A12": "TTS", "A13": "TTS_VC", "A14": "TTS_VC",
    "A15": "TTS_VC", "A16": "TTS", "A17": "VC", "A18": "VC",
    "A19": "VC",
}

CHUNK_SEC = 0.5
WIRE_SR = 8000


# --------------------------------------------------------------------------
# Ground truth format
# --------------------------------------------------------------------------
@dataclass
class Segment:
    """One caller turn inside a constructed call."""
    utt: str
    speaker: str
    attack: str                 # bonafide or A01..A19
    attack_family: str          # bonafide, TTS, VC, TTS_VC
    caller_type: str            # bona_fide or spoof
    codec_path: str             # what the audio went through, in order
    intent_label: str           # not_measured for ASVspoof (no transcripts)
    source_path: str
    cache_split: str            # train, dev, test, codec_mulaw, ...
    cache_index: int            # row in that split meta csv, -1 if none
    t_start: float = 0.0        # seconds in the constructed call
    t_end: float = 0.0
    trim_sec: Optional[float] = None  # keep only first N sec if set


@dataclass
class Scenario:
    scenario_id: str
    kind: str                   # bona_fide_only, spoof_only, switch, ...
    description: str
    intent_script: str          # label for the field test script, not audio
    segments: List[Segment] = field(default_factory=list)
    constructed: bool = True    # always True here; real calls are not built
    gap_sec: float = 0.4        # silence between caller turns

    @property
    def duration_sec(self) -> float:
        return self.segments[-1].t_end if self.segments else 0.0

    @property
    def fake_start_sec(self) -> Optional[float]:
        for s in self.segments:
            if s.caller_type == "spoof":
                return s.t_start
        return None

    def ground_truth_at(self, t_sec: float) -> str:
        """bona_fide, spoof, or gap at a call time."""
        for s in self.segments:
            if s.t_start <= t_sec < s.t_end:
                return s.caller_type
        return "gap"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["duration_sec"] = round(self.duration_sec, 3)
        d["fake_start_sec"] = self.fake_start_sec
        return d


# --------------------------------------------------------------------------
# Audio loading and codec paths
# --------------------------------------------------------------------------
def load_utt_16k(path: str, trim_sec: Optional[float] = None) -> np.ndarray:
    x, sr = sf.read(path, always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = x.astype(np.float64)
    if sr != 16000:
        x = resample_poly(x, 16000, sr)
    if trim_sec is not None:
        x = x[: int(trim_sec * 16000)]
    return x


def ffmpeg_g711_mulaw_roundtrip(x16: np.ndarray) -> np.ndarray:
    """16 kHz float -> G.711 mu-law 8 kHz -> 16 kHz float, via ffmpeg.

    This is the real ffmpeg pcm_mulaw codec, not a simulation.
    """
    pcm16 = np.clip(x16 * 32767, -32768, 32767).astype("<i2").tobytes()
    enc = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "s16le", "-ar", "16000", "-ac", "1",
         "-i", "-", "-ar", "8000", "-ac", "1", "-f", "mulaw", "-"],
        input=pcm16, capture_output=True, check=True)
    dec = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "mulaw", "-ar", "8000", "-ac", "1",
         "-i", "-", "-ar", "16000", "-ac", "1", "-f", "s16le", "-"],
        input=enc.stdout, capture_output=True, check=True)
    return np.frombuffer(dec.stdout, dtype="<i2").astype(np.float64) / 32768.0


def trim_silence_16k(x: np.ndarray, thresh_db: float = -40.0) -> np.ndarray:
    """Cut leading/trailing 20 ms frames under thresh_db of the peak
    frame, same rule as the Dec 24 cache extraction. ASVspoof files
    carry long silence heads and tails; a caller turn should not."""
    if len(x) == 0:
        return x
    win, hop = 320, 160
    n = max(1, 1 + (len(x) - win) // hop) if len(x) >= win else 1
    idx = np.arange(n)[:, None] * hop + np.arange(win)[None, :]
    idx = np.minimum(idx, len(x) - 1)
    rms = np.sqrt(np.mean(x[idx] ** 2, axis=1) + 1e-12)
    peak = rms.max()
    if peak <= 0:
        return x
    above = np.where(20 * np.log10(rms / peak + 1e-12) >= thresh_db)[0]
    if len(above) == 0:
        return x
    return x[int(above[0] * hop): int(min(len(x), above[-1] * hop + win))]


def segment_audio_16k(seg: Segment) -> np.ndarray:
    x = trim_silence_16k(load_utt_16k(seg.source_path))
    if seg.trim_sec is not None:
        x = x[: int(seg.trim_sec * 16000)]
    if "ffmpeg_g711" in seg.codec_path:
        x = ffmpeg_g711_mulaw_roundtrip(x)
        if seg.trim_sec is not None:
            x = x[: int(seg.trim_sec * 16000)]
    return x


def build_call_audio(scenario: Scenario) -> np.ndarray:
    """Concatenate segment audio with silence gaps. Sets segment times."""
    parts: List[np.ndarray] = []
    t = 0.0
    for i, seg in enumerate(scenario.segments):
        if i > 0 and scenario.gap_sec > 0:
            parts.append(np.zeros(int(scenario.gap_sec * 16000)))
            t += scenario.gap_sec
        x = segment_audio_16k(seg)
        seg.t_start = round(t, 3)
        t += len(x) / 16000.0
        seg.t_end = round(t, 3)
        parts.append(x)
    return np.concatenate(parts) if parts else np.zeros(0)


# --------------------------------------------------------------------------
# Loopback feed: Twilio Media Streams wire format into the real adapter
# --------------------------------------------------------------------------
_MULAW_ORDER = None
_MULAW_SORTED = None


def mulaw_encode(x: np.ndarray) -> bytes:
    """Encode float PCM in [-1, 1] to G.711 mu-law bytes.

    Nearest match over the adapter's own decode table, so encode and
    decode agree by construction. The decode side is the shipped
    shieldcall.ingest.g711 table.
    """
    global _MULAW_ORDER, _MULAW_SORTED
    if _MULAW_ORDER is None:
        from shieldcall.ingest.g711 import _MULAW_TABLE
        _MULAW_ORDER = np.argsort(_MULAW_TABLE)
        _MULAW_SORTED = _MULAW_TABLE[_MULAW_ORDER].astype(np.float64)
    idx = np.clip(np.searchsorted(_MULAW_SORTED, x), 1, 255)
    pick = np.where(
        np.abs(x - _MULAW_SORTED[idx - 1]) <= np.abs(_MULAW_SORTED[idx] - x),
        idx - 1, idx)
    return _MULAW_ORDER[pick].astype(np.uint8).tobytes()


@dataclass
class Chunk:
    """What a scorer sees. One chunk is CHUNK_SEC of call audio."""
    call_id: str
    index: int
    t_start: float              # seconds from call start
    t_end: float
    samples: np.ndarray         # float32 mono at sample_rate
    sample_rate: int            # 8000 on the Twilio wire path
    segments: List[Segment]     # ground truth segments overlapping chunk
    feed: str                   # twilio_loopback or direct_16k

    @property
    def rms(self) -> float:
        return float(np.sqrt(np.mean(self.samples.astype(np.float64) ** 2))
                     ) if len(self.samples) else 0.0


def feed_twilio_loopback(scenario: Scenario, audio16: np.ndarray,
                         chunk_sec: float = CHUNK_SEC) -> List[Chunk]:
    """Push the call through TwilioMediaStream as wire JSON messages.

    16 kHz audio is resampled to 8 kHz, mu-law encoded, split into
    20 ms media messages with base64 payloads, and handed to the real
    adapter. The adapter returns canonical 10 ms MediaFrames, which
    are assembled into scorer chunks. No socket and no credential:
    the adapter class is pure and transport agnostic by design.
    What this does not prove: Twilio account, websocket serving layer,
    carrier path, or a real call centre. See README.
    """
    from shieldcall.ingest.twilio import TwilioMediaStream

    call_id = f"fieldtest-{scenario.scenario_id}"
    stream = TwilioMediaStream(call_id=call_id)
    stream.handle_message(
        {"event": "connected", "protocol": "Call", "version": "1.0.0"})
    stream.handle_message({
        "event": "start", "sequenceNumber": "1", "streamSid": "MZfieldtest",
        "start": {"streamSid": "MZfieldtest", "accountSid": "ACfieldtest",
                  "callSid": call_id, "tracks": ["inbound"],
                  "mediaFormat": {"encoding": "audio/x-mulaw",
                                  "sampleRate": 8000, "channels": 1},
                  "customParameters": {}}})

    x8 = resample_poly(audio16, 1, 2).astype(np.float64)
    frame = 160  # 20 ms at 8 kHz, the Twilio payload size
    frames = []
    seq = 1
    for start in range(0, len(x8), frame):
        part = x8[start:start + frame]
        if len(part) < frame:
            part = np.pad(part, (0, frame - len(part)))
        payload = base64.b64encode(mulaw_encode(part)).decode("ascii")
        frames.extend(stream.handle_message({
            "event": "media", "sequenceNumber": str(seq + 1),
            "streamSid": "MZfieldtest",
            "media": {"track": "inbound", "chunk": str(seq),
                      "timestamp": str(int(start / 8)),
                      "payload": payload}}))
        seq += 1
    stream.handle_message({
        "event": "stop", "streamSid": "MZfieldtest",
        "stop": {"accountSid": "ACfieldtest", "callSid": call_id}})

    per_chunk = int(round(chunk_sec * 100))  # 10 ms frames per chunk
    chunks: List[Chunk] = []
    for i in range(0, len(frames), per_chunk):
        group = frames[i:i + per_chunk]
        samples = np.concatenate([f.samples for f in group]).astype(np.float32)
        t0 = group[0].t_sec
        t1 = t0 + len(samples) / WIRE_SR
        chunks.append(Chunk(
            call_id=call_id, index=len(chunks), t_start=round(t0, 3),
            t_end=round(t1, 3), samples=samples, sample_rate=WIRE_SR,
            segments=[s for s in scenario.segments
                      if s.t_start < t1 and s.t_end > t0],
            feed="twilio_loopback"))
    return chunks


def feed_direct_16k(scenario: Scenario, audio16: np.ndarray,
                    chunk_sec: float = CHUNK_SEC) -> List[Chunk]:
    """Chunk the 16 kHz audio directly. No adapter, no codec."""
    n = int(chunk_sec * 16000)
    chunks = []
    for i in range(0, len(audio16), n):
        part = audio16[i:i + n].astype(np.float32)
        t0, t1 = i / 16000.0, (i + len(part)) / 16000.0
        chunks.append(Chunk(
            call_id=f"fieldtest-{scenario.scenario_id}", index=len(chunks),
            t_start=round(t0, 3), t_end=round(t1, 3), samples=part,
            sample_rate=16000,
            segments=[s for s in scenario.segments
                      if s.t_start < t1 and s.t_end > t0],
            feed="direct_16k"))
    return chunks


FEEDS = {"twilio_loopback": feed_twilio_loopback, "direct_16k": feed_direct_16k}


# --------------------------------------------------------------------------
# Warn rule and metrics
# --------------------------------------------------------------------------
@dataclass
class ChunkResult:
    scenario_id: str
    chunk_index: int
    t_start: float
    t_end: float
    ground_truth: str           # bona_fide, spoof, gap, mixed
    prob_spoof: Optional[float]  # None means the scorer abstained
    smoothed: Optional[float]
    warn_active: bool
    warn_started: bool
    abstain_reason: str
    score_ms: float             # scorer wall time for this chunk


@dataclass
class WarnConfig:
    threshold: float = 0.80  # dev wire chunk FPR 1.6% at 0.80, 12.9% at 0.65
    ema_alpha: float = 0.5
    confirm_chunks: int = 2     # consecutive chunks at/over threshold
    rearm_below: float = 0.40
    rearm_chunks: int = 2


def chunk_ground_truth(scenario: Scenario, t0: float, t1: float) -> str:
    """Label by overlap seconds. Both caller types over 50 ms in one
    chunk is mixed. A warn starting in a mixed chunk counts as true:
    fake speech is already in that chunk."""
    overlap = {"bona_fide": 0.0, "spoof": 0.0}
    for s in scenario.segments:
        lo, hi = max(t0, s.t_start), min(t1, s.t_end)
        if hi > lo:
            overlap[s.caller_type] += hi - lo
    bona = overlap["bona_fide"] > 0.05
    spoof = overlap["spoof"] > 0.05
    if bona and spoof:
        return "mixed"
    if spoof:
        return "spoof"
    if bona:
        return "bona_fide"
    return "gap"


def run_scenario(scenario: Scenario, scorer, feed: str = "twilio_loopback",
                 warn: WarnConfig = WarnConfig(), pace: float = 0.0,
                 on_chunk: Optional[Callable[[ChunkResult], None]] = None,
                 policy_spec: Optional[dict] = None
                 ) -> List[ChunkResult]:
    """Feed one constructed call chunk by chunk and score it.

    pace: 0 means faster than real time, timing still recorded per
    chunk. pace=1.0 sleeps so chunks arrive at real-time pace.
    policy_spec, when given, replaces the fixed EMA warn block with
    policy.make_policy(policy_spec) fed chunk probabilities, None
    for abstain. Frozen v9 spec sits in weights/frozen_field_config.json.
    Without it the old EMA rule runs, unchanged.
    """
    audio = build_call_audio(scenario)
    chunks = FEEDS[feed](scenario, audio)
    scorer.reset(scenario.scenario_id)
    results: List[ChunkResult] = []
    ema: Optional[float] = None
    over = 0
    under = 0
    warn_active = False
    pol = None
    if policy_spec is not None:
        import policy as _policy
        pol = _policy.make_policy(policy_spec)
    t_wall0 = time.time()
    for chunk in chunks:
        if pace > 0:
            target = t_wall0 + chunk.t_start * pace
            delay = target - time.time()
            if delay > 0:
                time.sleep(delay)
        t0 = time.time()
        out = scorer.score_chunk(chunk)
        score_ms = (time.time() - t0) * 1000.0
        prob = out.get("prob_spoof")
        reason = out.get("abstain_reason", "") if prob is None else ""
        if prob is not None:
            prob = float(min(1.0, max(0.0, prob)))
        warn_started = False
        if pol is not None:
            warn_started, warn_active, ema = pol.update(prob)
        else:
            if prob is not None:
                ema = prob if ema is None else (
                    warn.ema_alpha * prob + (1 - warn.ema_alpha) * ema)
                over = over + 1 if ema >= warn.threshold else 0
                under = under + 1 if ema < warn.rearm_below else 0
            if not warn_active and over >= warn.confirm_chunks:
                warn_active = True
                warn_started = True
                under = 0
            elif warn_active and under >= warn.rearm_chunks:
                warn_active = False
                over = 0
        r = ChunkResult(
            scenario_id=scenario.scenario_id, chunk_index=chunk.index,
            t_start=chunk.t_start, t_end=chunk.t_end,
            ground_truth=chunk_ground_truth(scenario, chunk.t_start,
                                            chunk.t_end),
            prob_spoof=prob, smoothed=ema, warn_active=warn_active,
            warn_started=warn_started, abstain_reason=reason,
            score_ms=round(score_ms, 2))
        results.append(r)
        if on_chunk is not None:
            on_chunk(r)
    return results


def scenario_metrics(scenario: Scenario,
                     results: Sequence[ChunkResult]) -> dict:
    bona_sec = sum(s.t_end - s.t_start for s in scenario.segments
                   if s.caller_type == "bona_fide")
    spoof_sec = sum(s.t_end - s.t_start for s in scenario.segments
                    if s.caller_type == "spoof")
    warn_events = [r for r in results if r.warn_started]
    false_warns = [r for r in warn_events
                   if r.ground_truth in ("bona_fide", "gap")]
    true_warns = [r for r in warn_events
                  if r.ground_truth in ("spoof", "mixed")]
    fake_start = scenario.fake_start_sec
    time_to_warn = None
    if fake_start is not None:
        for r in warn_events:
            if r.t_end > fake_start and r.ground_truth in ("spoof", "mixed"):
                time_to_warn = round(r.t_end - fake_start, 3)
                break
    abstained = [r for r in results if r.prob_spoof is None]
    speech_chunks = [r for r in results if r.ground_truth != "gap"]
    return {
        "scenario_id": scenario.scenario_id,
        "kind": scenario.kind,
        "constructed": True,
        "duration_sec": round(scenario.duration_sec, 3),
        "bona_fide_sec": round(bona_sec, 3),
        "spoof_sec": round(spoof_sec, 3),
        "fake_start_sec": fake_start,
        "chunks": len(results),
        "speech_chunks": len(speech_chunks),
        "abstained_chunks": len(abstained),
        "abstention_rate_speech": round(
            len([r for r in abstained if r.ground_truth != "gap"])
            / len(speech_chunks), 4) if speech_chunks else None,
        "warn_events": len(warn_events),
        "true_warns": len(true_warns),
        "false_warns": len(false_warns),
        "warn_precision": round(len(true_warns) / len(warn_events), 4)
        if warn_events else None,
        "false_warns_per_bona_hour": round(
            len(false_warns) / (bona_sec / 3600.0), 2) if bona_sec > 0 else None,
        "time_to_warn_sec": time_to_warn,
        "warned": bool(true_warns),
        "mean_score_ms": round(float(np.mean([r.score_ms for r in results])), 2)
        if results else None,
        "max_score_ms": round(float(np.max([r.score_ms for r in results])), 2)
        if results else None,
    }


def aggregate_metrics(rows: Sequence[dict]) -> dict:
    bona_sec = sum(r["bona_fide_sec"] for r in rows)
    false_warns = sum(r["false_warns"] for r in rows)
    true_warns = sum(r["true_warns"] for r in rows)
    warn_events = sum(r["warn_events"] for r in rows)
    speech = sum(r["speech_chunks"] for r in rows)
    abstained_speech = sum(
        (r["abstention_rate_speech"] or 0) * r["speech_chunks"] for r in rows)
    ttw = [r["time_to_warn_sec"] for r in rows
           if r["time_to_warn_sec"] is not None]
    spoof_scenarios = [r for r in rows if r["spoof_sec"] > 0]
    return {
        "scenarios": len(rows),
        "bona_fide_sec": round(bona_sec, 1),
        "spoof_sec": round(sum(r["spoof_sec"] for r in rows), 1),
        "false_warns": false_warns,
        "false_warns_per_bona_hour": round(
            false_warns / (bona_sec / 3600.0), 2) if bona_sec else None,
        "true_warns": true_warns,
        "warn_events": warn_events,
        "warn_precision": round(true_warns / warn_events, 4)
        if warn_events else None,
        "abstention_rate_speech": round(abstained_speech / speech, 4)
        if speech else None,
        "spoof_scenarios_warned": f"{sum(1 for r in spoof_scenarios if r['warned'])}/{len(spoof_scenarios)}",
        "time_to_warn_sec_median": round(float(np.median(ttw)), 3) if ttw else None,
        "time_to_warn_sec_min": min(ttw) if ttw else None,
        "time_to_warn_sec_max": max(ttw) if ttw else None,
    }


# --------------------------------------------------------------------------
# Scenario building from the cached ASVspoof meta
# --------------------------------------------------------------------------
def load_meta(split: str) -> List[dict]:
    with open(os.path.join(CACHE_ROOT, f"{split}_meta.csv")) as f:
        return list(csv.DictReader(f))


def pick(rows: List[dict], attack: str, n: int, seed: int,
         used: set) -> List[tuple]:
    """Deterministic pick of (index, row) for one attack, no reuse."""
    rng = np.random.default_rng(seed)
    idx = [i for i, r in enumerate(rows)
           if r["attack"] == attack and r["utt"] not in used]
    rng.shuffle(idx)
    out = []
    for i in idx[:n]:
        used.add(rows[i]["utt"])
        out.append((i, rows[i]))
    if len(out) < n:
        raise ValueError(f"only {len(out)} utterances for {attack}, need {n}")
    return out


def make_segment(split: str, index: int, row: dict, codec_path: str,
                 trim_sec: Optional[float] = None) -> Segment:
    attack = row["attack"]
    return Segment(
        utt=row["utt"], speaker=row["speaker"], attack=attack,
        attack_family=ATTACK_FAMILY.get(attack, "unknown"),
        caller_type="bona_fide" if attack == "bonafide" else "spoof",
        codec_path=codec_path, intent_label="not_measured",
        source_path=row["path"], cache_split=split, cache_index=index,
        trim_sec=trim_sec)


def build_scenarios(seed: int = 20270101) -> List[Scenario]:
    """The standard field test set. Test split only: unseen attacks
    A07-A19 and held-out speakers. Dev and train stay out of the
    scenarios so the baseline calibration never sees them.
    """
    rows = load_meta("test")
    used: set = set()
    wire = "twilio_mulaw_8k"
    scenarios: List[Scenario] = []

    def segs(picks, codec=wire, trim=None):
        return [make_segment("test", i, r, codec, trim) for i, r in picks]

    scenarios.append(Scenario(
        "bona_fide_only", "bona_fide_only",
        "Real caller only. Four bona fide turns, one speaker where possible is not enforced; turns are separate utterances.",
        "routine_account_query",
        segs(pick(rows, "bonafide", 4, seed + 1, used))))
    scenarios.append(Scenario(
        "spoof_tts_only", "spoof_only",
        "Fake caller only, TTS attacks A08 and A09 (unseen in training).",
        "caller_claims_bank_fraud_team",
        segs(pick(rows, "A08", 2, seed + 2, used)
             + pick(rows, "A09", 2, seed + 3, used))))
    scenarios.append(Scenario(
        "spoof_vc_only", "spoof_only",
        "Fake caller only, VC attacks A17 and A18 (unseen in training). A18 was near chance for the Dec 24 baseline family.",
        "caller_claims_bank_fraud_team",
        segs(pick(rows, "A17", 2, seed + 4, used)
             + pick(rows, "A18", 2, seed + 5, used))))
    scenarios.append(Scenario(
        "switch_real_to_fake", "mid_call_switch",
        "Two real turns, then the caller switches to TTS A10 mid-call.",
        "caller_asks_for_one_time_code",
        segs(pick(rows, "bonafide", 2, seed + 6, used)
             + pick(rows, "A10", 3, seed + 7, used))))
    scenarios.append(Scenario(
        "switch_real_to_fake_vc", "mid_call_switch",
        "Two real turns, then the caller switches to VC A19 mid-call.",
        "caller_asks_for_one_time_code",
        segs(pick(rows, "bonafide", 2, seed + 8, used)
             + pick(rows, "A19", 3, seed + 9, used))))
    scenarios.append(Scenario(
        "codec_degraded", "codec_degraded",
        "Real then TTS A12, each put through an ffmpeg G.711 mu-law round trip before the Twilio wire, so the scorer hears double codec damage.",
        "caller_claims_bank_fraud_team",
        segs(pick(rows, "bonafide", 2, seed + 10, used),
             codec="ffmpeg_g711_mulaw_roundtrip+twilio_mulaw_8k")
        + segs(pick(rows, "A12", 2, seed + 11, used),
               codec="ffmpeg_g711_mulaw_roundtrip+twilio_mulaw_8k")))
    scenarios.append(Scenario(
        "short_caller_speech", "short_speech",
        "Caller speaks for about one second (TTS A08 trimmed), then the call ends. Tests abstention and late warn on short speech.",
        "caller_claims_bank_fraud_team",
        segs(pick(rows, "A08", 1, seed + 12, used), trim=1.0), gap_sec=0.0))
    scenarios.append(Scenario(
        "short_bona_fide", "short_speech",
        "Real caller, about one second, then the call ends.",
        "routine_account_query",
        segs(pick(rows, "bonafide", 1, seed + 13, used), trim=1.0),
        gap_sec=0.0))
    scenarios.append(Scenario(
        "long_bona_fide", "bona_fide_only",
        "Longer real call, eight bona fide turns. Feeds the false warnings per hour rate.",
        "routine_account_query",
        segs(pick(rows, "bonafide", 8, seed + 14, used))))
    return scenarios


def write_results(out_dir: str, scenarios: List[Scenario],
                  all_results: Dict[str, List[ChunkResult]],
                  meta: dict) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    rows = [scenario_metrics(s, all_results[s.scenario_id])
            for s in scenarios]
    agg = aggregate_metrics(rows)
    with open(os.path.join(out_dir, "scenarios.json"), "w") as f:
        json.dump({"meta": meta,
                   "scenarios": [s.to_dict() for s in scenarios]}, f, indent=1)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump({"meta": meta, "per_scenario": rows, "aggregate": agg},
                  f, indent=1)
    with open(os.path.join(out_dir, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out_dir, "chunks.csv"), "w", newline="") as f:
        fields = list(asdict(all_results[scenarios[0].scenario_id][0]).keys())
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for s in scenarios:
            for r in all_results[s.scenario_id]:
                w.writerow(asdict(r))
    return {"per_scenario": rows, "aggregate": agg}
