"""Liveness evidence accumulator, shadow mode (ADR-053).

Chunk by chunk sequential evidence for a live call, as Prof Hafiz
Malik asked for on 2026-12-30: score short pieces of speech as they
arrive, accumulate the evidence into a dial, warn only when the
evidence is strong, and abstain when it is weak.

Measured 2027-01-01 on spliced real ASVspoof 2019 utterances with an
LFCC GMM chunk scorer (test chunk EER 25.0 percent on unseen
attacks): a symmetric evidence cap of plus or minus 8 let eight
seconds of real speech bury the state at minus 8, so the same fake
speech warned 88.0 percent of the time from call start but only
42.3 percent after a real-to-fake switch. An exploratory replay
with the negative cap at minus 2 gave 83.3 percent switch detection
at 3.5 percent false warn. That replay was tuned after seeing test,
so it is design guidance only, not a validated operating point.

This module therefore ships in shadow mode with separate positive
and negative caps. Nothing here feeds CSCF or any live decision
path. Adoption gate: retune beta, caps, and warn threshold on
unseen-attack development data or Malik field test data, freeze,
then measure once on held-out calls.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class LivenessConfig:
    beta: float = 0.9
    cap_pos: float = 8.0
    cap_neg: float = 2.0
    llr_clip: float = 4.0
    warn_t: float = 1.0
    clear_t: float = -2.0
    min_chunks: int = 3


class LivenessAccumulator:
    """Leaky sequential evidence accumulator with abstention.

    S_t = clip(beta * S_{t-1} + clip(llr_t, -clip, clip),
               -cap_neg, cap_pos)

    States: insufficient (fewer than min_chunks seen), warn, clear,
    abstain. The dial is 100 * sigmoid(S), a display map. It is not
    a calibrated call level probability.
    """

    def __init__(self, config: LivenessConfig | None = None):
        self.config = config or LivenessConfig()
        self.s = 0.0
        self.t = 0

    def reset(self) -> None:
        self.s = 0.0
        self.t = 0

    @property
    def dial(self) -> float:
        return 100.0 / (1.0 + math.exp(-self.s))

    def state(self) -> str:
        c = self.config
        if self.t < c.min_chunks:
            return "insufficient"
        if self.s >= c.warn_t:
            return "warn"
        if self.s <= c.clear_t:
            return "clear"
        return "abstain"

    def update(self, llr: float) -> tuple[float, str, float]:
        c = self.config
        clipped = max(-c.llr_clip, min(c.llr_clip, float(llr)))
        self.s = max(-c.cap_neg, min(c.cap_pos, c.beta * self.s + clipped))
        self.t += 1
        return self.s, self.state(), self.dial


def loudness_contour_std(frame_db, smooth_frames: int = 51) -> float:
    """Microphone movement consistency feature (ADR-053).

    Standard deviation of the smoothed loudness contour, in dB.
    A real head moves, so distance to the microphone changes and
    loudness drifts. Synthetic audio fed into a call stays glued.

    Measured 2027-01-01 on ASVspoof 2019 test: AUC 0.650 alone,
    bona fide median 5.57 dB against spoof 4.62 dB. Studio read
    speech only. Handheld calls, AGC, codecs, and synthetic speech
    with gain drift added on purpose are unmeasured.
    """
    vals = [float(v) for v in frame_db]
    if len(vals) < 2:
        return 0.0
    half = max(1, smooth_frames // 2)
    smoothed = []
    for i in range(len(vals)):
        lo = max(0, i - half)
        hi = min(len(vals), i + half + 1)
        smoothed.append(sum(vals[lo:hi]) / (hi - lo))
    mean = sum(smoothed) / len(smoothed)
    var = sum((v - mean) ** 2 for v in smoothed) / len(smoothed)
    return math.sqrt(var)
