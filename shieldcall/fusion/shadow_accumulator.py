"""Shadow evidence accumulator with Platt config (ADR-055).

Sprint 2 measured, 2027-01-02. SSL chunk scorer, 1 s chunks.
Platt map and accumulator parameters tuned only on ASVspoof 2021
transfer splices, frozen before test splices. Test switch
detection by 8 s was 96.75 percent, median delay 3 s, false
warn on real to real 2.0 percent, 400 constructed calls per
condition. Constructed splices are not real calls.

The sprint 2 detector itself was worse than sprint 1 on unseen
attacks and codecs. It does not ship as an improvement. This
module ships only the accumulator and its measured config.

Nothing here feeds CSCF or any live decision path. Shadow only.
Adoption gate: labelled real calls, false warnings per hour and
time to warn measured live, detector at or better than sprint 1.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class PlattMap:
    a: float = 0.3306961075576496
    b: float = 0.13861335582278836

    def __post_init__(self):
        if not math.isfinite(self.a) or self.a <= 0:
            raise ValueError("platt a must be finite and positive")
        if not math.isfinite(self.b):
            raise ValueError("platt b must be finite")

    def llr(self, score: float) -> float:
        if not math.isfinite(score):
            raise ValueError("score must be finite")
        return self.a * score + self.b

    def prob(self, score: float) -> float:
        return 1.0 / (1.0 + math.exp(-self.llr(score)))


@dataclass(frozen=True)
class ShadowAccumulatorConfig:
    beta: float = 0.8
    cap_pos: float = 8.0
    cap_neg: float = 1.0
    llr_clip: float = 4.0
    warn_t: float = 3.0
    clear_t: float = -2.0
    min_chunks: int = 3
    platt: PlattMap = PlattMap()

    def __post_init__(self):
        vals = [self.beta, self.cap_pos, self.cap_neg,
                self.llr_clip, self.warn_t, self.clear_t]
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("config values must be finite")
        if not 0 <= self.beta < 1:
            raise ValueError("beta must be in [0, 1)")
        if self.cap_pos <= 0 or self.cap_neg <= 0:
            raise ValueError("caps must be positive")
        if self.llr_clip <= 0:
            raise ValueError("llr_clip must be positive")
        if self.warn_t <= self.clear_t:
            raise ValueError("warn_t must exceed clear_t")
        if self.min_chunks < 1:
            raise ValueError("min_chunks must be at least 1")


@dataclass(frozen=True)
class AccumulatorSnapshot:
    state_value: float
    state: str
    dial: float
    chunks: int
    last_llr: float


class ShadowAccumulator:
    """Leaky evidence accumulator. Dial is display only."""

    def __init__(self, config: ShadowAccumulatorConfig | None = None):
        self.config = config or ShadowAccumulatorConfig()
        self.s = 0.0
        self.t = 0

    def reset(self) -> None:
        self.s = 0.0
        self.t = 0

    def update_llr(self, llr: float) -> AccumulatorSnapshot:
        if not math.isfinite(llr):
            raise ValueError("llr must be finite")
        c = self.config
        clipped = max(-c.llr_clip, min(c.llr_clip, llr))
        self.s = max(-c.cap_neg, min(c.cap_pos, c.beta * self.s + clipped))
        self.t += 1
        if self.t < c.min_chunks:
            state = "insufficient"
        elif self.s >= c.warn_t:
            state = "warn"
        elif self.s <= c.clear_t:
            state = "clear"
        else:
            state = "abstain"
        dial = 100.0 / (1.0 + math.exp(-self.s))
        return AccumulatorSnapshot(self.s, state, dial, self.t, clipped)

    def update_score(self, score: float) -> AccumulatorSnapshot:
        return self.update_llr(self.config.platt.llr(score))
