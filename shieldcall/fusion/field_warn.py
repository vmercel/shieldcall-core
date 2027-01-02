"""Field warn policy for the sprint 2 SSL chunk scorer (ADR-056).

The field harness warn rule (EMA of chunk probability, confirm
chunks, rearm) with a threshold tuned for this scorer instead of
the sprint 1 baseline scorer. Threshold 0.68 was chosen on
ASVspoof 2021 LA transfer splices only, under a false warn cap
of 5 percent on real-to-real calls, frozen before measurement.
Held out: field harness replay warned 3 of 6 spoof scenarios
with 0 false warns (was 1 of 6 at the baseline threshold 0.80);
test splices detected 83.5 percent of switches by 8 s at a
3.5 percent false warn rate.

This policy is scorer specific. It pairs with the sprint 2
FT-AUG chunk scorer and its transfer Platt map (ADR-055). It is
not a general threshold and must not be applied to other
scorers without retuning on transfer or field data.

The EMA shape is weaker than the shadow accumulator: on the
same test splices the accumulator detected 96.75 percent by 8 s
at 2.0 percent false warn. This module exists so the field
harness and demo can run a fair warn rule for this scorer, not
because EMA is the better policy.

Nothing here feeds CSCF or any live decision path. Shadow only.
Adoption gate: labelled real calls, false warnings per hour and
time to warn measured live.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class FieldWarnConfig:
    threshold: float = 0.68
    ema_alpha: float = 0.5
    confirm_chunks: int = 2
    rearm_below: float = 0.40
    rearm_chunks: int = 2

    def __post_init__(self):
        for name in ("threshold", "ema_alpha", "rearm_below"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be finite and in (0, 1)")
        if self.rearm_below >= self.threshold:
            raise ValueError("rearm_below must be below threshold")
        if self.confirm_chunks < 1 or self.rearm_chunks < 1:
            raise ValueError("confirm and rearm chunks must be at least 1")


@dataclass(frozen=True)
class FieldWarnSnapshot:
    smoothed: Optional[float]
    warn_active: bool
    warn_started: bool
    chunks: int


class FieldWarnPolicy:
    """Stateful EMA warn rule, one instance per call.

    Mirrors the field harness warn logic exactly, including
    abstention handling: a None probability leaves the EMA and
    both counters unchanged.
    """

    def __init__(self, config: FieldWarnConfig | None = None):
        self.config = config or FieldWarnConfig()
        self.reset()

    def reset(self) -> None:
        self._ema: Optional[float] = None
        self._over = 0
        self._under = 0
        self._active = False
        self._chunks = 0

    def update(self, prob_spoof: Optional[float]) -> FieldWarnSnapshot:
        c = self.config
        if prob_spoof is not None:
            if not math.isfinite(prob_spoof):
                raise ValueError("prob_spoof must be finite or None")
            prob = min(1.0, max(0.0, float(prob_spoof)))
            self._ema = prob if self._ema is None else (
                c.ema_alpha * prob + (1.0 - c.ema_alpha) * self._ema)
            self._over = self._over + 1 if self._ema >= c.threshold else 0
            self._under = self._under + 1 if self._ema < c.rearm_below else 0
        started = False
        if not self._active and self._over >= c.confirm_chunks:
            self._active = True
            started = True
            self._under = 0
        elif self._active and self._under >= c.rearm_chunks:
            self._active = False
            self._over = 0
        self._chunks += 1
        return FieldWarnSnapshot(self._ema, self._active, started,
                                 self._chunks)
