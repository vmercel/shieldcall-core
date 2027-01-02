"""Warn policies for the field harness.

Ported 2027-01-02 from shieldcall-superior loop/field policy.py.
Frozen v9 policy is the OR branch in weights/frozen_field_config.json.
See ADR-057. A policy consumes
chunk probabilities in order (None means abstain) and emits warn events.
Event semantics match harness.scenario_metrics: a warn starting in a
bona_fide or gap chunk is false, in a spoof or mixed chunk is true.
"""
import math


class EmaPolicy:
    """Shipped harness shape: EMA alpha 0.5, confirm 2, rearm low."""

    family = "ema"

    def __init__(self, threshold, alpha=0.5, confirm=2,
                 rearm_below=0.35, rearm_chunks=2):
        self.threshold = threshold
        self.alpha = alpha
        self.confirm = confirm
        self.rearm_below = rearm_below
        self.rearm_chunks = rearm_chunks
        self.reset()

    def reset(self):
        self.ema = None
        self.over = 0
        self.under = 0
        self.warn_active = False
        self.state_value = None

    def update(self, prob):
        """Returns (warn_started, warn_active, smoothed)."""
        if prob is not None:
            prob = float(min(1.0, max(0.0, prob)))
            self.ema = prob if self.ema is None else (
                self.alpha * prob + (1 - self.alpha) * self.ema)
            self.over = self.over + 1 if self.ema >= self.threshold else 0
            self.under = (self.under + 1
                          if self.ema < self.rearm_below else 0)
            self.state_value = self.ema
        warn_started = False
        if not self.warn_active and self.over >= self.confirm:
            self.warn_active = True
            warn_started = True
            self.under = 0
        elif self.warn_active and self.under >= self.rearm_chunks:
            self.warn_active = False
            self.over = 0
        return warn_started, self.warn_active, self.ema


class AccumulatorPolicy:
    """Sprint 2 accumulator shape driven by chunk LLR.

    LLR is logit(prob) clipped to plus or minus 4, which inverts the
    field scorer Platt probability exactly. Beta, negative cap and
    warn threshold are in accumulator units, the units sprint 2 tuned
    on transfer splices. min_chunks 2 means 1 s of harness chunks.
    Rearm when the state falls under 1.0 for 2 chunks.
    """

    family = "accumulator"

    def __init__(self, warn_t, beta=0.8, cap_neg=1.0, cap_pos=8.0,
                 llr_clip=4.0, llr_weight=1.0, min_chunks=2,
                 rearm_below=0.0, rearm_chunks=2):
        self.warn_t = warn_t
        self.beta = beta
        self.cap_neg = cap_neg
        self.cap_pos = cap_pos
        self.llr_clip = llr_clip
        self.llr_weight = llr_weight
        self.min_chunks = min_chunks
        self.rearm_below = rearm_below
        self.rearm_chunks = rearm_chunks
        self.reset()

    def reset(self):
        self.s = 0.0
        self.t = 0
        self.under = 0
        self.warn_active = False
        self.state_value = 0.0

    def update(self, prob):
        if prob is not None:
            p = float(min(1.0 - 1e-9, max(1e-9, prob)))
            llr = math.log(p / (1.0 - p))
            llr = max(-self.llr_clip, min(self.llr_clip, llr))
            self.s = max(-self.cap_neg, min(
                self.cap_pos,
                self.beta * self.s + self.llr_weight * llr))
            self.t += 1
            self.under = (self.under + 1
                          if self.s < self.rearm_below else 0)
            self.state_value = self.s
        warn_started = False
        if (not self.warn_active and self.t >= self.min_chunks
                and self.s >= self.warn_t):
            self.warn_active = True
            warn_started = True
            self.under = 0
        elif self.warn_active and self.under >= self.rearm_chunks:
            self.warn_active = False
        return warn_started, self.warn_active, self.s


def make_policy(spec):
    if spec["family"] == "ema":
        return EmaPolicy(spec["threshold"])
    if spec["family"] == "accumulator":
        return AccumulatorPolicy(spec["warn_t"])
    if spec["family"] == "accumulator_scaled":
        p = AccumulatorPolicy(spec["warn_t"], beta=math.sqrt(0.8),
                              llr_weight=0.5)
        p.family = "accumulator_scaled"
        return p
    if spec["family"] == "or":
        return OrPolicy(spec)
    if spec["family"] == "extreme_or":
        return ExtremeOrPolicy(spec)
    if spec["family"] == "latch":
        return LatchPolicy(spec)
    raise ValueError(spec)


def policy_grid():
    specs = []
    for i in range(15):
        specs.append({"family": "ema",
                      "threshold": round(0.50 + 0.025 * i, 3)})
    for fam in ("accumulator", "accumulator_scaled"):
        for i in range(11):
            specs.append({"family": fam,
                          "warn_t": round(1.0 + 0.25 * i, 2)})
    return specs


def evaluate_calls(calls, chunks_by_call, spec):
    """calls: list of dicts with call_id, call_type, bona_sec,
    fake_start_sec. chunks_by_call: call_id -> chunk dicts in order
    with t_end, truth, prob (float or None)."""
    spoof_types = {"spoof_only", "switch", "codec_switch",
                   "short_spoof"}
    false_warns = 0
    true_warns = 0
    bona_sec = sum(c["bona_sec"] for c in calls)
    spoof_calls = [c for c in calls if c["call_type"] in spoof_types]
    warned = 0
    ttws = []
    per_type = {}
    for c in calls:
        pol = make_policy(spec)
        call_true = False
        call_ttw = None
        for ch in chunks_by_call[c["call_id"]]:
            started, _active, _val = pol.update(ch["prob"])
            if started:
                if ch["truth"] in ("bona_fide", "gap"):
                    false_warns += 1
                else:
                    true_warns += 1
                    call_true = True
                    if (call_ttw is None
                            and c["fake_start_sec"] is not None
                            and ch["t_end"] > c["fake_start_sec"]):
                        call_ttw = ch["t_end"] - c["fake_start_sec"]
        if c["call_type"] in spoof_types:
            warned += 1 if call_true else 0
            if call_ttw is not None:
                ttws.append(call_ttw)
            e = per_type.setdefault(c["call_type"], [0, 0])
            e[1] += 1
            e[0] += 1 if call_true else 0
    ttws.sort()
    median_ttw = None
    if ttws:
        m = len(ttws) // 2
        median_ttw = (ttws[m] if len(ttws) % 2
                      else 0.5 * (ttws[m - 1] + ttws[m]))
    return {
        "spec": spec,
        "false_warns": false_warns,
        "true_warns": true_warns,
        "bona_sec": round(bona_sec, 1),
        "false_per_600s_bona": (round(false_warns / bona_sec * 600, 3)
                                if bona_sec else None),
        "spoof_calls": len(spoof_calls),
        "spoof_warned": warned,
        "spoof_warn_rate": (round(warned / len(spoof_calls), 4)
                            if spoof_calls else None),
        "median_ttw_sec": (round(median_ttw, 3)
                           if median_ttw is not None else None),
        "per_type_warned": {k: f"{v[0]}/{v[1]}"
                            for k, v in sorted(per_type.items())},
    }


def select_policy(results):
    """Iteration 2 rule: feasible false rate, then warn rate, then
    median time to warn, then higher threshold."""
    feasible = [r for r in results
                if r["false_per_600s_bona"] is not None
                and r["false_per_600s_bona"] <= 2.0]
    if not feasible:
        # v2 fallback: lowest false rate first, never max warn alone
        best_false = min(r["false_per_600s_bona"] for r in results)
        pool = [r for r in results
                if r["false_per_600s_bona"] == best_false]
    else:
        pool = feasible

    def threshold_value(r):
        s = r["spec"]
        return s.get("threshold", s.get("warn_t", 0))

    def key(r):
        return (r["spoof_warn_rate"],
                -(r["median_ttw_sec"] if r["median_ttw_sec"] is not None
                  else 999.0),
                threshold_value(r))

    return max(pool, key=key), bool(feasible)


class OrPolicy:
    """Warn when either sub-policy is active. Event on transition."""

    family = "or"

    def __init__(self, spec):
        self.spec = spec
        if spec["acc_family"] == "accumulator_scaled":
            self.acc = AccumulatorPolicy(
                spec["warn_t"], beta=math.sqrt(0.8), llr_weight=0.5)
        else:
            self.acc = AccumulatorPolicy(spec["warn_t"])
        self.ema = EmaPolicy(spec["ema_threshold"])
        self.reset()

    def reset(self):
        self.acc.reset()
        self.ema.reset()
        self.warn_active = False
        self.state_value = 0.0

    def update(self, prob):
        self.acc.update(prob)
        self.ema.update(prob)
        active = self.acc.warn_active or self.ema.warn_active
        warn_started = active and not self.warn_active
        self.warn_active = active
        self.state_value = self.acc.s
        return warn_started, self.warn_active, self.state_value


class ExtremeOrPolicy:
    """Accumulator warn OR single chunk extreme probability."""

    family = "extreme_or"

    def __init__(self, spec):
        self.spec = spec
        if spec.get("acc_family", "accumulator_scaled") == \
                "accumulator_scaled":
            self.acc = AccumulatorPolicy(
                spec["warn_t"], beta=math.sqrt(0.8), llr_weight=0.5)
        else:
            self.acc = AccumulatorPolicy(spec["warn_t"])
        self.extreme = spec["extreme_threshold"]
        self.reset()

    def reset(self):
        self.acc.reset()
        self.extreme_active = False
        self.under = 0
        self.warn_active = False
        self.state_value = 0.0

    def update(self, prob):
        self.acc.update(prob)
        if prob is not None:
            if prob >= self.extreme:
                self.extreme_active = True
                self.under = 0
            elif prob < 0.50:
                self.under += 1
                if self.under >= 2:
                    self.extreme_active = False
            else:
                self.under = 0
        active = self.acc.warn_active or self.extreme_active
        warn_started = active and not self.warn_active
        self.warn_active = active
        self.state_value = self.acc.s
        return warn_started, self.warn_active, self.state_value


class LatchPolicy:
    """Warn once per call, stay active. Inner spec in spec['inner']."""

    family = "latch"

    def __init__(self, spec):
        self.spec = spec
        self.inner = make_policy(spec["inner"])
        self.reset()

    def reset(self):
        self.inner.reset()
        self.warn_active = False
        self.state_value = 0.0

    def update(self, prob):
        started, active, val = self.inner.update(prob)
        warn_started = active and not self.warn_active
        if active:
            self.warn_active = True
        self.state_value = val
        return warn_started, self.warn_active, val
