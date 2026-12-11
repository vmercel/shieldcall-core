"""Measuring the false-challenge rate of the gated planner (ADR-032).

TDD section 9.3 records the v1 failure: in scripted
simulation the planner spent its single challenge on
social-engineering calls, a false-challenge rate of
1.0 on n = 4. ADR-031 built the value-of-information
gate that is meant to fix it, and deliberately claimed
no measured rate for the gated planner. This module
is the measurement procedure, not a new policy: it
runs the two evaluations that already exist in the
repo, reports counts with intervals, and judges the
TDD acceptance criterion on the scripted suite only.

The two evaluations are different instruments and are
never pooled. The scripted evaluation
(``shieldcall.agent.simulator.compare_policies``)
feeds the agent class-conditional sensor-score
trajectories, so it measures the planner against
heuristic beliefs. The closed-loop evaluation
(``shieldcall.eval.agent_closed_loop``) feeds it
pipeline scores from real speech and injected
scripts, so it measures planner plus pipeline, and
its numbers inherit the acoustic scorer and the
vocoder used for spoof audio. A closed-loop result
is a finding about the whole stack, not a verdict
on the gate alone.

Comparison with the v1 figure is quoted, not
re-run. The v1 code and its four scripted inputs
are not preserved in the repo: ADR-031 removed the
full-entropy challenge value the v1 policy used, so
no same-input re-run of the v1 planner is possible.
The 1.0 figure below is the TDD quotation, carried
verbatim, and the same-input comparator on both
evaluations is the open-loop threshold baseline the
evaluators already return beside the agent. A rate
of 0 on the scripted suite therefore does not prove
the gate beat v1 on v1's inputs; it proves the
gated planner does not waste the challenge on the
scripted trajectories this repo can still run.

Rates are always reported as counts. A rate without
its denominator hides whether 0 means 0 of 4 or 0
of 200, and the TDD criterion is stated on a suite
of at least 200 scripted calls. Every false-challenge
rate carries a Wilson 95% interval, computed from
the count, so a small suite cannot look precise.

The criterion is the TDD acceptance rule, quoted:
false-challenge rate on social-engineering scenarios
at most 0.05, with no loss of challenge use on
synthetic scenarios, on a suite of at least 200
scripted calls. "No loss" is operationalised here
as an ADR-032 parameter, not a TDD quotation: the
synthetic challenge rate stays above zero and the
synthetic missed-harvest rate is no worse than the
threshold baseline's on the same runs. The threshold
challenges on synth score alone, so its rate of 1.0
is not a target to match; it is the ceiling the
gated planner is allowed to fall short of while
still spending the challenge on synthetic calls.
Handoff challenge use is reported beside the
criterion but is not part of it: TDD names synthetic
scenarios, and whether the gate should challenge
handoff trajectories is an open question this
measurement surfaces rather than settles.

No planner, belief, or pipeline code is touched
here, and no measured rate is adopted as a default
anywhere. A closed-loop leg that fails its own
reported check is a finding for a follow-up, not a
reason to retune the gate inside this slice.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..agent.simulator import compare_policies
from .agent_closed_loop import compare_closed_loop
from .speech_data import SpeechClip

# TDD section 9.3 acceptance criterion, quoted: at most
# 0.05 false-challenge on social-engineering scenarios,
# on a suite of at least 200 scripted calls.
SE_FALSE_CHALLENGE_MAX = 0.05
MIN_SCRIPTED_CALLS = 200

# ADR-032 parameters, stated as such: the scripted
# suite defaults, and the operational reading of "no
# loss of challenge use on synthetic scenarios".
DEFAULT_N_PER_CLASS = 200
DEFAULT_N_STEPS = 5
DEFAULT_SEED = 0

# TDD section 9.3, quoted: the v1 false-challenge
# rate on social-engineering calls, and its n. The
# inputs behind it are not preserved in the repo.
V1_FALSE_CHALLENGE_RATE = 1.0
V1_FALSE_CHALLENGE_N = 4

_Z = 1.959963984540054


def wilson_interval(k: int, n: int) -> tuple[float, float]:
    """Wilson score interval for a binomial rate, 95%.

    ``k`` is the count of events in ``n`` trials. A
    zero count still gets a nonzero upper bound: 0 of
    200 is compatible with a true rate up to about
    0.019, not with a true rate of exactly zero.
    """
    if n <= 0:
        raise ValueError("wilson_interval needs n >= 1")
    if k < 0 or k > n:
        raise ValueError("count k must lie between 0 and n")
    p = k / n
    denom = 1.0 + _Z * _Z / n
    centre = (p + _Z * _Z / (2.0 * n)) / denom
    half = (_Z / denom) * math.sqrt(p * (1.0 - p) / n + _Z * _Z / (4.0 * n * n))
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass(frozen=True)
class PolicyRow:
    """One policy on one hypothesis: counts, rates, interval.

    ``false_challenge_k`` and ``challenge_k`` are the
    raw counts behind the rates, so a reader can see
    the denominator without trusting the rate alone.
    """

    hypothesis: str
    n: int
    false_challenge_k: int
    false_challenge: float
    false_challenge_ci: tuple[float, float]
    false_warn: float
    missed_harvest: float
    mean_cost: float
    challenge_k: int
    challenge_rate: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "hypothesis": self.hypothesis,
            "n": self.n,
            "false_challenge_k": self.false_challenge_k,
            "false_challenge": self.false_challenge,
            "false_challenge_ci": list(self.false_challenge_ci),
            "false_warn": self.false_warn,
            "missed_harvest": self.missed_harvest,
            "mean_cost": self.mean_cost,
            "challenge_k": self.challenge_k,
            "challenge_rate": self.challenge_rate,
        }


@dataclass(frozen=True)
class VoiGateMeasurement:
    """One evaluation leg: agent and threshold on the same inputs."""

    kind: str
    total_calls: int
    rows: Dict[str, Dict[str, PolicyRow]]

    def to_dict(self) -> Dict[str, object]:
        return {
            "kind": self.kind,
            "total_calls": self.total_calls,
            "rows": {
                policy: {h: row.to_dict() for h, row in hyps.items()}
                for policy, hyps in self.rows.items()
            },
        }


@dataclass(frozen=True)
class VoiGateCriterion:
    """The TDD section 9.3 criterion, judged on one leg.

    ``met`` is True only when every named condition
    holds. ``notes`` carries the reading of each
    condition in words, including which comparisons
    are quotations and which are ADR-032 parameters.
    """

    met: bool
    se_false_challenge: float
    se_false_challenge_k: int
    se_n: int
    se_false_challenge_ci: tuple[float, float]
    synthetic_challenge_rate: float
    synthetic_missed_harvest: float
    threshold_synthetic_missed_harvest: float
    notes: List[str]

    def to_dict(self) -> Dict[str, object]:
        return {
            "met": self.met,
            "se_false_challenge": self.se_false_challenge,
            "se_false_challenge_k": self.se_false_challenge_k,
            "se_n": self.se_n,
            "se_false_challenge_ci": list(self.se_false_challenge_ci),
            "synthetic_challenge_rate": self.synthetic_challenge_rate,
            "synthetic_missed_harvest": self.synthetic_missed_harvest,
            "threshold_synthetic_missed_harvest": self.threshold_synthetic_missed_harvest,
            "notes": list(self.notes),
        }


def _row_from_sim_metrics(hypothesis: str, metrics) -> PolicyRow:
    n = int(metrics.n)
    fc_k = int(round(float(metrics.false_challenge) * n))
    ch_k = int(round(float(metrics.challenge_rate) * n))
    return PolicyRow(
        hypothesis=hypothesis,
        n=n,
        false_challenge_k=fc_k,
        false_challenge=float(metrics.false_challenge),
        false_challenge_ci=wilson_interval(fc_k, n),
        false_warn=float(metrics.false_warn),
        missed_harvest=float(metrics.missed_harvest),
        mean_cost=float(metrics.mean_cost),
        challenge_k=ch_k,
        challenge_rate=float(metrics.challenge_rate),
    )


def _row_from_closed_loop(hypothesis: str, row: dict) -> PolicyRow:
    n = int(row["n"])
    fc_k = int(round(float(row["false_challenge"]) * n))
    ch_k = int(round(float(row["challenge_rate"]) * n))
    # compare_closed_loop computes each rate as an exact
    # count over n, so rounding recovers the count.
    return PolicyRow(
        hypothesis=hypothesis,
        n=n,
        false_challenge_k=fc_k,
        false_challenge=float(row["false_challenge"]),
        false_challenge_ci=wilson_interval(fc_k, n),
        false_warn=float(row["false_warn"]),
        missed_harvest=float(row["missed_harvest"]),
        mean_cost=float(row["mean_cost"]),
        challenge_k=ch_k,
        challenge_rate=float(row["challenge_rate"]),
    )


def measure_scripted(
    n_per_class: int = DEFAULT_N_PER_CLASS,
    n_steps: int = DEFAULT_N_STEPS,
    seed: int = DEFAULT_SEED,
) -> VoiGateMeasurement:
    """Run the gated planner on the class-conditional simulator.

    The default suite is 200 runs per hypothesis, 1000
    calls in total, so the social-engineering leg alone
    meets the TDD suite size of at least 200 scripted
    calls. The threshold baseline runs on the same
    trajectories, so the two policies are compared on
    identical inputs.
    """
    if n_per_class < 1:
        raise ValueError("n_per_class must be at least 1")
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1")
    table = compare_policies(n_per_class=n_per_class, n_steps=n_steps, seed=seed)
    rows = {
        policy: {h: _row_from_sim_metrics(h, m) for h, m in hyps.items()}
        for policy, hyps in table.items()
    }
    total = sum(row.n for row in rows["agent"].values())
    return VoiGateMeasurement(kind="scripted", total_calls=total, rows=rows)


def measure_closed_loop(
    bona: Sequence[SpeechClip],
    spoof: Sequence[np.ndarray],
    *,
    n_per_class: int = 5,
    acoustic_scorer=None,
) -> VoiGateMeasurement:
    """Run the gated planner on pipeline scores.

    ``bona`` is bona fide speech and ``spoof`` is
    vocoded spoof audio aligned with it, as in
    ``compare_closed_loop``; an empty ``spoof`` list
    falls back to bona fide audio for the spoof legs,
    which the caller must say plainly, since those
    legs then measure nothing about synthetic voices.
    The acoustic scorer, when supplied, is the
    caller's trained scorer; without one the pipeline
    default scores the audio. The result describes
    the whole stack on these clips, not the gate in
    isolation, and the suite is small by construction:
    intervals, not point estimates, carry the claim.
    """
    if not bona:
        raise ValueError("closed-loop measurement needs bona fide clips")
    if n_per_class < 1:
        raise ValueError("n_per_class must be at least 1")
    table = compare_closed_loop(
        bona, spoof, n_per_class=n_per_class, acoustic_scorer=acoustic_scorer
    )
    rows = {
        policy: {h: _row_from_closed_loop(h, row) for h, row in hyps.items()}
        for policy, hyps in table.items()
    }
    total = sum(row.n for row in rows["agent"].values())
    return VoiGateMeasurement(kind="closed_loop", total_calls=total, rows=rows)


def judge_criterion(measurement: VoiGateMeasurement) -> VoiGateCriterion:
    """Judge the TDD section 9.3 criterion on one leg.

    The criterion is met only when the agent's
    social-engineering false-challenge rate is at most
    0.05, the synthetic challenge rate stays above
    zero, and the synthetic missed-harvest rate is no
    worse than the threshold baseline's on the same
    runs. The suite-size condition is reported by the
    caller: a leg with fewer than 200 scripted calls
    cannot meet the TDD criterion, and this function
    says so in its notes rather than passing it.
    """
    agent = measurement.rows["agent"]
    threshold = measurement.rows["threshold"]
    se = agent["social_engineering"]
    synth = agent["synthetic_full"]
    thr_synth = threshold["synthetic_full"]
    notes = [
        "TDD section 9.3, quoted: SE false-challenge at most 0.05, "
        "suite of at least 200 scripted calls.",
        "ADR-032 parameter: no loss of challenge use on synthetic "
        "scenarios means synthetic challenge rate above zero and "
        "synthetic missed harvest no worse than the threshold "
        "baseline on the same runs.",
        "V1 baseline quoted from TDD section 9.3: false-challenge "
        f"1.0 on n = {V1_FALSE_CHALLENGE_N}. Its inputs and code are "
        "not preserved in the repo, so no same-input v1 re-run is "
        "claimed; the threshold baseline is the same-input comparator.",
    ]
    if measurement.kind == "scripted" and measurement.total_calls < MIN_SCRIPTED_CALLS:
        notes.append(
            f"Suite size {measurement.total_calls} is below the TDD "
            f"minimum of {MIN_SCRIPTED_CALLS} scripted calls, so the "
            "criterion cannot be met on this leg."
        )
    met = (
        se.false_challenge <= SE_FALSE_CHALLENGE_MAX
        and synth.challenge_rate > 0.0
        and synth.missed_harvest <= thr_synth.missed_harvest
        and not (measurement.kind == "scripted" and measurement.total_calls < MIN_SCRIPTED_CALLS)
    )
    return VoiGateCriterion(
        met=bool(met),
        se_false_challenge=se.false_challenge,
        se_false_challenge_k=se.false_challenge_k,
        se_n=se.n,
        se_false_challenge_ci=se.false_challenge_ci,
        synthetic_challenge_rate=synth.challenge_rate,
        synthetic_missed_harvest=synth.missed_harvest,
        threshold_synthetic_missed_harvest=thr_synth.missed_harvest,
        notes=notes,
    )
