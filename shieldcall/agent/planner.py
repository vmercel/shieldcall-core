"""Information-gain planner with an interruption budget.

For each candidate action we predict a tiny observation model, take the
expected posterior entropy, and score

    IG − λ_cost * cost − λ_delay * threat_mass * 1[action is passive]

Likelihoods here are also heuristic. The claim is: the *policy shape*
is active testing, not that the λ values are optimal.

The liveness challenge is gated by the value-of-information gate of
TDD section 9.3 (ADR-031): it is offered only when the expected
information gain about the one binary question it can answer --
machine voice versus human voice -- reaches 0.25 bits and the
machine-voice mass reaches 0.25. The full-entropy challenge figure
that produced the v1 false-challenge failure plays no part in
selection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from .belief import Belief
from .hypotheses import ALL, Action, Hypothesis


# P(challenge_fail | hypothesis) — human-like voices usually pass a nonce;
# vocoded voices should fail our acoustic-gated verifier.
P_CHALLENGE_FAIL = {
    Hypothesis.BENIGN: 0.06,
    Hypothesis.SOCIAL_ENGINEERING: 0.10,
    Hypothesis.SYNTHETIC_FULL: 0.82,
    Hypothesis.HANDOFF: 0.55,
    Hypothesis.UNKNOWN_FAMILY: 0.40,
}

COST = {
    Action.MONITOR: 0.00,
    Action.ABSTAIN: 0.08,
    Action.ADAPT: 0.10,
    Action.WARN: 0.22,
    Action.CHALLENGE: 0.40,
    Action.ESCALATE: 0.55,
}

LAMBDA_COST = 0.45
LAMBDA_DELAY = 0.70

# TDD section 9.3 (ADR-031): the VOI challenge gate. The challenge is
# offered only if the expected information gain about the binary
# machine-voice question reaches VOI_IG_THRESHOLD_BITS and the
# machine-voice mass reaches VOI_MACHINE_MASS_MIN. Both values are
# TDD quotations, not fitted here: no challenge outcome has been
# observed in the repo.
VOI_IG_THRESHOLD_BITS = 0.25
VOI_MACHINE_MASS_MIN = 0.25

# Hypotheses whose voice is machine-produced or unidentified, in the
# TDD section 9.3 sense of Y = 1. Social engineering and benign are
# the human-voice hypotheses: a liveness challenge cannot separate
# them from each other, and on a human scammer it can only mislead.
MACHINE_VOICE = (
    Hypothesis.SYNTHETIC_FULL,
    Hypothesis.HANDOFF,
    Hypothesis.UNKNOWN_FAMILY,
)
THREAT = (
    Hypothesis.SOCIAL_ENGINEERING,
    Hypothesis.SYNTHETIC_FULL,
    Hypothesis.HANDOFF,
)


@dataclass(frozen=True)
class Plan:
    action: Action
    utility: float
    info_gain: float
    cost: float
    rationale: str
    ranked: List[Tuple[Action, float]]
    voi_information_gain: float = 0.0
    voi_machine_mass: float = 0.0
    challenge_gated: bool = False


@dataclass(frozen=True)
class ChallengeGate:
    """The TDD section 9.3 VOI gate for one belief state (ADR-031).

    ``machine_mass`` is m, the belief mass on the machine-voice
    hypotheses. ``machine_mass_on_fail`` / ``machine_mass_on_pass``
    are m+ / m- of TDD equation 26: the machine mass after a failed
    and a passed challenge. ``passes`` is True only when the
    information gain reaches the threshold and the machine mass
    reaches the floor. The gate is a reported quantity, not a
    decision: passing it makes the challenge eligible, never
    selected.
    """

    machine_mass: float
    p_fail: float
    machine_mass_on_fail: float
    machine_mass_on_pass: float
    information_gain_bits: float
    passes: bool


def _binary_entropy(p: float) -> float:
    """Binary entropy in bits, with H2(0) = H2(1) = 0."""
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p))


def machine_mass(belief: Belief) -> float:
    """Belief mass on the machine-voice hypotheses (TDD section 9.3)."""
    total = float(sum(belief.p[h] for h in ALL))
    if total <= 0.0:
        raise ValueError("belief masses must sum to a positive total")
    return float(sum(belief.p[h] for h in MACHINE_VOICE) / total)


def challenge_information_gain(
    belief: Belief,
    *,
    ig_threshold: float = VOI_IG_THRESHOLD_BITS,
    machine_mass_min: float = VOI_MACHINE_MASS_MIN,
) -> ChallengeGate:
    """Expected information gain about the machine-voice question.

    TDD equation 26: IG_Y(b) = H2(m) - P(fail) H2(m+) -
    P(pass) H2(m-), with fail probabilities from the design
    priors in P_CHALLENGE_FAIL. When the outcome is certain
    (P(fail) 0 or 1) the gain is 0 and both posterior masses
    are the prior mass: the challenge cannot move a belief
    it cannot surprise. Deterministic for a fixed belief;
    the belief is never mutated.
    """
    total = float(sum(belief.p[h] for h in ALL))
    if total <= 0.0:
        raise ValueError("belief masses must sum to a positive total")
    weights = {h: float(belief.p[h]) / total for h in ALL}
    m = float(sum(weights[h] for h in MACHINE_VOICE))
    p_fail = float(sum(weights[h] * P_CHALLENGE_FAIL[h] for h in ALL))
    p_fail = min(max(p_fail, 0.0), 1.0)
    if p_fail <= 0.0 or p_fail >= 1.0:
        gain = 0.0
        mass_on_fail = m
        mass_on_pass = m
    else:
        mass_on_fail = float(
            sum(weights[h] * P_CHALLENGE_FAIL[h] for h in MACHINE_VOICE) / p_fail
        )
        mass_on_pass = float(
            sum(weights[h] * (1.0 - P_CHALLENGE_FAIL[h]) for h in MACHINE_VOICE)
            / (1.0 - p_fail)
        )
        gain = float(
            _binary_entropy(m)
            - p_fail * _binary_entropy(mass_on_fail)
            - (1.0 - p_fail) * _binary_entropy(mass_on_pass)
        )
    return ChallengeGate(
        machine_mass=float(min(max(m, 0.0), 1.0)),
        p_fail=float(p_fail),
        machine_mass_on_fail=float(min(max(mass_on_fail, 0.0), 1.0)),
        machine_mass_on_pass=float(min(max(mass_on_pass, 0.0), 1.0)),
        information_gain_bits=float(max(gain, 0.0)),
        passes=bool(gain >= float(ig_threshold) and m >= float(machine_mass_min)),
    )


def select_action(
    belief: Belief,
    *,
    challenges_used: int = 0,
    max_challenges: int = 1,
    abstain_band: bool = False,
    voi_ig_threshold: float = VOI_IG_THRESHOLD_BITS,
    voi_machine_mass_min: float = VOI_MACHINE_MASS_MIN,
) -> Plan:
    threat = belief.mass(*THREAT)
    h0 = belief.entropy()
    ranked: List[Tuple[Action, float]] = []
    # ADR-031: the VOI gate is evaluated once per decision. A failing
    # gate excludes the challenge outright; a passing gate makes it
    # eligible with IG_Y as its gain, competing on utility as before.
    gate = challenge_information_gain(
        belief,
        ig_threshold=voi_ig_threshold,
        machine_mass_min=voi_machine_mass_min,
    )

    def util(action: Action, ig: float) -> float:
        delay = LAMBDA_DELAY * threat if action in (Action.MONITOR, Action.ABSTAIN) else 0.0
        # Once threat is sharp, escalate beats more probing.
        if action == Action.ESCALATE:
            ig = ig + 0.35 * threat
        if action == Action.WARN:
            ig = ig + 0.20 * threat
        if action == Action.ADAPT:
            ig = ig + 0.25 * belief.p[Hypothesis.UNKNOWN_FAMILY]
        return ig - LAMBDA_COST * COST[action] - delay

    candidates = {
        Action.MONITOR: 0.0,
        Action.ABSTAIN: 0.05 if abstain_band or h0 > 1.8 else 0.0,
        Action.WARN: 0.12 * threat,
        Action.ESCALATE: 0.08 * threat,
        Action.ADAPT: (
            0.10 * belief.p[Hypothesis.UNKNOWN_FAMILY]
            if belief.p[Hypothesis.UNKNOWN_FAMILY] >= 0.25
            else -1.0
        ),
        Action.CHALLENGE: gate.information_gain_bits
        if gate.passes and challenges_used < max_challenges
        else -1.0,
    }
    # Hard constraints
    if not gate.passes:
        candidates[Action.CHALLENGE] = -10.0
    if challenges_used >= max_challenges:
        candidates[Action.CHALLENGE] = -10.0
    if belief.mode() == Hypothesis.BENIGN and threat < 0.30:
        candidates[Action.CHALLENGE] = -10.0
        candidates[Action.ESCALATE] -= 0.4
        candidates[Action.WARN] -= 0.25

    for a, ig in candidates.items():
        ranked.append((a, util(a, ig)))
    ranked.sort(key=lambda t: t[1], reverse=True)
    best, u = ranked[0]
    ig_best = candidates[best]
    rationale = (
        f"mode={belief.mode().value} p={belief.p[belief.mode()]:.2f} "
        f"threat={threat:.2f} H={h0:.2f} IGY={gate.information_gain_bits:.3f} "
        f"m={gate.machine_mass:.2f} → {best.value} "
        f"(U={u:.3f} IG={ig_best:.3f} cost={COST[best]:.2f})"
    )
    return Plan(
        action=best,
        utility=u,
        info_gain=ig_best,
        cost=COST[best],
        rationale=rationale,
        ranked=ranked,
        voi_information_gain=gate.information_gain_bits,
        voi_machine_mass=gate.machine_mass,
        challenge_gated=not gate.passes,
    )
