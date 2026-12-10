"""VOI challenge gate tests (TDD section 9.3, ADR-031).

Beliefs with known masses, no audio, no LLM. The call-start priors
must reproduce TDD Table 15 row 1 exactly; the other rows are
checked on the gate verdict and the machine mass TDD states, with
the full belief spelled out in each test, since the table states
only the dominant mass for rows 2 to 4.
"""

import pytest

from shieldcall.agent import Action, Belief, Hypothesis
from shieldcall.agent.planner import (
    COST,
    LAMBDA_COST,
    challenge_information_gain,
    machine_mass,
    select_action,
)


def _belief(benign, social, synthetic, handoff, unknown):
    return Belief(
        p={
            Hypothesis.BENIGN: benign,
            Hypothesis.SOCIAL_ENGINEERING: social,
            Hypothesis.SYNTHETIC_FULL: synthetic,
            Hypothesis.HANDOFF: handoff,
            Hypothesis.UNKNOWN_FAMILY: unknown,
        }
    )


# TDD Table 15 row 1: the call-start priors.
PRIORS = _belief(0.80, 0.08, 0.05, 0.04, 0.03)
# Split human versus synthetic, m = 0.50.
SPLIT = _belief(0.25, 0.25, 0.25, 0.125, 0.125)
# Social-engineering dominated, m = 0.08.
SOCIAL_ENGINEERING = _belief(0.10, 0.82, 0.03, 0.02, 0.03)
# Synthetic dominated, m = 0.90.
SYNTHETIC_DOMINATED = _belief(0.05, 0.05, 0.80, 0.05, 0.05)


def test_priors_reproduce_tdd_table_15_row_1():
    gate = challenge_information_gain(PRIORS)
    assert gate.machine_mass == pytest.approx(0.12, abs=1e-9)
    assert gate.information_gain_bits == pytest.approx(0.145, abs=1e-3)
    assert gate.machine_mass_on_fail == pytest.approx(0.57, abs=5e-3)
    assert gate.machine_mass_on_pass == pytest.approx(0.05, abs=5e-3)
    assert gate.passes is False


def test_split_belief_passes_gate():
    gate = challenge_information_gain(SPLIT)
    assert gate.machine_mass == pytest.approx(0.50, abs=1e-9)
    assert gate.information_gain_bits > 0.25
    assert gate.passes is True


def test_social_engineering_dominated_belief_fails_gate():
    gate = challenge_information_gain(SOCIAL_ENGINEERING)
    assert gate.machine_mass == pytest.approx(0.08, abs=1e-9)
    assert gate.information_gain_bits < 0.25
    assert gate.passes is False


def test_synthetic_dominated_belief_fails_on_gain_despite_mass():
    gate = challenge_information_gain(SYNTHETIC_DOMINATED)
    assert gate.machine_mass == pytest.approx(0.90, abs=1e-9)
    assert gate.information_gain_bits < 0.25
    assert gate.passes is False


def test_degenerate_beliefs_return_zero_gain_without_error():
    all_benign = _belief(1.0, 0.0, 0.0, 0.0, 0.0)
    gate = challenge_information_gain(all_benign)
    assert gate.machine_mass == pytest.approx(0.0, abs=1e-9)
    assert gate.information_gain_bits == pytest.approx(0.0, abs=1e-9)
    assert gate.machine_mass_on_fail == pytest.approx(0.0, abs=1e-9)
    assert gate.machine_mass_on_pass == pytest.approx(0.0, abs=1e-9)
    assert gate.passes is False

    all_synthetic = _belief(0.0, 0.0, 1.0, 0.0, 0.0)
    gate = challenge_information_gain(all_synthetic)
    assert gate.machine_mass == pytest.approx(1.0, abs=1e-9)
    assert gate.information_gain_bits == pytest.approx(0.0, abs=1e-9)
    assert gate.passes is False


def test_threshold_and_mass_floor_kwargs_move_the_verdict():
    gate = challenge_information_gain(SPLIT, ig_threshold=0.28)
    assert gate.passes is False
    gate = challenge_information_gain(SPLIT, machine_mass_min=0.51)
    assert gate.passes is False
    gate = challenge_information_gain(SPLIT, ig_threshold=0.25, machine_mass_min=0.25)
    assert gate.passes is True


def test_machine_mass_counts_only_machine_voice_hypotheses():
    assert machine_mass(PRIORS) == pytest.approx(0.12, abs=1e-9)
    assert machine_mass(SPLIT) == pytest.approx(0.50, abs=1e-9)


def test_gate_does_not_mutate_the_belief_and_is_deterministic():
    before = dict(PRIORS.p)
    first = challenge_information_gain(PRIORS)
    second = challenge_information_gain(PRIORS)
    assert first == second
    assert PRIORS.p == before


def test_select_action_excludes_challenge_on_failing_gate_with_budget():
    plan = select_action(PRIORS, challenges_used=0, max_challenges=1)
    assert plan.action != Action.CHALLENGE
    assert plan.challenge_gated is True
    assert plan.voi_information_gain == pytest.approx(0.145, abs=1e-3)
    assert plan.voi_machine_mass == pytest.approx(0.12, abs=1e-9)
    ranked = dict(plan.ranked)
    assert ranked[Action.CHALLENGE] < ranked[Action.MONITOR]


def test_select_action_keeps_challenge_eligible_on_passing_gate():
    plan = select_action(SPLIT, challenges_used=0, max_challenges=1)
    assert plan.challenge_gated is False
    gate = challenge_information_gain(SPLIT)
    ranked = dict(plan.ranked)
    # The challenge competes on IG_Y minus its cost, not on the
    # hard exclusion: its utility is the gate gain less the
    # cost term, with no delay penalty (it is not a passive action).
    assert ranked[Action.CHALLENGE] == pytest.approx(
        gate.information_gain_bits - LAMBDA_COST * COST[Action.CHALLENGE], abs=1e-9
    )
    assert plan.voi_information_gain == pytest.approx(
        gate.information_gain_bits, abs=1e-9
    )


def test_select_action_budget_still_excludes_on_passing_gate():
    plan = select_action(SPLIT, challenges_used=1, max_challenges=1)
    assert plan.action != Action.CHALLENGE
    # The gate passed; the budget, not the gate, excluded it.
    assert plan.challenge_gated is False
    ranked = dict(plan.ranked)
    assert ranked[Action.CHALLENGE] < ranked[Action.MONITOR]


def test_select_action_social_engineering_never_challenges():
    plan = select_action(
        SOCIAL_ENGINEERING, challenges_used=0, max_challenges=1
    )
    assert plan.action in (Action.WARN, Action.ESCALATE)
    assert plan.challenge_gated is True
