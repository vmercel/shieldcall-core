# ADR-031: Value-of-information challenge gate (TDD section 9.3)

## Status

Accepted (2026-12-10). Implements TDD section 9.3: the
liveness challenge is offered only when it can answer
the one binary question it can answer, judged by the
expected information gain about that question and by
the machine-voice mass. It changes the planner only:
CSCF stays the production fusion, the belief update
is untouched, the one-challenge budget is untouched,
and no fitted value, no splice-set AUC, and no live
BOCPD feed ships in this slice, because none exists
yet.

## Context

The v1 failure is recorded in TDD section 9.3 itself:
in scripted simulation the planner spent its single
challenge on social-engineering calls, a
false-challenge rate of 1.0 on n = 4. The cause is
structural, and TDD states it plainly: a liveness
challenge can only separate a human voice from a
synthetic one, so on a human-scammer call it can
only mislead, and its value was computed from total
threat mass, which cannot see that.

The planner as built has the same structure. Its
challenge value is the expected drop in entropy over
all five hypotheses, and its only challenge
exclusions are the one-challenge budget and a
benign-mode guard. A belief dominated by social
engineering can therefore still rank the challenge
first on full-entropy gain, and a belief already
confidently synthetic can spend the challenge where
it adds almost nothing and delays the warning. The
fix TDD specifies is to evaluate the challenge on
the binary question alone. Let Y = 1 if the voice is
machine-produced, with m the belief mass on the
machine-voice hypotheses, and fail probabilities
phi_H from the design priors. The expected
information gain about Y is

  IG_Y(b) = H2(m) - P(fail) H2(m+) - P(pass) H2(m-),

where m+ and m- are the machine masses after a fail
and a pass, H2 is binary entropy, and P(fail) is the
belief-weighted fail probability. The challenge is
offered only if IG_Y(b) >= theta_IG = 0.25 bits and
m >= 0.25; otherwise the planner chooses among the
remaining actions as before. TDD Table 15 works the
gate through four belief states, including the call
start priors (m 0.12, IG_Y 0.145 bits, no challenge)
and the split human-versus-synthetic state (m 0.50,
IG_Y 0.392 bits, challenge).

Three facts shape this slice, and all three are
recorded rather than assumed away.

First, the fail probabilities are design priors, not
measurements. They are already in the planner as
P_CHALLENGE_FAIL (benign 0.06, social engineering
0.10, synthetic 0.82, handoff 0.55, unknown 0.40),
matching the TDD Figure 17 values, and this slice
reuses them unchanged. No challenge outcome has
been observed in the repo, so no phi is fitted here,
and a gate built on them inherits their status: a
stated prior, not evidence.

Second, the belief the gate reads still carries the
v1 handoff evidence. TDD section 9.1 says that in v2
h is the BOCPD change probability, but the BOCPD
posterior is unmeasured and unwired by the ADR-030
gate, so belief.py still raises handoff evidence to
at least 0.55 on a low SAPC p-value. This slice does
not change that: the gate consumes belief masses
only, and the h semantics change only when the
BOCPD feed lands under its own gate. Conflating the
two would let an unmeasured posterior move the
challenge decision through the back door.

Third, passing the gate does not force a challenge.
TDD says the challenge is "offered only if" the gate
holds, and otherwise the planner chooses as before.
The gate is an eligibility condition on one action,
not a policy: a passing belief still competes on
utility against warning and escalation, and a
confidently synthetic belief that passes on mass
alone still fails on gain and warns directly.

## Decision

1. **The binary question is machine versus human
   voice.** `MACHINE_VOICE` is synthetic full,
   handoff, and unknown family, the three hypotheses
   whose voice is machine-produced or unidentified
   in the TDD sense. Social engineering and benign
   are the human-voice hypotheses. `machine_mass`
   is their summed belief mass. The set is stated
   here, not derived: unknown family counts as
   machine-voice mass because its voice is far from
   both acoustic manifolds and a challenge is the
   probe that can place it, which is the reading
   TDD's m definition gives.

2. **The gate is equation 26, exactly.** `challenge_
   information_gain` returns a frozen
   `ChallengeGate` carrying the machine mass, the
   fail probability, the machine masses after a
   fail and a pass, the information gain in bits,
   and whether the gate passes. The posterior
   masses are the belief-weighted conditional
   masses: the machine mass that fails, over the
   fail probability, and the machine mass that
   passes, over the pass probability. Binary
   entropy is in bits, with H2(0) = H2(1) = 0. The
   belief dict is normalised before computing, so
   a belief whose entries do not quite sum to one
   still yields a probability; belief.update
   already normalises, so real beliefs are
   unchanged by this. When the fail probability is
   0 or 1 the outcome is certain, the gain is 0,
   and both posterior masses are the prior mass:
   no division by zero, no invented update.

3. **Both thresholds are TDD quotations, and both
   are required.** `VOI_IG_THRESHOLD_BITS` is 0.25
   and `VOI_MACHINE_MASS_MIN` is 0.25, the
   theta_IG and m values of TDD section 9.3. The
   gate passes only when the gain reaches the
   threshold and the mass reaches the minimum.
   Either condition alone is not enough: high mass
   with low gain is a confident belief that a
   challenge cannot move, and high gain at tiny
   mass is a question about a voice the belief
   barely entertains. Both thresholds are
   overridable as keyword arguments to
   `select_action` and to the gate function, with
   the TDD values as defaults, so the boundary
   can be tested without editing the module.

4. **A failing gate excludes the challenge, and
   nothing else changes.** In `select_action` the
   gate is evaluated once per decision. When it
   fails, the challenge candidate takes the same
   hard exclusion (-10) the budget exhaustion
   already uses, and the remaining actions compete
   exactly as before, on the same utilities, costs,
   and bonuses. When it passes, the challenge
   candidate's information gain is IG_Y, replacing
   the full-entropy figure, and it competes on the
   same utility formula. The one-challenge budget
   and the benign-mode guard still apply on top of
   the gate, in either order: a passing gate with
   the budget spent still cannot challenge, and a
   failing gate with budget to spare still cannot
   challenge. Passing the gate never selects the
   challenge by itself.

5. **The full-entropy challenge figure is removed
   from selection.** `expected_challenge_ig`, the
   expected drop in five-hypothesis entropy, is
   deleted. It was the quantity whose structure
   produced the v1 failure, and keeping it beside
   the gate would leave two challenge values in
   the module with no rule for which one decides.
   Nothing outside the planner imported it. The
   planner's other uses of entropy (the belief
   entropy in the utility computation) are
   untouched.

6. **The gate is reported on the plan.** `Plan`
   gains `voi_information_gain`,
   `voi_machine_mass`, and `challenge_gated`, all
   defaulted, so existing constructions keep
   working. The rationale string carries IG_Y and
   m beside the mode, threat, and entropy it
   already carried, so the audit trace shows why
   a challenge was or was not available on every
   decision. `DefenseAgent` needs no change: it
   calls `select_action`, and a gated challenge is
   never selected, so the budget is never spent on
   one and the nonce protocol is never reached.

7. **No belief, challenge-design, or decision-path
   change.** The belief update, the likelihoods,
   and the SAPC-based handoff evidence are
   untouched. The challenge tool, the nonce
   protocol, the user-mediated design of TDD
   section 9.4, and the one-per-call budget are
   untouched. A skipped challenge still leaves the
   belief unchanged; that semantics belongs to the
   tool layer, not the gate. CSCF, the pipeline,
   the shadow observer, and the cascade are
   untouched: the gate lives in the agent's
   planner, which only ever saw sufficient
   statistics.

8. **No new dependency, no fitted value, no live
   path.** The gate uses the standard library only
   and is deterministic for a fixed belief: no
   random draws, no sampling, no seed. No phi, no
   threshold, and no belief is fitted or adopted,
   because no challenge outcome has been observed.
   No false-challenge rate is claimed in this
   slice: the TDD v1 figure (1.0, n = 4) stands
   until a new evaluation run measures the gated
   planner, which is a follow-up, not a claim made
   here.

9. **Follow-ups, in order.** (a) Measuring the
   false-challenge rate of the gated planner on
   the scripted and closed-loop evaluations, to be
   compared with the v1 figure on the same inputs.
   (b) The belief update consuming the BOCPD
   posterior h as TDD section 9.1 specifies, once
   the ADR-030 splice gate holds. (c) Revisiting
   the phi design priors against observed
   challenge outcomes, when any exist. Nothing in
   this slice pre-empts any of these, and none of
   them is claimed done.

## Alternatives considered

**Keep the full-entropy gain and add a hard ban on
challenging social-engineering-dominated beliefs.**
Rejected: it patches one symptom of the structural
cause and leaves the confidently-synthetic case
spending the challenge for no gain. The gate
handles both cases from one quantity, as TDD
specifies.

**Gate on machine mass alone.** Rejected: a
confidently synthetic belief has high mass and
almost nothing to learn from a challenge, and TDD
Table 15 shows it warning directly. Mass alone
would spend the challenge exactly where it delays
the warning.

**Gate on information gain alone.** Rejected: gain
can be high at tiny machine mass, where the
question is about a hypothesis the belief barely
entertains. The mass floor keeps the challenge for
beliefs where the machine voice is a live
possibility.

**Force the challenge whenever the gate passes.**
Rejected: TDD offers the challenge only if the gate
holds; it does not make it mandatory. Utility
competition with warn and escalate is the existing
policy, and the gate is an eligibility condition,
not a replacement for it.

**Fit phi from the v1 scripted runs.** Rejected:
n = 4 scripted outcomes cannot fit five fail
probabilities, and the v1 runs used the old
full-entropy policy, so their challenge outcomes
are not samples from the gated policy. The design
priors stand until real outcomes exist.

## Consequences

The challenge can now be spent only where the
belief is split between a human and a synthetic
voice in the TDD sense: enough machine mass for
the question to matter, and enough expected gain
for the answer to move the belief. Social-
engineering-dominated beliefs warn or escalate
instead, and confidently synthetic beliefs warn
directly. What cannot yet be claimed: any measured
false-challenge rate for the gated planner, any
fitted fail probability, or any effect on a live
call. The gate is a mechanism over heuristic
beliefs and design priors, and it says so in the
module.

## Verification

Tests in `tests/test_voi_gate.py` use beliefs with
known masses, following the `test_agent.py`
pattern. They cover: the call-start priors
reproducing TDD Table 15 row 1 exactly (m 0.12,
IG_Y 0.145 bits, m+ 0.57, m- 0.05, gate fails); a
split belief (m 0.50) passing the gate; a
social-engineering-dominated belief (m 0.08)
failing it; a synthetic-dominated belief (m 0.90)
failing it on gain despite the mass; degenerate
all-benign and all-synthetic beliefs returning
gain 0 with no division error; the threshold and
mass-floor keyword arguments moving the verdict
on the same belief; `select_action` excluding the
challenge on a failing gate while the budget is
available, keeping it eligible (with IG_Y as its
gain) on a passing gate, and still excluding it
on a passing gate when the budget is spent; the
gate not mutating the belief; and determinism for
a fixed belief. The full core suite must stay
green. No licensed ASVspoof data is touched, no
model is downloaded, and no live call is scored.
