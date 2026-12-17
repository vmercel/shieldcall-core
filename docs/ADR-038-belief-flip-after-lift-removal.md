# ADR-038: Does the one-step belief flip survive the corrected percept?

## Status

Accepted (2026-12-17). Follows ADR-033, which located
the closed-loop false challenges in a single high
synth percept flipping the belief past the VOI gate
in one step; ADR-034 and ADR-035, which traced that
percept to the residual cue's double entry and set
the fix order; and ADR-037, which adopted residual
lift weight 0 as the production default and named
this question as next: if the one-step belief flip
survives the corrected percept, ADR-035's order makes
it the next candidate on its own evidence.

## Context

ADR-033 measured the closed loop with the historical
lift in place: the gated planner challenged 5 of 5
benign and 5 of 5 social-engineering calls, the
challenge fired on the first speech percept in 17 of
the 19 challenged runs, and the median maximum synth
was 0.90 on bona fide-kind runs and 0.90 on
spoof-kind runs. ADR-037 then removed the lift from
the production default, on the ADR-035 acceptance
test as met on the larger corpus (ADR-036). What
ADR-037 did not measure is the closed loop itself
after the change. The ablation numbers are per fuse
row; the challenge decision is per call, through the
belief update and the gate, and a lower percept does
not by itself say whether the flip still happens,
happens later, or stops.

Comparing a fresh run against the ADR-033 numbers
alone would rest on two runs on different days. The
stronger check is paired: the same clips, the same
scripts, the same scorer, run twice in one process,
once at the historical lift weight 0.65 and once at
the adopted weight 0. Any difference between the two
arms is then the lift and nothing else, and the
historical arm must reproduce the ADR-033 shape
before the adopted arm is read against it.

## Decision

1. **Thread the lift weight through the closed-loop
   path.** `run_pipeline_agent` and
   `compare_closed_loop` in
   `shieldcall/eval/agent_closed_loop.py`, and
   `diagnose_closed_loop` in
   `shieldcall/eval/closed_loop_diagnosis.py`, gain a
   `residual_lift_weight` argument. `None`, the
   default, means the production default from
   `PipelineConfig` (0.0 since ADR-037), so every
   existing caller keeps measuring production. An
   explicit value is forwarded to `PipelineConfig`
   and validated by `FusionEngine` as before.

2. **Add a paired comparison.**
   `compare_lift_weights` runs the diagnosis at the
   historical weight (`HISTORICAL_LIFT_WEIGHT`, 0.65,
   imported from the ADR-035 ablation so the constant
   has one home) and at the adopted weight 0.0, on
   identical inputs, and reports per arm: the full
   `DiagnosisSummary`, the count of runs challenged
   on their first speech step, the count challenged
   within their first two speech steps, the median
   speech steps to challenge, and the median synth at
   the first speech step. A speech step is a step
   with synth above 0; leading silence steps score
   0.0, so counting from step 0 would bury the flip
   under the clip's leading silence. Those counts are
   this slice's operational form of the ADR-033
   one-step flip: a challenge decided on the first
   speech percept, or the second.
   Per hypothesis it reports the challenged count in
   each arm and the delta. It judges no criterion and
   moves no default; it is a measurement, and the
   belief-flip decision, if the numbers call for one,
   is a separate ADR on this evidence.

3. **Expose it in the diagnosis script.**
   `scripts/diagnose_closed_loop.py --compare-lift`
   adds the paired comparison to the report. Without
   the flag the script behaves exactly as ADR-033
   left it, which now means it traces the adopted
   production percept.

4. **Run it on the ADR-033 protocol** (8 train / 8
   test speakers, 2 utterances, LPC vocoder, clean
   and narrowband profiles, seed 0, 5 runs per
   hypothesis) and record the numbers here, including
   whether the historical arm reproduces ADR-033.

## Alternatives considered

**Just re-run the ADR-033 script after adoption and
compare across days.** Rejected as the only evidence.
It is still run, since the script now traces
production, but the paired arms in one process remove
every difference except the weight, and the
historical arm doubles as a regression check that
the ADR-033 finding still reproduces when the lift
is put back.

**Damping the belief update in the same slice.**
Rejected. ADR-035 deferred the belief flip until the
percept was corrected precisely so it would be judged
on its own evidence. Changing the update before
measuring whether the flip survives would repeat the
masking ADR-035 warned against.

**A larger closed-loop suite in this slice.**
Rejected for now. The ADR-033 protocol is the
comparison point, and changing the suite and the
percept in one step would blur which change moved
the numbers. The suite stays small and toy-scored,
and every rate below carries its count.

## Consequences

No live decision path changes in this slice: the
production default stays weight 0, CSCF stays the
production fusion, and no gate, likelihood, or belief
parameter moves. What this slice produces is the
evidence for the next decision. If challenges still
fire on the first percept at weight 0, the one-step
belief flip is a live driver on its own and ADR-035's
order makes it the next candidate. If they stop or
move later, the flip was downstream of the amplified
percept and the belief update needs no change on this
evidence. Either way the spoof side remains LPC, not
real spoof audio, and no rate here is a claim about
real calls.

## Verification

Tests cover: the default diagnosis matching an
explicit weight 0.0 run on the same synthetic clips;
the historical arm's per-run maximum synth never
below the adopted arm's on paired runs (the lift is
a max against the blend, so it can only raise the
percept); the comparison reporting both arms, the
first-step and two-step challenge counts, and the
per-hypothesis deltas; and an out-of-range weight
refused through the threaded path. The full core
suite must stay green. No licensed ASVspoof data is
touched, no model is downloaded, and no live call is
scored.

Measured with `scripts/diagnose_closed_loop.py
--compare-lift` on the ADR-033 protocol (8 train / 8
test speakers, 2 utterances, LPC vocoder, clean and
narrowband profiles, seed 0, 5 runs per hypothesis,
20 runs per arm). The historical arm reproduces
ADR-033: 19 of 20 runs challenged (benign 5 of 5,
social engineering 5 of 5, synthetic 5 of 5, handoff
4 of 5), 17 of the 19 challenged runs decided on the
first speech step and all 19 within two, median
speech steps to challenge 1, median first-speech
synth 0.683, median maximum synth 0.896 on bona
fide-kind runs and 0.901 on spoof-kind runs.

The adopted arm, on identical inputs, challenges the
same 19 of 20 runs, with the same count in every
hypothesis (delta 0 throughout; benign and social
engineering still 5 of 5). What changed is the
timing and the percept level. Only 2 of the 19
challenged runs are decided on the first speech
step, 16 within two speech steps, and the median
speech steps to challenge is 2. Median first-speech
synth falls 0.683 to 0.523, median maximum synth
falls 0.896 to 0.704 on bona fide-kind runs and
0.901 to 0.716 on spoof-kind runs, and the benign
median synth at challenge falls 0.678 to 0.629 with
median machine mass 0.393 to 0.340.

So the one-step flip does not survive the corrected
percept in its ADR-033 form: the challenge that used
to fire on the first speech percept now typically
fires on the second. The false challenges themselves
do survive. The corrected percept is lower but still
sits above 0.5 on bona fide speech from the first
speech step (median 0.523) and rises from there, so
one more belief update crosses the same gate. On
this evidence, damping the belief update alone would
delay the challenge further without addressing why
bona fide percepts stay in synthetic territory for
the whole clip; the remaining driver is upstream, in
the frame score the residual cue still dominates
(ADR-034: residual cue mean 0.708 on bona fide
against a prototype cue mean of 0.376). That retune
still needs labelled real spoof audio. Any belief
likelihood or gate change from here needs its own
ADR with a pre-registered acceptance test on this
paired harness, judged on challenged counts, not on
challenge timing alone.

Full core suite: 1017 passed, 3 skipped (was 1013
passed, 3 skipped; 4 new tests). ShieldCallAI
untouched this session.
