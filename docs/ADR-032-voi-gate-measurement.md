# ADR-032: Measuring the false-challenge rate of the gated planner

## Status

Accepted (2026-12-11). Implements ADR-031 follow-up
(a): measuring the false-challenge rate of the gated
planner on the scripted and closed-loop evaluations,
against the TDD v1 figure. It measures only: the
planner, the belief update, the pipeline, and the
shadow observer are untouched, CSCF stays the
production fusion, and no measured rate is adopted
as a default anywhere.

## Context

TDD section 9.3 records the v1 failure in one line:
in scripted simulation the planner spent its single
challenge on social-engineering calls, a
false-challenge rate of 1.0 on n = 4. ADR-031 built
the value-of-information gate meant to fix it and
claimed no measured rate for the gated planner. This
slice supplies the measurement procedure and the
first measured rates, on the two evaluations the
repo already has.

The two evaluations are different instruments, and
treating them as one measurement would hide what
each one can and cannot say. The scripted evaluation
(`shieldcall.agent.simulator.compare_policies`)
feeds the agent class-conditional sensor-score
trajectories with known means per hypothesis, so it
measures the planner against heuristic beliefs: if
the gate cannot keep the challenge off
social-engineering trajectories there, the gate
itself is at fault. The closed-loop evaluation
(`shieldcall.eval.agent_closed_loop.
compare_closed_loop`) feeds the agent pipeline
scores from real speech and injected scripts, so it
measures planner plus pipeline: a false challenge
there may come from the gate, from an acoustic
scorer that scores bona fide speech as synthetic,
or from linguistic scores on the scripts, and the
measurement cannot separate those causes. Both legs
are reported, never pooled, and the TDD criterion
is judged on the scripted leg only.

Three facts shape this slice, and all three are
recorded rather than assumed away.

First, the v1 figure cannot be re-run. The v1 code
and its four scripted inputs are not preserved in
the repo: ADR-031 removed the full-entropy challenge
value the v1 policy used, and no script, seed, or
trajectory from the v1 run survives. The comparison
with 1.0 is therefore a quoted baseline, carried
verbatim from TDD section 9.3, not a same-input
re-measurement. The same-input comparator on both
legs is the open-loop threshold baseline the
evaluators already return beside the agent, run on
identical trajectories and clips. A scripted rate of
0 does not prove the gate beat v1 on v1's inputs;
it proves the gated planner does not waste the
challenge on the scripted trajectories this repo can
still run. Any text that claims more than that is
overclaiming, and this ADR forbids it.

Second, the scripted simulator already gave a 0
false-challenge rate before the gate, on the
confirmatory table in the paper (n = 20 per
hypothesis) and in the standing
`test_agent_sim_warns_on_se_and_does_not_challenge_
benign_much` bounds. The threshold baseline also
scores 0 there: its challenge fires on synth score
alone, which social-engineering trajectories rarely
reach, while its warn fires on fraud. The scripted
leg therefore cannot distinguish the gated planner
from the threshold on false challenges; its value is
the suite size and the interval. A 0 on 200
social-engineering runs bounds the true rate far
tighter than a 0 on 4, and the synthetic challenge
rate shows the challenge is still spent where the
voice question is live. The distinguishing leg is
the closed-loop one, where the threshold challenges
everything and the gate is the only mechanism that
could hold it back.

Third, the closed-loop leg is small and toy-scored.
Its spoof audio is LPC-vocoded read speech, its
scorer is trained on eight speakers of the same
corpus, and its suite is a handful of runs per
hypothesis because each run drives the full
pipeline. Its rates carry wide intervals, and a
closed-loop failure is a finding for a follow-up,
not a verdict on the gate and not a reason to
retune the gate inside this slice. Retuning on
four runs would fit noise.

## Decision

1. **Two legs, both existing, no new simulator.**
   `shieldcall/eval/voi_gate.py` adds
   `measure_scripted` over `compare_policies` and
   `measure_closed_loop` over `compare_closed_loop`.
   No trajectory, clip, script, scorer, or vocoder
   is invented here, and no evaluation input is
   generated: the scripted leg draws trajectories
   from the simulator's own seeded generator, and
   the closed-loop leg reads Mini LibriSpeech from
   disk and refuses to run without it.

2. **Counts, not just rates, with Wilson
   intervals.** Every false-challenge rate is
   reported as k/n with a Wilson 95% interval
   (`wilson_interval`). A rate without its
   denominator hides whether 0 means 0 of 4 or 0
   of 200, and the TDD criterion is stated on a
   suite of at least 200 scripted calls. The
   closed-loop counts are recovered from
   `compare_closed_loop` rates, which are exact
   counts over n, and the recovery is stated in
   the module.

3. **The scripted suite meets the TDD size.**
   The default is 200 runs per hypothesis, 5 steps,
   seed 0: 1000 scripted calls, 200 of them
   social-engineering. The threshold baseline runs
   on the same trajectories. Smaller suites are
   allowed for tests, but `judge_criterion` refuses
   to pass any scripted leg below 200 total calls,
   and says so in its notes.

4. **The criterion is the TDD rule, with one
   ADR-032 parameter.** `judge_criterion` meets
   the criterion only when the agent's
   social-engineering false-challenge rate is at
   most 0.05 (TDD quotation), the synthetic
   challenge rate stays above zero, and the
   synthetic missed-harvest rate is no worse than
   the threshold baseline's on the same runs. The
   last two are the ADR-032 operational reading of
   TDD's "no loss of challenge use on synthetic
   scenarios": the threshold's challenge rate of
   1.0 is a ceiling, not a target, since it
   challenges on synth score alone without asking
   whether the answer would move the belief.
   Handoff challenge use is reported beside the
   criterion but is not part of it: TDD names
   synthetic scenarios, and whether the gate should
   challenge handoff trajectories is an open
   question this measurement surfaces rather than
   settles.

5. **The closed-loop leg is reported, never
   gated.** `scripts/measure_voi_gate.py` runs the
   scripted leg always and the closed-loop leg
   only with `--closed-loop`, using the upgrade
   suite's own configuration (8 train / 8 test
   speakers, 2 utterances, LPC vocoder, clean and
   narrowband profiles, seed 0, 5 runs per
   hypothesis). Its criterion field is labelled
   `criterion_reported`, and the script's exit code
   rests on the scripted leg alone: 0 met, 2 not
   met, 1 un-runnable. If the speech data is
   missing, the leg reports unavailable and the
   script exits 1; nothing is synthesised in its
   place. Without `--output` the JSON report goes
   to stdout and no file is written, so no stale
   numbers file ships in the repo.

6. **No policy change, no adoption.** The planner,
   the belief update, the pipeline, and every
   default are untouched. A measured rate, met or
   not, moves no default in the codebase, and a
   passing scripted criterion is not a promotion:
   the belief update consuming the BOCPD posterior
   (ADR-031 follow-up (b)) and the phi priors
   against observed outcomes (follow-up (c)) are
   still open, and no challenge outcome has been
   observed.

7. **Follow-ups, in order.** (a) Investigate the
   closed-loop false challenges: which percepts and
   gate states produce them, and whether the LPC
   scorer scores bona fide speech as synthetic
   before the planner ever sees it. (b) A larger
   closed-loop suite, or real spoof audio, before
   any closed-loop rate is treated as a verdict.
   (c) The belief update consuming the BOCPD
   posterior once the ADR-030 splice gate holds.
   Nothing in this slice pre-empts any of these,
   and none of them is claimed done.

## Alternatives considered

**Reconstruct the v1 planner from git history and
re-run it on the same inputs.** Rejected: the
deleted full-entropy code would have to be revived
as a second planner in the evaluation path, with no
rule for which one decides and a standing drift
risk, and its four scripted inputs are still lost,
so the "same inputs" claim would be false anyway.
The quoted baseline plus the same-input threshold
comparator is the honest comparison available.

**Judge the criterion on the pooled legs.**
Rejected: pooling a 1000-run simulator with a
20-run closed-loop leg would let the simulator
swamp the pipeline behaviour the closed-loop leg
exists to expose, and would launder a pipeline
failure into a planner pass.

**Retune the gate until the closed-loop leg
passes.** Rejected: the leg is four to five runs
per hypothesis on toy-scored audio. Tuning a
threshold on it would fit noise and destroy the
TDD-quotation status of the gate values. The leg
is a finding, and the finding is reported.

**Report rates only, as the evaluators do.**
Rejected: the evaluators' rates hide their
denominators, and the whole point of this slice is
that 0 of 4 and 0 of 200 are different evidence.
Counts and intervals are the measurement.

## Consequences

The gated planner now has a repeatable measurement
and a first measured rate on both evaluations, with
the comparison to v1 stated as a quotation and the
limits of each leg stated beside its numbers. What
cannot yet be claimed: that the gate beat v1 on
v1's inputs, that the closed-loop rate is a verdict
on the gate, or that any challenge outcome has been
observed. The closed-loop finding, whatever it
measures, is the next investigation, not a
retrospective justification for changing the gate
in this slice.

## Verification

Tests in `tests/test_voi_gate_measurement.py`
cover: the Wilson interval on 0 of 200 and on 1 of
4, and its rejection of bad inputs; the scripted
measurement reporting counts, rates, and intervals
that agree with each other; the criterion refusing
to pass a below-size suite and passing the full
one; the closed-loop measurement running on short
synthetic clips; and the lab script reporting the
criterion and refusing bad arguments without
writing a file. The full core suite must stay
green. No licensed ASVspoof data is touched, no
model is downloaded, and no live call is scored.

Measured with `scripts/measure_voi_gate.py
--closed-loop` on the lab VM (scripted defaults:
200 runs per hypothesis, 5 steps, seed 0;
closed-loop defaults: 8 train / 8 test speakers, 2
utterances, LPC vocoder, clean and narrowband
profiles, seed 0, 5 runs per hypothesis):

Scripted, 1000 calls. The agent's
social-engineering false-challenge rate is 0 of
200, Wilson 95% interval [0.000, 0.019], against
the quoted v1 figure of 1.0 on n = 4. The synthetic
challenge rate is 0.50 with missed harvest 0.0, the
same missed harvest as the threshold baseline, so
the TDD criterion is met on this leg. The handoff
challenge rate is 0.0 against the threshold's 1.0,
with missed harvest 0.0 on both: the challenge is
not spent on handoff trajectories in this
simulator, and that open question is recorded, not
hidden. The threshold baseline scores 0 on
social-engineering false challenges too, so the
scripted leg does not distinguish the gated planner
from the threshold on that rate; its value is the
suite size and the interval.

Closed-loop, 20 calls, reported only. The agent
challenges 5 of 5 benign calls and 5 of 5
social-engineering calls (Wilson interval [0.566,
1.0] in both cases), and warns falsely on 5 of 5
benign calls. The threshold baseline is identical
on both rates, so on pipeline scores the gate does
not hold the challenge back at all in this small
suite. That is a finding about the whole stack,
not a verdict on the gate: the next investigation
is which percepts and gate states produce these
challenges, and whether the LPC scorer scores bona
fide speech as synthetic before the planner ever
sees it. No gate value was changed on the strength
of it, and none is changed here.

Full core suite: 985 passed, 3 skipped (was 975
passed, 3 skipped; 10 new tests). ShieldCallAI
untouched this session.
