# ADR-033: Investigating the closed-loop false challenges

## Status

Accepted (2026-12-12). Implements ADR-032
follow-up (a): investigate the closed-loop
false challenges, which percepts and gate
states produce them, and whether the LPC
scorer scores bona fide speech as synthetic
before the planner ever sees it. It
investigates only: the planner, the belief
update, the pipeline, the scorer, and every
default are untouched, CSCF stays the
production fusion, and no gate value is
retuned on the strength of this slice.

## Context

ADR-032 measured the gated planner on the
closed-loop leg and reported a finding: the
agent challenges 5 of 5 benign calls and 5
of 5 social-engineering calls, identical to
the threshold baseline, and warns falsely on
5 of 5 benign calls. The leg is small (5
runs per hypothesis) and describes planner
plus pipeline, so the measurement could not
separate the causes. ADR-032 forbade
retuning the gate on it, and named this
investigation as the next step, in order:
which percepts and gate states produce the
challenges, and whether the LPC scorer
scores bona fide speech as synthetic.

Three candidate causes were on the table
before the investigation, and they point at
different fixes. First, the gate itself
could be passing on beliefs it should
exclude, for example a social-engineering
dominated belief reaching the machine-mass
floor. Second, the belief update could be
turning a modest synth percept into a
machine-dominated belief in one step, so a
correct gate reads a wrong belief. Third,
the scorer could be reporting bona fide
speech as synthetic at 0.5 or above, so
both the belief and the gate are downstream
of a wrong percept. A trace that records
percepts, beliefs, and gate states step by
step separates the three: the gate state at
the challenge step, the belief at that
step, and the synth percept that produced
it, on the same runs ADR-032 measured.

## Decision

1. **Per-step traces on the same runs.**
   `shieldcall/eval/closed_loop_diagnosis.py`
   adds `diagnose_closed_loop`, which runs
   the same hypothesis-to-script-and-audio
   mapping as `compare_closed_loop` (the
   same independent scripts, the same 2.5 s
   clip truncation, the same
   `run_pipeline_agent`) and records every
   decision in the agent trace as a
   `StepTrace`: the percept (synth, fraud,
   handoff, coverage gap, regime, risk), the
   belief after the update, the gate state
   carried on the plan (machine mass,
   information gain, gated or not), the
   action, and the rationale. A `RunTrace`
   carries the hypothesis, the audio kind
   (bona fide or spoof), the script id, and
   the first challenge and warn steps. No
   trajectory, clip, script, scorer, or
   vocoder is invented here, and no
   evaluation input is generated.

2. **Aggregates, not anecdotes.** `summarize`
   aggregates the traces per hypothesis:
   how many runs challenge, the median step
   of the first challenge, the median
   percept, belief, and gate state at the
   challenge step, how many runs ever pass
   the gate, and the median maximum synth
   percept. It also separates the audio
   kinds: the median maximum synth percept
   on bona fide-kind runs against the same
   figure on spoof-kind runs. A single
   trace can illustrate a cause; only the
   aggregate over all runs in the suite
   shows whether it is the cause.

3. **A scorer-only separation check.**
   `scorer_separation` scores whole clips
   through `score_acoustic_clip` on the
   clean profile, bona fide clips against
   their LPC-vocoded counterparts, using
   the caller-supplied scorer. It reports
   the score lists, means, medians, and
   how many bona fide clips score above
   0.5. This is a scorer check, not a
   pipeline check: it says nothing about
   fusion, the belief update, or the gate,
   and its whole-clip scores are not the
   per-step percepts the planner sees. The
   two checks together place the fault: if
   whole-clip bona fide scores sit above
   0.5 and the first speech percept does
   too, the scorer is the upstream cause;
   if they sit low while percepts run high,
   the fault is downstream of the scorer.

4. **A lab script, no adoption.** `scripts/
   diagnose_closed_loop.py` runs the same
   acoustic protocol as the ADR-032 script
   (8 train / 8 test speakers, 2
   utterances, LPC vocoder, clean and
   narrowband profiles, seed 0), diagnoses
   the closed-loop runs, adds the scorer
   separation, and prints a JSON report. It
   exits 1 when the speech data is missing
   and writes no file without `--output`.
   It judges no criterion, moves no default,
   and retunes nothing.

5. **No policy change, no new claim.**
   The finding is recorded in the
   Verification section below, with the
   suite size beside every rate. A larger
   closed-loop suite, or real spoof audio,
   is still needed before any closed-loop
   rate is treated as a verdict (ADR-032
   follow-up (b)), and the belief update
   consuming the BOCPD posterior still
   waits on the ADR-030 splice gate
   (follow-up (c)). Nothing here pre-empts
   either, and neither is claimed done.

## Alternatives considered

**Retune the gate until the closed-loop
leg passes.** Rejected, as in ADR-032: the
leg is five runs per hypothesis on
toy-scored audio, and tuning a threshold
on it would fit noise and destroy the
TDD-quotation status of the gate values.
The investigation first establishes
whether the gate is even the faulty
stage.

**Fix the belief update or the scorer
inside this slice.** Rejected: a fix needs
a located cause and a separate ADR with
its own acceptance test. Changing a
likelihood, a scorer weight, or a gate
threshold here, on the evidence of one
small suite, would be the retune ADR-032
forbade, done under a different name.

**Report only the aggregate rates again.**
Rejected: ADR-032 already reported the
rates. The open question is the mechanism,
and rates alone cannot answer it. The
per-step traces are the new evidence.

## Consequences

The closed-loop false challenges now have
a located mechanism, recorded with counts
in the Verification section, and the next
fix has a named stage to address instead
of a rate to chase. What cannot yet be
claimed: that the gate, the belief update,
or the scorer is at fault on real calls,
that any value should move, or that a
larger suite would show the same pattern.
The suite stays small and toy-scored, and
its limits travel with the finding.

## Verification

Tests in `tests/test_closed_loop_diagnosis.py`
cover: traces on short synthetic clips
recording every step with percept, belief,
and gate fields that agree with the plan;
a challenge step always carrying a
passing gate (a gated challenge is never
selected); the summary recovering the
challenge counts and the first-challenge
steps; the scorer separation reporting
bona fide and spoof scores separately;
and the lab script refusing bad arguments
without writing a file. The full core
suite must stay green. No licensed
ASVspoof data is touched, no model is
downloaded, and no live call is scored.

Measured with `scripts/diagnose_closed_loop.py`
on the lab VM (same protocol as ADR-032;
5 runs per hypothesis, seed 0):

The gate is not the faulty stage. Every
challenge step carries a passing gate, as
it must, and the gate states at those
steps are well clear of the thresholds:
median machine mass 0.39 on benign runs
and 0.40 on social-engineering runs
(threshold 0.25), median information gain
0.47 bits on both (threshold 0.25 bits).
The belief at the challenge step is split
between benign and synthetic, not
social-engineering dominated: median
synthetic belief 0.39 on both benign and
social-engineering runs. The linguistic
stream is not driving the challenges:
median fraud at the challenge step is 0.0
on benign runs and 0.07 on
social-engineering runs, and handoff is
0.0 at every challenge step.

The fault is upstream, in the acoustic
percept, and it acts in one step. The
challenge fires on the first speech
percept in 17 of the 19 challenged runs
(the other two fire on the second speech
percept): median first-challenge step 5
in all four hypotheses, on 25-step runs.
That first speech percept already scores
bona fide speech as synthetic: median
maximum synth is 0.90 on bona fide-kind
runs and 0.90 on spoof-kind runs, and all
10 bona fide-kind runs and all 10
spoof-kind runs exceed 0.5. One such
percept flips the belief from the
call-start priors (synthetic 0.05) to a
split belief, and the gate, reading that
belief correctly, passes.

The scorer-only check agrees, at a lower
level. Whole-clip scores through the same
fitted scorer sit above 0.5 for all 16
bona fide clips (mean 0.54, median 0.54)
and all 16 LPC-vocoded clips (mean 0.56,
median 0.55): a separation of 0.02, so
the scorer barely separates the two
classes on this corpus and already
places bona fide speech on the synthetic
side of 0.5 before the pipeline, the
belief update, or the gate ever see it.
The per-step percepts run higher still
(median maximum about 0.90), so the
pipeline stage between the scorer and
the percept also needs reading when the
scorer is addressed; this slice does not
locate that amplification, and does not
claim the whole-clip figure explains the
per-step figure.

What follows, in order, is not decided
here: whether the LPC scorer, the
per-step acoustic mapping, or the
one-step belief flip is addressed first,
each under its own ADR; a larger
closed-loop suite or real spoof audio
before any closed-loop rate is treated
as a verdict; and the belief update
consuming the BOCPD posterior once the
ADR-030 splice gate holds. No gate
value was changed, and none should move
on this evidence: on the beliefs it was
given, the gate did what TDD section 9.3
specifies.

Full core suite: 993 passed, 3 skipped
(was 985 passed, 3 skipped; 8 new tests).
ShieldCallAI untouched this session.
