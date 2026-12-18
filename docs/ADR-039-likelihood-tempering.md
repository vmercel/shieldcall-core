# ADR-039: Likelihood tempering, judged on challenged counts

## Status

Accepted (2026-12-18). Follows ADR-038, which measured
the closed loop after the residual lift was removed
from the production default (ADR-037) and found the
one-step belief flip delayed to the second speech
percept while the false challenges persisted at the
same count: benign 5 of 5 and social engineering 5
of 5 challenged at both lift weights. ADR-038 closed
with a condition on any next step: a belief
likelihood or gate change needs its own ADR with a
pre-registered acceptance test on the paired harness,
judged on challenged counts, not on challenge timing
alone. This is that ADR. It registers the test before
the candidate is measured, and it moves no default:
adoption, if the test is met, is a separate decision
on these numbers, as it was for the residual lift
(ADR-035 to ADR-037).

## Context

The belief update treats every percept as fresh,
independent evidence. On the closed-loop path it is
not. Percepts arrive every 100 ms (fuse every 10
frames at a 10 ms hop), and the synth percept itself
is 0.55 times the peak frame score over the last 15
speech frames plus 0.45 times the last frame score
(`FusionEngine._effective_synth`). Successive
percepts therefore share most of their frames and
the same peak, yet `belief.update` multiplies the
full hand-written likelihood in at every step, and
the likelihood enters the update formula twice: once
in the inertia mix and once as the multiplier. The
same acoustic evidence is counted again at each step
at full strength. That is the same structural shape
as the residual cue's double entry (ADR-034,
ADR-035), one stage later: not a wrong weight fitted
to data, but the same evidence entering more than
once.

ADR-038 also stated the honest limit of this line of
attack. The corrected bona fide percept still sits
above 0.5 from the first speech step (median 0.523)
and rises (median maximum 0.704), so the remaining
driver is upstream, in the frame score the residual
cue still dominates, and that retune needs labelled
real spoof audio, which does not exist in the repo.
Damping the belief update may therefore only delay
the challenge further, exactly as removing the lift
delayed it from the first speech percept to the
second without changing the count. That is why the
acceptance test below is judged on challenged
counts. A candidate that only moves timing fails it,
and that failure is a result worth recording: it
closes the damping path on evidence instead of
leaving it as a standing suggestion.

## Decision

1. **Add a likelihood exponent to the belief update.**
   `belief.update` gains `likelihood_exponent`
   (default 1.0, the current behaviour bit for bit).
   The tempered likelihood `like[h] ** alpha`
   replaces `like[h]` at both places it enters the
   update, so alpha scales the log-likelihood-ratio
   each percept contributes. Alpha must lie in
   (0, 1]: alpha above 1 would sharpen the
   likelihoods, which no evidence here supports, and
   alpha 0 is not a no-op in this update formula (it
   would pull the belief toward the inertia mix), so
   both are refused at the boundary rather than
   silently accepted.

2. **The candidate is alpha 0.5, stated in advance.**
   Square-root tempering halves the
   log-likelihood-ratio per percept. It is a prior
   candidate chosen from the overlap structure
   above, not a value fitted to this corpus: no
   sweep over alpha is run, and no other alpha is
   measured in this slice. If 0.5 fails the test,
   the answer is not to try 0.3 on the same clips;
   that would be fitting to a 20-run toy suite.

3. **Thread it through the closed-loop path.**
   `DefenseAgent`, `run_pipeline_agent`,
   `compare_closed_loop`, and `diagnose_closed_loop`
   gain a `likelihood_exponent` argument defaulting
   to 1.0, so every existing caller, including the
   runtime session, keeps measuring and running
   production. Validation happens once, in
   `DefenseAgent` construction and in
   `belief.update`, so an out-of-range value fails
   before any clip is scored.

4. **Add a paired comparison with a judged verdict.**
   `compare_likelihood_exponents` runs the diagnosis
   at alpha 1.0 and alpha 0.5 on identical clips,
   scripts, and scorer. The pipeline is untouched by
   alpha, so the per-run maximum synth must be
   identical across arms; the comparison reports that
   check, and a mismatch voids the verdict. Per arm
   it reports the full `DiagnosisSummary`, the
   challenged count on the human-voice hypotheses
   (benign plus social engineering), the challenged
   count on the machine-voice hypotheses (synthetic
   full plus handoff), and the median speech steps
   to challenge. Timing is reported, never judged.

5. **The pre-registered acceptance test.** The
   candidate is met only if all three hold on the
   ADR-033 protocol (8 train / 8 test speakers, 2
   utterances, LPC vocoder, clean and narrowband
   profiles, seed 0, 5 runs per hypothesis, 20 runs
   per arm):

   - the human-voice challenged count strictly
     falls against the alpha 1.0 arm;
   - the machine-voice challenged count does not
     fall;
   - the paired per-run maximum synth is identical
     across arms, so the only difference measured is
     the belief update.

   Anything else is not met, including a pure delay
   at unchanged counts. The verdict is computed in
   code (`judge_tempering`), not read off the report
   by eye.

6. **Expose it in the diagnosis script.**
   `scripts/diagnose_closed_loop.py
   --compare-likelihood` adds the paired comparison
   and its verdict to the report. Without the flag
   the script behaves exactly as ADR-038 left it.

## Alternatives considered

**Raising the VOI machine-mass floor.** The gate
values (0.25 bits, mass 0.25) are TDD section 9.3
quotations (ADR-031). Raising the mass floor to a
majority value would contradict the specification
on the strength of a 20-run LPC suite, and the
belief keeps rising while percepts stay high, so it
has the same delay-not-fix shape. It stays available
as a later ADR if the tempering result points at the
gate rather than the update, judged the same way.

**Recalibrating the synth percept before the
likelihood.** The bona fide percept sitting above
0.5 is a calibration failure, and a shift fitted on
this corpus would be circular: the same clips would
fit the correction and judge it. A real calibration
needs held-out labelled data, ideally real spoof
audio. Not available, so not attempted.

**Sweeping alpha and picking the best.** Rejected.
That fits a belief parameter to 20 toy runs and
voids the registration. One candidate, stated above,
judged once.

**Adopting alpha 0.5 in the same slice if the test
is met.** Rejected, following ADR-035 to ADR-037:
measurement first, adoption as its own decision with
the real-spoof gap stated. The spoof side here is
LPC, not real spoof audio, and a met test on this
suite is evidence toward adoption, not proof.

## Consequences

No live decision path changes in this slice: the
production exponent stays 1.0, CSCF stays the
production fusion, the VOI gate thresholds stay at
the TDD values, and no likelihood, weight, or
threshold is retuned. If the test is met, the next
slice is the adoption decision on these numbers. If
it is not met, the damping path is closed on this
evidence and the remaining driver stays where
ADR-038 put it: upstream, in the frame score,
waiting on labelled real spoof audio. Either way no
rate here is a claim about real calls.

## Verification

Tests cover: the default diagnosis matching an
explicit alpha 1.0 run on the same synthetic clips;
a tempered update moving the belief less toward
synthetic than the full update on the same percept;
out-of-range exponents (0, negative, above 1)
refused through the agent and the diagnosis path;
the paired comparison reporting both arms, the
human and machine challenged counts, and identical
paired maximum synth on synthetic clips; and the
judge function accepting only a strict human-voice
fall with no machine-voice fall and identical paired
percepts, rejecting a pure delay at unchanged
counts. The full core suite must stay green. No
licensed ASVspoof data is touched, no model is
downloaded, and no live call is scored.

Measured with `scripts/diagnose_closed_loop.py
--compare-likelihood` on the ADR-033 protocol (8
train / 8 test speakers, 2 utterances, LPC vocoder,
clean and narrowband profiles, seed 0, 5 runs per
hypothesis, 20 runs per arm). The baseline arm
reproduces the ADR-038 adopted arm: 19 of 20 runs
challenged, benign 5 of 5, social engineering 5 of
5, synthetic 5 of 5, handoff 4 of 5, median speech
steps to challenge 2. The tempered arm, on identical
inputs, challenges the same 19 of 20, with delta 0
in every hypothesis: human-voice 10 of 10 and
machine-voice 9 of 10 in both arms, and the median
speech steps to challenge is 2 in both arms. The
paired per-run maximum synth is identical across
arms, so the comparison is clean. The median synth
at challenge is lower under tempering (benign 0.629
to 0.551, social engineering 0.629 to 0.527) at
similar median machine mass (benign 0.340 to 0.365):
halving every log-likelihood-ratio, fraud included,
changes the belief composition enough that the gate
passes at a lower synth percept, which offsets the
slower acoustic accumulation.

The pre-registered acceptance test is therefore NOT
met: the human-voice challenged count does not fall.
Recorded as measured. No sweep over alpha follows
from this; trying a smaller exponent on the same
clips would be fitting to the toy suite, which this
ADR ruled out in advance. The damping path is closed
on this evidence, and the result strengthens the
ADR-038 reading: the false challenges are not an
artefact of evidence being counted too fast, because
counting it at half strength changes neither the
count nor the median timing. The driver remains
upstream, in bona fide percepts that sit in synthetic
territory for the whole clip, and the residual
heuristic retune still needs labelled real spoof
audio. The exponent knob stays in the code at its
production default of 1.0, as the rollback and
re-measurement path if a future corpus, with real
spoof audio, reopens the question under its own ADR.

Full core suite results are recorded in the daily
log for 2026-12-18. ShieldCallAI untouched this
session.
