# ADR-037: Adopting residual lift weight 0

## Status

Accepted (2026-12-16). Follows ADR-035, which made
the fusion residual lift ablatable and pre-registered
the acceptance test an adoption decision must pass,
and ADR-036, which ran that test on the larger
held-out corpus (18 test speakers, 36 bona fide clips
and their 36 LPC counterparts, scorer fit unchanged)
and recorded it met on all four conditions. ADR-036
deliberately did not move the default in the
measurement slice. This slice takes the adoption
decision on those numbers, with the real-spoof gap
stated.

## Context

The residual cue enters the effective synth score
twice by construction. It carries weight 0.45 inside
the frame score, and the fusion lift
`max(blend, 0.65 * residual + 0.35 * blend)` then
lets the same cue override the blend a second time
(ADR-035). With the residual cue at 1.0 and the
prototype cue at 0, one cue alone produces an
effective synth of 0.81.

The ADR-035 acceptance test was written before the
numbers were seen, and it names its own adoption
rule: the default moves to weight 0 only when, on a
larger or real-spoof corpus, the bona fide median
maximum falls with the lift removed, the
maximum-row and median-row separations do not
shrink, and the replication stays exact. On the
16-clip corpus the test was not met (median-row
separation shrank 0.0159 to 0.0142) and the default
stayed. On the larger corpus it is met: bona fide
maximum 0.894 to 0.700, maximum-row separation
0.0040 to 0.0174, median-row separation 0.0273 to
0.0366, replication diff 0.0 on all 72 clips, and
the speaker-level sensitivity check agrees in
direction (ADR-036).

The limit is unchanged and is part of the decision,
not a footnote to it: the spoof side is the LPC
vocoder, not real spoof audio. The larger corpus
settled whether the ADR-035 near miss was
small-corpus noise. It did not show the lift carries
no signal on real calls. Two things carry the
adoption despite that gap. First, the double entry
is structural: whatever signal the residual cue has,
counting it twice is not a calibrated way to use it,
and the cue still counts once, at its 0.45 frame
weight, after adoption. Second, the pre-registered
rule is the commitment device that keeps this from
being retuning by argument. It said larger or
real-spoof, the larger-corpus test is met, and
moving the goalposts now because the answer is
inconvenient would void the registration for every
future decision that relies on it.

The user-visible stakes run the other way from the
risk. ADR-033 showed the challenge firing on the
first speech percept in 17 of 19 challenged runs,
driven by a bona fide first-row percept the lift
inflates. On the larger corpus the bona fide first
speech row sits at 0.601 with the lift and 0.460
without it, below the level ADR-033 showed flipping
the belief past the gate in one step. Keeping the
lift while waiting for real spoof audio keeps that
false-challenge driver in the production path.

## Decision

1. **The default residual lift weight becomes 0.**
   `FusionEngine` and `PipelineConfig` both default
   `residual_lift_weight` to 0.0. The residual cue
   counts exactly once, inside the frame score. The
   knob stays, validated to [0, 1], so the historical
   0.65 behaviour remains one explicit argument away
   for comparison and rollback. No other weight,
   threshold, or fusion term moves. CSCF stays the
   production fusion.

2. **The decomposition replication reads the
   configured weight.** `percept_amplification`
   hardcoded the 0.65 lift in its replication of the
   pipeline arithmetic. It now reads
   `pipe.fusion.residual_lift_weight`, so the
   replication cross-check (`max_reported_diff`)
   stays exact whatever weight the pipeline runs,
   instead of silently assuming the historical one.

3. **The ablation computes the historical lift
   explicitly.** `residual_lift_ablation` took its
   lift-on rows from the decomposition's `effective`
   values, which equal the lift-off blend once the
   default is 0, making the comparison degenerate.
   Lift-on is now computed from each row's blend and
   residual cue at the named historical weight
   (`HISTORICAL_LIFT_WEIGHT = 0.65`), so the ADR-035
   test can be re-run unchanged on any future
   corpus, including a real-spoof one, and judged
   against the same numbers.

4. **Re-run the larger-corpus measurement after the
   change** and record it: the lift-on and lift-off
   medians must reproduce the ADR-036 numbers, and
   the replication diff must stay 0.0, now against a
   pipeline running weight 0. That is the end-to-end
   check that adoption changed the default and
   nothing else.

## Alternatives considered

**Wait for real spoof audio before adopting.**
Rejected. It overrides the pre-registered rule after
the result is known, and it keeps a structural
double count, with a measured false-challenge
driver, in the production path for an unbounded
wait: labelled real spoof audio does not exist in
the repo and no date for it is on record. The knob
makes adoption reversible in one line if real-spoof
evidence later shows the second entry carried
signal.

**Adopt a partial weight, such as 0.3.** Rejected.
No corpus on record can fit that constant; it would
be a fitted value with nothing to fit it on, and it
keeps the double entry in place at reduced size.
Weight 0 is the value the structural argument and
the registered test both name.

**Remove the knob and the ablation with the lift.**
Rejected. The knob is the rollback path and the
ablation is how a future real-spoof corpus re-judges
this decision. Deleting the measurement that
produced the decision would make the decision
unattackable, which is the opposite of the ADR-035
design.

## Consequences

Production effective synth scores drop where the
lift used to bind: on the larger corpus, bona fide
median maximum 0.894 to 0.700 and first speech row
0.601 to 0.460. Spoof-side scores drop too (maximum
0.898 to 0.718 on LPC), with separations growing
rather than shrinking on every row measured. What
still cannot be claimed: that weight 0 is better on
real spoof audio or real calls. That claim needs
the labelled corpus that does not exist yet, and
the ablation is kept runnable for exactly that
judgement. The residual heuristic retune still
needs labelled real spoof audio, and the belief
update consuming the BOCPD posterior still waits on
the ADR-030 splice gate. If the one-step belief flip
survives the corrected percept, ADR-035's order
makes it the next candidate on its own evidence.

## Verification

Tests cover: the default weight being 0 in both
`FusionEngine` and `PipelineConfig`, with a residual
cue at 1.0 unable to lift the blend by default; the
historical 0.65 behaviour still exact when set
explicitly; out-of-range weights still refused; the
ablation lift-on rows computed at the historical
weight even when the decomposition rows carry
effective equal to blend (the post-adoption shape);
and the existing acceptance behaviour unchanged. The
full core suite must stay green, and any test that
asserted the historical default is updated to assert
the adopted one, with the historical value covered
explicitly instead. No licensed ASVspoof data is
touched, no model is downloaded, and no live call is
scored.

Measured after the change with
`scripts/measure_residual_lift_ablation.py
--test-speakers 18` (36 bona fide clips from 18
held-out speakers and their 36 LPC counterparts,
seed 0, scorer fit unchanged, train/test speaker
overlap empty). The lift-on and lift-off medians
reproduce ADR-036 exactly: bona fide first row
0.601 to 0.460, median row 0.659 to 0.592, maximum
row 0.894 to 0.700; spoof first row 0.666 to 0.559,
median row 0.686 to 0.628, maximum row 0.898 to
0.718. Maximum-row separation 0.0040 to 0.0174,
median-row separation 0.0273 to 0.0366, acceptance
met, and the replication diff is 0.0 on all 72
clips, now against a pipeline running the adopted
weight 0. Adoption changed the default and nothing
else in the measurement path.

Full core suite: 1013 passed, 3 skipped (was 1011
passed, 3 skipped; 2 new tests, and the tests that
asserted the historical default now assert the
adopted one). ShieldCallAI untouched this session.
