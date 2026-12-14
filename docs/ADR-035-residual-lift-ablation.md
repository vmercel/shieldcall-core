# ADR-035: The residual double entry is addressed first

## Status

Accepted (2026-12-14). Follows ADR-034, which
decomposed the percept amplification and left three
candidate stages for the next fix, in no decided
order: the residual heuristic, its double entry
through the fusion lift, or the one-step belief
flip. This slice decides the order, makes the chosen
stage ablatable, and pre-registers the acceptance
test an adoption decision must pass. The production
default does not move: CSCF stays the production
fusion at the historical lift weight, and no value
is retuned.

## Context

The three candidates differ in what evidence a fix
needs:

1. **The residual heuristic.** On the ADR-034 corpus
   its mean runs higher on bona fide speech (0.708)
   than on the LPC spoof clips (0.672), so it
   separates in the wrong direction there. But the
   corpus is 16 toy-scored clips per kind. Retuning
   the heuristic's terms or its 0.45 frame weight on
   that corpus would fit the toy, the same reason
   ADR-032 to ADR-034 rejected retuning. A heuristic
   fix needs labelled real spoof audio, which does
   not exist in the repo.
2. **The double entry.** The residual cue enters
   twice by construction. It carries weight 0.45
   inside the frame score
   (`0.45 * residual + 0.55 * prototype`), and the
   fusion lift then computes
   `max(blend, 0.65 * residual + 0.35 * blend)`, so
   the same cue can override the blend a second
   time. With the residual cue at 1.0 and the
   prototype cue at 0, the frame score is 0.45 but
   the effective synth is 0.81: one cue, counted
   twice, crosses every threshold on its own. This
   is a structural defect, provable from the
   arithmetic alone, with no corpus at all. ADR-034
   measured its size on the lab corpus: the lift
   binds on a median 62 percent of bona fide speech
   rows and adds 0.196 at the maximum row.
3. **The one-step belief flip.** ADR-033 showed the
   challenge firing on the first speech percept in
   17 of 19 challenged runs. The belief update is
   doing what it is specified to do on the percept
   it is given: a synth percept of 0.666 (the ADR-034
   bona fide first-row median) moves synthetic mass
   from the 0.05 prior to about 0.45 in one step,
   past the gate's 0.25 machine-mass threshold.
   Damping the update (higher inertia, or holding
   the first percept) would treat the symptom, mask
   the upstream amplification, and delay genuine
   detections by the same mechanism. It stays a
   candidate only if the percept is fixed and the
   flip remains.

## Decision

1. **Order decided: double entry first**, then the
   residual heuristic when labelled real spoof audio
   exists, then the belief flip only if it survives
   a corrected percept. The reasons are recorded
   above so the order can be attacked on evidence,
   not re-litigated from scratch.

2. **The lift becomes a named, validated weight.**
   `FusionEngine` gains `residual_lift_weight`,
   default 0.65, the historical behaviour bit for
   bit. The effective synth is
   `max(blend, w * residual + (1 - w) * blend)`.
   Weight 0 removes the double entry: the residual
   cue counts exactly once, inside the frame score.
   Values outside [0, 1] are refused at
   construction. `PipelineConfig` forwards the same
   knob with the same default, so an ablation can
   run through the real pipeline. No production
   caller sets it; the default path is unchanged.

3. **A counterfactual measurement on the ADR-034
   rows.** `shieldcall/eval/residual_lift_ablation.py`
   takes the ADR-034 decomposition and reports, per
   kind, the first-row, median, and maximum effective
   synth with the lift on and off, re-selecting the
   maximum row under each condition.
   `scripts/measure_residual_lift_ablation.py` runs
   it on the same lab protocol as ADR-032 to ADR-034
   and writes no file without --output.

4. **Pre-registered acceptance test.** The default
   moves to weight 0 only when, on a larger or
   real-spoof corpus: (a) the bona fide median
   maximum effective synth falls with the lift
   removed; (b) the spoof-minus-bona separation at
   the maximum row does not shrink; (c) the
   separation at the median row does not shrink;
   and (d) the ADR-034 replication still agrees with
   the pipeline exactly, so the counterfactual is
   the pipeline's own arithmetic. Missing speech
   rows fail closed. Judging the test on the current
   toy corpus is for the record only and adopts
   nothing either way.

## Alternatives considered

**Remove the lift outright now.** Rejected. The
structural argument shows the cue is double-counted,
but not that the second entry carries no signal on
real calls: the grid-artifact term is described in
the scorer as the strongest telephony-stable cue,
and the lift may be what lets a genuine grid
artifact act when the prototype cue is unmoved.
Removing it on a 32-clip toy corpus, where the
acceptance test below is in fact not met, would be
the retuning ADR-032 to ADR-034 rejected. The knob
plus the pre-registered test is the honest step.

**Cap the residual cue instead.** Rejected for now:
a cap is another fitted constant with no corpus to
fit it on, and it leaves the double entry in place
below the cap.

**Damp the belief update first.** Rejected for the
reasons in the context: it masks the measured
upstream amplification and delays genuine
detections equally.

## Consequences

The double entry is now measurable end to end
through the real pipeline, and the adoption decision
has a stated test instead of a future argument. What
cannot yet be claimed: that weight 0 is better on
real calls, that the heuristic separates wrongly
beyond this corpus, or that the belief flip needs
any change once the percept is corrected. A larger
closed-loop suite or real spoof audio is still
needed before any rate is treated as a verdict, and
the belief update consuming the BOCPD posterior
still waits on the ADR-030 splice gate.

## Verification

Tests in `tests/test_residual_lift_ablation.py`
cover: the default weight reproducing the historical
lift exactly; weight 0 leaving the blend untouched
by a residual cue at 1.0; out-of-range weights
refused; the pipeline config forwarding the knob
with the historical default; the ablation removing
the lift and re-selecting the maximum row; the
acceptance test met when separation is kept and
failing closed without speech rows; and the script
refusing bad arguments without writing a file. The
full core suite must stay green. No licensed
ASVspoof data is touched, no model is downloaded,
and no live call is scored.

Measured with
`scripts/measure_residual_lift_ablation.py` on the
lab VM (16 bona fide test clips and their 16 LPC
counterparts, seed 0, same protocol as ADR-034).
Medians across clips, lift on then off:

Bona fide: first speech row 0.666 to 0.491, median
row 0.676 to 0.595, maximum row 0.895 to 0.703.
Spoof: first row 0.681 to 0.540, median row 0.692
to 0.609, maximum row 0.902 to 0.728. The replication
diff is 0.0 on all 32 clips.

Against the pre-registered test: the bona fide
maximum falls (0.895 to 0.703), and the maximum-row
separation grows (0.008 to 0.025). But the
median-row separation shrinks slightly, 0.0159 to
0.0142, so the test is **not met** on this corpus.
That is recorded as measured, not argued away: the
shrink is small and the corpus is toy-scored, but
the test was written before the numbers were seen,
and it is the test a larger or real-spoof corpus
must pass before the default moves. The first-row
figures show why the question matters: without the
lift, the bona fide first speech percept sits at
0.491, below the level ADR-033 showed flipping the
belief past the gate in one step.

Full core suite: 1008 passed, 3 skipped (was 999
passed, 3 skipped; 9 new tests). ShieldCallAI
untouched this session.
