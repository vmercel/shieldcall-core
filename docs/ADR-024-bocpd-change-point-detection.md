# ADR-024: BOCPD change-point detection with ephemeral voice continuity (TDD section 6.7)

## Status

Accepted (2026-12-03). Implements the ADR-016
follow-up (d) and the ADR-023 follow-up: the
BOCPD posterior of TDD v2.0 section 6.7
replacing the StreamingCUSUM alarm proxy as
the cascade change-point trigger. This slice
delivers the BOCPD detector, the ephemeral
voice-continuity score it consumes, the
change-point trigger path in the cascade,
and the offline splice-set evaluator that
judges it against the Table 31 kill
criterion. It changes no live decision
path: CSCF stays the production fusion,
the pipeline still feeds the CUSUM alarm
to shadow, and no fitted hyperparameter,
no splice-set AUC, and no live BOCPD
observation feed ships in this slice,
because none exists yet.

## Context

TDD section 6.5 trigger (ii) is a
change-point posterior above 0.5, which
belongs to the BOCPD detector of section
6.7. ADR-016 built the cascade with a
proxy instead: a latched StreamingCUSUM
alarm during the window. A CUSUM alarm
is a cumulative-excess statistic crossing
a fixed threshold, not a posterior, and
ADR-016 named it as an alarm everywhere
rather than smoothing the difference
over. The proxy also sees only one score:
the Tier 0 synthetic probability. It
cannot see a voice change that leaves
that score unchanged, which is exactly
the rapport-then-clone handoff (adversary
A3) that section 6.7 is about.

Section 6.7 defines the exact form. A
compact speaker embedding e_t, from the
same early SSL layers as Tier 1, pooled
over 1 s, is compared with a running
call-local reference e-bar formed from
the first 6 s of far-end speech. The
continuity score is kappa_t =
cos(e_t, e-bar). The reference is P1
data: it exists only in session memory,
is never compared across calls, and is
zeroized at hang-up (invariant I5). It
answers whether this is still the same
voice as earlier in this call, never who
the speaker is. BOCPD then maintains a
posterior over the run length r_t since
the last change in the joint stream
y_t = (l_ac_t, kappa_t), following Adams
and MacKay (TDD reference 88):

  P(r_t | y_1:t) proportional to sum over
  r_{t-1} of P(y_t | r_{t-1}, y^(r))
  P(r_t | r_{t-1}) P(r_{t-1} | y_1:t-1),
  with P(r_t = 0 | r_{t-1}) = 1 / lambda_haz.

The handoff evidence passed on is
h_t = P(r_t <= w | y_1:t), the probability
that a change occurred within the last w
windows. Unlike the retired SAPC coupling
(AUC 0.47, chance, section 6.8), it
requires no alignment with the script
and reports uncertainty directly. In
section 9.1, h is the BOCPD change
probability feeding the agent belief
update. Table 31 fixes the kill
criterion before the work starts: BOCPD
with continuity continues only if
handoff detection AUC is at least 0.75
on splice sets; otherwise keep CUSUM
and record the negative result.

Four facts shape this slice, and all
four are recorded rather than assumed
away.

First, TDD section 6.7 gives no
observation model, no hazard value, no
window w, and no prior. The recursion
is specified; the numbers are not.
Every number this slice uses for the
detector is therefore an ADR-024
parameter, stated in item 3, provisional
and unfitted. None of them is presented
as a TDD quotation or as fitted on real
calls.

Second, no speaker-embedding source
exists in the live path. The acoustic
scorer carries a STRF feature vector,
not an SSL embedding, and the Phase 8
backbone is not loaded by the pipeline.
Building an embedding encoder in this
slice would invent the very evidence
BOCPD must judge. Voice continuity is
therefore built as a caller-supplied
embedding interface with the reference
and cosine rules exact, and no live
feed is wired until an embedding source
exists. The detector itself is
dimension-generic, so it can be tested
exactly on synthetic joint streams
without any encoder.

Third, h_t has a trivial early period
that follows from its own definition.
Before any observation the run length
is 0, and after the first observation it
is 0 or 1, so P(r_t <= w) is 1 for the
first w steps whatever the data says.
A per-call handoff score that takes the
maximum h_t over all steps would
therefore be 1 for every call. The
evaluator in item 6 scores only steps
after the first w, and the cascade
consequence in item 4 is stated plainly:
the first w windows of a call trigger
through the change-point reason on the
posterior path, as the first window
already does on every path.

Fourth, the reference in section 6.7 is
called running and is formed from the
first 6 s. A reference that keeps
absorbing the new voice would erase
the change the detector must report.
This slice reads it as fixed once the
first 6 s are in: the mean of the
first six 1 s embeddings, frozen for
the rest of the call. That reading is
stated here so it can be revisited
from splice data, not hidden in code.

## Decision

1. **One joint observation per step,
   caller supplied.** `BocpdDetector`
   consumes one vector y per step. In
   the TDD use the vector is
   (l_ac, kappa): the window Tier 0 LLR
   and the voice-continuity cosine for
   the same window. The detector is
   generic in the dimension D, so the
   recursion can be tested on 1-D and
   2-D streams with known ground truth
   and the same code serves the TDD
   joint stream when a feed exists.
   Observations must be finite; a
   dimension change mid-stream, an
   empty vector, or a non-finite value
   is refused. A step is one window in
   the cascade use, and the run length
   counts steps.

2. **Voice continuity is ephemeral,
   frozen-reference, and caller
   supplied.** `VoiceContinuity` takes
   one pooled embedding per 1 s step of
   far-end speech. The first six steps
   form the reference: their mean. No
   kappa is reported until the
   reference is complete; a kappa
   computed against a partial reference
   would judge the voice against
   itself. After the reference is
   complete, kappa_t is the cosine
   similarity of the step embedding to
   the frozen reference, in [-1, 1].
   Embeddings of the wrong dimension,
   and zero embeddings whose cosine is
   undefined, are refused. `reset()`
   zeroizes the reference and drops
   every embedding; a second call
   starts with no reference, and no
   state is shared between instances,
   so no embedding or reference can
   leak across calls. No encoder is
   built, no embedding is stored to
   disk, and no embedding is compared
   across calls. The class is the
   interface the embedding source must
   feed, not the source.

3. **BOCPD recursion is exact, in log
   space, with an independent
   Normal-Gamma model per dimension.**
   `BocpdConfig` carries the hazard
   (default 0.01 per step, an expected
   run of 100 steps), the change
   window w (default 2 steps), and
   the conjugate prior per dimension:
   prior mean 0, prior pseudo-count 1,
   prior shape 1, prior rate 1, before
   any observation. These are ADR-024
   parameters, provisional and
   unfitted, chosen weak so the data
   dominates after a few steps; they
   must be fitted on splice sets
   before any live use, and fitting
   them is a follow-up, not a claim
   made here. Dimensions are treated
   as independent given the run
   length: the joint predictive log
   density is the sum of the per
   dimension Student-t predictive log
   densities from the Normal-Gamma
   posterior for that run. The
   changepoint-before-observation
   convention is used and is stated
   here because the recursion can be
   written either way: when a change
   occurs before step t, y_t belongs
   to the new run, so its predictive
   density is the prior predictive,
   not the old run predictive. Growth
   mass for run r + 1 is the old
   joint mass for run r times
   (1 - hazard) times the predictive
   under run r; changepoint mass for
   run 0 is the total old joint mass
   times hazard times the prior
   predictive. The joint is kept in
   log space and renormalised every
   step, so long calls cannot
   underflow. The run-length posterior
   is capped at 200 steps (an ADR-024
   parameter): mass beyond the cap is
   dropped and renormalised, and the
   dropped mass is counted and
   exposed, never silently absorbed.
   No score is ever invented when the
   model has no data: before the
   first observation the change
   probability is 0 and the posterior
   is the single run length 0.

4. **h_t is the change probability,
   and 0.5 is the cascade threshold.**
   After each step the detector
   reports h_t = P(r_t <= w). The
   cascade trigger (item 5) fires on
   h_t > 0.5, the TDD section 6.5
   threshold. The detector also
   reports the full posterior, the
   most likely run length, and the
   step count, so an evaluator can
   judge the posterior rather than
   only the threshold. Consequence
   of item 3 in the Context: on the
   posterior path the first w windows
   trigger through the change-point
   reason whatever the data says,
   because h_t is 1 there by
   definition. The first window
   triggers on every path, so the
   added cost of the posterior path
   is at most w - 1 extra triggered
   windows per call, and it is
   bounded and stated, not hidden.

5. **The cascade trigger takes the
   posterior, and refuses two
   sources at once.** `CascadeTrigger.
   decide` gains an optional
   `changepoint_posterior` argument.
   When it is supplied it must lie in
   [0, 1]; the change-point reason
   holds exactly when it exceeds 0.5,
   and the decision records the
   posterior value and the source
   "bocpd". When it is absent, the
   existing boolean latch keeps its
   meaning and the source is "cusum"
   when it holds and "none" when it
   does not. Supplying both a true
   boolean latch and a posterior is
   refused: two change-point sources
   must never silently agree or
   disagree in one decision. The
   boolean path is kept, not removed:
   the pipeline still feeds the CUSUM
   alarm, and callers that have only
   an alarm keep working. The
   posterior is the cascade
   change-point source when it is
   supplied; the CUSUM alarm remains
   the pipeline and SAPC change
   detector, untouched by this
   slice.

6. **Shadow records the posterior
   when a caller supplies it.**
   `ShadowObserver.observe_frame`
   gains an optional
   `changepoint_posterior` argument.
   When supplied, the largest
   posterior seen during the window
   is latched, mirroring the CUSUM
   latch, and passed to the trigger
   at window completion; the record
   carries the latched posterior and
   the source. When absent, the
   existing CUSUM latch behaviour is
   unchanged, including the pipeline
   path, which passes no posterior.
   CSCF risk scores are identical
   with the posterior path on or off
   on the same audio, because shadow
   records and never decides. The
   live BOCPD feed into shadow, from
   per-window LLR and kappa, is a
   follow-up: it needs the embedding
   source of item 2 and fitted
   hyperparameters of item 3.

7. **The kill criterion is measured
   offline, on splice sets, with a
   stated per-call score.**
   `shieldcall/eval/bocpd.py`
   evaluates labelled sequences of
   joint observations: label 1 is a
   spliced call (a voice change
   inside the call), label 0 is a
   call with no change. The per-call
   score is the largest h_t over
   steps after the first w, so the
   trivial early period of item 4 in
   the Context cannot score a call.
   Sequences of w steps or fewer are
   refused as too short to judge,
   counted by reason, never scored
   as no-change. The report gives the
   AUC over the per-call scores, the
   detection rate at the 0.5
   threshold, the false-alarm rate on
   no-change calls, and the counts.
   With only one class present the
   AUC is None and the criterion is
   not met: a single-class set cannot
   show discrimination, and this
   evaluator does not pretend it can.
   The criterion passes only when
   the AUC is at least 0.75, the TDD
   Table 31 value. A failing AUC
   keeps CUSUM as the change-point
   source and records the negative
   result; it does not promote
   BOCPD. No splice set exists yet,
   so no AUC ships in this slice.
   `scripts/evaluate_bocpd.py` runs
   the evaluator over an
   operator-labelled JSONL export
   only, generates no data, and
   exits 1 on insufficient or
   malformed input.

8. **No new dependency, no fitted
   value, no live path.** The detector
   uses NumPy only, plus the standard
   library for the Student-t log
   density. It is deterministic for a
   fixed input sequence: no random
   draws, no sampling, no seed. No
   default in the cascade, shadow, or
   pipeline moves from this slice.
   The cascade default tau0 stays
   0.0, the shadow default stays the
   CUSUM latch, and no fitted
   calibration, threshold, or
   hyperparameter is adopted, because
   no labelled splice traffic exists
   yet.

9. **Follow-ups, in order.** (a) A
   speaker-embedding source feeding
   `VoiceContinuity` from the early
   SSL layers, pooled over 1 s, with
   the reference and zeroizing rules
   of item 2 verified on real calls.
   (b) Fitting the hazard, window,
   and prior on labelled splice sets,
   and measuring the AUC of item 7 on
   held-out splice sets. (c) The live
   BOCPD feed into shadow, replacing
   the CUSUM latch in the pipeline
   path once (a) and (b) hold. (d)
   The agent belief update consuming
   h as section 9.1 specifies, once
   the posterior is measured. (e)
   Input randomisation and
   disagreement handling (TDD
   section 6.9). (f) Re-reading the
   frozen-reference choice in the
   Context against splice evidence.
   Nothing in this slice pre-empts
   any of these, and none of them is
   claimed done.

## Consequences

The change-point trigger can now be
exercised exactly: joint streams with
known change points can be run
through the detector, the posterior
can be inspected step by step, and
the splice-set AUC can be computed
from labelled exports. What cannot
yet be claimed: any handoff AUC on
real calls, any trigger rate on real
traffic, any fitted hazard or prior,
or any effect on live verdicts. The
CUSUM alarm stays in the pipeline
and in shadow as the working
change-point source until the splice
evidence in item 7 says otherwise.

## Verification

Tests in `tests/test_bocpd.py` use synthetic
data with known ground truth, following the
cascade and shadow test pattern. They cover:
voice continuity reporting no kappa before
the reference is complete, kappa of 1 for
the same voice, -1 for the opposite voice,
and 0 for an orthogonal voice, the
reference as the mean of the first steps,
rejection of zero, non-finite, empty, and
dimension-changing embeddings, reset
zeroizing and starting a new reference,
and no state shared between instances;
BOCPD config validation, the first
observation splitting exactly as
[hazard, 1 - hazard], the posterior
summing to 1 and growing with steps, a
constant stream staying quiet after the
change window, a step change crossing
0.5 within two steps and falling again
once the run grows past the window, a
1-D step, the most likely run length
restarting after a step, rejection of
bad observations, reset clearing the
posterior, determinism for a fixed
sequence, the run-length cap
renormalising and counting dropped
mass, and change window 0; the cascade
trigger firing on a posterior above
0.5 with source "bocpd" and the
posterior recorded, not firing at
exactly 0.5 or below, recording source
"none" by default and "cusum" for the
alarm path, and refusing two sources
or a posterior outside [0, 1]; the
evaluator passing the kill criterion
with AUC 1.0 on separated synthetic
splice sets, reporting no AUC and not
passing on a single-class set, counting
too-short sequences instead of scoring
them, and refusing empty and
all-too-short inputs, with the script
verified end to end on a synthetic
export (exit 0, AUC 1.0), on malformed
input (exit 1), and on a too-short
export (exit 1); and shadow latching
the largest posterior in a window and
recording it with source "bocpd",
resetting the latch between windows,
and refusing a posterior supplied with
a CUSUM alarm. The full core suite is
860 passed, 3 skipped (was 826 passed,
3 skipped), with the 34 new tests in
`tests/test_bocpd.py`. No licensed
ASVspoof data is touched, no model is
downloaded, and no live call is scored.
