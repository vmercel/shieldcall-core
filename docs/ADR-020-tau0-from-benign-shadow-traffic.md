# ADR-020: Tau0 fitted from benign shadow traffic (TDD section 6.5, Table 31)

## Status

Accepted (2026-11-29). Implements ADR-016 follow-up (b)
and the TDD section 6.5 operating point: tau0, the Tier 0
LLR threshold that triggers Tier 1, is set from benign
shadow traffic so the cascade trigger rate stays at most
0.15 on benign traffic. This slice delivers the
estimator, the per-cell fit with a pooled fallback, the
holdout evaluator, and a lab script that fits tau0 from
an operator-labelled shadow export. It changes no live
decision path: CSCF stays the production fusion, the
`CascadeConfig` default tau0 stays 0.0, no threshold
moves, and no fitted tau0 value ships in this slice,
because no labelled benign shadow traffic exists yet.
A fitted value can only come from real shadow records,
and inventing one from synthetic LLRs would be exactly
the fabrication this ADR refuses.

## Context

ADR-016 left tau0 at its neutral default of 0.0, the
point where a calibrated LLR says spoof and bona fide
are equally likely. TDD section 6.5 says tau0 is set
low, for high recall and poor precision, so the
expensive tier does the deciding, and Table 31 fixes
the kill criterion before the work starts: the cascade
continues only if the trigger rate is at most 0.15 on
benign traffic and the cascade miss rate is within 1
point of always-on Tier 1. ADR-018 wired the shadow
observer that records the evidence tau0 must be fitted
from: every completed window carries its mean Tier 0
LLR, its trigger decision with every reason recorded,
and its CSCF verdict, in a `ShadowWindowRecord`. What
was missing is the procedure that turns those records,
once labelled benign or spoof by the operator, into a
tau0, with the uncertainty and the failure modes
stated instead of smoothed over.

Three facts shape the procedure, and all three are
recorded rather than assumed away.

First, tau0 is only one of five trigger reasons. The
first window of every call triggers, a latched
change-point alarm triggers, a latched requested
action triggers, and a random audit triggers 2% of
windows. Those four reasons spend trigger budget
whether tau0 is high or low. A tau0 fitted from the
LLR distribution alone, ignoring the other reasons,
would overshoot the 0.15 target on exactly the calls
where the other reasons fire. The estimator therefore
fits tau0 against the budget that remains after the
other reasons, measured on the same benign windows,
and reports infeasible, with no tau0, when the other
reasons alone already exceed the target. No threshold
can fix that case; it is a finding about the other
triggers, not a number to tune around.

Second, the first window is not an ordinary window.
Every call contributes exactly one, so its share of
the benign trigger rate depends on how many windows
a call contains: short calls spend more of the budget
on first windows than long ones. The estimator counts
first windows explicitly, from the record's window
index, rather than treating them as LLR evidence.
A labelled export that cannot identify first windows
must say so, and the fit then treats every row as a
non-first window, which understates the true trigger
rate. The script input format therefore carries an
`is_first_window` flag, and the record adapter derives
it from `window_index == 0`.

Third, fitting and reporting on the same windows is
optimistic. A threshold chosen as a quantile of the
benign LLRs will, by construction, meet the target on
the windows it was fitted on, up to ties. That is a
property of the order statistic, not evidence the
threshold generalises. The fit therefore reports a
bootstrap confidence interval for the benign trigger
rate at the fitted tau0, and the evaluator is a
separate function meant for held-out rows the fit
never saw. The operator must supply the holdout; the
code cannot know whether two exports overlap, and it
says so. A tau0 is not adopted on its in-sample rate
alone.

## Decision

1. **One estimator module, no pipeline change.** The
   procedure lives in `shieldcall/acoustic/tau0.py`.
   It imports nothing from the pipeline, the serve
   layer, or the shadow observer at runtime except
   the trigger reason constants it already shares
   with the cascade module, so it cannot change a
   live verdict. It takes labelled rows, not live
   calls: a `Tau0Row` carries a Tier 0 LLR, a label
   (0 bona fide, 1 spoof), a channel cell, an
   `other_triggered` flag for the change-point,
   requested-action, and audit reasons, and an
   `is_first_window` flag. Labels are the operator's:
   shadow records carry no label, and none is
   inferred from CSCF tiers or Tier 1 scores, which
   would be circular.

2. **Tau0 is an order statistic on the windows the
   other reasons did not trigger.** For a scope
   (pooled, or one cell), let `n` be the benign
   windows in scope and `other` the fraction of them
   with `other_triggered` or `is_first_window` set.
   The remaining budget is `target - other`. If it
   is negative, the scope is infeasible and its tau0
   is None: even a tau0 no LLR can exceed cannot
   meet the target. Otherwise the allowed number of
   LLR triggers is `floor(remaining * n)`, counted
   over the benign windows the other reasons did not
   trigger, sorted by LLR descending. Tau0 is the
   LLR at that rank, so the number of windows above
   it can never exceed the allowance, whatever ties
   the data holds. Ties make the realised rate fall
   below the target, never above it; that
   conservatism is deliberate. The strict `>` in
   `CascadeTrigger.decide` is what the estimator
   models: a window whose LLR equals tau0 does not
   trigger on the LLR reason.

3. **Per-cell fits fall back to the pooled fit, visibly.**
   A cell gets its own tau0 only when it holds at
   least 50 benign windows (default
   `min_benign_windows`, following the ADR-005
   pattern of a stated minimum support with a pooled
   fallback, set higher here because a tail quantile
   needs more support than an affine map). Cells
   below the minimum, and cells unknown at evaluation
   time, use the pooled tau0, and are listed in
   `fallback_cells`. A pooled fit needs at least the
   same minimum over all benign windows; below it the
   estimator raises `InsufficientShadowDataError`
   and returns no tau0 at all. A guessed tau0 from
   a handful of windows would be worse than none,
   because it would look fitted while being noise.

4. **The fit reports what the threshold costs, not
   just the threshold.** Every `Tau0Fit` carries the
   in-sample benign trigger rate at the fitted tau0
   (all reasons), the tau0-only rate, the other-reason
   rate, and the spoof Tier 0 recall: the fraction of
   spoof windows whose LLR exceeds tau0, which is the
   recall the LLR reason alone contributes before the
   other reasons and Tier 1 are considered. Spoof
   recall is None when the export holds no spoof
   windows; tau0 fitting is benign-only by design,
   and a benign-only export is usable. A bootstrap
   interval (default 200 resamples, percentile
   method, paired LLR and flags, caller-supplied
   seed for reproducibility) bounds the benign
   trigger rate. The interval is reported, never
   used to move the threshold: shrinking tau0 to
   chase a bootstrap bound would be fitting to the
   resamples.

5. **Evaluation is separate and holdout-shaped.**
   `evaluate_tau0` takes rows and a tau0 per cell
   (or one tau0 for all cells, plus a pooled value
   for unknown cells) and reports the benign trigger
   rate, the tau0-only rate, the spoof Tier 0 recall
   and miss rate, and whether the target is met. It
   refuses to evaluate a cell whose tau0 is missing
   and no pooled value was supplied, naming the
   cell, rather than silently counting those windows
   as untriggered. It imposes no minimum sample
   count: a holdout of any size can be reported, and
   its size is in the report, so a rate from 12
   windows cannot be mistaken for one from 12,000.

6. **Shadow records convert to rows without new
   labels.** `rows_from_shadow_records` takes
   `ShadowWindowRecord` objects (ADR-018) and an
   aligned sequence of operator labels, and derives
   `other_triggered` from the decision reasons
   `changepoint`, `requested_action`, and
   `random_audit`, and `is_first_window` from
   `window_index == 0`. The `first_window` reason is
   not double-counted as an other reason. A length
   mismatch between records and labels raises; a
   record cannot be labelled by position silently.
   The cell defaults to `"unknown"` unless the
   caller supplies one cell or one per record: the
   shadow record carries no channel cell, and none
   is invented from the CSCF score.

7. **A script fits from an operator export, and from
   nothing else.** `scripts/fit_tau0.py` reads a
   JSONL file, one labelled window per line, fits
   with `fit_tau0`, and prints a JSON report. It
   refuses to run without an input file and
   generates no synthetic windows: there is no
   `--synthetic` flag and no default dataset. It
   exits 2 when the fit is infeasible (the report
   is still printed, so the other-reason rate that
   blocks adoption is visible), 1 on insufficient
   data or malformed input, and 0 on a feasible fit.
   Exit 0 means the estimator ran, not that the
   threshold is adopted: adoption is the operator's
   decision, on held-out evidence, and the script
   says so in its output. The fitted tau0 is a
   configuration value the operator applies to
   `CascadeConfig` / `ShadowConfig`; no default in
   the codebase moves in this slice.

## Consequences

Tau0 can now be fitted honestly from the first
labelled benign shadow export, per cell, with the
other trigger reasons charged against the same
budget and the failure modes (too few windows,
other reasons already over target) reported as
findings rather than hidden by a threshold. What
cannot yet be claimed: any fitted tau0 value, any
trigger rate on real traffic, or any windowed Tier 1
accuracy. The neutral default of 0.0 remains in
place until an operator fits and adopts a value on
held-out evidence. The kill-criteria check in
`evaluate_cascade` (ADR-016) is unchanged and still
needs Tier 1 scores for every window offline; this
slice fits the trigger operating point only.

## Verification

Tests in `tests/test_tau0.py` use synthetic LLR
distributions with known ground truth, following
the cascade and calibration test pattern. They
cover: hand-computed order-statistic thresholds
including ties and the zero-budget edge; budget
consumption by other reasons and first windows;
infeasibility when other reasons alone exceed the
target, with no tau0 returned; per-cell fits, the
pooled fallback, and unknown-cell evaluation;
insufficient-data refusal with the counts stated;
invalid rows (non-finite LLR, bad label) rejected;
bootstrap interval bounds and seed determinism;
the shadow-record adapter, including the length
mismatch and the first-window derivation; and the
script's refusal to run without an input file.
The full core suite must stay green. No licensed
ASVspoof data is touched, no model is downloaded,
and no live call is scored.

Follow-ups, not in this slice: windowed Tier 1
re-measurement on labelled 2 s windows (which the
fitted tau0's trigger decisions make measurable);
per-cell Tier 1 calibration on held-out window
scores; the 7-day shadow gate G7, run with a
fitted tau0 adopted on held-out evidence; BOCPD
replacing the CUSUM proxy and the factorial state
replacing the SDTG proxy in the other-reason
budget, which will change the other-reason rate
this estimator charges.
