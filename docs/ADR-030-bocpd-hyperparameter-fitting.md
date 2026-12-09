# ADR-030: Fitting the BOCPD hazard, window, and prior on labelled splice sets

## Status

Accepted (2026-12-09). Implements
ADR-024 follow-up (b) as a
procedure, not as a result: the
fitting and held-out evaluation
of the BOCPD hazard, change
window, and prior strength on
labelled splice sets, judged
against the TDD Table 31 kill
criterion. It changes no live
decision path: CSCF stays the
production fusion, the CUSUM
alarm stays the change-point
source, the cascade and shadow
defaults stay at the ADR-024
provisional values, and no
fitted hyperparameter, no
splice-set AUC, and no live
BOCPD feed ships in this slice,
because no labelled splice set
exists yet.

## Context

ADR-024 built the BOCPD detector
with provisional numbers and
said so plainly: hazard 0.01,
change window 2, and a weak
Normal-Gamma prior (kappa 1,
alpha 1, beta 1, mean 0) per
dimension. TDD section 6.7
specifies the recursion and
none of the numbers. ADR-029
then supplied the speaker
embedding the detector consumes,
and closed with the same order
this slice follows: measure
discrimination on splice sets,
fit the hyperparameters on
those sets, and only then wire
the live feed into shadow.

The labels the splice export
carries are call-level only: 1
for a spliced call, 0 for a
call with no change. No export
format in the repo carries a
change time, and none is
invented here. The hazard
therefore cannot be estimated
as a rate of labelled changes,
and the prior cannot be fitted
by maximum likelihood on
labelled run lengths, because
the run lengths are unobserved.
What the available labels do
support is discriminative
fitting: choose the
configuration whose per-call
scores best separate spliced
calls from unchanged calls, and
judge the choice on calls it
did not see. That is the
procedure this ADR specifies.

Three facts shape it, and all
three are recorded rather than
assumed away.

First, fitting and reporting on
the same calls is optimistic by
construction. A grid search
that has seen the evaluation
calls will pick the
configuration that flatters
them. The fit set and the
evaluation set must therefore
be disjoint by call, checked
here and refused when they
overlap, in the ADR-023
pattern. Call-disjointness is
necessary, not sufficient: the
sets must also be held out
from the data the backbone was
trained on, which no module
can verify from the rows
alone. That part is the
operator's attestation, carried
verbatim, never assumed.

Second, the change window
changes which sequences can be
scored. A sequence of w steps
or fewer cannot be scored at
all (ADR-024 item 7), so a
larger window excludes more
sequences. Comparing
configurations over different
subsets would let a window
win by excluding the calls it
scores worst. The evaluable
set is therefore fixed once,
for the whole grid, by the
largest window in it: every
sequence at or below that
length is excluded and
counted, and every candidate
is scored on exactly the
sequences that remain.

Third, a grid search over a
discriminative score will
always return a winner, even
on noise. A winner chosen on
a handful of calls, or on one
class only, is not evidence.
The procedure therefore
requires a minimum number of
calls of each class in each
set, refuses single-class
sets, and reports the fitted
configuration beside the
ADR-024 defaults on the same
held-out calls, so a fit that
does not beat the defaults is
visible as such. A held-out
AUC below 0.75 keeps CUSUM
as the change-point source
and records the negative
result; it does not promote
BOCPD.

## Decision

1. **The grid is three
   ADR-030 parameters, and
   nothing else is fitted.**
   `fit_bocpd` searches hazard,
   change window, and one prior
   strength. The strength sets
   both `prior_kappa` and
   `prior_alpha` to the same
   value, leaving the prior
   means at 0 and the prior
   betas at 1. One strength
   parameter, not two, because
   kappa and alpha both
   control how hard the prior
   resists the first
   observations, and fitting
   them separately on
   call-level labels would
   chase noise in a direction
   the labels cannot resolve.
   Prior means and betas are
   not fitted: they are
   per-dimension values the
   call-level labels cannot
   identify, and fitting them
   would tune the detector to
   the mean LLR and kappa of
   the fit set rather than to
   change points. The
   run-length cap (200) is
   computational, not fitted.
   The default grid is hazard
   (0.005, 0.01, 0.02, 0.05),
   change window (1, 2, 3),
   and prior strength (0.5,
   1.0, 2.0, 5.0): 48
   configurations, including
   the ADR-024 defaults. The
   grid is an ADR-030
   parameter, stated here,
   not a TDD quotation, and
   the operator may narrow or
   widen it through the lab
   script. Every value in it
   is validated, duplicates
   are removed, and an empty
   grid is refused.

2. **One evaluable set for
   the whole grid.** Sequences
   of length at or below the
   largest window in the grid
   are excluded before any
   candidate is scored, counted
   as too short, and never
   scored as no-change. The
   remaining sequences are
   scored by every candidate
   through the existing
   `evaluate_bocpd` procedure:
   the per-call score is the
   largest h_t after the first
   w steps, at the candidate's
   own window. All sequences
   in a set must share one
   observation dimension: the
   TDD joint stream is
   (Tier 0 LLR, kappa), and a
   set mixing dimensions has
   no single detector to fit.
   Mixed dimensions are
   refused.

3. **A minimum of 20 calls
   of each class per set.**
   The fit set and the
   evaluation set each need at
   least 20 spliced and 20
   unchanged sequences after
   the too-short exclusion,
   or the procedure raises
   `InsufficientBocpdDataError`
   and returns no
   configuration. 20 is an
   ADR-030 parameter, matching
   the ADR-022 gate minimum
   of 20 per class. A
   single-class set has no
   AUC and cannot choose
   between configurations; it
   is refused, not reported
   with a pretended winner.

4. **The winner is the
   highest fit AUC, with
   stated tie-breaks, and
   the defaults are reported
   beside it.** Candidates are
   ordered by fit AUC
   descending. Exact ties are
   broken, in order, by the
   higher detection rate at
   the 0.5 threshold, the
   lower false-alarm rate,
   and the smaller distance
   to the ADR-024 defaults
   (window distance, then
   log hazard distance, then
   log strength distance),
   so that on evidence that
   cannot distinguish
   configurations the
   provisional values win
   rather than an extreme of
   the grid. The ordering is
   deterministic: the same
   fit set and grid always
   return the same winner.
   The fit report carries
   every candidate in that
   order, the fitted
   configuration, and the
   ADR-024 default
   configuration scored on
   the same fit set, so the
   selection is auditable
   rather than a single
   number.

5. **Held-out judgement is
   separate, disjoint, and
   attested.** `evaluate_bocpd_fit`
   fits on one set and
   measures the winner on a
   second set that must be
   disjoint by `sequence_id`.
   An overlap is refused,
   naming the ids. A sequence
   with no id cannot be
   proved disjoint, so
   unnamed sequences are
   refused in this function,
   naming the count; the
   single-set evaluator keeps
   its looser rule. The
   held-out report carries
   the winner's AUC,
   detection, and false-alarm
   rates, the defaults'
   report on the same calls,
   and the AUC difference
   between them. The kill
   criterion passes only
   when the held-out AUC is
   at least 0.75, the TDD
   Table 31 value. A
   `held_out_from_training`
   attestation is carried
   verbatim and reported,
   never inferred. No
   configuration is installed
   by this procedure: the
   fitted values are
   returned, never applied.

6. **A lab script over
   operator-labelled exports
   only.** `scripts/fit_bocpd.py`
   reads `--fit` and `--eval`
   JSONL exports in the
   `evaluate_bocpd.py` format
   (one labelled call per
   line, `label` and
   `observations`, with
   `sequence_id`), generates
   no data, and refuses to
   run without both files.
   It accepts `--hazards`,
   `--change-windows`, and
   `--prior-strengths` to
   narrow or widen the grid,
   `--min-per-class`, and
   `--held-out-attested`.
   Exit 0 means the procedure
   ran, not that BOCPD passes
   or that the fitted values
   are adopted; exit 1 means
   insufficient, overlapping,
   or malformed input, and no
   report or config file is
   written on failure. The
   optional `--config-out`
   file carries the fitted
   configuration with the
   fit and held-out AUCs and
   an explicit `adopted:
   false` marker. No default
   in the codebase moves
   from the script's output.

7. **No new dependency, no
   fitted value, no live
   path.** The procedure uses
   the existing detector and
   evaluator, NumPy only. It
   is deterministic for a
   fixed pair of exports and
   grid: no random draws, no
   sampling, no seed. The
   cascade default tau0 stays
   0.0, the shadow default
   stays the CUSUM latch, and
   no fitted hazard, window,
   or prior is adopted,
   because no labelled splice
   set exists yet to fit
   them on.

8. **Follow-ups, in order.**
   (a) Measuring kappa
   discrimination and the
   BOCPD AUC on labelled
   splice sets, running this
   procedure on real exports.
   (b) The live BOCPD feed
   into shadow, forming y_t
   per window from the window
   LLR and the 1 s kappas,
   once (a) holds and the
   held-out AUC reaches
   0.75. (c) The agent belief
   update consuming h as TDD
   section 9.1 specifies,
   once the posterior is
   measured. (d) Re-reading
   the frozen-reference
   choice and the single
   prior-strength parameter
   against splice evidence.
   Nothing in this slice
   pre-empts any of these,
   and none of them is
   claimed done.

## Alternatives considered

**Fitting on the fit AUC
alone, with no held-out set.**
Rejected: a grid winner
reported on the calls it was
chosen on is optimistic by
construction, and the ADR-023
pattern already shows the
honest form. The held-out
set is required, not
optional.

**Bayesian optimisation or
random search over the
hyperparameters.** Rejected:
the search would be harder
to audit and harder to
reproduce exactly, and the
grid is small enough to
enumerate. The cost is
stated plainly: the default
grid multiplies the
evaluator's cost by 48, and
an operator with a large
export narrows the grid
first.

**Fitting the hazard by
counting labelled changes.**
Rejected: the export carries
no change times, so there is
nothing to count. Inventing
change times from the scores
would fit the detector to
itself.

**Fitting prior means and
betas per dimension.**
Rejected: call-level labels
cannot identify them, and
the fit would tune to the
fit set's mean LLR and kappa
rather than to change
points. They stay at the
ADR-024 defaults.

**Wiring the fitted
configuration into the
cascade or shadow now, with
the provisional values as a
placeholder.** Rejected: the
provisional values are
unfitted, and a recorded
posterior from them would
look like evidence while
resting on neither a fit
nor a measurement. The
wiring waits for the splice
measurement, as ADR-024
follow-ups (b) and (c)
require.

## Consequences

The fitting procedure exists
as tested code: an operator
with labelled splice exports
can run it, see every
candidate in selection order,
see the defaults on the same
held-out calls, and judge the
kill criterion without
touching a default. What
cannot yet be claimed: any
fitted hazard, window, or
prior, any splice-set AUC on
real calls, any trigger rate
on real traffic, or any
effect on a verdict. The
CUSUM alarm stays in the
pipeline and in shadow as the
working change-point source
until the splice evidence in
ADR-024 item 7 says
otherwise.

## Verification

Tests in `tests/test_bocpd_fit.py`
use synthetic sequences with
known change points, following
the `test_bocpd.py` pattern.
They cover: the winner and
the held-out criterion on
separated synthetic sets; the
default 48-configuration grid
running to completion; grid
validation and duplicate
removal; the uniform
too-short exclusion counted
once for the whole grid; the
minimum-per-class and
single-class refusals; fit
and evaluation overlap
refused by `sequence_id`, and
unnamed sequences refused;
mixed observation dimensions
refused; tie-breaking that
returns the ADR-024 defaults
when every configuration
separates perfectly; the
fitted configuration carrying
the chosen prior strength in
both `prior_kappa` and
`prior_alpha`; and the lab
script end to end on
synthetic exports (exit 0
with `adopted: false`, exit 1
with no files written on
insufficient input, and
refusal to run without both
files). The full core suite
must stay green. No licensed
ASVspoof data is touched, no
model is downloaded, and no
live call is scored.
