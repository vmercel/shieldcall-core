# ADR-022: Seven-day shadow gate G7 (TDD section 11.2)

## Status

Accepted (2026-12-01). Implements the G7 release
gate of TDD v2.0 section 11.2: at least 7 days
scored in shadow, with disagreement against the
incumbent reviewed. This slice delivers the gate
evaluator, the shadow-record adapter, and a lab
script that runs the gate over an operator-labelled
export. It changes no live decision path: CSCF
stays the production fusion, no threshold is
fitted or adopted, no default moves, and a gate
verdict is not a promotion. Promotion still needs
every other gate in TDD Table 22 (G1 to G6 and
G8) plus a human sign-off, none of which this
slice claims or checks. No shadow traffic exists
yet, so no gate verdict ships in this slice: the
first real run, on labelled shadow traffic with
the scorer present, is the first moment a verdict
exists.

## Context

The shadow observer (ADR-018) records the cascade
trigger, the Tier 1 score, and the CSCF verdict
for every 2 s window, without acting on any of
them. The cascade kill criteria (ADR-016, TDD
Table 31), the windowed Tier 1 measurement
(ADR-021), and the fitted tau0 (ADR-020) each
measure one part of that record. Nothing until
now combined them into the release decision TDD
section 11.2 requires before any of it reaches a
user: a shadow run of at least 7 days, with the
places where shadow and incumbent disagree
reviewed by a human. The gate must be runnable
before the run exists, so that the run is judged
by criteria written before it is scored, not by
criteria fitted to its outcome. TDD pre-registers
the G7 criterion in one line ("at least 7 days
scored in shadow; disagreement with incumbent
reviewed"). Everything else in this ADR is a
parameter of this ADR, stated as such, not a
quotation of the TDD: the minimum evidence counts,
the unscored fraction, the held-out attestation,
and the disagreement definition.

Four facts shape the procedure, and all four are
recorded rather than assumed away.

First, a shadow export alone cannot judge the
cascade. The cascade kill criteria compare the
cascade miss rate with always-on Tier 1
(ADR-016), and always-on Tier 1 needs a score
for every window, including windows the cascade
did not trigger. The live shadow path scores
only triggered windows. The gate therefore needs
Tier 1 scores for all windows in its input: the
operator supplies them, from an offline re-score
of the same windows (the ADR-021 script's rows
file is one source), and the input states per
window whether its score came from the live
shadow worker or from that offline re-score.
A window with no score is counted, never scored
as zero, and a gate input missing scores cannot
pass, however long the run.

Second, disagreement needs a definition before
it can be reviewed. The incumbent speaks in
tiers (SAFE, SUSPICIOUS, HIGH_RISK, ABSTAIN)
and Tier 1 speaks in a score against an
operator-supplied threshold. A disagreement is
a scored window where the two point opposite
ways: CSCF SAFE with a spoof-like Tier 1 score,
or CSCF HIGH_RISK with a bona-fide-like Tier 1
score. SUSPICIOUS and ABSTAIN are not verdicts
in either direction and never disagree. The
threshold is the operator's, stated in the
report; the gate fits none. Review is an
operator attestation per disagreeing window,
not a number: the TDD criterion is that the
disagreement was reviewed, not that it was
zero. A high disagreement rate is reported in
full and does not by itself fail the gate;
an unreviewed disagreement blocks a pass.

Third, windowed accuracy has no pre-registered
pass value. TDD fixes kill criteria for the
cascade and a spread criterion for per-cell
calibration, but no windowed EER threshold for
the gate. The gate therefore reports the
ADR-021 windowed measurement (EER, minDCF, and
actDCF/Cllr/Cllr-min when the rows carry fitted
LLRs) and certifies only that the measurement
exists, on both classes, over the shadow run.
It never passes or fails on the value of the
EER, and it never quotes the 11.78% whole-clip
Phase 8 figure for 2 s windows.

Fourth, the gate judges held-out evidence. The
tau0 fit (ADR-020) and any per-cell calibration
are fitted on traffic; judging them on the same
traffic is optimistic by construction. The gate
takes the operator's attestation that the export
is held out from the fits it judges, as a whole-
export flag, and the report states it. Without
that attestation the verdict is incomplete, not
a pass. The evaluator cannot verify held-out-ness
from the rows alone, and the ADR says so rather
than pretending otherwise. The caller owns the
train, calibration, and test separation, as in
ADR-006.

## Decision

1. **One evaluator module, no pipeline change.**
   The procedure lives in
   `shieldcall/eval/shadow_gate.py`. It imports
   nothing from the pipeline, the serve layer,
   or the shadow observer at runtime except the
   record type it adapts, so it cannot change a
   live verdict. It takes labelled rows, not
   live calls: a `GateWindow` carries a call
   identifier, a window index, a wall-clock
   timestamp (epoch seconds, or an ISO 8601
   string at the script boundary), an operator
   label (0 bona fide, 1 spoof), the trigger
   decision, an optional Tier 1 score with an
   optional fitted calibrated LLR, the CSCF
   tier, a review flag, a channel cell, the
   model SHA-256 when known, whether the score
   came from the live shadow worker, and the
   unavailability reason when a triggered
   window was never scored. Labels are the
   operator's in every case; none is inferred
   from a CSCF tier or a Tier 1 score, which
   would be circular.

2. **Three verdicts, and only one of them fails.**
   The gate returns PASS, FAIL, or INCOMPLETE.
   FAIL is reserved for complete evidence that
   contradicts a kill criterion: the cascade
   check, computed over scores for every window.
   Missing evidence is INCOMPLETE, never FAIL
   and never PASS: too short a run, too few
   scored windows, scores missing, disagreements
   unreviewed, provenance unpinned, or no
   held-out attestation. An empty input and a
   duplicate (call, window) pair are input
   errors and raise, with the counts stated,
   rather than returning a verdict over bad
   data. Mixed model provenance across scored
   rows also raises: pooling scores across
   models is meaningless (ADR-021 item 2).
   Missing evidence dominates a failure: when
   any check is incomplete the verdict is
   incomplete, even if the cascade check fails
   on the partial evidence, because later days
   of a run still being gathered may change it.
   FAIL needs every check computable.

3. **Coverage is a span and a day count.**
   Coverage passes when the export spans at
   least 7 days from its first to its last
   window timestamp and holds scored windows
   on at least 7 distinct UTC dates. Both
   numbers are reported, with the first and
   last timestamps and the number of calls.
   Days inside the span with no traffic are
   reported as gap days, not failed: the TDD
   criterion is 7 days scored, not 7
   consecutive days of traffic, and a pilot
   that only runs on weekdays must not fail
   for the weekend. The span and the day count
   are the ADR-022 parameters; the 7-day
   figure itself is TDD Table 22.

4. **Minimum evidence is stated before scoring.**
   The gate needs at least 100 scored windows,
   with at least 20 scored windows of each
   class (ADR-022 parameters). Below either
   floor the verdict is incomplete, with the
   counts stated: an EER over a handful of
   windows, or over one class, would be an
   empty claim. Triggered windows that were
   never scored must be at most 20% of
   triggered windows (ADR-022 parameter);
   above that the evidence is too incomplete
   to judge, and the verdict is incomplete
   with the unscored count by reason. Windows
   the cascade did not trigger are expected
   to be unscored by the live path and do not
   count against this fraction; they count
   against the cascade check instead (item 5).

5. **The cascade check reuses ADR-016, whole.**
   When every row carries a Tier 1 score, the
   gate calls `evaluate_cascade` at the
   operator-supplied threshold and adopts its
   kill verdict: benign trigger rate at most
   0.15 and cascade miss rate within 1 point
   of always-on Tier 1 (TDD Table 31). The
   threshold is required: without it the
   cascade check is incomplete, with the
   missing threshold stated. When any row
   lacks a score, the check is incomplete,
   naming how many spoof and bona fide windows
   are unscored, because the miss gap cannot
   be computed without them. No threshold is
   fitted, shipped, or implied by this slice;
   the EER threshold of the windowed
   measurement is an oracle threshold and is
   never used here.

6. **Windowed accuracy is reported, not gated
   on value.** When the scored rows hold both
   classes, the gate calls `measure_windowed`
   and carries its report (pooled and per-cell
   rows, the call-weighted view, the clip
   comparison when supplied). The check passes
   when the measurement is computable and
   fails on nothing: no windowed EER value is
   pre-registered as a pass criterion, so none
   is invented here. When the rows are
   single-class or too few, the check is
   incomplete with the reason stated. The
   report carries the calibration status
   exactly as ADR-021 states it: actDCF, Cllr,
   and Cllr-min appear only when every row
   carries a fitted LLR.

7. **Every disagreement must be reviewed.**
   The disagreement check counts scored
   windows with a CSCF tier, classifies them
   by item 2 of the Context, and passes only
   when every disagreeing window carries
   `reviewed` true. An unreviewed disagreement
   makes the verdict incomplete, naming the
   windows, so the operator can review exactly
   what is owed. The disagreement rate, the
   counts in each direction, and the reviewed
   count are all reported; a reviewed
   disagreement is evidence examined, not a
   failure. Windows without a CSCF tier or
   without a score are excluded from the
   disagreement denominator and counted, never
   treated as agreement.

8. **Provenance and held-out status are checks,
   not footnotes.** The provenance check passes
   when every scored row carries the same model
   SHA-256; a missing SHA on any scored row
   makes the verdict incomplete, since the gate
   must pin which model it judged. The
   held-out check passes only on the
   operator's attestation (`held_out=True`);
   without it the verdict is incomplete. The
   tau0 value in force during the run, when
   the operator states it, is reported
   verbatim; when unstated, the report says
   the run used the neutral default or an
   unstated value, and no fitted value is
   claimed.

9. **Shadow records convert without new labels.**
   `gate_rows_from_shadow_records` takes
   `ShadowWindowRecord` objects (ADR-018), an
   aligned sequence of operator labels, an
   aligned sequence of wall-clock timestamps,
   one call identifier for the batch, and
   optional cells and review flags, and returns
   the gate rows plus an exclusion count by
   reason. The shadow record carries no label,
   no timestamp, and no cell, and none is
   invented: labels, timestamps, and cells are
   the caller's, aligned by position, and a
   length mismatch raises. A record Tier 1
   scored becomes a row with
   `scored_in_shadow` true; an unscored record
   becomes a row with no score and its
   unavailability reason, counted under that
   reason, so the completeness check sees it.
   The calibrated LLR is used only when the
   record is marked calibrated.

10. **A script runs the gate, and nothing else.**
    `scripts/run_shadow_gate.py` reads a JSONL
    export, one gate window per line, with the
    fields of `GateWindow.to_dict`, and prints
    a JSON report. It refuses to run without
    `--input`, generates no data, and has no
    synthetic mode. The Tier 1 threshold comes
    from `--tier1-threshold`; without it the
    cascade and disagreement checks report
    incomplete. `--held-out` is the operator's
    attestation for item 8. Exit codes: 0 when
    the gate passes, 2 when it fails on
    complete evidence, 1 when the verdict is
    incomplete or the input is invalid. Exit 0
    means the gate passed, not that anything
    is promoted: promotion needs G1 to G6 and
    G8 plus a human sign-off, and no default
    in the codebase moves from this script's
    output.

11. **No new dependency, no serve change.** The
    evaluator uses the standard library, NumPy,
    and the ADR-005, ADR-016, and ADR-021
    evaluators only. The serve layer is
    untouched: exposing the gate on an
    endpoint, and the first real shadow run,
    are follow-ups, not part of a gate slice.

## Consequences

The G7 decision is now a procedure with
pre-registered criteria, runnable before any
shadow traffic exists, instead of a judgement
to be improvised after the run. What cannot yet
be claimed: any gate verdict, any trigger rate
on real traffic, any windowed Tier 1 accuracy,
or any effect on live verdicts. The first real
run of the script, on a labelled 7-day shadow
export with always-on Tier 1 scores, held-out
attestation, and reviewed disagreements, is the
first moment a verdict exists. On this lab
machine no such export exists, and the script
has nothing to run on; inventing one from
synthetic scores would be exactly the
fabrication this ADR refuses. CSCF stays the
production fusion until G7 and every other
gate in TDD Table 22 pass and a human signs
off.

## Verification

Tests in `tests/test_shadow_gate.py` use
synthetic rows with known ground truth,
following the cascade, calibration, tau0, and
windowed test pattern. They cover: a passing
gate over 8 days with the cascade kill
criteria met and no disagreements; a failing
gate when the benign trigger rate exceeds
0.15 on complete evidence; an incomplete
verdict when the span is under 7 days, when
held-out attestation is absent, when scores
are missing for the cascade check, when a
disagreement is unreviewed (and a pass when
the same disagreement is reviewed), when the
scored evidence is too thin or single-class,
and when triggered windows are too often
unscored; the disagreement definition in both
directions, with SUSPICIOUS and ABSTAIN never
disagreeing; duplicate (call, window) pairs
and malformed rows refused; mixed model
provenance refused; the shadow-record adapter,
including exclusion reasons, length mismatches,
and the calibrated flag deciding the LLR; and
the script end to end on synthetic JSONL
exports, including exit 0 on a pass, exit 2
on a fail, exit 1 on incomplete, and refusal
without an input file. The full core suite
must stay green. No licensed ASVspoof data is
touched, no model is downloaded, and no live
call is scored.

Follow-ups, not in this slice: per-cell Tier 1
calibration fitted on held-out window scores
(the gate's windowed report feeds the ADR-005
calibrator); BOCPD replacing the CUSUM proxy
and the factorial state replacing the SDTG
proxy in the trigger; input randomisation and
disagreement handling (TDD section 6.9); a
serve endpoint exposing the gate report; the
first real 7-day shadow run, with a fitted
tau0 adopted on held-out evidence.
