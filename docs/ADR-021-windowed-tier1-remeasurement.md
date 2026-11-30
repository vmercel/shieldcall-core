# ADR-021: Windowed Tier 1 re-measurement (TDD section 6.5, Table 31)

## Status

Accepted (2026-11-30). Implements the second half of
ADR-016 follow-up (b) and the ADR-020 follow-up: the
windowed Tier 1 re-measurement on labelled 2 s windows.
This slice delivers the evaluator, the shadow-record
adapter, and a lab script that scores operator-labelled
clips through the same window builder and scorer the
shadow path uses. It changes no live decision path:
CSCF stays the production fusion, no threshold is
fitted or adopted, no default moves, and no windowed
accuracy number ships in this slice, because no
labelled window scores exist yet and the lab machine
cannot run the real scorer (torch and the backbone
cache are absent). A windowed number can only come
from a real run of the script in this ADR, on labelled
data, with the scorer present, and inventing one from
synthetic scores would be exactly the fabrication
this ADR refuses.

## Context

Phase 8 measured the truncated wav2vec2 encoder at
11.78% pooled EER and 0.442 min t-DCF on the full
ASVspoof 2021 LA evaluation (148,176 trials). That
number describes whole clips scored offline, under
the Phase 8 protocol (silence trimmed, clips capped
at 4 s, per-clip normalisation). The cascade scores
something else: fixed 2 s slices of far-end speech,
no silence trim, per-window normalisation (ADR-016
item 5). The whole-clip figure says nothing about
2 s windows, and ADR-016 forbids quoting it for
windowed scores. Until now nothing measured the
windowed form at all, even though Table 31 fixes the
cascade kill criteria against always-on Tier 1, and
the shadow gate (G7) needs windowed Tier 1 accuracy
as evidence before any live use.

ADR-020 fitted tau0 from benign shadow traffic, so
the trigger operating point is now measurable. What
remains unmeasured is what Tier 1 does on the windows
the cascade escalates, and what it would have done
on the windows it skips. The evaluator in ADR-016
(`evaluate_cascade`) already needs Tier 1 scores for
every window offline to compute the cascade miss
rate against always-on Tier 1. This slice supplies
the measurement that feeds it: window scores with
labels, reported with the ADR-005 metrics (EER,
minDCF, actDCF, Cllr, Cllr-min), per cell, pooled,
and against whole-clip scores on the same calls
where the operator supplies them.

Three facts shape the procedure, and all three are
recorded rather than assumed away.

First, a raw Tier 1 score is a spoof logit, not an
LLR (ADR-016 item 6). EER and minDCF are invariant
to monotone transforms, so they are valid on raw
scores, evaluated on the sigmoid posterior. Actual
DCF and Cllr are not: they judge the threshold and
the calibration the system actually uses, so they
are reported only when every row carries a fitted
calibrated LLR, and are absent otherwise, with the
reason stated. A raw score is never fed to actDCF
or Cllr as if it were an LLR.

Second, pooled window metrics are window-weighted:
a long call contributes more windows than a short
one, so one talkative call can dominate the pooled
EER. The report therefore carries a second view
alongside it, one score per call (the mean window
score), labelled as the call-weighted view. Neither
view is hidden, and neither is presented as the
other.

Third, two evidence sources must give comparable
numbers. Operator-labelled clips scored offline by
the script, and labelled shadow records from the
ADR-018 observer, are different paths to the same
kind of row: a window, a label, a Tier 1 score.
Both flow through the one evaluator in this ADR,
so a windowed number from either source means the
same thing. Shadow records carry no label and no
call identifier, and none is inferred: labels are
the operator's, aligned by position, and the call
identifier is supplied by the caller, one call per
batch of records. Unscored shadow records (no
scorer, outage, dropped, or still pending) are
counted as excluded with their reasons, never
counted as untriggered or as zero scores.

## Decision

1. **One evaluator module, no pipeline change.**
   The procedure lives in
   `shieldcall/eval/windowed_tier1.py`. It imports
   nothing from the pipeline, the serve layer, or
   the shadow observer at runtime except the
   record type it adapts, so it cannot change a
   live verdict. It takes labelled rows, not live
   calls: a `WindowScoreRow` carries a call
   identifier, a window index, a label (0 bona
   fide, 1 spoof), a Tier 1 score (the
   uncalibrated spoof logit), an optional fitted
   calibrated LLR, a channel cell, optional
   whole-clip score and LLR for the same call,
   and the model SHA-256 when known. Labels are
   the operator's in every case.

2. **The score basis is all-or-nothing, and mixed
   rows are refused.** Either every row carries a
   calibrated LLR, or none does. A mixture would
   leave actDCF and Cllr defined on some windows
   and meaningless on others, and a pooled number
   over such a mixture would mean nothing. The
   evaluator raises on a mixture, naming the
   rows, rather than silently dropping the LLRs
   or the scores. When LLRs are present, the
   report carries the full ADR-005 set (EER,
   minDCF, actDCF, Cllr, Cllr-min) per cell and
   pooled, with the best-to-worst actDCF spread.
   When only scores are present, the report
   carries EER and minDCF (on the sigmoid
   posterior, which preserves the ordering), and
   actDCF, Cllr, and Cllr-min are None with
   `calibration` reported as
   `"uncalibrated scores"`. The EER threshold is
   an oracle threshold in both cases: no
   operating threshold is fitted, shipped, or
   implied by this slice.

3. **Empty and single-class inputs are refused,
   with the counts stated.** An EER over one class
   is undefined, and a report over zero windows
   would be an empty claim. The evaluator raises
   `InsufficientWindowDataError` when the row set
   is empty or holds only one class, stating how
   many rows and calls it saw. A single cell
   holding only one class is not a refusal: its
   row carries None for the metrics that need
   both classes (the per-cell pattern of
   ADR-005), and it is excluded from the actDCF
   spread, while the pooled row is still
   reported when both classes are present
   overall.

4. **Whole-clip comparison is paired, or absent.**
   When the operator supplies whole-clip scores,
   the evaluator deduplicates them by call:
   every window of a call must carry the same
   clip value and the same label, or the input
   is refused as inconsistent. The comparison
   covers the calls present in both the window
   set and the clip set, and reports the three
   counts (windowed calls, clip calls, compared
   calls) so a comparison over a subset cannot
   be mistaken for one over all calls. Clip
   scores are whole-clip scores supplied by the
   operator, under whatever protocol produced
   them; the evaluator does not re-score clips,
   and the report does not claim the clip
   numbers are the Phase 8 protocol numbers.
   The clip metrics use the same score-basis
   rule as the window metrics (item 2). When no
   clip score is supplied for any call, the
   comparison is absent, not zero.

5. **Shadow records convert to rows without new
   labels.** `rows_from_shadow_records` takes
   `ShadowWindowRecord` objects (ADR-018), an
   aligned sequence of operator labels, one
   call identifier for the batch, and optional
   cells, and returns the scored rows plus an
   exclusion count by reason. Only records with
   a Tier 1 score become rows; a record with an
   unavailability reason, a dropped flag, or no
   score yet is excluded and counted under that
   reason. A length mismatch between records and
   labels raises; a record cannot be labelled by
   position silently. The calibrated LLR is used
   only when the record is marked calibrated;
   otherwise the row carries the score alone, so
   the all-or-nothing rule of item 2 is decided
   by the records themselves. The cell defaults
   to `"unknown"` unless the caller supplies
   one cell or one per record: the shadow record
   carries no channel cell, and none is invented
   from the CSCF score.

6. **A script scores labelled clips, and nothing
   else.** `scripts/measure_windowed_tier1.py`
   reads a JSONL manifest, one labelled clip per
   line (`path`, `label`, optional `cell`), loads
   each clip at 8 kHz with the existing audio
   loader, frames it at 25 ms with a 10 ms hop,
   decides speech per frame with the standalone
   streaming VAD, feeds the newest hop of each
   speech frame to the same `WindowBuilder` the
   cascade uses, and scores each completed 2 s
   window with a `Phase8Tier1Scorer` built from
   the `--model` file. The framing and the VAD
   are reported in the output, because they are
   not the live path's acoustic speech decision:
   this is an offline re-measurement, and its
   windows are VAD-gated offline windows. A
   partial trailing window is discarded and
   counted, never scored short, exactly as
   ADR-016 defines. Calls with no completed
   window are counted and named by path. The
   script refuses to run without `--input` and
   `--model`, generates no data, and has no
   synthetic mode. When the scorer is
   unavailable (torch, the backbone cache, or
   the model file missing), the script exits 1
   with the reason, and writes no report and no
   rows: a partial or empty result must not look
   like a measurement. On success it prints a
   JSON report (provenance, counts, window
   metrics, per-cell rows, the call-weighted
   view, dropped partial samples) and, when
   `--rows-out` is given, writes the scored rows
   as JSONL for the cascade evaluator and the
   per-cell calibration fit. Exit 1 on
   insufficient data or malformed input, with
   the counts in the printed report. Exit 0
   means the measurement ran, not that any
   windowed accuracy claim is adopted: adoption
   is the shadow gate's decision, on held-out
   evidence.

7. **No new dependency, no serve change.** The
   evaluator uses NumPy and the ADR-005 metrics
   only. The script uses the existing audio
   loader, VAD, window builder, and scorer, plus
   the standard library. The serve layer is
   untouched: exposing windowed measurements on
   an endpoint is a follow-up, not part of a
   measurement slice.

## Consequences

Windowed Tier 1 accuracy is now measurable, in
one procedure, from labelled clips or from
labelled shadow records, with the calibration
status, the weighting, and the clip comparison
stated instead of smoothed over. What cannot yet
be claimed: any windowed EER, minDCF, actDCF, or
Cllr value; any comparison with the 11.78%
whole-clip figure, which describes a different
scoring protocol; or any effect on live verdicts.
The first real run of the script, on labelled
data with torch and the backbone cache present,
is the first moment a windowed number exists.
On this lab machine that run cannot happen: the
script fails closed, and the tests prove it
does, with an injected scorer standing in for
the backbone everywhere else.

## Verification

Tests in `tests/test_windowed_tier1.py` use
synthetic scores and synthetic audio with known
ground truth, following the cascade, calibration,
and tau0 test pattern. They cover: perfect
separation and chance-level scores on the
evaluator, with hand-checked EER values;
calibrated rows reporting actDCF, Cllr, and
Cllr-min while uncalibrated rows report None
for those fields; mixed score and LLR rows
refused; empty and single-class inputs refused
with the counts stated; per-cell rows with a
single-class cell carrying None metrics while
the pooled row still reports; clip comparison
pairing, inconsistent clip values refused,
and subset comparisons reporting all three
call counts; the call-weighted mean-score view
differing from the window-weighted view on a
constructed case; the shadow-record adapter,
including exclusion reasons, the length
mismatch, and the calibrated flag deciding the
score basis; the script end to end on synthetic
wav files with an injected scorer, including
window counts, dropped partial samples, zero-
window calls, and the rows file; and the script
failing closed with the real scorer where torch
is absent, writing no report and no rows. The
full core suite must stay green. No licensed
ASVspoof data is touched, no model is
downloaded, and no live call is scored.

Follow-ups, not in this slice: per-cell Tier 1
calibration fitted on held-out window scores
(the rows this slice exports feed the ADR-005
calibrator); the 7-day shadow gate G7, run with
a fitted tau0 adopted on held-out evidence;
BOCPD replacing the CUSUM proxy and the
change-point posterior entering the trigger;
input randomisation and disagreement handling
(TDD section 6.9); a serve endpoint exposing
windowed measurements; the first real run on
licensed ASVspoof data with the scorer present.
