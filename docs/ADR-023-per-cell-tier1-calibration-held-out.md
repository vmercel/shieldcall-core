# ADR-023: Per-cell Tier 1 calibration on held-out window scores (TDD sections 5, 6.6, 15.4, Table 31)

## Status

Accepted (2026-12-02). Implements the ADR-021
follow-up and the ADR-020 follow-up: per-cell
Tier 1 calibration fitted on held-out window
scores. This slice delivers the fit-and-evaluate
procedure, the calibrator serialisation it needs,
and a lab script that runs it over row exports.
It changes no live decision path: CSCF stays
the production fusion, no threshold is fitted
or adopted, no default moves, and no fitted map
ships in this slice, because no labelled window
scores exist yet. A fitted map can only come
from a real run of the script in this ADR, on
labelled data, with the fit and evaluation sets
call-disjoint, and inventing one from synthetic
scores would be exactly the fabrication this
ADR refuses.

## Context

ADR-005 fitted per-cell affine LLR maps, but
only as a mechanism: its calibrator was fitted
and reported on the same synthetic scores, and
its acceptance criterion (the per-codec actDCF
spread must narrow without pooled minDCF
rising) was demonstrated on a constructed
case, not measured. ADR-021 then measured
Tier 1 on labelled 2 s windows, but its rows
carry a fitted LLR only when some calibrator
already produced one: the evaluator never
fits one. So the two halves have never met.
A Tier 1 score on a 2 s window still has no
fitted per-cell calibration, and the shadow
gate (ADR-022) still has no held-out
calibration evidence to judge, because its
held-out attestation covers the export it
judges, not a fit performed on it.

Three facts shape the procedure, and all three
are recorded rather than assumed away.

First, fitting and evaluating on the same
windows is optimistic by construction. An
affine map fitted by minimising Cllr will
always look calibrated on the data that
fitted it, and a per-cell map fitted on few
windows will look better still, because it
has more freedom to chase the fit set. The
fit and the evaluation therefore need
separate row sets, and the separation must
be by call, not by window: windows from one
call share a speaker, a channel, and a
recording, so a window-level split leaks the
call into both sides. Call-disjointness is
checkable from the rows themselves, and this
procedure checks it and refuses an overlap,
naming the calls. Call-disjointness is
necessary, not sufficient: the rows must
also be held out from the data the scorer
was trained on, which no module can verify
from the rows alone. That part stays an
operator attestation, in the ADR-022
pattern, reported verbatim and never
assumed.

Second, a raw Tier 1 score is a spoof logit,
not an LLR (ADR-016 item 6, ADR-021). The
fit must therefore start from uncalibrated
scores. Rows that already carry a fitted
LLR already have a calibrator, and fitting
a second affine map over the first map's
output would double-calibrate: the second
fit would treat calibrated LLRs as if they
were raw scores. This procedure refuses
rows that already carry an LLR, naming the
calls, instead of silently re-fitting them.

Third, the per-cell claim needs a baseline
that isolates it. Comparing per-cell
calibration against uncalibrated scores
proves only that calibration helps, which
ADR-005 already establishes; it says
nothing about per-cell maps versus one
global map. The evaluation therefore
measures the same held-out rows three ways:
uncalibrated (EER and minDCF only, as in
ADR-021), calibrated with the single pooled
map applied to every cell, and calibrated
with the per-cell maps. The TDD section 5
criterion is then checkable on the held-out
set: the per-cell actDCF spread against the
pooled actDCF spread, and the pooled
minDCF against the pooled map's pooled
minDCF. Pooled minDCF can move under
per-cell maps, because different slopes per
cell can reorder the pooled scores, so
"without raising pooled minDCF" is a real
check, not a formality. The 20% spread
reduction used here is an ADR-023
parameter, stated as such: TDD Table 31
fixes the criterion in words (narrow the
spread without raising pooled minDCF) and
this ADR fixes the number it is judged
against, rather than quoting a number the
TDD does not print in the material read
for this slice.

## Decision

1. **One evaluator module, no pipeline
   change.** The procedure lives in
   `shieldcall/eval/tier1_calibration.py`.
   It imports the ADR-005 calibrator and
   the ADR-021 evaluator only, so it cannot
   change a live verdict. It takes labelled
   `WindowScoreRow` sets, not live calls,
   and returns fitted maps plus held-out
   reports. Labels are the operator's in
   every case, as in ADR-020 and ADR-021.

2. **Fit on the fit set only, with the
   ADR-005 support rule.** `fit_tier1_
   calibration` groups the fit rows by cell
   and fits a `PerCellCalibrator` with the
   ADR-005 minimum of 20 trials of each
   class per cell (overridable). Cells
   below the minimum fall back to the
   pooled map and are listed in
   `fallback_cells`, visibly, exactly as
   in ADR-005. The fit set must hold both
   classes overall, or no map is returned:
   a single-class fit would leave the
   pooled map uninformative (0, 0) and the
   held-out actDCF meaningless, so the
   module raises
   `InsufficientCalibrationDataError`
   stating the counts, following the
   ADR-020 pattern, instead of returning
   a pretended calibration. The fit
   report carries, per cell, the fitted
   map and the in-sample Cllr of the
   fitted LLRs, labelled `fit_cllr`:
   in-sample Cllr is evidence about the
   fit, never a held-out claim, and the
   name says so.

3. **Held-out evaluation is call-disjoint
   and provenance-checked, or it refuses.**
   `evaluate_tier1_calibration` takes a
   fit set and an evaluation set. It
   refuses when a call identifier appears
   in both sets, naming the overlapping
   calls; when the two sets carry
   different model SHA-256 values, since
   pooling scores across models is
   meaningless (the ADR-021 rule); when
   either set carries a fitted LLR
   already (item 2 of the Context); or
   when a (call_id, window_index) pair
   repeats inside one set, since a
   duplicated window would double-count.
   The evaluation carries
   `call_disjoint: True` as a checked
   fact, and `held_out_from_training` as
   the operator's attestation, default
   False, reported as given. A held-out
   report without the attestation is a
   call-disjoint measurement, not a
   training-held-out one, and the report
   does not pretend otherwise.

4. **Three reports over the same held-out
   rows, one criterion.** The evaluation
   applies the per-cell maps to the
   evaluation rows, applies the pooled map
   alone to a second copy, and measures
   all three copies (per-cell, pooled-only,
   uncalibrated) with `measure_windowed`
   under the same DCF parameters, so the
   three reports are directly comparable
   and carry the same per-cell, pooled,
   and call-weighted views ADR-021
   defines. It reports the actDCF spread
   for the per-cell and pooled-only
   calibrations, the relative spread
   reduction, and the pooled minDCF delta
   (per-cell minus pooled-only). The
   criterion is met when the spread
   reduction is at least 20% and the
   pooled minDCF delta is not positive
   (a 1e-12 tolerance guards binary
   float noise, in the ADR-020 pattern).
   When either spread is unavailable
   (fewer than two two-class cells on
   the held-out set) the criterion is
   None, not False: an unmeasurable
   criterion is not a failed one. The
   spread comparison has one known
   limit, stated here so it is not
   rediscovered as a surprise: when the
   cell shifts are so large that the
   pooled fit collapses, the pooled-only
   actDCF saturates at the ceiling in
   every cell and its spread is near
   zero, leaving nothing for per-cell
   calibration to narrow. In that case
   the spread reduction is honestly
   negative or unavailable, and the
   Cllr and minDCF comparisons in the
   same report are the evidence. The
   evaluation also reports the G2 pooled
   check from ADR-005 (pooled actDCF
   within 10% of pooled minDCF) on the
   per-cell held-out report, so the gate
   evidence is in the same place. Meeting
   the criterion adopts nothing: the
   maps are returned, not installed, and
   no default in the codebase moves.

5. **Fitted maps are serialisable, and
   loadable only as saved.** The
   `PerCellCalibrator` gains `to_dict`
   and `from_dict` (maps, pooled map,
   fallback cells, minimum class count),
   so a fitted calibration can be saved
   by the script, inspected, and loaded
   back for the scorer's existing
   calibrator injection
   (`Phase8Tier1Scorer` accepts any
   object with `llr(cell, score)`).
   `from_dict` validates finite maps, a
   present pooled map, fallback cells
   that are among the mapped cells and
   equal to the pooled map, and refuses
   anything else, so a hand-edited file
   cannot silently become a different
   calibration. Serialisation is the
   only new surface: no serve endpoint,
   no pipeline wiring, and no fitted map
   is checked into the repo.

6. **A script fits and evaluates over row
   exports, and nothing else.**
   `scripts/fit_windowed_calibration.py`
   reads two JSONL files of
   `WindowScoreRow` objects in the
   `to_dict` format the ADR-021 script
   writes with `--rows-out`: `--fit` and
   `--eval`, both required. It generates
   no data, has no synthetic mode, and
   refuses to run without both files.
   `--held-out-attested` records the
   operator's attestation that both sets
   are held out from scorer training;
   without it the report carries False.
   On success it prints the evaluation
   report (fit detail, the three
   held-out reports, the spread and
   minDCF comparison, the criterion, the
   G2 check, `adopted: False`) and, when
   `--calibration-out` is given, writes
   the fitted maps file. Exit 0 means
   the procedure ran, not that the maps
   are adopted. Exit 1 on insufficient,
   overlapping, or malformed input, with
   no report and no maps file written:
   a failed fit must not leave a stale
   maps file looking like a result.
   Adoption is the operator's decision,
   on this held-out evidence plus the
   shadow gate, applied as an explicit
   calibrator to the scorer; no default
   moves from this script's output.

## Consequences

Per-cell Tier 1 calibration is now fittable
and measurable on held-out window scores,
in one procedure, with the leakage checks
a window-level split would miss and the
pooled baseline the per-cell claim needs.
What cannot yet be claimed: any fitted
map, any held-out spread reduction, any
Cllr improvement, or any effect on live
verdicts. The first real run of the script,
on labelled rows with the scorer present,
is the first moment a fitted map exists.
On this lab machine that run cannot happen:
no labelled window rows exist, and the
tests prove the procedure on synthetic
rows with known ground truth.

## Verification

Tests in `tests/test_tier1_calibration.py`
use synthetic scores with known ground
truth, following the calibration, tau0,
and windowed Tier 1 test pattern. They
cover: a two-cell case where per-cell
maps recover the cell shifts, the pooled
fallback for a low-support cell, and the
in-sample fit Cllr bound; fit refusal on
empty, single-class, pre-calibrated, and
duplicate-window inputs, and on mixed
model provenance; application of the maps
preserving row fields and refusing
pre-calibrated rows; evaluation refusal
on call overlap (naming the calls), on
model mismatch, and on pre-calibrated
evaluation rows; the held-out spread
narrowing against the pooled-only
baseline with pooled minDCF not raised,
and the criterion met on the constructed
case and None when the spread is
unavailable; calibrator serialisation
round-tripping, including rejection of a
tampered fallback map; and the script end
to end on row exports, including the
maps file, the attestation flag, and the
overlap failure writing no files. The
full core suite must stay green. No
licensed ASVspoof data is touched, no
model is downloaded, and no live call is
scored.

Follow-ups, not in this slice: BOCPD
replacing the CUSUM proxy (TDD section
6.7) and the change-point posterior
entering the trigger; adopting a fitted
calibration in the shadow observer, so
shadow records can carry per-cell
calibrated LLRs under the fitted maps;
input randomisation and disagreement
handling (TDD section 6.9); a serve
endpoint exposing the held-out
calibration report; the first real run
on labelled window scores.
