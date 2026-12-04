# ADR-025: Adopting a fitted calibration in the shadow observer (TDD sections 5, 6.6, 15.4, Table 31)

## Status

Accepted (2026-12-04). Implements the ADR-023
follow-up: adopting a fitted calibration in the
shadow observer, so shadow records can carry
per-cell calibrated LLRs under the fitted maps.
This slice delivers the adoption wiring only:
a loader for a fitted maps file, a per-window
cell on the shadow record, and observer-side
application of the fitted maps to Tier 1 scores
that arrive uncalibrated. It changes no live
decision path: CSCF stays the production
fusion, no threshold is fitted or adopted by
this slice itself, and no fitted map ships in
the repo, because no labelled window scores
exist yet. A fitted map can only come from a
real run of the ADR-023 script, on labelled
data, with the fit and evaluation sets
call-disjoint, and inventing one from
synthetic scores would be exactly the
fabrication this ADR refuses.

## Context

ADR-023 fitted per-cell Tier 1 calibration
and measured it on held-out window rows, and
its item 5 made the fitted maps serialisable
"so a fitted calibration can be saved by the
script, inspected, and loaded back for the
scorer's existing calibrator injection".
That injection exists on the scorer
(`Phase8Tier1Scorer` accepts any object with
`llr(cell, score)`), but it takes one fixed
cell per scorer instance, while a call's
channel cell is a property of the audio, not
of the scorer: the Channel Passport
(ADR-007) emits a cell per 500 ms of audio,
and the shadow observer (ADR-018) scores
windows across a whole call. The two halves
have never met in the running system. A
shadow record still carries no cell at all,
so the ADR-021 adapters that turn shadow
records into window rows must be handed
cells from outside, defaulting every record
to "unknown", which is the pooled map for
every window whatever channel carried it.
And the observer has no way to receive a
fitted calibration, so a fitted map, once
it exists, has nowhere to be adopted.

Three facts shape the adoption, and all
three are recorded rather than assumed
away.

First, calibration must be applied exactly
once. The scorer already applies its own
calibrator when one was supplied to it, and
returns `calibrated` True with the fitted
LLR. Applying the observer's fitted maps
over that result would double-calibrate:
the second map would treat calibrated LLRs
as if they were raw scores, the same error
ADR-023 refuses on rows that already carry
an LLR. The observer therefore applies its
maps only to scores that arrive
uncalibrated, and a scorer-calibrated
result is kept as scored, with its source
recorded. Configuring both a scorer
calibrator and an observer calibrator is
an operator error; it is not refused at
construction, because the observer cannot
know what calibrator a lazily constructed
scorer carries until it scores, but the
scorer result wins and the double
application never happens.

Second, a fitted map must be loaded
fail-closed. An operator who asks for
calibration and gets silent uncalibrated
scores has a shadow run that looks
calibrated in its reports and is not. A
missing file, a malformed file, or a map
that fails the ADR-023 validation must
therefore refuse to start the pipeline,
naming the file, rather than running
uncalibrated. The loader accepts exactly
the two formats the codebase already
writes: the `PerCellCalibrator` serialisation
from ADR-005/ADR-023 item 5, and the
`Tier1Calibration` report from the
ADR-023 script, which carries that same
serialisation under its "calibrator" key.
Anything else is refused, by the same
validation `from_dict` already performs:
finite maps, a present pooled map, and
fallback cells that map to the pooled map.

Third, the cell is a property of the
window, and the pipeline does not yet
estimate it. The Channel Passport is built
(ADR-007) but is not wired into the
pipeline: no passport is estimated per
call, and no serve route supplies one.
This slice does not wire the passport in;
that is a separate slice with its own
estimation cadence and envelope questions.
Instead the cell travels the way the
trigger threshold travels: the operator
supplies one configured cell for the
pipeline instance (a trunk or test rig
whose channel is known), the observer
carries a default cell, and a direct
caller of the observer may supply a
different cell per window. The default
is "unknown", which the calibrator maps
to the pooled map under the ADR-005 rule,
so a pipeline with no configured cell
behaves exactly as before when no
calibrator is supplied, and honestly
pooled when one is. A window whose cell
is supplied per call overrides the
default for that window only. No cell is
ever inferred from audio in this slice,
and the record carries the cell it was
scored under, so downstream adapters no
longer need to be handed cells from
outside to know it.

## Decision

1. **A loader for fitted maps, in the
   ADR-023 module.** `tier1_calibrator_
   from_dict` unwraps a `Tier1Calibration`
   report (its "calibrator" key) or
   accepts a `PerCellCalibrator`
   serialisation directly, and rebuilds
   it through `PerCellCalibrator.from_dict`,
   so the ADR-023 validation is the only
   validation. `load_tier1_calibrator`
   reads one JSON file and returns the
   calibrator, raising `ValueError`
   naming the path on a missing file,
   malformed JSON, or a refused map.
   The loader lives in
   `shieldcall/eval/tier1_calibration.py`,
   beside the fit it loads; it imports
   nothing new and touches no live path.

2. **The shadow record carries its cell
   and its calibration source.**
   `ShadowWindowRecord` gains `cell`
   (default "unknown") and
   `tier1_calibration_source` ("none",
   "scorer", or "shadow") plus
   `tier1_calibration_error`, None
   unless applying the observer's maps
   failed. The source says which
   calibration, if any, produced the
   record's LLR, so a report reader can
   tell a scorer-calibrated LLR from an
   observer-calibrated one and from an
   uncalibrated score, without guessing
   from the presence of an LLR alone.

3. **The observer applies its fitted
   maps, once, on the worker thread.**
   `ShadowObserver` accepts an optional
   `tier1_calibrator` (any object with
   `llr(cell, score)`) and
   `set_tier1_calibrator` installs one
   after construction, mirroring
   `set_tier1_scorer`. `ShadowConfig`
   gains `default_cell`, validated
   non-empty, and `observe_frame` gains
   an optional `cell` argument that
   overrides it for one window. When a
   scored window returns, the worker
   keeps a scorer-calibrated result as
   scored (source "scorer"); otherwise,
   when an observer calibrator is
   present, it computes the LLR from the
   record's cell, requires it finite,
   and marks the record calibrated with
   source "shadow". A calibrator that
   raises, or returns a non-finite LLR,
   leaves the score in place,
   uncalibrated, with the error recorded
   on the record: a failed calibration
   must never lose a score or invent an
   LLR. With no calibrator anywhere the
   record is unchanged from ADR-018.
   Calibration never touches the
   trigger, the factorial state, or the
   CSCF risk on the record.

4. **The pipeline adopts a fitted map
   only when the operator says so.**
   `PipelineConfig` gains
   `shadow_tier1_calibration_path`
   (default None) and `shadow_cell`
   (default "unknown"). When a path is
   given, the pipeline loads it at
   construction through the ADR-023
   loader and hands the calibrator to
   the shadow observer; a missing or
   refused file raises at construction,
   so the pipeline never runs
   uncalibrated under an operator's
   calibration request. When no path is
   given, no calibrator is loaded and
   no default moves. The cell is passed
   as the observer's default cell, so
   every window of the pipeline is
   labelled with the configured cell.
   The scorer factory is unchanged: the
   pipeline does not inject a scorer
   calibrator, so the observer is the
   one place a fitted map is adopted
   and the double-calibration guard in
   item 3 is the only calibration path
   in a pipeline run.

5. **Downstream adapters read the
   record's cell.** `rows_from_shadow_
   records` in `windowed_tier1.py` and
   `gate_rows_from_shadow_records` in
   `shadow_gate.py` use the record's
   cell when no cells are supplied,
   instead of defaulting every record
   to "unknown"; an explicitly supplied
   cells argument still wins, exactly
   as before, so existing callers are
   unchanged. Records built before this
   slice carry no cell attribute, and
   the adapters fall back to "unknown"
   for those, through `getattr`. The
   tau0 adapter is unchanged in this
   slice: it fits on Tier 0 LLRs, not
   Tier 1 scores, and its cell argument
   keeps its existing meaning.

## Consequences

A fitted calibration, once it exists
from a real ADR-023 run, can be adopted
in shadow by naming its file in the
pipeline configuration and the channel
cell the run was recorded on. Shadow
records then carry per-cell calibrated
LLRs under the fitted maps, with the
cell and the calibration source on the
record, and the ADR-021/ADR-022
adapters carry them forward without
the operator re-supplying cells. What
cannot yet be claimed: any fitted map,
any held-out spread reduction, any
effect on live verdicts, or any per-call
cell estimate. The first real adoption
needs the first real ADR-023 run, a
labelled window export, and an operator
decision on the held-out evidence plus
the shadow gate. On this lab machine
that run cannot happen: no labelled
window rows exist, no model is present,
and the tests prove the wiring on
synthetic scores with known ground
truth, as in every slice before this
one.

## Verification

Tests in `tests/test_shadow_calibration.py`
use synthetic scores with known ground
truth, following the shadow-wiring and
calibration test patterns. They cover:
the loader accepting both file formats
and refusing a missing file, malformed
JSON, and a tampered map; the observer
applying a fitted calibrator per window
cell, with the pooled map for "unknown"
and the source recorded as "shadow"; a
scorer-calibrated result kept as scored
with source "scorer" and the observer
maps never applied over it; no
calibrator leaving records uncalibrated
exactly as in ADR-018; a failing
calibrator keeping the score
uncalibrated with the error recorded;
an empty cell refused; the default cell
from configuration used when no
per-window cell is supplied; the
pipeline refusing a bad calibration
path at construction and wiring a good
one to its observer; and the windowed
and gate adapters reading the record's
cell when no cells are supplied while
an explicit cells argument still wins.
The full core suite must stay green. No
licensed ASVspoof data is touched, no
model is downloaded, and no live call
is scored.

Follow-ups, not in this slice: wiring
the Channel Passport into the pipeline
so the cell is estimated per call
instead of configured; a speaker-embedding
source feeding VoiceContinuity (ADR-024
follow-up); fitting the BOCPD hazard,
window, and prior on labelled splice
sets; input randomisation and
disagreement handling (TDD section
6.9); a serve endpoint exposing the
held-out calibration report; the first
real run on labelled window scores and
the first real adoption decision.
