# ADR-026: Channel Passport wired into the pipeline

## Status

Accepted (2026-12-05). Implements the ADR-025
follow-up: wiring the Channel Passport into
the pipeline so the cell is estimated per
call instead of configured. This slice
delivers the estimation wiring only: the
pipeline runs one Channel Passport beside
CSCF, feeds its cell, support score, and
abstention flag into shadow window
records, and exposes the passport history
for telemetry. It changes no live decision
path: CSCF stays the production fusion,
the cascade trigger is unchanged, no
threshold is fitted or adopted, and
abstention is recorded, not enforced.
No fitted map ships, and no reference
point is fitted, because no labelled
channel traffic exists yet.

## Context

The Channel Passport is built (ADR-007)
but has never run inside the pipeline:
no passport is estimated per call, and
no serve route supplies one. ADR-025
adopted fitted per-cell calibration in
the shadow observer, but the cell still
travels as one configured label for the
whole pipeline instance, defaulting
every window to "unknown", which is the
pooled map whatever channel carried the
call. The passport emits a cell every
500 ms from the audio itself, so the two
halves can now meet: a window recorded
under a fitted calibrator can carry the
cell the audio actually travelled on.

Three facts shape the wiring, and all
three are recorded rather than assumed
away.

First, the passport must see the audio
before the preprocessor. The preprocessor
bandlimits to 300 to 3400 Hz and
normalises the peak whenever no channel
twin is configured, which is the normal
serve path. A passport fed from
post-preprocessor frames would measure
the preprocessor's filter, not the
channel: every call would look
narrowband, companding evidence would be
smoothed away, and the bandwidth that
catches upstream transcoding would be
gone. The tap is therefore the raw input
to `push_audio`, at its native sample
rate, before resampling, bandlimiting,
and normalisation. The cost is stated
plainly below: when a channel twin is
configured for lab simulation, the twin
runs inside the preprocessor, so the raw
tap sees the pre-twin source, not the
simulated channel, and the passport cell
describes the source. That is the honest
limit of this slice, not a claim about
twin channels.

Second, a configured cell the operator
knows must win over an estimate. ADR-025
defines `shadow_cell` as a configured
label for a trunk or test rig whose
channel is known. Overwriting it with a
blind estimate would throw away known
truth and would change the behaviour
ADR-025 tested, where a pipeline
configured with `shadow_cell="pstn"`
labels every window "pstn". The
precedence is therefore: a configured
cell other than "unknown" labels every
shadow window, exactly as in ADR-025;
the passport cell labels a window only
when the configured cell is "unknown".
Before the first passport emission a
window is "unknown", as before. The
passport still runs and is still
recorded when a configured cell wins,
so its support score and abstention
flag are visible on the record beside
the configured cell; only the cell
label is not overwritten.

Third, the passport cadence and the
window cadence differ and must not be
confused. The passport emits every
500 ms; a shadow window completes every
2 s. A window therefore carries the
latest passport emission at the moment
it completes, not a passport computed
over the window, and not an average of
the four emissions inside it. Averaging
cells or support scores would invent a
channel that carried no part of the
call. The record carries the cell, the
support score rho, and the abstention
flag of that latest emission, so a
reader can tell exactly which 500 ms
vector a window was labelled from, and
can see when no emission existed yet
(rho and flag are None).

## Decision

1. **The pipeline owns one passport per
   call.** `ShieldCallPipeline` holds a
   `ChannelPassport` constructed from
   the configuration's declared codec
   and rate, or with neither when none
   is configured. `push_audio` feeds the
   raw input to it in hop-sized slices
   (one hop at the input sample rate),
   so a large chunk emits every complete
   500 ms window in order instead of
   only the first, and a small streaming
   chunk behaves the same. Each emitted
   vector is appended to a per-call
   history and becomes the latest
   passport. `reset` discards the
   passport, its buffer, its history,
   and, once audio has been fed,
   runtime envelope notes, and builds
   a fresh one from the configuration,
   so no channel state crosses calls. A sample-rate change
   mid-call rebuilds the buffered
   passport under the new rate rather
   than mixing rates in one window;
   emissions already made are kept in
   the history. `PipelineConfig` gains
   `passport_enabled` (default True),
   `passport_declared_codec`, and
   `passport_declared_rate`. With
   `passport_enabled` False the pipeline
   behaves exactly as in ADR-025: no
   passport runs, no history exists,
   and shadow windows carry the
   configured cell only.

2. **Envelope data arrives through
   explicit pipeline methods, and
   reverts on reset.**
   `note_channel_envelope(declared_codec,
   declared_rate)` and
   `note_channel_packets(total, lost,
   concealed)` forward to the
   passport's `note_envelope` /
   `note_packets`, so a caller that
   knows the wire codec or the packet
   counts can supply them without
   waiting for serve-route wiring. Both
   are no-ops when the passport is
   disabled, so callers need not branch.
   Runtime envelope notes are per-call:
   once audio has been fed, the next
   `reset` reverts the declared codec
   and rate to the configured values,
   so a codec noted for one call never
   labels the next. A note made before
   any audio is fed is a note for the
   next call, so it survives the reset
   that starts that call (which is what
   `stream` does) and is carried into
   the fresh passport. The serve ingest
   routes do not call these methods in
   this slice, and no `MediaFrame`
   provenance is forwarded yet; that
   is a follow-up, stated in
   Consequences. Until it lands, the
   only declared codec a serve call
   carries is one the operator put in
   the pipeline configuration.

3. **Shadow windows carry the passport
   evidence.** `ShadowWindowRecord`
   gains `passport_rho` and
   `passport_out_of_support`, both None
   when no passport has been emitted
   yet or the passport is disabled.
   `ShadowObserver.observe_frame` gains
   the same two optional arguments; a
   rho outside [0, 1] or non-finite is
   refused at the boundary, like the
   BOCPD posterior, because a
   mis-scaled support score recorded
   as evidence would be worse than
   none. The pipeline passes the
   latest passport's rho and its
   `is_out_of_support()` flag (the
   ADR-007 default rho_min of 0.25) on
   every frame, and passes the
   passport's cell only under the
   precedence in item 2 of Context.
   The observer records what it is
   handed and decides nothing: the
   cell, rho, and flag never touch
   the trigger, the factorial state,
   or the CSCF risk on the record, and
   a fitted calibrator still maps the
   record's cell exactly as in
   ADR-025. The stale comments in
   `shadow.py` and `pipeline.py`
   saying the passport is not wired
   are updated to describe this
   wiring.

4. **The passport is visible without
   the shadow observer.**
   `PipelineEvent` gains `passport`,
   the latest vector emitted up to
   that frame, or None. The pipeline
   exposes `last_passport` and
   `passport_history` (a copy, in
   emission order) for telemetry
   under TDD section 5.2 item 4; the
   vectors carry no audio. History is
   kept whether or not shadow is
   enabled, because the channel
   evidence is useful on its own, and
   because a caller that disables
   shadow should not silently lose
   the passport it asked for. With
   shadow disabled and the passport
   enabled, windows do not exist and
   nothing is labelled; the history
   is the whole record.

5. **Abstention stays a report.**
   `passport_out_of_support` on a
   record means the latest passport
   fell below the ADR-007 support
   threshold. Nothing in this slice
   suppresses acoustic evidence,
   changes a tier, or stops a call
   on that flag; the caller decides,
   as ADR-007 requires. Likewise no
   gate weight is computed in the
   pipeline: the channel-expert
   mixture does not exist yet, and
   the passport's `gate_weights`
   helper remains the gate signal
   for when it does.

## Alternatives considered

**Feeding the passport from
post-preprocessor frames.** Rejected:
the bandlimit and normalisation erase
the evidence the passport measures,
as stated in Context. The raw tap is
the only honest one available in the
pipeline.

**Running the passport inside the
shadow observer.** Rejected: the
observer is fed one hop at a time and
owns window decisions, not continuous
audio or envelope data. The pipeline
already owns the audio tap and the
configuration, and the observer's
per-window cell argument from ADR-025
is the existing seam; this slice uses
it instead of inventing a second one.

**Overwriting a configured cell with
the estimate.** Rejected: it discards
known truth and breaks the ADR-025
contract for known trunks. The
precedence rule keeps both sources
honest about which one labelled a
window.

**Averaging passport vectors over a
window.** Rejected: a mean of cells is
not a cell, and a mean support score
hides the one out-of-support half
second that should be visible. The
latest emission is the record.

## Consequences

Shadow records from a pipeline with
no configured cell now carry a cell
estimated from the call's own audio,
with its support score and abstention
flag, so the ADR-023 fitted maps can
be applied per estimated cell instead
of pooled for every call, and the
ADR-021/ADR-022 adapters carry the
estimated cell forward without the
operator re-supplying one. What cannot
yet be claimed: any fitted map, any
held-out spread reduction, any effect
on live verdicts, any abstention
enforcement, or any cell estimate on
a live serve call, since the serve
routes do not yet forward envelope
data and no live call has been run.
The first real estimate on live
traffic needs the serve-route follow-up
and an operator decision on the
evidence, as before.

Follow-ups, not in this slice:
forwarding `MediaFrame` source codec,
rate, and packet-gap counts from the
ingest routes into the pipeline's
envelope methods, so a serve call's
declared codec and loss are real
envelope data instead of configuration;
a speaker-embedding source feeding
VoiceContinuity (ADR-024 follow-up);
fitting the BOCPD hazard, window, and
prior on labelled splice sets; input
randomisation and disagreement
handling (TDD section 6.9); a serve
endpoint exposing the held-out
calibration report; the first real run
on labelled window scores and the
first real adoption decision.

## Verification

Tests in `tests/test_passport_pipeline.py`
use synthetic audio with known ground
truth, following the passport and
shadow-wiring test patterns. They
cover: the observer recording rho and
the abstention flag and refusing an
out-of-range rho; the pipeline
estimating `clean_wideband` from
wideband burst audio fed at 16 kHz
and labelling shadow windows with it;
a configured declared codec labelling
windows `opus_wideband`; a configured
`shadow_cell` winning over the
estimate while rho is still recorded;
packet counts noted before a call
labelling the first passport
`high_loss`; a runtime envelope note
reverting to the configured codec on
reset, with no channel state crossing
calls; the passport disabled leaving
the pipeline exactly as in ADR-025;
CSCF risk scores identical with the
passport on and off on the same audio;
and passport history, last passport,
and event passports present and in
order. The full core suite must stay
green. No licensed ASVspoof data is
touched, no model is downloaded, and
no live call is scored.
