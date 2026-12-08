# ADR-029: Speaker-embedding source feeding VoiceContinuity (TDD section 6.7)

## Status

Accepted (2026-12-08). Implements
ADR-024 follow-up (a): a
speaker-embedding source feeding
`VoiceContinuity` from the same
early SSL layers as Tier 1, pooled
over 1 s. This slice delivers the
source and the 1 s streaming feed
that calls it, with the reference
and zeroizing rules of ADR-024
item 2 verified through the
existing `VoiceContinuity`
interface. It changes no live
decision path: CSCF stays the
production fusion, the pipeline
and shadow are untouched, the
CUSUM alarm stays the
change-point source, and no
fitted hyperparameter, no kappa
threshold, and no splice-set AUC
ships, because no labelled splice
traffic exists yet and the
discrimination of the embedding
is unmeasured.

## Context

TDD section 6.7 defines the form
exactly and little else. A compact
speaker embedding e_t, "from the
same early SSL layers, pooled
over 1 s", is compared with a
call-local reference e-bar formed
from the first 6 s of far-end
speech, with kappa_t = cos(e_t,
e-bar). The reference is P1 data:
session memory only, never
compared across calls, zeroized
at hang-up (invariant I5). It
answers whether this is still the
same voice as earlier in this
call, never who the speaker is.
BOCPD then runs on the joint
stream y_t = (l_ac_t, kappa_t).

ADR-024 built the detector and
the continuity interface, and
stated plainly that no
speaker-embedding source existed
in the live path: the acoustic
scorer carries a STRF feature
vector, not an SSL embedding, and
the Phase 8 backbone is not
loaded by the pipeline. Voice
continuity was therefore built as
a caller-supplied embedding
interface, and no live feed was
wired until an embedding source
exists. The 2026-12-07 session
skipped this item for the same
reason, judging that building an
encoder would need a model choice
and a human decision.

That judgement is revisited here,
because the encoder already
exists in the repo and the model
choice is already made. The
Phase 8 Tier 1 scorer
(`Phase8Tier1Scorer`, ADR-016)
loads a truncated wav2vec2
encoder, layers 1 to 4, from the
local Hugging Face cache only,
never downloading, and returns
hidden-state statistics: one row
per hidden state, each row the
time mean and time standard
deviation concatenated. The
Phase 8 head (`phases/phase8/
model8.npz`) is fitted on those
rows, layers 1 to 4. The same
backbone, the same truncation,
and the same per-window
normalisation can therefore
serve both consumers: the head
reads mean and standard
deviation, and the speaker
embedding reads the time mean.
No new model is chosen, no model
is downloaded, and no new
dependency is added in this
slice. What TDD does not specify
is which pooling statistic the
embedding is, whether it is
normalised, the minimum audio a
step needs, or what happens when
the backbone is absent. Those
are ADR-029 parameters, stated
in the Decision, not TDD
quotations.

Three facts shape this slice,
and all three are recorded
rather than assumed away.

First, this machine has no torch
and no backbone cache, so the
real backbone path cannot be
exercised here. The source must
fail closed where the backbone
is absent, exactly as Tier 1
does, and must be tested through
the same injected-embedding seam
Tier 1 is tested through. A
slice that can only be verified
by downloading a model would
not be verified at all.

Second, the embedding's ability
to tell one voice from another
is unmeasured. Early SSL layers
carry spoof evidence (TDD
section 6.5, Phase 8), which is
not the same claim as carrying
speaker identity, and a cosine
that separates synthetic test
vectors says nothing about real
voices. This slice is a
mechanism: it produces the
embedding TDD specifies, in the
shape `VoiceContinuity`
consumes. Whether kappa
discriminates a handoff is a
measurement for splice sets,
under the ADR-024 kill
criterion, and no claim is made
here.

Third, the frozen-reference
reading of ADR-024 stands. TDD
calls the reference "running"
and formed from the first 6 s;
ADR-024 reads it as fixed once
the first 6 s are in, because a
reference that keeps absorbing
the new voice would erase the
change the detector must
report. This slice does not
re-read that choice; it feeds
the interface as built.

## Decision

1. **One backbone, two
   consumers.** `Phase8Tier1Scorer`
   gains a public
   `hidden_statistics(samples,
   sample_rate)` method returning
   the (1 + max layer) by (2 x
   hidden width) array its
   private embed step already
   produced: row 0 the embedding
   output, rows 1 and up the
   transformer layers, each row
   the time mean followed by the
   time standard deviation.
   `score_window` is refactored
   onto it with no behaviour
   change: the same validation,
   the same upsampling, the same
   head arithmetic. The injected
   `EmbedFn` layout is unchanged,
   so existing tests and injected
   fakes keep working. The
   returned array is a copy, so a
   caller cannot mutate the
   scorer's next score. A second
   backbone loader is not built:
   two loaders would diverge on
   truncation, normalisation, or
   cache policy, and the
   divergence would be silent.

2. **The embedding is the
   time mean, concatenated over
   the early layers, unit
   normalised.** `SslSpeakerEmbeddingSource`
   wraps a scorer. Its layers
   default to the scorer's head
   layers (1 to 4 from the Phase
   8 head file) and may be any
   non-empty subset of them; row
   0 and layers the scorer does
   not carry are refused, and
   duplicates are refused, so a
   source cannot silently score
   a layer the head never saw.
   For each selected layer the
   source takes the first half of
   the hidden-statistics row, the
   time mean, and concatenates
   the layers in ascending order.
   The standard-deviation half is
   not used: it is within-step
   variability, the head's input,
   not the pooled representation
   TDD calls for. The
   concatenated vector is L2
   normalised to unit length, so
   the embedding contract is
   explicit and no layer
   dominates by magnitude; the
   normalisation does not change
   kappa, since
   `VoiceContinuity` takes a
   cosine. The dimension is
   fixed per source (layers x
   hidden width, 3072 for the
   default four layers at width
   768) and a dimension change
   across calls is refused. A
   zero-norm embedding is
   refused: its cosine is
   undefined, and the same rule
   already holds in
   `VoiceContinuity`. The
   pooling statistic, the
   layer set, and the
   normalisation are ADR-029
   parameters, provisional until
   splice evidence says
   otherwise, not TDD quotations.

3. **Sample-rate and length
   rules mirror the scorer.**
   Only 8000 Hz and 16000 Hz are
   accepted; other rates are
   refused, never silently
   resampled by the source. The
   scorer's existing 8 kHz to
   16 kHz upsampling inside
   `hidden_statistics` is the
   only resampling, and it is
   the scorer's existing
   behaviour, not new work.
   Windows shorter than 0.5 s
   are refused, as the scorer
   refuses them. The streaming
   feed calls the source only on
   full 1 s steps of speech, so
   the 0.5 s floor is a guard,
   not an operating point.
   Non-finite, empty, or
   multi-dimensional audio is
   refused.

4. **Fail-closed, no substitute
   evidence.** When torch,
   transformers, or the backbone
   cache is absent, the scorer
   raises `Tier1UnavailableError`
   and the source propagates it:
   no fallback embedding is ever
   produced. The STRF 64-D
   feature vector is not
   substituted: it is spoof
   evidence, not a speaker
   representation, and
   substituting it would change
   what kappa means while keeping
   its name. A source built from
   a model path
   (`from_model_path`) reads
   the head file through the
   scorer and raises the same
   error when the file is missing
   or unreadable. Construction
   never loads the backbone: the
   load stays lazy, on the first
   scored step, from the local
   cache only.

5. **The stream feeds
   `VoiceContinuity` on 1 s
   steps of far-end speech.**
   `SpeakerContinuityFeed` owns
   a 1 s `WindowBuilder`
   (speech-only, as in the
   cascade: non-speech frames
   contribute nothing, so a step
   is 1 s of far-end speech, not
   1 s of wall time) and a
   `VoiceContinuity` with the
   ADR-024 defaults (6 s
   reference, 1 s steps, both
   configurable together: the
   builder window and the
   continuity step are the same
   duration). `observe` returns
   the kappa for a completed
   step, or None while the
   reference is forming and for
   steps that produce no kappa.
   A source outage latches, as
   a Tier 1 outage latches in
   shadow (ADR-018): the first
   `Tier1UnavailableError` sets
   `unavailable_reason`, later
   steps return None without
   calling the source again, and
   no score is invented. A
   data-dependent failure of one
   step (a zero-norm embedding,
   a dimension change) skips
   that step and is counted, not
   latched: it says nothing
   about the next step. `reset`
   discards any partial step,
   zeroizes the continuity
   reference through
   `VoiceContinuity.reset`, and
   keeps the latched outage,
   because a missing backbone
   stays missing across calls.
   The feed is synchronous and
   has no thread: one backbone
   pass per second of speech
   must not run on the 10 ms
   cadence, so callers run it
   off the cadence (an offline
   run, or a shadow worker)
   until its cost is measured.
   That cost is unmeasured in
   this slice: no backbone runs
   on this machine, and no CPU
   figure is claimed.

6. **Embeddings are session
   memory only.** The source
   returns a fresh array per
   step and retains nothing.
   The feed retains no embedding
   after `VoiceContinuity`
   consumes it; the continuity
   object retains only the
   pending reference steps and
   then the frozen reference
   mean, as ADR-024 specifies.
   Nothing is written to disk,
   nothing is logged, and no
   embedding or reference is
   compared across calls or
   across instances. `reset`
   zeroizes the reference and
   drops the pending steps and
   the partial audio buffer.

7. **No wiring, no threshold,
   no verdict.** The pipeline
   and shadow are untouched by
   this slice. No kappa is
   recorded on a shadow record,
   no BOCPD observation is
   formed, and no change-point
   source changes: forming
   y_t = (l_ac_t, kappa_t) per
   window and updating BOCPD
   needs the window LLR beside
   the 1 s kappas and the fitted
   hyperparameters of ADR-024
   item 3, both of which are
   follow-ups. No kappa
   threshold is set and no AUC
   is reported, because no
   splice set exists to measure
   either. The source is the
   mechanism the live feed will
   use; it is not evidence that
   the feed works on real calls.

## Alternatives considered

**A separate backbone loader in
the new module.** Rejected: the
loader, the truncation, the
normalisation, and the
local-cache-only policy would
exist twice, and the two copies
would diverge silently. One
loader, exposed through
`hidden_statistics`, keeps the
policy in one place.

**Mean and standard deviation
concatenated as the embedding.**
Rejected: the standard
deviation over a 1 s step
measures how much the voice
varied inside the step, not the
voice itself. The head uses
both statistics to score
spoofing; the speaker embedding
uses the pooled mean TDD
specifies.

**STRF features as the
embedding.** Rejected: the 64-D
STRF vector is built to
separate human from synthetic
speech. Calling its cosine a
voice-continuity score would
keep the name kappa and change
its meaning, and a handoff
between two human voices would
be invisible to it by design.

**A dedicated speaker encoder
(ECAPA-TDNN or similar).**
Rejected for this slice: a new
dependency, a model download, a
training-data question, and a
speaker-verification claim all
need a human decision and none
is needed to build the TDD
form, which specifies the same
early SSL layers Tier 1 already
loads. A dedicated encoder
remains an option if splice
evidence shows the SSL mean
does not discriminate voices;
it is not assumed here.

**Wiring the feed into shadow
now, with the provisional BOCPD
hyperparameters.** Rejected:
the hyperparameters are
unfitted (ADR-024 item 3) and
the kill criterion is
unmeasured, so a recorded
posterior would look like
evidence while resting on
neither. The wiring waits for
the splice measurement, as
ADR-024 follow-ups (b) and (c)
require.

## Consequences

The embedding source exists as
a tested mechanism: a caller
with a backbone in its local
cache can produce 1 s pooled
embeddings from layers 1 to 4
and feed `VoiceContinuity`
without building an encoder or
choosing a model. What cannot
yet be claimed: any kappa
value on a real call, any
handoff discrimination, any
BOCPD AUC, any trigger rate,
any CPU cost, or any effect on
a verdict. The first real kappa
still needs a machine with
torch and the cached backbone,
and the first judgement of the
embedding still needs labelled
splice sets.

Follow-ups, in order: (a)
measuring kappa discrimination
and the BOCPD AUC on labelled
splice sets, under the ADR-024
kill criterion (AUC at least
0.75); (b) fitting the BOCPD
hazard, window, and prior on
those sets; (c) the live BOCPD
feed into shadow, forming y_t
per window from the window LLR
and the 1 s kappas, once (a)
and (b) hold; (d) measuring the
per-step backbone cost on
reference hardware; (e)
re-reading the frozen-reference
choice against splice evidence
(ADR-024 item 9f). Nothing in
this slice pre-empts any of
these, and none of them is
claimed done.

## Verification

Tests in
`tests/test_speaker_embedding.py`
use synthetic hidden-state
rows with known ground truth,
through the real scorer's
injected-embedding seam, plus a
fake scorer where the seam
cannot express the case. They
cover: the embedding taking the
time-mean half of each selected
layer row and ignoring the
standard-deviation half, the
layer order and the unit norm,
the default four-layer
dimension and a two-layer
subset, refusal of layer 0, of
a layer the scorer does not
carry, of duplicates, and of an
empty layer set; refusal of a
bad sample rate, a short
window, non-finite and empty
audio, and a zero-norm
embedding; refusal of a
dimension change across calls;
`hidden_statistics` returning
the rows `score_window` scores
and a copy the caller cannot
mutate into the next score;
`from_model_path` failing
closed on a missing head file;
the feed returning None for the
first six 1 s steps and kappa
1.0 for the same voice and -1.0
for the opposite voice after
the reference, non-speech hops
not advancing a step, a source
outage latching after one call
with the reason recorded, a
skipped zero-norm step not
latching the outage, and reset
discarding a partial step,
zeroizing the reference, and
keeping the latched outage;
and the real backbone path
failing closed on this machine
(no torch, no cache) through
the scorer, verified by the
existing missing-backbone test
and by construction of the
source over the real head file
with no embed function. The
full core suite must stay
green. No licensed ASVspoof
data is touched, no model is
downloaded, and no live call is
scored.
