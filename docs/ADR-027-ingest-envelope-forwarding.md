# ADR-027: Ingest envelope data forwarded into the pipeline

## Status

Accepted (2026-12-06). Implements the
ADR-026 follow-up: forwarding
`MediaFrame` source codec and rate
from the ingest routes into the
pipeline's envelope methods, so a
serve call's Channel Passport carries
the declared codec and rate the wire
actually used instead of only what
the operator put in the pipeline
configuration. This slice delivers
the codec and rate forwarding only.
Packet-gap counts are not forwarded:
no adapter exposes a uniform
expected-packet total from which a
loss rate could be computed honestly,
and that gap is stated in
Consequences, not papered over. It
changes no live decision path: CSCF
stays the production fusion, the
cascade trigger is unchanged, no
threshold is fitted or adopted, and
abstention is recorded, not enforced.
No fitted map ships, and no live
call has been run.

## Context

ADR-026 wired the Channel Passport
into the pipeline, but left the serve
half open in terms: "the serve ingest
routes do not call these methods in
this slice, and no `MediaFrame`
provenance is forwarded yet". The
pipeline methods exist
(`note_channel_envelope` and
`note_channel_packets`), the passport
uses a declared codec to choose its
cell, and the frame envelope already
carries `source_codec` and
`source_rate` for exactly this
purpose. Only one adapter filled
them in: the in-app fork records
"opus" and its hello rate. Every
other adapter left both fields at
their unknown defaults, even where
the protocol pins the format, and
every serve route concatenated the
frames into bare samples and called
`push_audio(samples, 8000)`, throwing
the provenance away before the
pipeline ever saw it. A Twilio call
therefore reached the passport with
no declared codec at all, and its
cell came only from bandwidth and
companding evidence, although the
`start` message had declared
`audio/x-mulaw` at 8 kHz.

Three facts shape the forwarding,
and all three are recorded rather
than assumed away.

First, the adapter owns the protocol
truth, and the serve layer must not
guess it. A codec name derived in the
serve layer from the route name
("twilio means mu-law") would be a
second, untested copy of each
protocol, drifting from the adapter
that already validates the format.
Each adapter therefore records on
its frames only the codec and rate
its own handshake pinned, and the
serve layer forwards only what the
frames carry. Where a protocol
declares no codec, the frame keeps
the unknown default, and the
passport falls back to its measured
evidence, as it does today.

Second, the envelope note must land
before the audio it describes. The
passport emits every 500 ms from
the raw tap in `push_audio`; a note
made after the first 500 ms of audio
would label the second window, not
the first, and a note made only
once at stream start would be lost
if the session was re-opened. The
seam is therefore a session method
that notes the envelope and then
pushes the audio in one call, used
by every route that pushes frames,
so no route can push audio without
noting its envelope first.

Third, packet-gap counts cannot be
derived from the frames alone. A
frame carries a `discontinuous`
flag, but the passport needs packet
counts: a total and a lost count
per window, from which it computes
a loss rate. The adapters do not
expose a uniform total. RTP streams
count datagrams, Telnyx counts a
chunk counter shared by both legs
and explicitly cannot say which leg
lost media, Vonage and FreeSWITCH
count no packets at all, and the
`lost_samples` counters mix whole
lost packets with discarded partial
buffers. Turning a discontinuous
flag into a loss rate would invent
the denominator. Loss therefore
stays unobserved on serve calls,
exactly as in ADR-026, until a
per-adapter packet-accounting
follow-up lands. Nothing in this
slice claims otherwise.

## Decision

1. **Adapters record the codec and
   rate they pinned.** Every
   `MediaFrame` carries `source_codec`
   and `source_rate` from the
   protocol handshake that produced
   it, or the unknown defaults when
   the protocol declares neither:
   Twilio records "PCMU" and 8000
   (its `audio/x-mulaw` encoding is
   G.711 mu-law, and the adapter
   already refuses anything else);
   Telnyx records its `start`
   encoding ("PCMU" or "PCMA") and
   8000; Vonage records "L16" and
   8000 (its pinned `audio/l16`
   content type, raw PCM, not a
   codec the passport maps to a
   cell); FreeSWITCH records no
   codec (its metadata declares
   only a sample rate and a mix
   type) and its declared rate;
   Amazon Connect records "L16"
   and 8000 once a fragment's
   MimeType tag has pinned them;
   the shared RTP base records a
   codec name and rate supplied at
   construction, so Asterisk
   records "PCMU" or "PCMA" for
   its ulaw/alaw format and SIPREC
   records the codec picked from
   the SDP offer, both at 8000;
   the in-app fork is unchanged
   ("opus" and its hello rate).
   The decoded `sample_rate` on
   every frame stays 8000, and
   `source_rate` never claims a
   bandwidth the decoded samples
   do not have: a 48 kHz Opus
   frame decoded to 8 kHz still
   records 48000 as its source
   rate, as the in-app adapter
   already did.

2. **The passport maps only codecs
   it knows.** No new declared-codec
   mapping is added. "PCMU" and
   "PCMA" already map to the
   `narrowband_g711` cell, and
   "opus" to `opus_wideband`. "L16"
   maps to no cell: raw PCM carries
   no codec evidence, so a Vonage
   or Amazon Connect passport falls
   through to bandwidth and
   companding, exactly as an
   undeclared call does today. An
   empty codec, as on FreeSWITCH
   frames, likewise leaves the
   cell to measured evidence, while
   the declared rate is still
   recorded on the vector. Nothing
   here invents a cell from a name
   the passport has never seen.

3. **One session seam notes the
   envelope and pushes the audio.**
   `CallSession.push_frames(frames)`
   takes the frames one route batch
   at a time, in order. An empty
   list is a no-op returning no
   events. A closed session raises,
   and a shed session returns the
   shed event, exactly as
   `push_audio` does, without
   touching the pipeline. Otherwise
   the seam notes the envelope from
   the first frame in the batch that
   carries a known codec or a known
   rate (an empty codec or a zero
   rate means unknown, never a
   guess), calling
   `pipeline.note_channel_envelope`
   with only the known parts, and
   then pushes the concatenated
   samples at the first frame's
   sample rate through `push_audio`.
   Adapters pin one format per
   stream, so batches are
   homogeneous; if a batch ever
   mixed formats, the first known
   frame wins and the rest of the
   batch is still pushed unchanged,
   so audio is never held back for
   an envelope disagreement. No
   track filtering is added: the
   caller supplies the scored leg,
   as today, and `push_frames`
   changes which frames reach the
   pipeline in no way. It does not
   consume the `discontinuous`
   flag and does not call
   `note_channel_packets`.

4. **Every frame-pushing route uses
   the seam.** The six ingest
   routes in `http_app.py` (Twilio,
   Telnyx, Vonage, Amazon Connect,
   FreeSWITCH, in-app) and the two
   standalone listeners
   (`asterisk_udp.py`,
   `siprec_sip.py`) call
   `push_frames` instead of
   concatenating samples and calling
   `push_audio` directly. Frame
   timing (`observe_frame_ms`)
   still wraps the push, and the
   FreeSWITCH route still sends
   nothing back over its socket.
   The Amazon Connect route still
   scores inbound frames only.
   The configured `shadow_cell`
   precedence from ADR-026 is
   unchanged: a configured cell
   other than "unknown" still
   labels every shadow window, and
   the forwarded envelope then
   affects only the passport
   vector itself, its support
   score, and its abstention flag,
   which are recorded beside the
   configured cell.

## Alternatives considered

**Noting the envelope in each route
separately.** Rejected: six routes
plus two listeners would each need
the same first-known-frame logic,
and the next adapter would need to
remember it. The session seam is
the one place every frame path
already passes through, and a route
that forgets it cannot push audio
at all.

**Changing `push_audio` to take
frames.** Rejected: `push_audio`
takes bare samples and is called
by lab scripts, the hosted
prototype, the detector
application, and the transcript
silence hop. Changing its signature
would touch every caller for a
concern only the ingest routes
have. `push_frames` is additive,
and `push_audio` is untouched.

**Deriving the codec from the route
name in the serve layer.** Rejected:
it duplicates protocol knowledge
the adapters already validate, in
a place with no protocol tests,
and it would record a codec for a
stream whose handshake the adapter
had refused. The adapter is the
only honest source.

**Forwarding gap counts from the
`discontinuous` flags.** Rejected:
the flags say a timeline jumped,
not how many packets were expected
or lost, and the passport's loss
rate needs both counts. See
Context, third fact. The follow-up
below states what would make gap
forwarding honest.

## Consequences

Shadow records from a serve call
now carry a passport whose declared
codec and rate are the ones the
wire used, so a Twilio or Telnyx
call is labelled `narrowband_g711`
from its first passport window
instead of from measured evidence
alone, and an in-app Opus call
keeps the labelling it already had.
What cannot yet be claimed: any
loss rate on a serve call (loss
stays unobserved, as in ADR-026),
any fitted map, any held-out spread
reduction, any effect on live
verdicts, any abstention
enforcement, or any cell estimate
on a live serve call, since no live
call has been run. The first real
estimate on live traffic still
needs an operator decision on the
evidence, as before.

Follow-ups, not in this slice:
per-adapter packet accounting that
exposes expected, lost, and
concealed packet deltas per batch
in one uniform shape, so the serve
seam can forward them through
`note_channel_packets` without
inventing a denominator; a
speaker-embedding source feeding
VoiceContinuity (ADR-024
follow-up); fitting the BOCPD
hazard, window, and prior on
labelled splice sets; input
randomisation and disagreement
handling (TDD section 6.9); a serve
endpoint exposing the held-out
calibration report; the first real
run on labelled window scores and
the first real adoption decision.

## Verification

Tests in
`tests/test_ingest_envelope_forwarding.py`
cover: each adapter's frames carry
the codec and rate its protocol
pins (Twilio, Telnyx, Vonage,
FreeSWITCH, Amazon Connect, the
Asterisk RTP stream, and the SIPREC
RTP stream), with FreeSWITCH
carrying no codec; the session seam
noting the envelope before the
audio, leaving an unknown envelope
undeclared, doing nothing on an
empty batch, and preserving the
closed and shed behaviour of
`push_audio`; and the Twilio route
end to end, where 500 ms of
streamed audio leaves a passport
with declared codec "PCMU" and
cell `narrowband_g711` on the
session, with CSCF risk scores
identical with and without the
forwarding on the same audio. The
full core suite must stay green.
No licensed ASVspoof data is
touched, no model is downloaded,
and no live call is scored.
