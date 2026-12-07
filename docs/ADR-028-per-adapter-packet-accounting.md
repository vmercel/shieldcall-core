# ADR-028: Per-adapter packet accounting for the Channel Passport loss rate

## Status

Accepted (2026-12-07). Implements the
ADR-027 follow-up: per-adapter
packet accounting that exposes
expected, lost, and concealed packet
deltas per batch in one uniform
shape, so the serve seam can forward
them through `note_channel_packets`
without inventing a denominator.
This slice delivers the accounting
for the four adapters whose protocol
gives the scored leg a genuine
packet denominator, and states
plainly why the other three cannot
have one. It changes no live
decision path: CSCF stays the
production fusion, the cascade
trigger is unchanged, no threshold
is fitted or adopted, and
abstention is recorded, not
enforced. No fitted map ships, and
no live call has been run.

## Context

ADR-026 wired the Channel Passport
into the pipeline and gave it a
`note_packets` seam, and ADR-027
forwarded the declared codec and
rate into that passport on serve
calls. The loss half of the passport
stayed unobserved on serve calls,
because no adapter exposed a uniform
expected-packet total. ADR-027
named the follow-up in exactly
those terms, and this ADR is that
follow-up. The passport's loss rate
is a packet rate: `(lost +
concealed) / total`, where `total`
is the packets the sender should
have sent for the window, not the
packets that arrived. A
`discontinuous` flag on a frame
says a timeline jumped; it does not
say how many packets were expected
or lost, and the `lost_samples`
counters in the adapters mix whole
lost packets with discarded partial
buffers, which were received audio,
not lost packets. Forwarding either
as a loss rate would invent the
denominator ADR-027 refused to
invent.

Four adapters do have a genuine
denominator for the scored leg, in
four different units, and the
accounting must be stated per
adapter rather than assumed uniform:

First, RTP (Asterisk External Media
and SIPREC, sharing `RtpStream`).
The sequence number is the loss
detector by design: a forward jump
of `n` means `n - 1` packets were
never received, each carrying as
many samples as the last payload
did. The expected total for a batch
is therefore the accepted packets
plus the sequence jumps. A
timestamp-only jump, where the
sequence is continuous but the
presentation clock moved, is not
packet loss in RTP terms: no packet
is known to be missing, so it
counts in no numerator and no
denominator, although the frame is
still flagged discontinuous, as
today. An SSRC re-pin (SIPREC only)
resets the continuity epoch: the
packets before and after belong to
different epochs, so no lost count
is claimed across the reset, and
the re-pinned packet counts as one
received packet. Duplicates and
out-of-order packets are dropped
before decoding and count in
neither total nor lost: counting a
duplicate as received would count
one packet twice.

Second, Twilio Media Streams. Each
media message carries one payload,
documented as 20 ms of mu-law, and
the timestamp is the presentation
time in milliseconds. A timestamp
that jumps past the end of the
previous payload means whole
payloads were never sent, but only
whole payloads can be counted: the
gap in samples divided by the
previous payload's sample count,
rounded down. A gap that is not a
whole number of payloads leaves its
remainder uncounted on both sides,
rather than inventing a fractional
packet or rounding one up. The
other track's messages are counted
for visibility, as today, and never
enter the scored leg's accounting.
The shared `chunk` counter is not
used: ADR-008 records that its
scope across tracks is not pinned
down by the docs, so a chunk jump
cannot say which leg lost media.

Third, Telnyx Media Streaming. The
shape is the same as Twilio's, with
the RTP timestamp in codec clock
units (one unit is one sample at
8 kHz) instead of milliseconds, and
the previous payload's sample count
as the payload size. Whole missing
payloads are counted the same way,
rounded down. The shared `chunk`
counter is likewise excluded, for
the same reason ADR-011 gives: it
is one counter for both tracks and
cannot attribute a loss to a leg.
The `chunk_gaps` stat stays as a
visibility counter only.

Fourth, the in-app fork. The fork
assigns its own sequence numbers,
so a sequence distance is a lost
packet count exactly, as in RTP.
Only the far-end leg is accounted:
the near-end leg is counted and
never decoded, and its sequence
accounting must never feed the
passport for the scored leg. A
packet counts as received when it
is appended to the frame buffer in
sequence order, not when it
arrives: a packet held in the
60 ms reorder buffer has not
reached the pipeline yet, and a
packet still held when the stream
finishes is discarded, never
counted. A sender-clock jump with
a continuous sequence is lost time
with no lost packet count, and is
excluded exactly as the RTP
timestamp-only gap is.

Three adapters have no packet
denominator at all, and no
accounting is invented for them:

Vonage sends no sequence number,
no timestamp, no stream id, and no
call id; its presentation clock is
counted from received samples.
There is nothing to count expected
packets against, so its loss stays
unobserved, and only the reconnect
discontinuity flag it already
carries says a gap happened.

FreeSWITCH mod_audio_fork likewise
sends no sequence number and no
timestamp: binary frames are raw
L16 with no header, and stereo
packets are de-interleaved with no
per-leg counter. No expected total
exists, so its loss stays
unobserved.

Amazon Connect streams MKV
fragments over Kinesis, not
packets: blocks carry timecodes,
and a timecode jump counts lost
samples, but a fragment is not a
packet and a block is not a fixed
duration, so no packet total can be
formed without inventing one. Its
`lost_samples` stay a visibility
stat, not a passport input.

## Decision

1. **One uniform accounting shape.**
   `shieldcall/ingest/accounting.py`
   defines the frozen dataclass
   `PacketAccounting(total, lost,
   concealed=0)`, where `total` is
   the packets expected for the
   batch (received plus lost),
   `lost` is the packets known
   never to have arrived, and
   `concealed` is the packets the
   sender replaced with concealment
   audio. The dataclass refuses
   negative counts and a lost-plus-
   concealed count above the total,
   so a malformed accounting can
   never reach the passport. No
   adapter in this slice reports
   concealment: none of the four
   protocols signals it, and the
   in-app fork explicitly performs
   no packet-loss concealment
   (ADR-015 item 7). The field
   exists so a future protocol
   that does signal concealment
   has somewhere honest to put it,
   and it stays zero until then.

2. **Adapters expose deltas, and
   only deltas.** Each adapter with
   a denominator gains
   `take_packet_accounting()`,
   returning the `PacketAccounting`
   for the packets handled since
   the last call, or `None` when
   nothing was handled, and
   clearing the pending counts as
   it returns them. The serve layer
   calls it once per handled
   message, so a delta can neither
   be forwarded twice nor dropped
   silently: a caller that never
   takes simply leaves the counts
   pending, and the adapter's
   `stats()` still carries the
   cumulative counters. The three
   adapters without a denominator
   gain the same method returning
   `None` always, so the absence is
   explicit and tested rather than
   a missing attribute. New
   cumulative `lost_packets`
   counters are added to the RTP
   and Twilio and Telnyx stats
   beside the existing
   `lost_samples`, which keep
   their current meaning (lost
   samples plus discarded partial
   buffers) and are not repurposed.

3. **Only the scored leg counts.**
   Twilio and Telnyx accumulate
   accounting only for the
   analyzed track; the other
   track's messages are validated
   and counted in stats, as today,
   and contribute nothing. The
   in-app fork accumulates only
   for the far-end track; a
   near-end stream's sequence
   accounting stays in stats and
   its `take_packet_accounting`
   returns `None`. RTP streams
   carry one track each by
   construction, and the SIPREC
   and Asterisk listeners forward
   a stream's accounting with its
   frames, whatever its track,
   exactly as its frames flow
   today; a two-leg SIPREC session
   therefore mixes legs in its
   passport accounting as it
   already mixes them in its
   audio, and that mixing is stated
   here rather than hidden by a
   filter this slice does not add.

4. **One session seam forwards the
   deltas.** `CallSession.push_frames`
   gains an optional
   `packet_accounting` argument.
   A closed session raises and a
   shed session returns the shed
   event, exactly as today, without
   noting the accounting or the
   envelope. Otherwise the seam
   notes the accounting through
   `pipeline.note_channel_packets`
   before the envelope note and
   before the audio, so the counts
   land in the passport window the
   batch's audio completes, under
   the same pending-note carry
   across the starting reset that
   ADR-026 gives the envelope. A
   batch with no frames but a
   non-empty accounting still
   notes the accounting and
   returns no events: a gap that
   produced no frame (a short
   payload buffered below the
   10 ms frame size) is still a
   loss the next passport window
   must see. The seam changes no
   frame, no risk, and no track
   filtering, and `push_audio` is
   untouched.

5. **Every frame-pushing path that
   has accounting uses the seam.**
   The Twilio, Telnyx, and in-app
   websocket routes in
   `http_app.py` take the
   accounting after each handled
   message and push when frames
   or accounting are present. The
   Asterisk UDP listener and the
   SIPREC RTP listener take the
   accounting from their stream
   after each datagram and pass it
   through their `on_frames` sink
   as an optional third argument;
   their `attach_*` closures pass
   it to `push_frames`. The Vonage,
   FreeSWITCH, and Amazon Connect
   routes are unchanged: they have
   no accounting to forward, and
   their passport vectors keep
   reporting loss as unobserved.
   The `FrameSink` type gains the
   optional accounting argument,
   and existing sink tests accept
   it as an optional parameter.

## Alternatives considered

**Deriving accounting from the
`discontinuous` flags on frames.**
Rejected: a flag says a timeline
jumped, not how many packets were
expected. For RTP the sequence
number gives the count, for Twilio
and Telnyx the timestamp gap gives
whole payloads, and for Vonage and
FreeSWITCH nothing gives it. A
flag-derived rate would be one
invented denominator wearing four
different protocols' clothes.

**Counting lost samples as lost
packets.** Rejected: the existing
`lost_samples` counters include
discarded partial buffers, which
were received, and a sample count
is not a packet count when packet
durations vary (Opus packets in
the in-app fork, variable RTP
payloads). The passport's rate is
a packet rate, and the sample
counters keep their own meaning.

**Carrying cumulative totals on
`MediaFrame`.** Rejected: frames
are 10 ms and packets are not, so
one packet's accounting would
have to ride one of its frames
arbitrarily, and a batch that
produces no frame would have
nowhere to carry its loss. The
take-and-clear delta beside the
frames keeps the accounting with
the batch that produced it
without touching the frame
envelope.

**A sample-based loss rate in the
passport.** Rejected for this
slice: the passport's loss rate,
cell rules, and support reference
points are all stated in packet
terms (ADR-007), and a second,
sample-based rate would need its
own cell thresholds and support
points fitted on data that does
not exist. The four denominators
above are packet denominators,
so the existing rate is the right
one; the sample gaps on the other
three adapters stay unobserved
rather than forcing a second
definition.

## Consequences

Shadow records from a Twilio,
Telnyx, Asterisk, SIPREC, or
in-app serve call now carry a
passport whose loss rate is
observed from the wire, so a call
that loses whole packets crosses
the 5% high-loss cell rule on
evidence instead of reporting
`loss_observed` False, and the
per-cell calibration in ADR-023
can be fed with a real cell for
those calls. Vonage, FreeSWITCH,
and Amazon Connect calls are
unchanged: their passports still
report loss as unobserved, and
their cell rules still fall
through to bandwidth, SNR, and
companding evidence. What cannot
yet be claimed: any loss rate on
a live call (no live call has
been run), any fitted map, any
held-out spread reduction, any
effect on live verdicts, or any
abstention enforcement. The first
real loss estimate on live
traffic still needs an operator
decision on the evidence, as
before, and a timestamp-only gap
or an SSRC re-pin still leaves
the packet accounting silent for
that batch, by design.

Follow-ups, not in this slice: a
speaker-embedding source feeding
VoiceContinuity (ADR-024
follow-up); fitting the BOCPD
hazard, window, and prior on
labelled splice sets; per-adapter
concealment reporting if a
protocol ever signals it; input
randomisation and disagreement
handling (TDD section 6.9); a
serve endpoint exposing the
held-out calibration report; the
first real run on labelled window
scores and the first real
adoption decision.

## Verification

Tests in
`tests/test_packet_accounting.py`
cover: the accounting dataclass
refusing negative counts and a
lost count above the total; each
counting adapter's delta on a
clean stream, on an exact
whole-payload gap, and on
duplicates and other-track
messages that must contribute
nothing; the RTP sequence-jump,
timestamp-only-gap, and SSRC
re-pin cases; the in-app far-end
sequence gap and the near-end
stream returning no accounting;
Vonage, FreeSWITCH, and Amazon
Connect returning no accounting;
the session seam noting the
accounting before the audio,
noting an accounting-only batch
with no frames, and preserving
the closed and shed behaviour of
`push_audio`; and the Twilio
route end to end, where streamed
audio with a whole-payload gap
leaves a passport with
`loss_observed` True on the
session, with CSCF risk scores
identical with and without the
forwarding on the same audio.
The full core suite must stay
green. No licensed ASVspoof data
is touched, no model is
downloaded, and no live call is
scored.
