# ADR-048: Asterisk adapter wired to the consent ledger (TDD sections 4 and 14.2)

## Status

Accepted (2026-12-28). ADR-040 wired the in-app adapter to the
consent ledger, ADR-044 wired Twilio, ADR-046 wired Telnyx, and
ADR-047 wired Vonage. Each left the remaining adapters for
follow-up work, one at a time, because each carries the subject
differently. This ADR wires the fifth adapter, Asterisk
External Media over RTP (ADR-009).

The TDD target is unchanged. Section 4: "`consent_ref` is
validated against the consent ledger when the session opens.
Without a valid record no session exists, so there is nothing to
fork into." Section 14.2: adapters query the ledger at session
open; revocation takes effect at the next session open.

Protocol, verified 2026-12-28 against Asterisk's own docs
("Channels - Asterisk REST Interface", docs.asterisk.org).
`POST /channels/externalMedia` takes `channelId`, `app`,
`external_host`, `encapsulation`, `transport`,
`connection_type`, `format`, `direction`, `data` ("an arbitrary
data field"), and `transport_data`. For the udp/rtp combination
this adapter uses, none of that reaches the media receiver: the
datagrams are plain RTP v2 (ADR-009), which carries no call
identifier, no credential, and no operator parameter object.
The `data` field is not in the RTP stream; it belongs to the
ARI channel and the Stasis application. Until now the adapter
therefore had no way to be presented with a consent record at
all, even when the operator had one.

## Decision

1. **The ref is presented by the operator at construction, not
   in band.** Asterisk is the one fabric adapter whose session
   is opened by the operator constructing the listener for a
   specific call and binding a per-call UDP port (ADR-009);
   there is no session-open message on the wire to read a ref
   from. So `AsteriskRtpStream` gains `consent_ref` and an
   optional `consent_ledger`, and `AsteriskUdpListener` and
   `attach_asterisk_listener` pass them through. The operator
   who creates the External Media channel for a call presents
   that call's ref when attaching the listener for it. The ref
   never traverses Asterisk or the unauthenticated RTP flow.
   A `consent_ref` that is present but not a string is refused
   at construction, with or without a ledger, like every other
   malformed construction argument.

2. **With a ledger, construction is refused without a valid
   record.** With a ledger supplied, the ref must validate for
   acoustic scope at construction, or construction raises
   `AsteriskError` with the ledger's reason (missing, unknown,
   revoked, expired, scope-insufficient). No stream object is
   handed out, so no listener exists and no UDP port is bound:
   there is nothing to fork into, in the section 4 sense, and
   it is refused before any socket opens rather than after
   audio arrives. A ledger that cannot be reached refuses too:
   "cannot check" is not authorized. The validated scope is
   kept on the stream (`consent_scope`) beside the ref, for
   the downstream language gate when it lands.

3. **The first datagram re-validates.** Construction and the
   first packet are not the same moment: the operator attaches
   the listener, then creates the External Media channel, and
   media starts when Asterisk sends it. A revocation or expiry
   in that gap must not be scored under. So the first
   datagram, which is where the media session actually opens
   (SSRC pin, ADR-009), re-validates the ref before any frame
   is produced. A refusal there stops the stream and raises
   `AsteriskError`; the listener's existing fail-closed path
   records the error and closes the socket, and later
   datagrams are refused as after-stop. Later datagrams are
   not re-checked: revocation mid-stream takes effect at the
   next session open, as section 14.2 states and as every
   other adapter behaves.

4. **No subject binding is possible, and none is faked.**
   Telnyx could bind the record to a leg of the call because
   its `start` carries the `from` and `to` numbers from the
   carrier (ADR-046 item 3). An RTP datagram carries no
   numbers, and the only party who could assert a number here
   is the same operator presenting the ref, so checking the
   record against an operator-asserted number would prove
   nothing (the Vonage position, ADR-047 item 3). Any valid
   record opens the stream, and the operator obligation
   stands: the listener attached for a call must be presented
   with that call's consent ref. What the gate proves is that
   a valid, unrevoked record was presented at session open,
   not that it names a party to this call. It also does not
   authenticate the RTP flow: anyone who can reach the port
   can still inject audio into a consented session, which is
   why the ADR-009 controls (per-call port, firewall,
   `allowed_peer`) still apply unchanged.

5. **Without a ledger, the ref is recorded, not validated.**
   The same staging as ADR-040, ADR-044, ADR-046 and ADR-047,
   for the same reason: enforcement turns on by environment,
   and with `SHIELDCALL_CONSENT_DB_PATH` unset every existing
   Asterisk integration behaves exactly as ADR-009 left it,
   except that a presented `consent_ref` is kept on the
   stream for audit. `consent_scope` stays `None` in that
   state, so nothing downstream can mistake the recording for
   a check.

6. **`attach_asterisk_listener` resolves the ledger from the
   environment and fails closed.** Asterisk has no HTTP route,
   so the attach call is the serving-layer entry, the
   equivalent of the websocket routes. It resolves the ledger
   from `SHIELDCALL_CONSENT_DB_PATH` (cached per path, rebuilt
   when the path changes, as in the HTTP app) unless the
   caller passes a ledger explicitly. Passing no ledger does
   not turn off environment enforcement: that is a deployment
   decision, not a per-call one, as on the websocket routes. If the path is
   configured but the database cannot be opened, the attach
   raises `ConsentLedgerError` before any socket is bound,
   rather than serving without the gate; a failed open is not
   cached, so it raises on every attach. The pre-opened-call
   check (P2-6b) keeps its order: an unknown call is refused
   first, then the ledger, then construction (item 2), then
   the bind. `AsteriskUdpListener` itself takes the ledger
   explicitly and reads no environment, like the adapters.

## What this slice does not do

- **Language scope is recorded, not yet enforced downstream,**
  exactly as ADR-040 left it. An acoustic-only record must not
  be treated as permission to run language analysis.
- **The other adapters still do not query the ledger.**
  SIPREC, Amazon Connect and FreeSWITCH each carry the
  subject differently; wiring them is follow-up work, one
  adapter at a time. SIPREC shares the RTP machinery with
  Asterisk but opens its session over SIP, so its ref channel
  is a separate decision, not inherited from this one.
- **No legal claim.** The ledger records an authorization;
  whether it suffices in a jurisdiction is the per-deployment
  legal review the TDD requires.
- No live decision path changes: CSCF stays the production
  fusion, no threshold, weight, or gate value moves, and with
  the environment variable unset the Asterisk listener behaves
  as before apart from where a presented ref is kept.

## Alternatives considered

**Carry the ref in the ARI `data` field.** Rejected: for
udp/rtp the field never reaches the media receiver, so the
adapter could not read it. It would also put a bearer-like
identifier into Asterisk channel state and Stasis arguments
for no benefit, when the operator presenting it to Asterisk
is the same operator who attaches the listener and can
present it to ShieldCall directly.

**Encode the ref in the channelId or the SSRC.** Rejected:
the channelId is the call binding (ADR-009) and is visible in
ARI events and logs; the SSRC is chosen by Asterisk, not the
operator. Neither is a credential channel.

**Validate only at the first datagram.** Rejected: the port
would already be bound and accepting datagrams before the
check, and a refused session would have existed as a bound
listener. Construction is the session open the operator
controls, so the refusal belongs there, with the first
datagram as a re-check for the gap (item 3).

**Validate only at construction.** Rejected for the gap in
item 3: attach-then-create-channel is the normal order, so a
revocation between the two would otherwise be scored under
until the call ended.

**Bind the record to an operator-asserted number.** Rejected
for the reason in item 4: both values come from the same
operator, so the check would be theatre. Telnyx's binding
means something because the numbers come from the carrier.

## Verification

Tests cover: a valid ref accepted at construction with its
scope kept and audio flowing from the first datagram; an
acoustic+language scope kept; missing, empty, unknown,
revoked and expired refs refused at construction; a ledger
that raises refused as unavailable; a non-string
`consent_ref` refused with and without a ledger; revocation
between construction and the first datagram refused at that
datagram, with no frames produced, the stream stopped, and
later datagrams refused; no-ledger behaviour recording the
ref with scope `None` and accepting construction with no ref
at all; the listener refusing construction under a ledger
without a valid ref and delivering frames with one, including
the fail-closed socket close when revocation lands before the
first datagram; and `attach_asterisk_listener` enforcing
consent when `SHIELDCALL_CONSENT_DB_PATH` is set (refused
without a ref, accepted with a granted ref through to flowing
audio, a revocation through a second ledger instance on the
same file seen at the first datagram), refusing the attach
when the configured ledger cannot be opened, twice, and
keeping ADR-009 behaviour with the variable unset. The full
core suite must stay green. No live Asterisk call: that still
needs an Asterisk host, a trunk or endpoint, and the
operator's ARI application (Mercel).

Measured results and the full suite count are recorded in the
daily log for 2026-12-28.
