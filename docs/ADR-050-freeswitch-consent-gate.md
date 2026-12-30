# ADR-050: FreeSWITCH adapter wired to the consent ledger (TDD sections 4 and 14.2)

## Status

Accepted (2026-12-30). ADR-040 wired the in-app adapter to the
consent ledger, ADR-044 wired Twilio, ADR-046 wired Telnyx,
ADR-047 wired Vonage, ADR-048 wired Asterisk, and ADR-049 wired
SIPREC. Each left the remaining adapters for follow-up work, one
at a time, because each carries the subject differently. This
ADR wires the seventh adapter, FreeSWITCH (ADR-014). Amazon
Connect is then the only fabric adapter that does not query the
ledger.

The TDD target is unchanged. Section 4: "`consent_ref` is
validated against the consent ledger when the session opens.
Without a valid record no session exists, so there is nothing
to fork into." Section 14.2: adapters query the ledger at
session open; revocation takes effect at the next session open.

Protocol (ADR-014, verified there against the mod_audio_fork
README): the module defines no handshake and no start message.
The first WebSocket text frame is the operator's `metadata`
argument from the `uuid_audio_fork start` command, verbatim,
and ADR-014 item 4 already requires it to be a JSON object
declaring `sample_rate` and `mix_type`, because the format
exists nowhere else. That first frame is therefore this
adapter's session open, and it is operator-written JSON, so it
can carry one more field. Until now it could not present a
consent record at all, even when the operator had one.

## Decision

1. **The ref travels in the metadata object as `consent_ref`.**
   The operator builds the metadata per call as
   `{"sample_rate": 8000, "mix_type": "mono",
   "consent_ref": "..."}` and the adapter reads exactly that
   one field, like the Twilio custom parameter (ADR-044) and
   the Vonage NCCO header (ADR-047). It is kept on the stream
   as `consent_ref` and is not copied into the generic
   `metadata` audit dict, so the ref is not spread into a
   container other code may log wholesale. The other metadata
   fields keep their ADR-014 behaviour: `call_id` checked
   against the route binding, `stream_id` recorded, the rest
   recorded and ignored. A `consent_ref` that is present but
   not a string is a protocol error, refused like every other
   malformed metadata field, with or without a ledger.

2. **With a ledger, the metadata frame is refused without a
   valid record.** `FreeSwitchMediaStream` gains an optional
   `consent_ledger`. With one, the first text frame must carry
   a `consent_ref` that validates for acoustic scope, or it
   raises `FreeSwitchError` with the ledger's reason (missing,
   unknown, revoked, expired, scope-insufficient) and the
   stream never starts: `started` stays false, so audio after
   a refused metadata frame is refused as audio before
   metadata and no frame reaches the pipeline. A ledger that
   cannot be reached refuses too: "cannot check" is not
   authorized. The format and call-binding checks run first,
   in their ADR-014 order, so a malformed metadata frame is
   refused as malformed rather than as unconsented; no stream
   state moves until every check has passed. The validated
   scope is kept on the stream (`consent_scope`) beside the
   ref, for the downstream language gate when it lands. The
   ref value itself is never put in an error message, and the
   route still sends nothing back over the socket (ADR-014
   item 10): a refusal closes with 4400 and the reason code in
   the close reason.

3. **No subject binding is possible, and none is faked.**
   Telnyx could bind the record to a leg of the call because
   its `start` carries the `from` and `to` numbers from the
   carrier (ADR-046 item 3). Here every field in the metadata
   frame was typed by the same operator who presents the ref,
   including `call_id`: that check proves the fork's metadata
   agrees with the URI the operator also wrote, not that the
   record names a party to the call. So, as with Twilio,
   Vonage and SIPREC, any valid record opens the stream, and
   the operator obligation stands, in a sharper form than the
   other adapters: the metadata must be built per call.
   Deployment write-ups pass a static config object as the
   metadata (ADR-014 item 3); a `consent_ref` pasted into a
   static dialplan metadata string would authorize every fork
   that dialplan ever starts, for as long as the record stays
   valid, and nothing in this gate could tell. What the gate
   proves is that a valid, unrevoked record was presented at
   session open, not that it names a party to this call.

4. **Later text frames are not re-validated and cannot change
   the ref.** A `send_text` frame mid-call and the final frame
   a `stop` command sends have no defined shape (ADR-014), so
   they stay recorded verbatim and never parsed: a
   `consent_ref` in one is ignored for consent purposes, and
   revocation after the metadata frame does not stop a live
   stream. Revocation takes effect at the next session open,
   as section 14.2 states; here that is the next fork start,
   which is a new WebSocket and a new metadata frame on a new
   adapter instance, validated the same way. The wire carries
   no reconnect announcement (ADR-014 item 7), so a restarted
   fork is indistinguishable from a first connect and needs
   no special case: it is gated because every first frame is.
   Operators must not put the ref in `send_text` frames: those
   frames are recorded verbatim in `text_events`, which is
   exactly where a bearer-like identifier should not
   accumulate.

5. **Without a ledger, the ref is recorded, not validated.**
   The same staging as ADR-040, ADR-044, ADR-046, ADR-047,
   ADR-048 and ADR-049, for the same reason: enforcement turns
   on by environment, and with `SHIELDCALL_CONSENT_DB_PATH`
   unset every existing FreeSWITCH integration behaves exactly
   as ADR-014 left it, except that a presented `consent_ref`
   is kept on the stream for audit (and out of `metadata`)
   instead of sitting in the generic metadata dict.
   `consent_scope` stays `None` in that state, so nothing
   downstream can mistake the recording for a check.

6. **The route passes the shared ledger and fails closed.**
   `/v1/ingest/freeswitch` resolves the same cached ledger as
   the in-app, Twilio, Telnyx and Vonage routes. If the path
   is configured but the database cannot be opened, the
   connection is refused with close code 4503 before any
   message is read, rather than serving without the gate. The
   per-integration token check and the pre-opened-call gate
   (P2-6b) keep their order and codes; consent is checked at
   the metadata frame, inside the adapter, where the ref
   arrives.

## What this slice does not do

- **The ref sits in the dialplan and the start command.** The
  metadata argument is part of the `uuid_audio_fork start`
  command the operator issues, so the ref can appear wherever
  that command is written or logged, the same exposure class
  as the route token in the `wss-url` (ADR-014 item 10). The
  ref is bearer-like: whoever holds it can present it. The
  operator must build the metadata per call (item 3), use
  `wss://` so the frame is not sent in clear, firewall the
  route to the FreeSWITCH host as ADR-014 already requires,
  and not log metadata frames wholesale.
- **Language scope is recorded, not yet enforced downstream,**
  exactly as ADR-040 left it. An acoustic-only record must not
  be treated as permission to run language analysis.
- **Amazon Connect still does not query the ledger.** It is
  the last fabric adapter left; its fragments carry no
  operator parameter object, so its ref channel is a separate
  decision, as each of these was.
- **No legal claim.** The ledger records an authorization;
  whether it suffices in a jurisdiction is the per-deployment
  legal review the TDD requires.
- No live decision path changes: CSCF stays the production
  fusion, no threshold, weight, or gate value moves, and with
  the environment variable unset the FreeSWITCH route behaves
  as before apart from where a presented ref is kept.

## Alternatives considered

**Carry the ref in the websocket URI query string.** Rejected:
the URI already carries the per-integration token and the call
id, and URIs are logged by proxies and servers far more widely
than message bodies (the ADR-047 reasoning, unchanged). It
would also fix the ref when the dialplan is written, which
invites exactly the static, every-call ref item 3 warns
against, while the metadata is at least built at fork start.

**Use the `streamID`, `accID` or `callSid` start-command
arguments.** Rejected: those are identity values, and they do
not travel on the wire at all unless the operator copies them
into the metadata (ADR-014 item 9). Overloading an identifier
as a credential would corrupt the identity the adapter
attributes the stream by, and gain no channel the metadata
does not already provide.

**Bind the record to a metadata-asserted number or call_id.**
Rejected for the reason in item 3: both values come from the
same operator-written frame, so the check would be theatre.
Telnyx's binding means something because the numbers come from
the carrier.

**Validate in the route instead of the adapter.** Rejected for
the ADR-040 reason: the metadata frame is where the ref
arrives and where every other metadata field is refused; a
route-level check would re-parse the frame and leave the
adapter usable without the gate by any future caller. It would
also break ADR-014 item 2: the route does not parse the text
frame, because only the first one has a defined shape.

## Verification

Tests cover: a valid ref accepted with its scope kept and
audio flowing; an acoustic+language scope kept; missing,
empty, unknown, revoked and expired refs refused at the
metadata frame with the stream unstarted and audio after the
refusal producing no frames; a ledger that raises refused as
unavailable; a non-string `consent_ref` refused as a protocol
error with and without a ledger; the ref kept out of the
`metadata` dict while other fields are still recorded; a
refused metadata frame leaving no metadata recorded, so a
corrected frame on the same instance is then accepted;
revocation after session open not re-checked on a later text
frame, with a `consent_ref` in a later frame ignored, then
refused at the next fork start on a fresh instance;
no-ledger behaviour recording the ref with scope `None` and
accepting metadata with no ref at all; and the route refusing
a metadata frame without consent when
`SHIELDCALL_CONSENT_DB_PATH` is set, accepting one with a
granted ref through to flowing audio, refusing the connection
with 4503 when the configured ledger cannot be opened, twice,
and keeping ADR-014 behaviour with the variable unset. The
full core suite must stay green. No live FreeSWITCH call: that
still needs a FreeSWITCH server with mod_audio_fork loaded, a
number or SIP trunk, and the operator's dialplan (Mercel).

Measured results and the full suite count are recorded in the
daily log for 2026-12-30.
