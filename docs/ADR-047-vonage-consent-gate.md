# ADR-047: Vonage adapter wired to the consent ledger (TDD sections 4 and 14.2)

## Status

Accepted (2026-12-26). ADR-040 wired the in-app adapter to the
consent ledger, ADR-044 wired Twilio, and ADR-046 wired Telnyx.
Each left the remaining adapters for follow-up work, one at a
time, because each carries the subject differently. This ADR
wires the fourth adapter, Vonage (ADR-012).

The TDD target is unchanged. Section 4: "`consent_ref` is
validated against the consent ledger when the session opens.
Without a valid record no session exists, so there is nothing to
fork into." Section 14.2: adapters query the ledger at session
open; revocation takes effect at the next session open.

Protocol, verified 2026-12-26 against Vonage's own docs
("WebSocket Voice Chat API Guide", developer.vonage.com). The
operator connects a call with an NCCO `connect` action whose
websocket endpoint carries a `headers` object of custom
name/value pairs. Vonage flattens those headers into top-level
fields of the `websocket:connected` message, alongside `event`
and `content-type` (the doc's example shows `"prop1": "value1"`
next to the content type). Until now the adapter recorded those
headers for audit and treated none of them as an identity, so a
Vonage stream could not present a consent record even when the
operator had one.

## Decision

1. **The ref travels as an NCCO header named `consent_ref`.**
   The operator sets `"headers": {"consent_ref": "..."}` on the
   websocket endpoint, and it arrives as a top-level
   `consent_ref` field of `websocket:connected`.
   `VonageMediaStream` reads exactly that one field. It is kept
   on the stream as `consent_ref` and is not copied into the
   generic `headers` audit dict, so the ref is not spread into
   a container other code may log wholesale. The other headers
   keep their ADR-012 behaviour: recorded, never treated as an
   identity. A `consent_ref` that is present but not a string
   is a protocol error, refused like every other malformed
   connected field, with or without a ledger.

2. **With a ledger, the connected message is refused without a
   valid record.** `VonageMediaStream` gains an optional
   `consent_ledger`, mirroring Twilio and Telnyx. With one, the
   first `websocket:connected` must carry a `consent_ref` that
   validates for acoustic scope, or it raises `VonageError`
   with the ledger's reason (missing, unknown, revoked,
   expired, scope-insufficient) and the stream never starts:
   `started` stays false, so audio after a refused connected
   is refused as audio-before-connected and no frame reaches
   the pipeline. A ledger that cannot be reached refuses too:
   "cannot check" is not authorized. The validated scope is
   kept on the stream (`consent_scope`) beside the ref, for
   the downstream language gate when it lands.

3. **No subject binding is possible, and none is faked.**
   Telnyx could bind the record to a leg of the call because
   its `start` carries the `from` and `to` numbers from the
   carrier (ADR-046 item 3). Vonage's connected message
   carries no numbers and no call identifier at all (ADR-012):
   the only fields are the operator's own headers. Binding the
   record to a number the same operator asserted in another
   header would prove nothing, since the party presenting the
   ref would also be asserting the number it is checked
   against. So, as with Twilio (ADR-044), any valid record
   opens the stream, and the operator obligation stands: the
   NCCO for a call must carry that call's consent ref, in a
   distinct websocket URI per call. What the gate proves is
   that a valid, unrevoked record was presented at session
   open, not that it names a party to this call.

4. **A reconnect is a new session open, and is re-checked.**
   Vonage resends `websocket:connected` with
   `reconnect_attempt` counting up, headers included. The route
   creates a fresh adapter instance per connection, so a
   reconnect normally arrives as the first connected message
   of a new instance and item 2 applies as written. The
   adapter also accepts a reconnect connected on a started
   instance (ADR-012); that path now re-validates the ref
   against the ledger, so a revocation or expiry between the
   original connected and the reconnect refuses the reconnect
   and finishes the stream: audio after it is refused, not
   scored under a record that no longer holds. The ref must
   also be the same one the stream started with, with or
   without a ledger. The NCCO headers are fixed for the call,
   so a reconnect presenting a different ref, or none where
   one was presented, is not the session that was opened and
   is refused rather than silently re-pointing the stream at
   another record.

5. **Without a ledger, the ref is recorded, not validated.**
   The same staging as ADR-040, ADR-044 and ADR-046, for the
   same reason: enforcement turns on by environment, and with
   `SHIELDCALL_CONSENT_DB_PATH` unset every existing Vonage
   integration behaves exactly as ADR-012 left it, except that
   a presented `consent_ref` is kept on the stream for audit
   (and out of `headers`) instead of sitting in the generic
   header dict. `consent_scope` stays `None` in that state,
   so nothing downstream can mistake the recording for a
   check.

6. **The route passes the shared ledger and fails closed.**
   `/v1/ingest/vonage` resolves the same cached ledger as the
   in-app, Twilio and Telnyx routes. If the path is configured
   but the database cannot be opened, the connection is
   refused with close code 4503 before any message is read,
   rather than serving without the gate. The per-integration
   token check and the pre-opened-call gate (P2-6b) keep their
   order and codes; consent is checked at
   `websocket:connected`, inside the adapter, where the ref
   arrives.

## What this slice does not do

- **The ref echoes in Vonage event webhooks.** Vonage's docs
  say event callbacks include any custom `headers` from the
  NCCO. Putting `consent_ref` in headers therefore sends it
  to the operator's own `eventUrl` as well as to this
  adapter. The operator must treat those webhook payloads as
  carrying a bearer-like identifier and not log them
  wholesale. This is the only in-band channel Vonage offers
  for per-stream operator data; the alternatives below are
  worse.
- **Language scope is recorded, not yet enforced downstream,**
  exactly as ADR-040 left it. An acoustic-only record must not
  be treated as permission to run language analysis.
- **The other adapters still do not query the ledger.**
  Asterisk, SIPREC, Amazon Connect and FreeSWITCH each carry
  the subject differently (several carry no operator
  parameter object at all); wiring them is follow-up work, one
  adapter at a time.
- **No legal claim.** The ledger records an authorization;
  whether it suffices in a jurisdiction is the per-deployment
  legal review the TDD requires.
- No live decision path changes: CSCF stays the production
  fusion, no threshold, weight, or gate value moves, and with
  the environment variable unset the Vonage route behaves as
  before apart from where a presented ref is kept.

## Alternatives considered

**Carry the ref in the websocket URI query string.** Rejected:
the URI already carries the per-integration token and the
call id, and URIs are logged by proxies and servers far more
widely than message bodies. The ref would also be fixed when
the NCCO is written, exactly like the header, so it buys
nothing over the header while spreading further.

**Carry the ref in the handshake `Authorization` header**
(Vonage's `custom` authorization mode). Rejected: that header
is the credential channel for the connection itself. Overloading
it with a consent ref would entangle two different checks, and
the adapter is transport-agnostic by design: it never sees the
handshake. The check belongs where the session opens, in the
connected message (section 14.2).

**Bind the record to a header-asserted number.** Rejected for
the reason in item 3: both values come from the same operator
NCCO, so the check would be theatre. Telnyx's binding means
something because the numbers come from the carrier.

**Validate in the route instead of the adapter.** Rejected for
the ADR-040 reason: `websocket:connected` is where the ref
arrives and where every other connected field is refused; a
route-level check would re-parse the message and leave the
adapter usable without the gate by any future caller.

## Verification

Tests cover: a valid ref accepted with its scope kept and
audio flowing; missing, empty, unknown, revoked and expired
refs refused at connected with the stream unstarted and audio
after the refusal producing no frames; a ledger that raises
refused as unavailable; a non-string `consent_ref` refused as
a protocol error with and without a ledger; the ref kept out
of the `headers` dict while other headers are still recorded;
no-ledger behaviour recording the ref with scope `None` and
accepting a connected message with no headers at all; a fresh
instance whose first connected is a reconnect validated the
same way; a reconnect on a started instance re-validated, so
revocation between connected messages refuses it and finishes
the stream, and a changed or dropped ref on reconnect refused
with and without a ledger; and the route refusing a connected
message without consent when `SHIELDCALL_CONSENT_DB_PATH` is
set, accepting one with a granted ref through to flowing
audio, refusing the connection with 4503 when the configured
ledger cannot be opened, and keeping ADR-012 behaviour with
the variable unset. The full core suite must stay green. No
live Vonage call: that still needs an account, a number, and
the operator's NCCO (Mercel).

Measured results and the full suite count are recorded in the
daily log for 2026-12-26.
