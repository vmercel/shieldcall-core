# ADR-046: Telnyx adapter wired to the consent ledger (TDD sections 4 and 14.2)

## Status

Accepted (2026-12-25). ADR-040 wired the in-app adapter to the
consent ledger and ADR-044 wired Twilio, the second adapter. Both
left the remaining adapters for follow-up work, one at a time,
because each carries the subject differently. This ADR wires the
third adapter, Telnyx (ADR-011).

The TDD target is unchanged. Section 4: "`consent_ref` is
validated against the consent ledger when the session opens.
Without a valid record no session exists, so there is nothing to
fork into." Section 14.2: adapters query the ledger at session
open; revocation takes effect at the next session open.

Protocol, verified 2026-12-25 against Telnyx's own docs. The
`streaming_start` command takes `custom_parameters` as an array of
`{name, value}` objects, described there as "Custom parameters to
be sent as part of the WebSocket connection". The TeXML `<Stream>`
verb takes `<Parameter name="..." value="..."/>` children and its
doc says "Parameters are included in the `start` message sent
over the WebSocket connection". In the start message the
parameters arrive as `start.custom_parameters`, a map of strings,
alongside the `from` and `to` numbers the adapter already reads.
Until now the adapter ignored `custom_parameters` entirely, so a
Telnyx fork could not present a consent record even when the
operator had one.

## Decision

1. **The ref travels in `start.custom_parameters.consent_ref`.**
   The operator sets it with `custom_parameters` on
   `streaming_start` (`[{"name": "consent_ref", "value": "..."}]`)
   or with a TeXML `<Parameter>` inside `<Stream>`.
   `TelnyxMediaStream` reads exactly that one key. The rest of the
   object is neither stored nor logged: custom parameters are
   operator data and can carry anything, so the adapter takes the
   one field it has a use for and leaves the others alone.

   The array shape is also accepted in the start message, since
   that is the shape the operator sends on `streaming_start` and
   a start message carrying it verbatim should not fail closed
   for a shape difference alone. In the array shape, entries must
   be objects with string `name` and `value`, and a repeated
   `consent_ref` entry is a protocol error rather than a
   first-wins or last-wins guess. A `custom_parameters` that is
   neither an object nor an array, or a `consent_ref` that is
   present but not a string, is a protocol error, refused like
   every other malformed start field, with or without a ledger.

2. **With a ledger, the start is refused without a valid
   record.** `TelnyxMediaStream` gains an optional
   `consent_ledger`, mirroring Twilio (ADR-044 item 2). With one,
   `start` must carry a `consent_ref` that validates for acoustic
   scope, or the start raises `TelnyxError` with the ledger's
   reason (missing, unknown, revoked, expired,
   scope-insufficient) and the stream never starts: `started`
   stays false, so media after a refused start is refused as
   media-before-start and no frame reaches the pipeline. A ledger
   that cannot be reached refuses too: "cannot check" is not
   authorized. The validated scope is kept on the stream
   (`consent_scope`) beside the ref (`consent_ref`), for the
   downstream language gate when it lands.

3. **The record is bound to a leg of the call.** This is where
   Telnyx differs from Twilio. Twilio's `start` carries no from
   or to numbers, so ADR-044 could not check the record's subject
   against the call and said so. Telnyx's `start` carries both
   numbers, so the check is possible and this ADR makes it: with
   a ledger, the validated record must be a `number` subject
   whose subject id matches the `from` or the `to` number,
   compared after stripping spaces, hyphens, parentheses and dots
   (the leading `+` is kept, so a national-format number does not
   silently match an E.164 record). Either leg may be the
   consenting party: on an inbound call the protected number is
   usually `to`, on an outbound dial it is usually `from`, and
   the start message does not say which direction the call runs.
   A record for a number that is on neither leg, an
   `app_account` record (nothing in a Telnyx start can bind it),
   or a start with no usable numbers is refused as
   `subject_mismatch`. Presenting one person's valid ref on
   another person's call therefore opens nothing.

4. **Without a ledger, the ref is recorded, not validated.**
   The same staging as ADR-040 item 4 and ADR-044 item 3, for the
   same reason: enforcement turns on by environment, and with
   `SHIELDCALL_CONSENT_DB_PATH` unset every existing Telnyx
   integration behaves exactly as ADR-011 left it, except that a
   presented `consent_ref` is now kept on the stream for audit
   instead of dropped. `consent_scope` stays `None` in that
   state, so nothing downstream can mistake the recording for a
   check. No subject binding is attempted without a ledger,
   because there is no record to bind.

5. **The route passes the shared ledger and fails closed.**
   `/v1/ingest/telnyx` resolves the same cached ledger as the
   in-app and Twilio routes. If the path is configured but the
   database cannot be opened, the connection is refused with
   close code 4503 before any message is read, rather than
   serving without the gate. The per-integration token check and
   the pre-opened-call gate (P2-6b) keep their order and codes;
   consent is checked at `start`, inside the adapter, where the
   ref and the numbers arrive.

## What this slice does not do

- **Direction is not inferred.** Either leg matching is accepted,
  as item 3 states. The adapter cannot tell an inbound call from
  an outbound dial from the start message, and guessing would
  refuse legitimate calls. What the binding proves is that the
  consenting number is a party to this call, not which party
  asked for the analysis.
- **Language scope is recorded, not yet enforced downstream,**
  exactly as ADR-040 left it. An acoustic-only record must not
  be treated as permission to run language analysis.
- **The other adapters still do not query the ledger.**
  Vonage, Asterisk, SIPREC, Amazon Connect and FreeSWITCH each
  carry the subject differently (several carry no operator
  parameter object at all); wiring them is follow-up work, one
  adapter at a time.
- **No legal claim.** The ledger records an authorization;
  whether it suffices in a jurisdiction is the per-deployment
  legal review the TDD requires.
- No live decision path changes: CSCF stays the production
  fusion, no threshold, weight, or gate value moves, and with the
  environment variable unset the Telnyx route behaves as before
  apart from recording a presented ref.

## Alternatives considered

**Carry the ref in `client_state`.** Rejected: `client_state` is
one opaque base64 string the operator also uses for their own
call state, echoed on webhooks. Overloading it would force every
operator to pack their state around our ref, and the ref would
ride along in webhook payloads. `custom_parameters` is the
channel Telnyx provides for per-stream operator data, and it
arrives inside the authenticated stream, at session open, where
section 14.2 puts the check.

**Carry the ref in `tags`.** Rejected: tags are labels for
grouping calls, visible wherever tags are reported. A consent ref
is a bearer-like identifier for one record; putting it in a
reporting label spreads it further than the stream needs.

**Mirror Twilio exactly and skip the subject binding.** Rejected:
the only reason ADR-044 skipped it is that Twilio's start has no
numbers to check against. Telnyx's start has both. Copying the
weaker check where the stronger one is available would leave a
valid ref usable on any call the operator forks.

**Validate in the route instead of the adapter.** Rejected for
the ADR-040 reason: `start` is where the ref arrives and where
every other start field is refused; a route-level check would
re-parse the message and leave the adapter usable without the
gate by any future caller.

## Verification

Tests cover: a valid ref accepted with its scope kept, in both
the map and array parameter shapes, bound to the `from` leg and
to the `to` leg, with formatting differences in the number
tolerated; missing, empty, unknown, and revoked refs refused at
`start` with the stream unstarted and media after the refusal
producing no frames; a valid ref for a number on neither leg, an
`app_account` record, and a start with no numbers refused as
subject mismatch; a ledger that raises refused as unavailable;
malformed `custom_parameters`, non-string `consent_ref`, and a
repeated array entry refused as protocol errors; no-ledger
behaviour recording the ref with scope `None` and accepting a
start with no parameters at all; unrelated custom parameters
ignored and not stored; and the route refusing a start without
consent when `SHIELDCALL_CONSENT_DB_PATH` is set, accepting one
with a granted, leg-bound ref through to a clean stop, and
refusing the connection with 4503 when the configured ledger
cannot be opened. The full core suite must stay green. No live
Telnyx call: that still needs an account, a test number, and the
operator's stream request (Mercel).

Measured results and the full suite count are recorded in the
daily log for 2026-12-25.
