# ADR-044: Twilio adapter wired to the consent ledger (TDD sections 4 and 14.2)

## Status

Accepted (2026-12-23). Stage 5's four named pieces shipped
(ADR-040 consent ledger, ADR-041 signed events, ADR-042 release
gates, ADR-043 model card). ADR-040 stated its own limit plainly:
"no other adapter queries the ledger yet", with the wiring to
follow one adapter at a time because each carries the subject
differently. This ADR wires the second adapter, Twilio, because
it is the first provider adapter in the fabric (ADR-008) and its
protocol already has a place for the ref: the `start` message's
`customParameters`, which the operator sets in TwiML with
`<Parameter name="consent_ref" value="..."/>` inside `<Stream>`.
Until now the adapter ignored `customParameters` entirely, so a
Twilio fork could not present a consent record even when the
operator had one.

The TDD target is unchanged from ADR-040. Section 4:
"`consent_ref` is validated against the consent ledger when the
session opens. Without a valid record no session exists, so
there is nothing to fork into." Section 14.2: adapters query the
ledger at session open; revocation takes effect at the next
session open.

## Decision

1. **The ref travels in `customParameters.consent_ref`.**
   `TwilioMediaStream` reads exactly that one key out of
   `start.customParameters`. The rest of the object is neither
   stored nor logged: custom parameters are operator data and
   can carry anything, so the adapter takes the one field it
   has a use for and leaves the others alone. A
   `customParameters` that is present but not an object, or a
   `consent_ref` that is present but not a string, is a
   protocol error, refused like every other malformed start
   field. Twilio sends parameter values as strings, so a
   non-string is a broken operator integration, not a shape to
   coerce.

2. **With a ledger, the start is refused without a valid
   record.** `TwilioMediaStream` gains an optional
   `consent_ledger`, mirroring `InAppMediaStream` (ADR-040
   item 4). With one, `start` must carry a `consent_ref` that
   validates for acoustic scope, or the start raises
   `TwilioError` with the ledger's reason (missing, unknown,
   revoked, expired, scope-insufficient) and the stream never
   starts: `started` stays false, so media after a refused
   start is refused as media-before-start and no frame reaches
   the pipeline. A ledger that cannot be reached refuses too:
   "cannot check" is not authorized. The validated scope is
   kept on the stream (`consent_scope`) beside the ref
   (`consent_ref`), for the downstream language gate when it
   lands.

3. **Without a ledger, the ref is recorded, not validated.**
   The same staging as ADR-040 item 4, for the same reason:
   enforcement turns on by environment, and with
   `SHIELDCALL_CONSENT_DB_PATH` unset every existing Twilio
   integration behaves exactly as ADR-008 left it, except that
   a presented `consent_ref` is now kept on the stream for
   audit instead of dropped. `consent_scope` stays `None` in
   that state, so nothing downstream can mistake the recording
   for a check.

4. **The route passes the shared ledger and fails closed.**
   `/v1/ingest/twilio` resolves the same cached ledger as the
   in-app route. If the path is configured but the database
   cannot be opened, the connection is refused with close code
   4503 before any message is read, rather than serving
   without the gate. The per-integration token check and the
   pre-opened-call gate (P2-6b) keep their order and codes;
   consent is checked at `start`, inside the adapter, where
   the ref arrives.

## What this slice does not do

- **The record is not bound to the call.** Twilio's `start`
  carries `accountSid` and `callSid`, not the from/to numbers,
  so there is nothing in the message to check the record's
  subject against. The operator's TwiML asserts the ref for
  that call, the same trust shape as the in-app hello, and
  choosing the right record for the number remains the
  operator's responsibility. The ledger row still names the
  subject, so an audit can see whose authorization was
  presented.
- **Language scope is recorded, not yet enforced downstream,**
  exactly as ADR-040 left it. An acoustic-only record must not
  be treated as permission to run language analysis.
- **The other adapters still do not query the ledger.**
  Telnyx, Vonage, Asterisk, SIPREC, Amazon Connect and
  FreeSWITCH each carry the subject differently (several carry
  no operator parameter object at all); wiring them is
  follow-up work, one adapter at a time.
- **No legal claim.** The ledger records an authorization;
  whether it suffices in a jurisdiction is the per-deployment
  legal review the TDD requires.
- No live decision path changes: CSCF stays the production
  fusion, no threshold, weight, or gate value moves, and with
  the environment variable unset the Twilio route behaves as
  before apart from recording a presented ref.

## Alternatives considered

**Carry the ref in the stream URL query string**, beside
`call_id` and `token`. Rejected: the URL is built once in TwiML
for the number, while consent is per subject and revokes; a ref
in the URL would also land in request logs next to the token.
`customParameters` is the channel Twilio provides for exactly
this per-call operator data, and it arrives inside the
authenticated stream, at session open, where section 14.2 puts
the check.

**Validate in the route instead of the adapter.** Rejected for
the ADR-040 reason: `start` is where the ref arrives and where
every other start field is refused; a route-level check would
re-parse the message and leave the adapter usable without the
gate by any future caller.

**Require the record's subject to match `accountSid`.**
Rejected: the subject kinds are `number` and `app_account`
(ADR-040), and an account SID is neither. Inventing a third
subject kind to make the check pass would record the operator
as the consenting party, which is the one thing the ledger
must not say.

## Verification

Tests cover: a valid ref in `customParameters` accepted with
its scope kept; missing, empty, unknown, and revoked refs
refused at `start` with the stream unstarted and media after
the refusal producing no frames; a ledger that raises refused
as unavailable; malformed `customParameters` and non-string
`consent_ref` refused as protocol errors; no-ledger behaviour
recording the ref with scope `None` and accepting a start with
no parameters at all; unrelated custom parameters ignored and
not stored; and the route refusing a start without consent
when `SHIELDCALL_CONSENT_DB_PATH` is set, accepting one with a
granted ref through to a clean stop, and refusing the
connection with 4503 when the configured ledger cannot be
opened. The full core suite must stay green. No live Twilio
call: that still needs an account, a number, and the
operator's TwiML (Mercel).

Measured results and the full suite count are recorded in the
daily log for 2026-12-23.
