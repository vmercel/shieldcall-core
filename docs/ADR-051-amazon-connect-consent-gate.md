# ADR-051: Amazon Connect adapter wired to the consent ledger (TDD sections 4 and 14.2)

## Status

Accepted (2026-12-31). ADR-040 wired the in-app adapter to the
consent ledger, ADR-044 wired Twilio, ADR-046 wired Telnyx,
ADR-047 wired Vonage, ADR-048 wired Asterisk, ADR-049 wired
SIPREC, and ADR-050 wired FreeSWITCH. Each left the remaining
adapters for follow-up work, one at a time, because each
carries the subject differently. This ADR wires the eighth
and last fabric adapter, Amazon Connect (ADR-013). Every
fabric adapter now queries the ledger at session open.

The TDD target is unchanged. Section 4: "`consent_ref` is
validated against the consent ledger when the session opens.
Without a valid record no session exists, so there is nothing
to fork into." Section 14.2: adapters query the ledger at
session open; revocation takes effect at the next session open.

Protocol (ADR-013, verified there against the Amazon Connect
docs): Connect streams call audio into Kinesis Video Streams
and the operator's consumer pulls MKV fragments with GetMedia
and POSTs each complete fragment to the sidecar route. The
fragment is written by Amazon Connect, not by the operator.
Its Tags carry the fragment number, ContactId, InstanceId and
MimeType, and nothing the operator can set per call, so there
is no in-band parameter object to present a ref in, unlike the
Twilio custom parameter (ADR-044) or the FreeSWITCH metadata
object (ADR-050). Until now the adapter therefore had no way
to be presented with a consent record at all, even when the
operator had one.

## Decision

1. **The ref is presented by the consumer at construction,
   through a header on the first fragment POST.** The
   operator's KVS consumer presents the call's consent ref in
   an `X-ShieldCall-Consent-Ref` header, the same header name
   SIPREC uses (ADR-049), on the first fragment POST for a
   call. The route passes it to `AmazonConnectStream` as
   `consent_ref`, with an optional `consent_ledger`, following
   the Asterisk construction presentation (ADR-048), because
   the party who opens this session is the consumer, not the
   platform that wrote the fragment. Only that one header is
   read. It is kept on the stream as `consent_ref`, is not
   echoed in any response, and a header on a later POST is
   ignored: the ref fixed at session open stands. A
   `consent_ref` that is present but not a string is refused
   at construction, with or without a ledger, like every other
   malformed construction argument. An empty header is treated
   as no ref presented.

2. **With a ledger, construction is refused without a valid
   record.** With a ledger supplied, the ref must validate for
   acoustic scope at construction, or construction raises
   `AmazonConnectConsentError` with the ledger's reason
   (missing, unknown, revoked, expired, scope-insufficient).
   No stream object is handed out and the route caches
   nothing, so no fragment is accepted and the consumer can
   retry the first fragment with a corrected header. There is
   nothing to fork into, in the section 4 sense, and it is
   refused before any audio is parsed rather than after. A
   ledger that cannot be reached refuses too: "cannot check"
   is not authorised. The validated scope is kept on the
   stream (`consent_scope`) beside the ref, for the downstream
   language gate when it lands. The ref value itself is never
   put in an error message or a response body.

3. **The first fragment re-validates.** Construction and the
   first fragment are not the same moment for a direct caller:
   the consumer opens the call, then starts pulling GetMedia,
   and media arrives when Connect sends it. A revocation or
   expiry in that gap must not be scored under. So until one
   fragment has been fed successfully, `feed_fragment`
   re-validates the ref before parsing, and a refusal there
   finishes the stream and raises, so no later fragment is
   scored under a record that no longer holds; the route
   evicts a finished stream, so a corrected ref can open a
   fresh session for the same call. A malformed first fragment
   does not open the session, so the next fragment is checked
   again. Later fragments are not re-checked: revocation
   mid-stream takes effect at the next session open, as
   section 14.2 states and as every other adapter behaves.
   Here that is the next first fragment POST after the call
   is closed and its stream dropped, which constructs a new
   adapter instance and is validated the same way. This is the
   Asterisk first-datagram rule (ADR-048 item 3) in fragment
   form.

4. **No subject binding is possible, and none is faked.**
   Telnyx could bind the record to a leg of the call because
   its `start` carries the `from` and `to` numbers from the
   carrier (ADR-046 item 3). A fragment carries the ContactId,
   which the adapter already checks against the pre-opened
   call (ADR-013 item 8), and the InstanceId, but no party
   number, and the only party who could assert a number here
   is the same consumer presenting the ref, so checking the
   record against an asserted number would prove nothing (the
   Vonage position, ADR-047 item 3). Any valid record opens
   the stream, and the operator obligation stands: the
   consumer must present that call's consent ref on its first
   fragment POST, built per call, not a static header value
   pasted into the consumer's configuration for every call.
   What the gate proves is that a valid, unrevoked record was
   presented at session open by an authenticated consumer, not
   that it names a party to this call.

5. **Without a ledger, the ref is recorded, not validated.**
   The same staging as ADR-040, ADR-044, ADR-046, ADR-047,
   ADR-048, ADR-049 and ADR-050, for the same reason:
   enforcement turns on by environment, and with
   `SHIELDCALL_CONSENT_DB_PATH` unset every existing Amazon
   Connect integration behaves exactly as ADR-013 left it,
   except that a presented `consent_ref` is kept on the stream
   for audit. `consent_scope` stays `None` in that state, so
   nothing downstream can mistake the recording for a check.

6. **The route passes the shared ledger and fails closed.**
   `/v1/ingest/amazon-connect` resolves the same cached ledger
   as the other consent-gated routes, but only when a POST
   opens a session (no cached stream for the call): later
   POSTs are the same session and do not re-resolve it. If the
   path is configured but the database cannot be opened, the
   POST is refused with 503 before any stream exists, rather
   than serving without the gate; a refused record answers
   403, and a malformed fragment keeps its 400. Consent
   refusals are a distinct error subclass
   (`AmazonConnectConsentError`, carrying whether the check
   itself was unavailable) so the route can tell them apart
   without matching on message text, while existing
   `AmazonConnectError` handling still catches them. The
   per-integration token check and the pre-opened-call gate
   (P2-6b) keep their order and codes: auth first, then the
   call gate, then consent at session open.

## What this slice does not do

- **The ref sits in the consumer's configuration and request
  headers.** The header is part of the consumer's POST, so the
  ref can appear wherever that request is written or logged.
  The ref is bearer-like: whoever holds it can present it.
  The consumer must build the header per call (item 4), use
  HTTPS so the header is not sent in clear, keep the
  per-integration token controls ADR-013 already requires,
  and not log request headers wholesale. The route token
  itself stays in the query string as ADR-013 left it; moving
  it is a separate decision, and the consent ref was not put
  beside it because query strings are logged far more widely
  than headers (the ADR-047 reasoning).
- **Language scope is recorded, not yet enforced downstream,**
  exactly as ADR-040 left it. An acoustic-only record must not
  be treated as permission to run language analysis. With this
  ADR every fabric adapter records the validated scope, so the
  downstream language gate is now the open consent item.
- **No legal claim.** The ledger records an authorisation;
  whether it suffices in a jurisdiction is the per-deployment
  legal review the TDD requires.
- No live decision path changes: CSCF stays the production
  fusion, no threshold, weight, or gate value moves, and with
  the environment variable unset the Amazon Connect route
  behaves as before apart from recording a presented ref.

## Alternatives considered

**Carry the ref in a fragment Tag.** Rejected: the Tags are
written by Amazon Connect and the operator cannot add a tag
per call, so there is no tag to carry it in. Writing one would
mean the consumer rewriting the MKV fragment before POSTing
it, which would put a bearer-like identifier inside the media
artefact itself, where it would be stored with any fragment
kept for debugging, and would break the adapter's rule that
the fragment is checked as Connect wrote it.

**Carry the ref in the POST query string, beside the token.**
Rejected: query strings are logged by proxies and servers far
more widely than headers (the ADR-047 and ADR-050 reasoning,
unchanged), and a ref fixed in a configured URL invites the
static, every-call ref item 4 warns against. The header at
least sits in the per-request part of the consumer's code.

**Bind the record to the ContactId or InstanceId.** Rejected:
those identify the contact and the Connect instance, not a
party to the call, so a record naming either would prove
nothing about the scored caller's consent. The ContactId check
already does its own job, binding the fragment to the
pre-opened call.

**Validate in the route instead of the adapter.** Rejected for
the ADR-040 reason: construction is where the ref arrives and
where every other construction argument is refused; a
route-level check would leave the adapter usable without the
gate by any future caller, and the first-fragment re-check
(item 3) has to live in the adapter in any case.

**Validate only at construction, with no first-fragment
re-check.** Rejected for the ADR-048 reason: the gap between
opening the call and the first fragment is real, and a record
revoked in that gap would otherwise be scored under for the
whole call. The re-check costs one ledger read per session.

## Verification

Tests cover: a valid ref accepted with its scope kept and
audio flowing; an acoustic+language scope kept; missing,
empty and unknown refs refused at construction with the ref
value kept out of the refusal; revoked and expired refs
refused; a ledger that raises refused as unavailable; a
non-string `consent_ref` refused as a protocol error with and
without a ledger; no-ledger behaviour recording the ref with
scope `None` and accepting no ref at all; revocation between
construction and the first fragment refused terminally with
no frames produced and later fragments refused as finished; a
malformed first fragment leaving the session unopened, so a
revocation after it still refuses the first real audio;
revocation after the session opens not re-checked on later
fragments, then refused at the next session open on a fresh
instance; and the route refusing a first fragment POST
without consent with 403 when `SHIELDCALL_CONSENT_DB_PATH` is
set, accepting a corrected retry with a granted ref through
to flowing audio, ignoring a different ref header on later
POSTs, keeping the live session after revocation, refusing
the next session for the same call after close and reopen,
refusing with 503 when the configured ledger cannot be
opened, twice, and keeping ADR-013 behaviour with the
variable unset. The full core suite must stay green. No live
Amazon Connect call: that still needs a Connect instance with
live media streaming enabled, a KVS stream, and the operator's
consumer (Mercel).

Measured results and the full suite count are recorded in the
daily log for 2026-12-31.
