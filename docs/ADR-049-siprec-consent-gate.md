# ADR-049: SIPREC adapter wired to the consent ledger (TDD sections 4 and 14.2)

## Status

Accepted (2026-12-29). ADR-040 wired the in-app adapter to the
consent ledger, ADR-044 wired Twilio, ADR-046 wired Telnyx,
ADR-047 wired Vonage, and ADR-048 wired Asterisk. Each left
the remaining adapters for follow-up work, one at a time,
because each carries the subject differently. This ADR wires
the sixth adapter, SIPREC (ADR-010). ADR-048 noted that
SIPREC shares the RTP machinery with Asterisk but opens its
session over SIP, so its ref channel is a separate decision;
this is that decision.

The TDD target is unchanged. Section 4: "`consent_ref` is
validated against the consent ledger when the session opens.
Without a valid record no session exists, so there is nothing
to fork into." Section 14.2: adapters query the ledger at
session open; revocation takes effect at the next session
open.

Protocol: SIPREC (RFC 7865) defines no consent or
authorization field. The INVITE carries SDP and recording
metadata (RFC 7866); the metadata schema allows extension
elements in other namespaces, and SIP itself allows new
header fields (RFC 3261 section 7.3.1: a UAS must ignore
header fields it does not understand, which is what makes a
custom header safe to send to other implementations and
readable by this one). Until now the adapter therefore had
no way to be presented with a consent record at all, even
when the operator had one.

## Decision

1. **The ref is presented in a custom INVITE header.** The
   Session Recording Client (SRC, the operator's PBX or SBC)
   presents the call's consent ref in an
   `X-ShieldCall-Consent-Ref` header on the initial INVITE.
   SIP is the one fabric transport where the session-open
   message itself is extensible by the operator who
   configures the SRC, so the ref travels with the session
   open it authorizes, like the Twilio custom parameter
   (ADR-044) and the Vonage NCCO header (ADR-047), rather
   than out of band as Asterisk required (ADR-048). Only
   that one header is read. It is not echoed in any
   response, and it is not copied into the recording
   session's metadata.

2. **With a ledger, the INVITE is refused without a valid
   record, before anything exists.** `SiprecSipHandler`
   gains an optional `consent_ledger`. On a new INVITE
   (no live dialog for the Call-ID), after the siprec tag,
   SDP, and metadata checks that already answer 488, the
   header ref must validate for acoustic scope. A refused
   record (missing, empty, unknown, revoked, expired,
   scope-insufficient) is answered `403 Forbidden` with the
   ledger's reason code in the reason phrase, and nothing
   is created: no recording session, no dialog, no RTP
   port allocation, no `on_session_started` call, so the
   serving layer opens no runtime call and binds no media
   listener. There is nothing to fork into, in the
   section 4 sense. A ledger that cannot be reached is
   answered `503 Service Unavailable` and likewise creates
   nothing: "cannot check" is not authorized. The
   validated ref and scope are kept on the recording
   session (`consent_ref`, `consent_scope`) for audit and
   for the downstream language gate when it lands.

3. **Re-INVITE and UPDATE are not re-validated.** A
   re-INVITE on a live dialog is the same session, not a
   new session open, so it is not re-checked even if the
   record was revoked after the initial INVITE, and a ref
   header on it is ignored: the ref fixed at session open
   stands. Revocation takes effect at the next session
   open, as section 14.2 states and as every other adapter
   behaves; here that is the next initial INVITE, including
   a new INVITE reusing a Call-ID whose dialog has ended
   with BYE. Media datagrams are not re-checked either:
   the INVITE is this adapter's session open, and unlike
   Asterisk there is no attach-then-create gap, because
   the ports are allocated in the same exchange that
   validates the ref.

4. **No subject binding is possible, and none is faked.**
   Telnyx could bind the record to a leg of the call
   because its `start` carries the `from` and `to` numbers
   from the carrier (ADR-046 item 3), independent of the
   operator presenting the ref. Here both the header and
   the metadata come from the same SRC, and the scored
   participant's AOR is not reliably a phone number
   (`sip:bob@biloxi.com` is the RFC 7866 example), so
   checking the record against the AOR would prove SRC
   consistency, not that the record names a party to the
   call. Any valid record opens the session, and the
   operator obligation stands: the SRC must be presented
   with that call's consent ref. What the gate proves is
   that a valid, unrevoked record was presented at
   session open by an allowlisted SRC, not that it names
   a party to this call. It also does not authenticate
   the SRC or the RTP flow: SIP Digest authentication is
   still not implemented (ADR-010), so the `allowed_srcs`
   allowlist, the per-stream `allowed_peer`, and the
   firewall controls still apply unchanged.

5. **The ref crosses the SIP signalling path.** Unlike
   Asterisk, where the ref never traversed the fabric
   (ADR-048 item 1), a header ref is visible to anything
   that can read the INVITE, and this listener speaks SIP
   over UDP with no TLS. The ref is bearer-like: whoever
   holds it can present it. The controls are the ones in
   item 4 (allowlist, firewall), plus the operator
   obligation not to log INVITE headers wholesale. This
   is the same exposure class as the Twilio and Vonage
   refs in provider systems (ADR-044, ADR-047); it is
   stated here because the operator, not a provider,
   owns this path. SIP over TLS is not implemented in
   this slice and is not claimed.

6. **Without a ledger, the ref is recorded, not
   validated.** The same staging as ADR-040, ADR-044,
   ADR-046, ADR-047 and ADR-048, for the same reason:
   enforcement turns on by environment, and with
   `SHIELDCALL_CONSENT_DB_PATH` unset every existing
   SIPREC integration behaves exactly as ADR-010 left it,
   except that a presented header ref is kept on the
   recording session for audit. `consent_scope` stays
   `None` in that state, so nothing downstream can
   mistake the recording for a check.

7. **`attach_siprec_listener` resolves the ledger from
   the environment and fails closed.** SIPREC has no HTTP
   route, so the attach call is the serving-layer entry,
   the equivalent of the websocket routes and of
   `attach_asterisk_listener` (ADR-048 item 6). It
   resolves the ledger from `SHIELDCALL_CONSENT_DB_PATH`
   (cached per path, rebuilt when the path changes)
   unless the caller passes a ledger explicitly. Passing
   no ledger does not turn off environment enforcement:
   that is a deployment decision, not a per-call one. If
   the path is configured but the database cannot be
   opened, the attach raises `ConsentLedgerError` before
   the SIP socket is bound, rather than serving without
   the gate; a failed open is not cached, so it raises on
   every attach. `SiprecSipListener` itself takes the
   ledger explicitly and reads no environment, like the
   adapters.

## What this slice does not do

- **Language scope is recorded, not yet enforced
  downstream,** exactly as ADR-040 left it. An
  acoustic-only record must not be treated as permission
  to run language analysis.
- **The other adapters still do not query the ledger.**
  Amazon Connect and FreeSWITCH each carry the subject
  differently; wiring them is follow-up work, one adapter
  at a time.
- **No SIP authentication is added.** Digest
  authentication and SIP over TLS remain unimplemented
  (ADR-010); the allowlist is still the gate for who may
  present a ref at all.
- **No legal claim.** The ledger records an
  authorization; whether it suffices in a jurisdiction is
  the per-deployment legal review the TDD requires.
- No live decision path changes: CSCF stays the
  production fusion, no threshold, weight, or gate value
  moves, and with the environment variable unset the
  SIPREC listener behaves as before apart from where a
  presented ref is kept.

## Alternatives considered

**Carry the ref in a metadata extension element.**
Rejected: RFC 7866 allows extensions, but the metadata
document is generated by the SRC's recording machinery
from the call state, and per-call custom elements are
less commonly configurable on PBXs and SBCs than a custom
SIP header on the recording profile. It would also put
the ref inside a document that operators routinely store
as the recording's metadata record, which is exactly
where a bearer-like identifier should not accumulate.

**Encode the ref in the session_id or a participant AOR.**
Rejected: the session_id is the call binding and is
visible in metadata and logs; the AOR identifies a party,
not an authorization. Neither is a credential channel,
and overloading either would corrupt the identity the
adapter attributes streams by.

**Operator-side lookup by scored AOR.** Rejected: it
would replace the presented-ref model every other adapter
uses with a subject lookup, and the scored AOR is a
per-listener constant, so one record would silently
authorize every call that listener ever takes. The ref
must be presented per session, as section 4 states.

**Validate on every re-INVITE and UPDATE.** Rejected:
section 14.2 puts revocation at the next session open,
and a re-INVITE is not one. Re-checking mid-session
would also make a metadata update fail for a reason the
SRC cannot act on without tearing down a live recording.

**Answer 488 for a refused record.** Rejected: 488 means
the offer is not acceptable here (SDP, metadata, codec),
which is what the existing checks use it for. A consent
refusal is an authorization refusal, and 403 says so;
503 separates "the ledger cannot be reached" from "the
record does not authorize this", so an operator can tell
a configuration outage from a missing consent.

## Verification

Tests cover: a valid ref accepted with its scope kept on
the session and the session started; an acoustic+language
scope kept; missing, empty, unknown, revoked and expired
refs refused with 403 and the reason code, creating no
session, dialog, or port allocation (a later valid INVITE
on the same Call-ID is accepted as new); a ledger that
raises refused with 503 and nothing created; the ref not
echoed in the 200 response; revocation after session open
not re-checked on re-INVITE, then refused on the next
initial INVITE after BYE; no-ledger behaviour recording
the ref with scope `None` and accepting an INVITE with no
ref at all; the listener passing its ledger through (a
refused INVITE opens no runtime call and binds no media
listener, an accepted one does); and
`attach_siprec_listener` enforcing consent when
`SHIELDCALL_CONSENT_DB_PATH` is set (refused without a
ref, accepted with a granted ref through to an opened
runtime call), refusing the attach when the configured
ledger cannot be opened, twice, and keeping ADR-010
behaviour with the variable unset. The full core suite
must stay green. No live SIPREC call: that still needs a
real SRC (a PBX or SBC configured to fork recording
sessions and insert the header), which is the operator's
infrastructure (Mercel).

Measured results and the full suite count are recorded in
the daily log for 2026-12-29.
