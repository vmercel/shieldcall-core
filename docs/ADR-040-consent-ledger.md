# ADR-040: Consent ledger, first stage 5 slice (TDD sections 4 and 14.2)

## Status

Accepted (2026-12-19). Roadmap stage 5 (TDD section 16) is
"safety controls and consented pilots: consent ledger, signed
events, release gates, model card". None of the four exists in
code yet. This ADR builds the first, because the other three
assume it: a signed event or a pilot warning is only lawful on
a call somebody authorized, and today nothing checks that.

The gap is concrete and already named in the code. ADR-015
item 8 left the in-app adapter recording `consent_ref` for
audit and validating it against nothing, because no ledger
existed. The TDD is not ambiguous about the target state.
Section 4: "`consent_ref` is validated against the consent
ledger when the session opens. Without a valid record no
session exists, so there is nothing to fork into." Section
14.2: "The consent ledger records who authorized analysis,
for which numbers or app accounts, in which jurisdiction, and
with what scope (acoustic only, or acoustic and language).
Adapters query it at session open (TB1). Revocation takes
effect at the next session open and deletes the user's
feedback labels from the L3 buffer."

## Decision

1. **A SQLite-backed ledger, stdlib only.**
   `shieldcall/governance/consent.py`, following the quota
   store's pattern (WAL, busy timeout, one lock, fail closed
   on open). One row per consent record: `consent_ref`
   (generated, unguessable), `subject_kind` (`app_account` or
   `number`), `subject_id` (the account id or number the
   authorization covers), `jurisdiction`, `scope`,
   `granted_at`, `expires_at` (optional), `revoked_at` and
   `revoke_reason` (set once, by revocation). Grant fields
   are never updated after insert; revocation is the only
   mutation, so the row is its own audit trail. The subject
   is stored as supplied: the ledger's job is to answer "who
   authorized this", and a hash cannot answer it. That makes
   the database file personal data; it stays on the operator's
   host, like the quota database, and is never served.

2. **Scope is the TDD's two values, ordered.**
   `acoustic` and `acoustic+language`. The second covers the
   first; nothing else is accepted at grant time. Validation
   takes a required scope and refuses a record that does not
   cover it, so an acoustic-only consent cannot silently
   authorize language analysis when that wiring lands.

3. **Validation is fail-closed and reasoned.**
   `validate(consent_ref, required_scope, now)` returns a
   decision, never raises for a bad ref: missing, unknown,
   revoked, expired, and scope-insufficient are distinct
   reason codes, so a refusal in a log says which. A store
   error raises `ConsentLedgerError`; callers must treat
   "cannot check" as "not authorized", the same contract as
   the quota store. Revocation takes effect at the next
   validation, which is the next session open, exactly as
   section 14.2 states; a session already open is not torn
   down by this slice.

4. **The in-app adapter enforces it when a ledger is given.**
   `InAppMediaStream` gains an optional `consent_ledger`.
   With one, the hello must carry a `consent_ref` that
   validates for acoustic scope, or the hello is refused and
   the stream never starts: no session, nothing to fork
   into. The validated scope is kept on the stream
   (`consent_scope`) for the downstream language gate. With
   no ledger, behaviour is byte-for-byte what ADR-015 left:
   the ref is recorded, not validated, and the code says so.
   Enforcement is staged this way because there is still no
   app client that can obtain a consent record (ADR-015 item
   11); making the gate unconditional today would refuse
   every fork, including the lab loopback, without making any
   real call more lawful.

5. **The route turns it on by environment.**
   `SHIELDCALL_CONSENT_DB_PATH` set means the
   `/v1/ingest/inapp` route opens that ledger (cached per
   path, rebuilt when the path changes, so tests can set it
   per case) and passes it to every stream. If the path is
   set but the database cannot be opened, the connection is
   refused: a configured-but-broken ledger must not degrade
   to no ledger. Unset means no ledger and the ADR-015
   behaviour, stated in the route comment.

6. **An operator CLI.** `scripts/consent_ledger.py` with
   `grant`, `revoke`, `validate`, and `list` subcommands
   against a `--db` path (or the same environment variable),
   so a pilot operator can create and withdraw records
   without writing code. `grant` prints the new
   `consent_ref`; that ref is what the app puts in its
   hello.

## What this slice does not do

- **No other adapter queries the ledger yet.** Twilio,
  Asterisk, SIPREC and the rest open sessions through the
  pre-opened-call gate; wiring each to validate a consent
  record for its number or account is follow-up work, one
  adapter at a time, because each carries the subject
  differently. The ledger API is adapter-agnostic so that
  work is wiring, not redesign.
- **Language scope is recorded, not yet enforced downstream.**
  The stream carries `consent_scope`; the pipeline does not
  yet read it to disable the language stream on an
  acoustic-only consent. Until it does, an acoustic-only
  record must not be treated as permission to run language
  analysis, and this ADR does not claim otherwise.
- **Revocation deletes no feedback labels, because there is
  no L3 feedback buffer in the code to delete from.** When
  that buffer exists, revocation must call into it; the
  ledger's revoke path is the single place to hook.
- **No legal claim.** The ledger records an authorization;
  whether that authorization is sufficient in a jurisdiction
  is the per-deployment legal review the TDD requires
  (Table 25). Jurisdiction is recorded so that review has
  something to review.
- No live decision path changes: CSCF stays the production
  fusion, no threshold, weight, or gate value moves, and
  with the environment variable unset every existing route
  behaves exactly as before.

## Alternatives considered

**Make the gate unconditional now.** Rejected for the reason
in item 4: no client can present a valid ref yet, so the
only effect would be breaking the lab path. The staging is
the same shape as shadow fusion: build the check, run it
where it can be exercised, make it mandatory when a real
client exists. The risk is that "opt-in" becomes permanent;
the counterweight is that stage 5's pilot gate cannot pass
without it, and the route comment names the unset state.

**Store a hash of the subject instead of the subject.**
Rejected: section 14.2 says the ledger records who
authorized analysis for which numbers or accounts. An audit
that cannot name the subject cannot answer a deletion or
revocation request. The exposure is bounded by keeping the
file local and unserved, and it is stated plainly above
rather than designed away on paper.

**Validate in the route instead of the adapter.** Rejected:
the hello is where `consent_ref` arrives and where every
other hello field is refused; a route-level check would have
to re-parse the first message and would leave the adapter
usable without the gate by any future caller. The adapter
takes the ledger as a constructor argument, like the
decoder.

## Verification

Tests cover: grant then validate passes for acoustic and,
with the wider scope, for language; acoustic-only refused
for language; unknown, missing, revoked, and expired refs
refused with distinct reasons; revocation effective at the
next validation and idempotent; duplicate subject grants
coexist as separate refs; invalid scope, subject kind, and
empty fields refused at grant; persistence across reopening
the same file; the adapter refusing a hello with no ref, an
unknown ref, and a revoked ref when a ledger is supplied,
accepting a valid one and keeping its scope, and behaving
exactly as ADR-015 with no ledger; and the route refusing a
hello without consent when `SHIELDCALL_CONSENT_DB_PATH` is
set, accepting one with a granted ref, and refusing the
connection when the configured path cannot be opened. The
full core suite must stay green. No licensed data, no model
download, no live call.

Measured results and the full suite count are recorded in
the daily log for 2026-12-19.
