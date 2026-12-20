# ADR-041: Signed risk events, second stage 5 slice (TDD 13.1, A9)

## Status

Accepted (2026-12-20). Roadmap stage 5 (TDD section 16) is
"safety controls and consented pilots: consent ledger, signed
events, release gates, model card". ADR-040 built the consent
ledger. This slice builds signed events.

The threat is A9, warning spoofing: imitate or replay a
ShieldCall warning to gain trust. The TDD answer is TB2:
"Warnings only in the authenticated app UI, never spoken into
the call", and section 13.1: every RiskEvent "is signed by the
worker key, which the app verifies before rendering (A9)".
Today the serving layer emits plain JSON verdicts. Anything
that can reach the client can forge one, and a captured
HIGH_RISK event can be replayed into a later call. Nothing in
the emitted dict lets a client tell a real verdict from an
invented one.

## Decision

1. **The TDD RiskEvent, fields 1 to 19, as a validated type.**
   `shieldcall/governance/signed_events.py` carries `RiskEvent`
   with exactly the section 13.1 fields in order: session id,
   media timestamp (microseconds), tier (SAFE, SUSPICIOUS,
   HIGH_RISK, ABSTAIN with the TDD enum values), p_threat, lo,
   hi, p_voice, p_script, severity, stage, requested action,
   tactics, belief, action, explanation id, channel cell, and
   the I8 provenance triple (model hash, lexicon lock,
   calibration version). Construction refuses out-of-range
   probabilities, lo above hi, negative timestamps or stages,
   unknown tiers, and empty provenance: an event that cannot
   name the model, lexicon, and calibration that produced it
   is not signable. Probabilities are normalised to float32,
   the TDD wire type, so the JSON form and the signed bytes
   describe the same numbers.

2. **Canonical bytes, specified here, not JSON.** The signature
   covers a domain separator (`shieldcall.risk_event.v1`) and
   then fields 1 to 19 in order, each prefixed with its field
   number: strings as a big-endian u32 length plus UTF-8,
   media_ts_us as u64, tier and stage as u32, floats as
   big-endian float32, repeated fields as a u32 count plus
   each element. JSON float formatting differs across
   languages; this encoding does not, so an app-side verifier
   in any language can reproduce the signed bytes exactly.
   A signature over one event can never be reinterpreted as a
   signature over another field layout.

3. **Ed25519, worker key from the environment.** `EventSigner`
   takes a 32-byte seed; the serving layer reads it base64
   from `SHIELDCALL_EVENT_SIGNING_KEY_B64`. The key id is the
   first 16 hex characters of the SHA-256 of the public key,
   carried in the envelope so a verifier holding several
   pinned keys (rotation) picks the right one. The public key
   itself is never served by this API: a key fetched over the
   same channel as the events authenticates nothing. The app
   pins it out of band. `/health` reports only whether signing
   is configured and the key id fingerprint.

4. **Verification is reasoned and replay-aware.**
   `EventVerifier` holds pinned public keys by key id and
   returns a decision, never raises for a bad envelope:
   malformed, unknown key, bad signature, wrong session
   (when the caller names the session it expects), and
   stale-or-replay. Replay state is per session: once an
   event at media time T is accepted, no event for that
   session at or before T is accepted again. A captured
   warning therefore cannot be re-rendered later in the same
   call, and the expected-session check stops it crossing
   into another call. Only accepted events advance the
   replay watermark, so a forged future-dated event cannot
   lock out the real stream.

5. **Emission policy from section 13.1, as a pure function.**
   `should_emit` returns true for the first event, on a tier
   or action change, when p_threat, p_voice, p_script, or
   severity moves by more than 0.05, and at least once per
   second of media time as a heartbeat, so a silent detector
   is distinguishable from a calm call.

6. **Serving wiring is opt-in and fail-closed, like consent.**
   With `SHIELDCALL_EVENT_SIGNING_KEY_B64` unset, every route
   behaves exactly as before and no signed event is emitted.
   With it set, the three provenance variables
   (`SHIELDCALL_MODEL_HASH`, `SHIELDCALL_LEXICON_LOCK`,
   `SHIELDCALL_CALIB_VERSION`) must all be set too; a partial
   configuration refuses to boot rather than signing events
   with invented provenance. When configured, the event dict
   the stream and ingest routes already send gains a
   `signed_event` envelope built from the current verdict:
   tier, risk, conformal lo/hi, synth and fraud probabilities,
   progression depth as stage, active linguistic groups as
   tactics, belief in hypothesis order, the agent action, and
   the Channel Passport cell when a passport vector exists.
   No verdict yet means no signed event: there is nothing to
   attest.

7. **An operator CLI.** `scripts/signed_events.py keygen`
   prints a fresh seed, public key, and key id (the seed is a
   secret: it goes in the worker environment, never in git);
   `verify` checks an envelope JSON file against a pinned
   public key and reports the reasoned decision.

## What this slice does not do

- **The app does not verify yet.** ShieldCallAI has no
  verifier and no pinned key; until it does, a signed event
  is evidence a client could check, not a warning a user can
  trust. The unsigned fields beside it remain for the lab UI
  and must not be rendered as warnings once the app verifies.
- **Severity, requested action, and explanation id are
  carried empty or zero.** CSCF produces no severity score,
  the factorial discourse model that would fill requested
  action does not exist yet, and explanations are still free
  text where the TDD requires an id into a closed template
  set. Signing invented values would be worse than signing
  honest empties; the fields are in the signed bytes so
  filling them later needs no format change.
- **Emission policy is not yet applied to the stream.** The
  routes still send an event dict per ingest batch; the
  signed envelope rides along. Throttling to the section
  13.1 change-plus-heartbeat rule is wiring for the client
  that consumes it, and `should_emit` is tested ready.
- **No key rotation automation, revocation list, or HSM.**
  Rotation is manual: pin the new public key in the app,
  then change the worker seed. The key-id envelope makes
  the overlap window work.
- No live decision path changes: CSCF stays the production
  fusion, no threshold, weight, or gate value moves, and
  with the environment unset every route is unchanged.

## Alternatives considered

**Sign the JSON dict as sent.** Rejected: the current dict
has no provenance, no belief, and free-text fields, and JSON
canonicalisation across languages is a known trap. The TDD
already specifies the event; sign that.

**HMAC with a shared secret.** Rejected: the app would hold
the same secret as the worker, so anyone extracting it from
the app can forge warnings, which is exactly A9. Ed25519
keeps the signing key on the worker and only a public key
in the app. The TDD also names Ed25519.

**Make signing unconditional.** Rejected for the ADR-040
reason: no client verifies yet and no worker key is
provisioned, so unconditional signing would either break the
lab path or force a committed default key, which would be
worse than no signature. Opt-in with fail-closed partial
configuration is the staging; the stage 5 pilot gate cannot
pass without it on.

## Verification

Tests cover: canonical bytes are deterministic and change
when any field changes; sign then verify round-trips through
the JSON envelope; tampering with tier, probability, session,
or provenance fails as bad signature; an unknown key id and
a wrong pinned key are refused distinctly; replay of an
accepted event and an older event after a newer one are
refused, while a forged future event does not advance the
watermark; wrong-session refusal; malformed envelopes
refused without raising; invalid event construction refused
(probability out of range, lo above hi, empty provenance,
unknown tier); emission policy (first, tier change, action
change, probability move above and below 0.05, heartbeat);
environment configuration (unset means none, partial
provenance refuses, bad seed refuses); and the route wiring
(no signed event unset, a verifiable signed event when
configured, boot refusal on partial configuration). The
full core suite must stay green. No licensed data, no model
download, no live call.

Measured results and the full suite count are recorded in
the daily log for 2026-12-20.
