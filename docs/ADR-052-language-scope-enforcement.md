# ADR-052: language-scope enforcement downstream of the consent ledger (TDD sections 4 and 14.2)

## Status

Accepted (2027-01-01). ADR-040 created the consent ledger with
two ordered scopes, `acoustic` and `acoustic+language`, and
stated the gap plainly: "Language scope is recorded, not yet
enforced downstream. The stream carries `consent_scope`; the
pipeline does not yet read it to disable the language stream
on an acoustic-only consent." ADR-044, ADR-046, ADR-047,
ADR-048, ADR-049, ADR-050 and ADR-051 then wired every fabric
adapter to the ledger, each recording the validated scope on
the stream and each leaving the same downstream item open.
With ADR-051 every adapter records the scope, so this ADR
closes the item: the pipeline now reads the scope and an
acoustic-only record disables the language stream.

## Decision

1. **The pipeline is the gate, because it is the only place
   language analysis happens.** Three things in
   `ShieldCallPipeline` consume words: the ASR bridge
   (`asr.push_audio`, which for a configured provider sends
   call audio to that provider, and `asr.push_text`), the
   linguistic scorer feeding CSCF fusion, and the shadow
   factorial model's `observe_turn`. All three sit behind
   one property, `language_authorized`, so no caller can
   reach language analysis by choosing a different entry
   point. When language is not authorised, `_process_frame`
   does not call the ASR bridge at all, so no audio leaves
   for transcription, no transcript fragment exists, the
   linguistic scorer and the shadow turn observer are never
   fed, and fusion keeps the no-linguistic state it already
   had (fraud 0.0, linguistic confidence 0.0, no active
   groups). The acoustic scorer, the Channel Passport, the
   shadow cascade windows and CSCF itself run exactly as
   before. No threshold, weight or gate value moves.

2. **Scope binds to the session once, and only ever
   narrows.** `bind_consent_scope(scope)` on the pipeline
   (forwarded by `CallSession.bind_consent_scope`) records
   the validated scope an adapter presented at session
   open. `None` means no ledger validated anything, which
   is the staged behaviour every consent ADR kept:
   enforcement is opt-in through
   `SHIELDCALL_CONSENT_DB_PATH`, and with it unset the
   pipeline behaves exactly as before. A bound
   `acoustic+language` authorises language. A bound
   `acoustic`, or any unrecognised scope value, does not:
   the check is `scope_covers(scope, "acoustic+language")`
   from the ledger module, so unknown values fail closed.
   Once a restricting scope has bound, a later wider scope
   does not widen the session: the scope is fixed at
   session open, like the ref itself in every adapter ADR,
   and a second record presented mid-call cannot upgrade
   what the first record authorised. A wider scope
   followed by a narrower one narrows. Widening requires a
   new session under the wider record.

3. **Binding a restriction clears language state already
   gathered.** In the normal fabric flow the scope binds
   at start, before the first frame, so nothing exists to
   clear. But a session is pre-opened (`POST /v1/calls`)
   and the operator routes can push a transcript or audio
   before the adapter starts. When a restricting scope
   binds, the pipeline resets the linguistic scorer, the
   ASR bridge and the fusion linguistic state
   (`FusionEngine.clear_linguistic`, new: it drops the
   last linguistic score and the co-activation history
   without touching acoustic history), and the session
   clears its stored `last_text`. Language evidence
   gathered before the restriction therefore stops
   influencing risk from the bind onward. What cannot be
   recalled is stated below.

4. **A refused transcript is counted, not stored and not
   scored.** `CallSession.push_transcript` under a
   restricting scope does not record the text, does not
   count a turn, and does not touch the ASR circuit
   breaker; it increments `language_blocked_turns` on the
   session so the refusal is observable without keeping
   the words. `ShieldCallPipeline.push_transcript` under
   a restricting scope returns a `LinguisticScore` with
   fraud 0.0 and confidence 0.0 and an empty discourse
   stage, the same honest empties fusion uses when no
   linguistic update exists, and increments
   `language_blocked_turns` on the pipeline. Confidence
   0.0 is the marker that nothing was measured; the score
   must not be read as a benign measurement. Session
   events report `asr_bypassed` while language is not
   authorised, and the serving layer's event dict gains
   `consent_scope` (the bound scope, or null) so a client
   can tell "language off by consent" from "language
   measured benign". The scope value is not a secret; the
   ref stays out of every response, as before.

5. **Every adapter route binds the scope it validated,
   before the first frame reaches the pipeline.** The six
   websocket and HTTP routes in `serve/http_app.py`
   (Twilio, Telnyx, Vonage, Amazon Connect, FreeSWITCH,
   in-app) bind `stream.consent_scope` to the session
   after each adapter message is handled and before any
   frames from that message are pushed, so the start
   message binds the scope before media flows. Audio
   before start is already refused by the Vonage and
   FreeSWITCH adapters, and the other adapters produce no
   frames before their start or hello. Amazon Connect
   binds right after construction, before the first
   fragment is fed. Asterisk binds in
   `attach_asterisk_listener` after the stream is
   constructed and before the listener binds its port;
   the first datagram still re-validates the record
   (ADR-048), and a refusal there produces no frames.
   SIPREC binds in the session-started callback, where
   the recording session already carries the validated
   scope (ADR-049 sets it before the callback fires) and
   before any RTP frame can be pushed.

## What this slice does not do

- **The direct operator routes are not consent-gated
  before a scope binds.** `POST /v1/calls/{id}/transcript`,
  `/audio` and `/inject`, and the lab websocket, are
  bearer-authenticated operator routes on a pre-opened
  call. If an operator pushes audio or a transcript
  before the fabric adapter starts, that language
  analysis happens under the staged no-scope behaviour,
  and audio already sent to a configured ASR provider
  cannot be recalled. Item 3 clears the resulting state
  when the restricting scope binds, and from the bind
  onward those routes are gated like every other path,
  because they go through the same session and pipeline.
  Gating the operator routes on a ledger record at call
  open is a separate decision about the lab API shape.
- **Shadow turns observed before a restriction binds stay
  in the shadow record.** The factorial model is
  record-only and never feeds CSCF, and there is no
  un-observe. In the fabric flow the bind precedes the
  first frame, so no turn exists; the gap needs an
  operator transcript pushed before adapter start.
- **The hosted analyze route carries no consent scope.**
  It is an ephemeral operator API call with a transcript
  the operator supplies; no consent ref exists in that
  contract, so it keeps the no-scope behaviour. Adding a
  ref to the hosted contract is a separate decision.
- **No legal claim.** The ledger records an authorisation
  and this gate enforces its scope in code; whether the
  authorisation suffices in a jurisdiction is the
  per-deployment legal review the TDD requires.
- No live decision path changes beyond the gate itself:
  CSCF stays the production fusion, and with no scope
  bound every path behaves as it did before this ADR.

## Alternatives considered

**Gate in each adapter instead of the pipeline.** Rejected:
adapters produce frames, not transcripts. The language
stream starts inside the pipeline, where ASR is called on
frame audio, so an adapter-side gate would have to stop
the audio itself, which would also stop the acoustic
analysis the record does authorise.

**Gate only `push_transcript`, leave ASR running.**
Rejected: ASR on call audio is language analysis, and for
a configured provider it sends the audio off the host.
An acoustic-only record must not authorise either, so the
audio path is gated at the same property.

**Refuse the session when the scope is acoustic-only.**
Rejected: the record authorises acoustic analysis, and
the acoustic stream is a real product on its own. Refusing
would punish the narrower consent and push operators to
ask for the wider scope by default.

**Let a later wider scope widen the session.** Rejected
for the ref-fixed-at-open reason in item 2, and because
the widening record would be presented by whoever holds
it mid-call, not at the session open the ledger check is
defined at. The cost is real and stated: after an Amazon
Connect first-fragment refusal and a corrected wider ref
on the same pre-opened call, language stays off for that
session and acoustic analysis continues; a new call
session under the wider record restores it.

## Tests

New `tests/test_language_scope.py`: acoustic-only scope
keeps ASR uncalled on audio while acoustic events still
flow; a scam transcript under acoustic-only scope scores
nothing, stores nothing and counts as blocked;
acoustic+language scores the same transcript; no scope
keeps the previous behaviour; an unknown scope fails
closed; narrowing after widening clears prior linguistic
state so fusion fraud returns to 0.0; widening after
narrowing does not widen; the shadow turn observer is not
fed under acoustic-only scope; session events report
`asr_bypassed`; and a route-level Twilio test where an
acoustic-only record starts the stream, media frames flow,
and a transcript pushed to the same call afterwards is
blocked and not stored, while the event dict reports the
bound scope.
