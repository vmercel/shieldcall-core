# ADR-043: Model card, fourth stage 5 slice (TDD 11.3)

## Status

Accepted (2026-12-22). Roadmap stage 5 (TDD section 16) is
"safety controls and consented pilots: consent ledger, signed
events, release gates, model card". ADR-040 built the consent
ledger, ADR-041 signed events, and ADR-042 the release-gate
evaluator. This slice builds the model card, the last named
stage 5 piece. Gate G8 (ADR-042) requires "model card
updated"; until now that was a boolean someone typed.

TDD section 11.3: "Model card PLANNED. Intended use (warn
authorized users; not identification, not blocking),
evaluation data, per-channel and per-population results,
known out-of-distribution conditions, and the explicit
statement that a warning is not proof of fraud."

## Decision

1. **The card is data, validated before it is prose.**
   `docs/model_card.json` holds the card for the Phase 8
   acoustic model (`phase8/model8.npz`, SHA-256 pinned in
   `phases/phase8/PROTOCOL.md`). `shieldcall/governance/
   model_card.py` validates it and renders
   `docs/MODEL_CARD.md` from it. The rendered file is
   checked in, and a test fails if it drifts from the JSON,
   so the published card cannot quietly diverge from the
   structured record.

2. **Every TDD 11.3 element is required, by name.**
   Intended use, an out-of-scope list that must name
   identification and blocking, a warning statement that
   must contain "not proof of fraud", evaluation data with
   trial count and pooled metrics, per-channel results,
   per-population results, known out-of-distribution
   conditions, limitations, and a source pointer for every
   measured number. Unknown top-level keys are malformed,
   so a mistyped section cannot silently drop off the card.

3. **Not measured is a stated result, not an omission.**
   Per-population entries are either `measured` (a
   false-alert rate with a source) or `not_measured` (with
   the reason). An absent or empty per-population section
   makes the card incomplete and it will not render. Today
   every G5 subgroup (language, accent, AAC users, device
   class) is `not_measured`: no labelled subgroup data
   exists in this repo, and the card says so instead of
   leaving the reader to assume the pooled number covers
   everyone. The same rule applies to the pooled metrics:
   EERs are percentage points in [0, 100], so a fraction
   such as 0.1178 cannot be rendered as 0.1178 percent.

4. **G8 reads the card, not a typed boolean.**
   `model_card_updated(card, artifact_sha256)` returns true
   only when the card is complete and its pinned SHA-256
   matches the candidate artifact. A complete card for a
   different artifact does not satisfy G8 for this one.
   Malformed card data raises `ModelCardError` instead of
   returning a verdict, matching ADR-042.

5. **Operator CLI.** `scripts/model_card.py validate`
   (exit 0 complete, 1 incomplete, 2 malformed), `render`
   (refuses an incomplete card), and `check` (rendered file
   matches the JSON). Defaults are the checked-in paths.

## Consequences

- No live decision path changes. CSCF stays the production
  fusion; the Phase 8 model is a benchmark artifact and
  Tier 1 windowed scores still need their own shadow
  measurement (ADR-016). The card states this, and states
  that the 11.78% whole-clip EER is not real-call
  performance and must not be quoted for windowed scores.
- The card does not make a release pass. G8 still needs a
  signed artifact, SLSA provenance, and a data manifest
  hash, none of which exists yet; G4, G5, and G7 evidence
  is still missing. What changes is that "model card
  updated" is now checkable against a real document.
- Updating the card for a new candidate means editing the
  JSON from measured reports, re-rendering, and letting
  the drift test confirm the pair. Numbers typed from
  memory would still validate structurally; the source
  pointers and the human sign-off in ADR-042 remain the
  guard against that, and this ADR does not claim more.
- Still blocked on Mercel: licensed ASVspoof data for
  local reproduction, labelled paired development calls
  and splice sets (which is also what per-population
  measurement needs), live adapter accounts and numbers,
  store products and receipt credentials, APNs/FCM
  provisioning, physical-device pass, worker signing key
  provisioning, and artifact signing for G8.
