# ADR-042: Release gates G1 to G8, third stage 5 slice (TDD 11.2)

## Status

Accepted (2026-12-21). Roadmap stage 5 (TDD section 16) is
"safety controls and consented pilots: consent ledger, signed
events, release gates, model card". ADR-040 built the consent
ledger and ADR-041 signed events. This slice builds the
release-gate evaluator. The model card is the remaining named
piece.

TDD section 11.2: "No model, lexicon or calibration map
reaches a user without passing every gate below. The gates
are pre-registered: thresholds are written before a candidate
is scored." Table 22 fixes the eight criteria. Until now
only G7 had an evaluator (ADR-022). The other seven lived as
prose, so a release decision would have been assembled by
hand from scattered reports, with nothing stopping a missing
measurement from being read as a pass.

## Decision

1. **One evaluator, Table 22 thresholds verbatim.**
   `shieldcall/governance/release_gates.py` evaluates an
   evidence document (plain dict, JSON-shaped) against:

   - G1 frozen suite: pooled EER regression at most 0.3
     points, per-cell regression at most 1.0 points, no rise
     in pooled minDCF. EERs are in percentage points, the
     unit Table 22 uses; values outside 0 to 100 are
     malformed, so a fraction such as 0.1178 cannot silently
     pass as 0.1178 percent.
   - G2 calibration: pooled and per-cell Cllr no worse than
     the incumbent, candidate actDCF within 10 percent of
     candidate minDCF.
   - G3 unseen attacks: leave-families-out EER no worse than
     the incumbent in every family.
   - G4 false-alert budget: a conformal risk control
     certificate is present and every cell's certified rate
     is at or under the target rate.
   - G5 fairness: no subgroup false-alert rate above 1.5
     times the pooled rate.
   - G6 latency: frame p95 at most 8 ms and time-to-warning
     p95 at most 2 s, with the reference hardware named.
   - G7 shadow: at least 7 days scored, every disagreement
     with the incumbent reviewed. This is the Table 22 line
     only; ADR-022 remains the detailed G7 procedure and
     its verdict can feed this evidence.
   - G8 provenance: signed artifact, SLSA provenance, a
     SHA-256 data manifest hash, model card updated.

2. **Three verdicts, missing evidence never passes.** Each
   gate returns `pass`, `fail`, or `not_evaluated`. Absent
   or empty evidence is `not_evaluated`, evidence that
   breaks a criterion is `fail`, and malformed evidence
   (wrong types, out-of-range numbers, mismatched candidate
   and incumbent cell sets) raises `ReleaseGateError`
   instead of producing a verdict. A release is `releasable`
   only when all eight gates pass and a human sign-off
   (name and date) is recorded, per ADR-022: a gate verdict
   is not a promotion, and promotion needs a human.

3. **Comparisons are like for like.** Where candidate and
   incumbent are compared per cell or per family, the key
   sets must match exactly and be non-empty. A candidate
   scored on fewer cells than the incumbent is malformed
   evidence, not a pass on the cells it chose to report.
   Boundary values pass: exactly 0.3 points of regression,
   exactly 1.5 times the pooled rate, exactly 7 days.
   Floating-point comparisons use a 1e-9 tolerance so a
   computed 0.30000000000000004 does not fail a boundary
   case, and no larger slack exists anywhere.

4. **Operator CLI.** `scripts/release_gates.py` prints an
   evidence template (`template`), evaluates a JSON file or
   stdin (`evaluate`), and exits 0 only when releasable,
   1 when not releasable, 2 on malformed evidence or usage
   errors. The report names every gate, its verdict, and
   the reasons, so a blocked release says what is missing.

## Consequences

- No live decision path changes. CSCF stays the production
  fusion, no threshold, weight, or gate value moves, and
  nothing is promoted by this slice. The evaluator judges
  evidence; it produces none.
- On today's evidence a real candidate is not releasable:
  there is no labelled shadow run (G7), no subgroup
  false-alert measurement (G5), no conformal certificate
  (G4), and no model card (G8). The evaluator will say so,
  gate by gate, instead of leaving it to memory.
- The evidence format is the contract future measurement
  slices fill in. Numbers must come from the frozen suite
  and the named procedures; the evaluator cannot tell a
  measured number from a typed one, which is why the human
  sign-off stays mandatory.
- Next stage 5 slice: the model card (TDD 11.3), which G8
  requires updated. Still blocked on Mercel: licensed
  ASVspoof data for local reproduction, labelled paired
  development calls and splice sets, live adapter accounts
  and numbers, store products and receipt credentials,
  APNs/FCM provisioning, physical-device pass, worker
  signing key provisioning.
