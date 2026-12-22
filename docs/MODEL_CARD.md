# Model card: ShieldCall Phase 8 acoustic model

Card version 1, updated 2026-12-22.
Generated from `docs/model_card.json` by
`scripts/model_card.py render`; edit the JSON, not this file.

## Model

- Artifact: `phase8/model8.npz`
- SHA-256: `ec4b535916128ba7ea19fb59426b783b7297253715200bb188e3a126953cfcaa`
- Architecture: Truncated wav2vec2-base (first 4 transformer layers) pooled statistics with a logistic regression head, trained with channel views and Griffin-Lim copy-synthesis pseudo-spoofs.
- Training data: ASVspoof 2019 LA train and dev only (19,600 views in the final refit); no ASVspoof 2021 audio, keys, or scores used in training or selection.
- Status: Research prototype and benchmark artifact. Not in the live decision path: CSCF remains the production fusion, and Tier 1 windowed scoring still needs its own shadow measurement before any live use (ADR-016).

## Intended use

Warn authorized users on calls they have consented to have analysed, as one signal that speech may be synthetic. The warning supports the user's own judgement; it does not decide for them.

## Out of scope

- Speaker identification: the model scores synthetic-speech likelihood, it does not identify who is speaking.
- Call blocking or any automatic refusal of a call: the detector fails open and the verdict is a warning, never a block.
- Proof of fraud, or evidence on its own in a dispute: see the warning statement.
- Analysis of calls without the authorization and consent the deployment tier requires (ADR-040).

## Warning statement

A ShieldCall warning means the audio matched patterns associated with synthetic speech under the conditions measured below. A warning is not proof of fraud, and the absence of a warning is not proof that a caller is genuine.

## Evaluation data

- Dataset: ASVspoof 2021 LA, full official eval set, scored with the organizers' evaluation package and official keys
- Trials: 148,176
- Pooled EER: 11.78% (95% CI 11.54 to 12.02)
- Pooled min t-DCF: 0.4421
- Source: `docs/results/PHASE8_ASVSPOOF2021_LA.md`

Protocol notes:

- Whole-clip scoring with leading and trailing silence trimmed and clips capped at 4 s. Live Tier 1 windows are fixed 2 s slices without trimming, so this EER must not be quoted for windowed scores (ADR-016).
- Second look at the 2021 set: Phase 7 scored it first (13.42% EER, 0.533 min t-DCF) and Phase 8 design choices were informed by that aggregate pattern. One final model, one evaluation, no tuning after seeing the 2021 numbers.
- 2021 LA source speech is anechoic VCTK passed through codecs. This is a lab benchmark, not real-call performance.
- Worse than the organizer RawNet2 (9.50% EER) and LFCC-LCNN (9.26% EER) baselines on both metrics; better than LFCC-GMM (19.30%) and CQCC-GMM (15.62%). Not state of the art.

## Per-channel results (EER %)

| Channel | EER % |
|---|---|
| alaw | 10.56 |
| g722 | 9.29 |
| gsm | 13.79 |
| none | 9.09 |
| opus | 10.24 |
| pstn | 16.35 |
| ulaw | 10.66 |

## Per-attack results (EER %, worst first)

| Attack | EER % |
|---|---|
| A10 | 35.8 |
| A11 | 15.4 |
| A12 | 13.0 |
| A15 | 13.0 |
| A07 | 11.8 |
| A08 | 8.1 |
| A14 | 7.2 |
| A16 | 7.1 |
| A18 | 6.1 |
| A09 | 3.9 |
| A17 | 3.1 |
| A19 | 2.7 |
| A13 | 0.7 |

## Per-population results

| Population | Result | Source or reason |
|---|---|---|
| AAC users | not measured | No speech from AAC (augmentative and alternative communication) device users has been evaluated; synthetic-sounding bona fide speech is a known false-alert risk. |
| accent | not measured | No accent-labelled bona fide set exists in this repo, so no subgroup false-alert rate can be computed. |
| device class | not measured | Codec conditions are measured per channel above, but no per-device-class false-alert measurement on real handsets exists. |
| language | not measured | Evaluation speech is English VCTK; no labelled non-English evaluation set exists in this repo. |
| real calls | not measured | No labelled paired development calls exist yet; all numbers on this card are from the ASVspoof lab benchmark. |

## Known out-of-distribution conditions

- Vocoder-type attacks like A10, the weakest measured family at 35.8% EER.
- Real PSTN paths: the pstn codec condition is the weakest channel at 16.35% EER, and real network impairments beyond the benchmark codecs are unmeasured.
- Neural codec resynthesis and codec-resynthesized speech, which are not in the training views.
- Partial spoofs and human-to-synthetic splices inside a call; change-point behaviour is evaluated separately and not covered by this whole-clip card.
- Languages other than English, and speakers unlike the VCTK source population.
- Short live windows: 2 s windowed scores are a different operating point from the whole-clip evaluation on this card.

## Limitations

- Pooled EER of 11.78% means roughly one in nine benchmark trials is misclassified at the equal-error threshold; this is a warning signal, not a determination.
- No per-population false-alert rates have been measured, so gate G5 (fairness) cannot pass on this card's evidence.
- No conformal false-alert certificate (G4), labelled shadow run (G7), signed artifact, or SLSA provenance (G8) exists yet; this card alone does not make a release pass.
- The score is uncalibrated as shipped in this artifact; a calibrated LLR needs a per-cell calibrator fitted on held-out window scores (ADR-005, ADR-016).

## Sources

- `docs/results/PHASE8_ASVSPOOF2021_LA.md`
- `phases/phase8/PROTOCOL.md`
- `docs/ADR-016-risk-triggered-cascade.md`
- `docs/ADR-042-release-gates.md`
- `docs/ADR-043-model-card.md`
