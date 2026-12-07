# Phase 12 protocol: stronger frozen front ends, more training clips, fusion with Phase 8

Written on 2026-12-07, before any Phase 12 model was scored on ASVspoof 2021 LA. Goal: lower the Phase 8 pooled EER (11.78%, min t-DCF 0.4421)
on the full 2021 LA evaluation set, with every design choice made on ASVspoof 2019 LA train/dev only.

## Why these candidates
1. Phase 8 kept only 4 layers of wav2vec2-base (an English-only base model) for compute reasons. Larger multilingual SSL models (XLS-R 300M) and
   WavLM are widely reported to carry stronger spoofing cues in their early and middle layers. Candidates: WavLM-base-plus (all 12 layers) and
   XLS-R-300M truncated to its first 12 of 24 layers, each with three layer sets (every third, layers 1-4, layers 5-8).
2. Phase 8 trained on 4,000 of the 25,380 2019 training clips. Every front end is also trained on 12,000 clips (nested: the 4,000 are a prefix).
3. Phase 8 and a new front end may fail on different attacks. Candidate: z-normalised score fusion of the Phase 8 recipe with the best single model
   of each new front end, weights 0.25 / 0.5 / 0.75.
Head for every candidate: Phase 8's logistic regression (C = 0.01, balanced classes), Griffin-Lim pseudo-spoofs, Phase 8 silence trimming and 4 s cap.

## Data rules
- Training and selection use ASVspoof 2019 LA train and dev only (HF mirror Bisher/ASVspoof_2019_LA). `phase12.py extract/select/final` never read 2021 audio, keys or scores.
- Channel views follow Phase 8 (`views_for`, same seeds). A codec that the local PyAV build lacks (usually AMR-NB) is dropped from the list for every
  candidate alike; the list actually used is saved in `work/<mode>/feats/channels.json`.

## Selection rule (fixed in code: `phase12.py select`)
Same score as Phase 8: 0.5 x mean(dev EER clean, seen channels, held-out channels; 0 dB noise excluded) + 0.5 x dev EER on A05/A06 for a model that
never saw A05/A06. Lowest score wins; exact ties go to the cheaper front end. If the Phase 8 recipe itself wins, nothing new is scored on 2021.

## Final evaluation
- The winner is refit on 2019 train+dev and scored once on all 148,176 2021 LA eval trials. A fusion winner uses the shipped `phase8/model8.npz` for its Phase 8 half;
  z-normalisation constants come from 2019 train+dev scores only.
- Reported whatever the outcome: pooled EER with bootstrap CI, official scorer tables (EER and min t-DCF), per-codec and per-attack EER, model hash,
  and a paired bootstrap comparison with Phase 8 on identical trials. The baseline is reproduced first with the unchanged Phase 8 code.
- Claimed improvement only if pooled EER < 11.78% and the paired 95% CI of (Phase 12 - Phase 8) lies below zero.
- Disclosure: this is the fifth scoring of the 2021 LA eval set (Phases 7, 8, 9, 10 before it; see docs/results/SCORING_LOG_ASVSPOOF2021_LA.md).
  The candidates were chosen knowing Phase 8's aggregate weaknesses (A10, PSTN). It is a repeated look, not an untouched test, and it will be logged either way.

## What this does not show
Real-call performance. 2021 LA source speech is anechoic VCTK.
