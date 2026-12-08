# Phase 12b protocol: one-class bona fide head on the Phase 12 features

Written on 2026-12-08, before any one-class model was fitted on real features or scored on ASVspoof 2021 LA.

## Why
Phase 8 and Phase 12 use a two-class logistic regression, which learns the 2019 training attacks. Phase 8's worst 2021 attack is A10
(35.8% EER), one it never saw. One-class training, which models bona fide speech only, is reported to generalize better to unseen attacks
(Zhang, Jiang and Duan, "One-class learning towards synthetic voice spoofing detection", IEEE SPL 2021). Phase 12b tests the cheapest form
of that idea on frozen features: no new extraction and no new download.

## Candidates (fixed in code: `phase12_oneclass.py select`)
- `oc`: standardize the pooled features, PCA to 256 components fitted on all training views, Ledoit-Wolf Gaussian fitted on bona fide
  views only; score = minus the squared Mahalanobis distance.
- `lr+oc w`: the Phase 8 logistic regression (C = 0.01) and `oc`, each z-normalised by its own training scores, mixed with weight w = 0.25,
  0.5 or 0.75 on the one-class side.
Every front end, layer set and training size of Phase 12 is crossed with these four heads (Phase 12's own LR-only candidates are judged by
`phase12.py select`).

## Data and selection rules
Identical to `PROTOCOL.md`: 2019 LA train/dev only, the same views and masks, the same selection score (0.5 x mean of clean, seen and
held-out channel EER + 0.5 x leave-A05/A06-out EER). Lower is better.

## Final evaluation
A one-class model is refit on 2019 train+dev and scored on the 2021 LA eval set only if its dev score is lower than the winner of
`phase12.py select`. Otherwise nothing new is scored, so the 2021 set is not looked at again for a candidate that did not win on dev. If it is
scored: pooled EER with bootstrap CI, official EER and min t-DCF, per codec and per attack, model hash, paired comparison with Phase 8.
Claimed improvement only if pooled EER < 11.78% and the paired 95% CI lies below zero. A scoring is logged in
`docs/results/SCORING_LOG_ASVSPOOF2021_LA.md` whatever the outcome.

## Checked so far
Wiring only, on synthetic arrays shaped like the Phase 12 features (select, final, save and load, eval scoring path, summary). No EER on
real data yet.
