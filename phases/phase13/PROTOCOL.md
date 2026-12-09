# Phase 13 protocol: fine-tune the Phase 8 front end end to end

Written on 2026-12-09, before any model was fine-tuned on real data or scored on ASVspoof 2021 LA.

## Why
Phases 7, 8 and 12 keep the self-supervised model frozen and train only a linear head on pooled features. The anti-spoofing systems that
reach low single-digit EER on ASVspoof 2021 LA fine-tune the self-supervised front end on the spoofing task (Tak et al., "Automatic speaker
verification spoofing and deepfake detection using wav2vec 2.0 and data augmentation", Odyssey 2022; Wang and Yamagishi, "Investigating
self-supervised front ends for speech spoofing countermeasures", Odyssey 2022). Phase 13 tests that one change on Phase 8's own front end
and data, so any gain is from fine-tuning and not from a bigger model or more clips.

## Model (fixed in code: `phase13.py`)
wav2vec2-base truncated to its first 4 transformer layers (Phase 8's front end), convolutional feature encoder frozen, LayerDrop off. A
softmax-weighted mix of the 5 hidden states, mean and standard deviation pooling over the valid frames, one linear output (higher = bona fide).
Input: each clip normalised to zero mean and unit variance, trimmed and capped at 4 s as in Phase 8.

## Training
2019 LA train only: the Phase 8 clip order and size (4000 clips in full mode), 3 channel views per clip and Griffin-Lim pseudo-spoofs on
the first 800 bona fide clips, all built by Phase 12's own view code. Binary cross-entropy with the class ratio as positive weight, AdamW
(1e-5 for the transformer layers, 1e-3 for the mix and head, weight decay 0.01), gradient clipping at 1.0, batch 16, 3 epochs, seed 20261209.
A second model is trained the same way without attacks A05 and A06 for the leave-attacks-out score. No hyperparameter search: this is one
pre-registered configuration.

## Selection on 2019 dev only
The Phase 12 score: 0.5 x mean of clean, seen-codec and held-out-codec EER + 0.5 x leave-A05/A06-out EER, on the same 1500 dev clips and
views. The fine-tuned model goes forward only if its score is lower than both the Phase 8 recipe and the Phase 12 winner in
`phases/phase12/out/full/selection.json`.

## Final evaluation
If it goes forward, the model trained on 2019 train (not refit on dev) scores the 2021 LA eval set once. Reported: pooled EER with
bootstrap CI, official EER and min t-DCF, per codec and per attack, model hash, paired comparison with Phase 8. Claimed improvement only
if pooled EER < 11.78% and the paired 95% CI lies below zero. A scoring is logged in `docs/results/SCORING_LOG_ASVSPOOF2021_LA.md`
whatever the outcome. If it does not go forward, nothing is scored, so the 2021 set is not looked at again for a losing candidate.

## Checked so far
Wiring only, offline (`smoke_offline.py`): a 6-layer random wav2vec2 with hidden size 32 on synthetic tones. Training, resume from
checkpoint, the leave-attacks-out run, the Phase 12 judge and the summary all run, and the toy task is learned. No EER on real data yet;
the 2019 data and wav2vec2-base cannot be downloaded from the build environment.
