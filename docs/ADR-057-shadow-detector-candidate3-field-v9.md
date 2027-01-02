# ADR-057: Shadow detector candidate 3 and frozen v9 field policy

## Status

Accepted 2027-01-02, shadow mode only.
No live decision path changes. CSCF stays the production fusion.
ADR-056 was taken earlier the same day by the field warn policy,
so this record is 057.

## Why

Two loop rounds passed their gates on held out data. Detector
candidate 3 passed G1. The field system passed G2 and G3 with a
frozen v9 scorer and warn policy. This ADR ships both into the
repo in shadow form so the measured systems are the shipped
systems, with weights and config in tree.

## Detector, gate G1

Selection on dev plus leave-one-generator-out proxy only. Test
confirmed once, after candidate 3 was frozen.

EER percent, higher score means spoof:

| Condition | n | EER | Gate |
|---|---|---|---|
| 2019 clean, unseen A07 to A19 | 6900 | 3.64 | at most 4.0 |
| Modern clean, pooled no switch | 401 | 0.00 | at most 4.0 |
| 2019 mu-law, fusion2 subset | 575 | 6.43 | at most 8.0 |
| Modern mu-law, pooled no switch | 401 | 0.00 | at most 8.0 |
| 2019 VC A17 to A19, clean | 3900 | 1.56 | at most 2.0 |

Score form, frozen: (1-g) * v2safe + g * (3 * z - 4), with
g = sigmoid((z - 2.75) / 0.5). z is the modern expert score,
standardised by bona fide dev mean and sd. v2safe is the gated
stacker: B0P base plus LFCC and spectral shape family logistics,
family gate 0.5. The expert is a layers 1 to 4 pooled logistic
trained on bona fide 2019 train plus mu-law copies against Piper
and Kokoro, voices and sentences disjoint from modern test. No
2019 spoof in expert training.

Shipped: shieldcall/fusion/shadow_detector.py, numpy only, and
shieldcall/fusion/weights/candidate3.npz. Inputs are precomputed
vectors: ssl 6144, pros 28, feats 330. Feature extraction stays
with the caller. Port checked against the loop scoring code on
synthetic vectors, max difference 0.0. Tests in
tests/test_shadow_detector.py cover shape, gate midpoint, expert
suppression firing at z 6 and quiet at z -2.

## Field system, gates G2 and G3

G2, sprint2 test splices, frozen settings: switch detected by
8 s 96.75 percent (387 of 400, gate at least 90), real to real
false warn 2.00 percent (8 of 400, gate at most 3), median
delay 3 s. G2 splice accumulator settings do not change.

G3, field harness, frozen v9: spoof scenarios warned 5 of 6
(gate at least 5), false warns 0 in 39.6 s bona fide, median
time to warn 1.0 s (gate at most 4). The one miss is the A10
mid-call switch. Warn precision 1.0, abstention 0.0.

Frozen v9: V2-safe stacker on a 2 s rolling window, one score
per 0.5 s chunk, Platt a 0.5448 b -1.1329 fit on transfer
calibration chunks. Warn policy is an OR of two branches: scaled
accumulator, s = clip(sqrt(0.8) s + 0.5 LLR, -1, 8), warn at
3.25 after at least 2 chunks; and EMA alpha 0.5, threshold 0.80,
confirm 2 chunks. Selection used transfer and dev data only. No
scenario outcome picked the scorer, threshold, or policy.

Shipped into scripts/fieldtest: policy.py, field_scorer.py,
pooled_heads.py, family_features.py, prosody_features.py, and
weights/ with the frozen config, family weights, stacker,
prosody model, and the B0 head extracted from the sprint 1
models file. The demo runs the frozen v9 policy by default:

    cd scripts/fieldtest && ./run_demo.sh

Old behaviour stays reachable: --scorer baseline runs the LFCC
GMM baseline with the fixed EMA warn rule. Verified after the
port on this VM: 5 of 6 warned, 0 false in 38.6 s bona fide in
the demo set, median time to warn 1.0 s, mean chunk score time
440 ms. The frozen scorer needs torch and transformers, which
the core venv does not carry. run_demo.sh takes
SHIELDCALL_FIELD_PYTHON, else the Dec 24 ssl venv on this VM,
else the core venv.

## Limits, plain

Corpus shape warning stands. Modern 0.00 clean and mu-law is not
proof of field performance. Bona fide is ASVspoof studio speech.
Modern spoof is clean TTS output with its own silence and
loudness shape. The expert term may read corpus shape, not
synthesis.

2019 clean margin is 0.36 points and VC margin is 0.44 points.
A different sample can move both across the gate. A10 stays weak
at 12.65 clean EER, and the A10 mid-call switch is the G3 miss.

Switch splices stay weak for the whole-clip detector: 12.71
clean and 19.83 mu-law EER, outside the gate. Chunk scoring is
the known fix and sits outside G1.

Calibration false warn rate was 6 in 596.6 s bona, about 36 per
bona hour. Zero false warns in the 39.6 s gate set fits that
rate. It is not proof of a low false warn rate on long real
calls. Calibration bona utterances repeat across calls, so the
effective bona sample is smaller than the chunk count.

Mean chunk score time was 443 ms on the full set in the loop
run and 440 ms in the ported demo, against a 500 ms chunk
cadence, 4 threads on a shared VM. Close to the line. A
production path needs timing on target hardware, and probably
parallel feature extraction or a trimmed front end.

These are constructed calls from ASVspoof 2019 LA test
utterances through Twilio loopback. No live carrier, no real
scam speech, no modern voice conversion, no cloning, no third
generator in this evaluation.

## Decision

Ship both systems in shadow form only. No wiring into the
pipeline, shadow observer, or any live decision. Production
default unchanged.

## Adoption gate

Matched field calls through one handset, codec, and packet path,
bona fide and synthetic, with known ground truth. That is the
Malik field test. It decides whether the modern expert term
reads synthesis or corpus shape, and whether the false warn
rate holds on long real calls. Until then, no field claim, no
threshold change, no tuning on test sets.
