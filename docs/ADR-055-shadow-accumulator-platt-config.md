# ADR-055: Shadow accumulator with transfer tuned Platt config

## Status

Accepted 2027-01-02, shadow mode only.
No live decision path changes. CSCF stays the production fusion.

## Why

Sprint 1 shipped the accumulator shape with an exploratory
operating point tuned after seeing test. Sprint 2 replaced the
LFCC GMM chunk scorer with an SSL chunk scorer and tuned the
Platt map and accumulator only on unseen attack transfer data,
frozen before test. This ADR records what was measured,
including the detector failure.

## What was measured

Protocol was written before test scoring. Full numbers in
the sprint 2 results file held with the experiment code.

Detector, clean unseen attacks: primary FT-AUG plus prosody
9.07 percent EER [8.02, 10.17] against sprint 1 B0P 6.23 and
N2-LRP 6.90. Paired intervals exclude zero. Worse.
Codecs: FT-AUGP mu-law 18.78, A-law 19.39, Opus NB 19.57,
Opus WB 12.43, against sprint 1 N2-LRP 10.43, 10.43, 10.61,
9.39. Far worse. Only layer 12 trained, half size epochs,
on cached layer 8 activations. That was the largest version
that fit this CPU after measured step times. Not enough.

Liveness, frozen transfer tuning: beta 0.8, negative cap 1.0,
warn at 3.0, Platt a 0.331, b 0.139.
Test splices, 400 constructed calls per condition:
switch detected by 4 s in 72.25 percent, by 8 s in
96.75 percent, median delay 3 s, false warn on real to
real 2.0 percent. Sprint 1 gave 42.3 percent by 8 s,
median delay 6 s, false warn 1.8 percent.

Field harness, fixed warn rule: 0 false warns, spoof
scenarios warned 1 of 6, against 3 of 6 for the sprint 1
baseline at the same rule. The Platt map shrinks logits so
smoothed probability rarely crosses 0.80 on mu-law audio.
The rule was not retuned on scenarios.

Latency: 0.223 s median per 2 s chunk, 2 threads.

## Decision

Ship `shieldcall/fusion/shadow_accumulator.py` with the
transfer tuned parameters and Platt map as config defaults,
plus `tests/test_shadow_accumulator.py`, 10 tests.
The sprint 2 detector does not ship as an improvement.
No wiring into the pipeline, shadow observer, or field harness.

## Adoption gate

1. Labelled real calls with known ground truth.
2. False warnings per hour and time to warn measured live.
3. Detector at or better than sprint 1 on unseen attacks
   and on telephony codecs, paired intervals excluding zero.
4. Field warn policy tuned on transfer or field data,
   frozen, then measured once on held-out calls.

## Limits

Constructed splices from ASVspoof 2019 utterances are not
real calls, not modern cloning tools, not handheld phones.
Transfer tuning used 9 eligible speakers. Small.
