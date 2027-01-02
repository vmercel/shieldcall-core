# ADR-056: Field warn policy tuned on transfer, frozen, measured

## Status

Accepted 2027-01-02, shadow mode only.
No live decision path changes. CSCF stays the production fusion.

## Why

ADR-055 recorded the miss plainly. The field harness warn rule,
EMA alpha 0.5 at or over 0.80 for 2 chunks, warned 1 of 6 spoof
scenarios with the sprint 2 SSL scorer and 0 false warns. The
0.80 threshold was set for the sprint 1 baseline scorer. The
sprint 2 scorer emits Platt-shrunk probabilities, so smoothed
probability rarely crosses 0.80 on mu-law wire audio. The sprint
2 protocol said the warn threshold should come from transfer
tuning, not from the scenarios. That step had not been done.

## Protocol

Written before tuning. Threshold only, grid 0.50 to 0.90 in
0.01 steps, alpha and confirm and rearm fixed at the harness
defaults. Tuning data: ASVspoof 2021 LA transfer chunk logits,
probability by the frozen Platt map, 1,000 spliced calls per
condition, speaker matched, seed 20270103. Cost rule, same as
the accumulator tuning: false warn on real-to-real at or under
5 percent first, then maximise switch detection by 8 s, then
minimise median delay, then prefer the higher threshold. The
chosen threshold was frozen to a file by a tuning script that
does not read field scenario data. Measurement ran after, in a
separate script.

Known mismatch: transfer chunks step 1 s, harness chunks step
0.5 s over a rolling 1 s window. The EMA time constant differs
between tuning and measurement. The threshold is what transfers.

## What was measured

Transfer tuning chose threshold 0.68. At 0.68: false warn on
real-to-real 4.6 percent, switch detection by 8 s 59.3 percent,
by 4 s 25.5 percent, median delay 5 chunks, pre-switch false
warn 4.7 percent. At 0.80 on the same transfer splices: false
warn 0.3 percent, detection by 8 s 15.6 percent. The cap was
met, so a threshold ships under the protocol ship rule.

Held-out measurement, once, at the frozen threshold. Stored
field harness chunk probabilities were replayed through the
exact harness warn logic. This is a replay of the warn rule on
measured chunk scores, not a new scorer run. Replay at 0.80
first reproduced the recorded aggregate exactly: 1 of 6 spoof
scenarios, 0 false warns, median time to warn 1.0 s. Replay at
0.68: 3 of 6 spoof scenarios warned, 0 false warns, 3 true
warns, median time to warn 2.0 s. The three warned scenarios
are TTS only, VC only, and the VC switch at 6.5 s. The TTS
switch, codec degraded, and short caller speech scenarios still
do not warn. 3 of 6 matches the sprint 1 baseline at its own
threshold. It does not beat it.

Second held-out read, test splices, 400 calls per condition,
seed 20270104. At 0.68: switch detection by 8 s 83.5 percent,
by 4 s 50.5 percent, median delay 4 chunks, false warn on
real-to-real 3.5 percent, pre-switch false warn 3.0 percent,
spoof-to-spoof warn any 99.25 percent. At 0.80: detection by
8 s 48.25 percent, false warn 0 percent.

Plain comparison: the EMA warn shape is weaker than the shadow
accumulator. On test splices the accumulator (ADR-055) detected
96.75 percent by 8 s at 2.0 percent false warn. Fixing the
threshold makes the harness rule fair for this scorer. It does
not make EMA the better policy, and no such claim is made.

## Decision

Ship `shieldcall/fusion/field_warn.py` with the frozen policy
as config defaults, plus `tests/test_field_warn.py`. The policy
is scorer specific: sprint 2 FT-AUG chunk scorer plus its
transfer Platt map. The field harness default stays 0.80,
because that default belongs to the baseline scorer.
`run_fieldtest.py` and `demo.py` gain a `--warn-threshold`
option so the frozen policy can be run explicitly, and the
recorded warn rule in results metadata now states the threshold
actually used. No wiring into the pipeline or any live path.

## Adoption gate

1. Labelled real calls with known ground truth.
2. False warnings per hour and time to warn measured live.
3. Any threshold change retuned on transfer or field data,
   frozen, then measured once on held-out calls. Never tuned
   on the field scenarios.

## Limits

Constructed splices and constructed field scenarios from
ASVspoof utterances are not real calls, not modern cloning
tools, not handheld phones. Transfer tuning used 9 eligible
speakers. The harness replay reuses stored chunk probabilities
from one scorer run over 90.4 s of audio. Small numbers, stated
as they are.
