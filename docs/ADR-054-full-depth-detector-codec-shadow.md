# ADR-054: full-depth wav2vec2 detector, codec augmentation, shadow

## Status

Accepted (2027-01-01), shadow mode only. No live decision path
changes. CSCF stays the production fusion. The Phase 8 tier-1
scorer is not replaced by this ADR.

## Why

Mercel directed on 2027-01-01 that ShieldCall needs superior
detection. Phase 8 measured 11.78 percent pooled EER on
ASVspoof 2021 LA and 16.35 percent on PSTN, with a truncated
wav2vec2-base front end, layers 1 to 4. Published XLS-R plus
AASIST systems report about 0.82 to 0.87 percent EER on that
test. Malik added the field conditions: chunk by chunk
liveness, mid-call switch, codec and packet reality, and a
call-centre test with ground truth.

## What was measured

Protocol written before new-detector test scoring. Same splits
as the Dec 24 rebuild. Train 5,160 utterances, attacks A01 to
A06. Dev 2,020, same attacks, all selection on dev. Test 6,900,
3,000 bona fide and 300 spoof per unseen attack A07 to A19.
Codec subsets nested in test, 1,150 utterances per codec, real
ffmpeg round trips. Baseline reproduction matched Dec 24
exactly: B0 test EER 8.17 percent, B0P with prosody 6.23.

Clean test EER, unseen attacks, speaker-cluster bootstrap CIs.

- B0 truncated baseline: 8.17 percent, CI 6.82 to 9.18.
- B0P baseline plus prosody: 6.23, CI 5.24 to 7.28.
- N1-LR all 12 layers logistic: 7.16, CI 5.71 to 8.35.
  Paired diff against B0 excludes zero. Depth helps alone.
- N1P full depth plus prosody: 6.74, CI 5.52 to 7.92.
  Does not beat B0P on clean test. Interval includes zero.
- N2 codec-augmented MLP: 7.97. N2P with prosody: 7.13.
- N2-LRP codec-augmented logistic plus prosody: 6.90,
  CI 5.58 to 8.08.

Codec test EER. N2-LRP best or tied best on all four codecs.

- Mu-law G.711: N2-LRP 10.43 against B0P 11.39.
- A-law G.711: 10.43 against 11.22.
- Opus narrowband 12k: 10.61 against 12.96.
- Opus wideband 24k: 9.39 against 9.39, a tie.

Codec intervals overlap. The subset is small. Point estimates
favour augmentation on three codecs and tie on the fourth.
Codec augmentation costs clean accuracy in every pairing.

Per attack: A10 and A11 carry most error for every system.
Full depth helps A11, 18.1 percent for B0 to 9.3 for N1-LR.
Full depth hurts A10 and the voice conversion attacks A17 to
A19. No system here is close to published XLS-R plus AASIST.
Those fine-tune a 300M front end on the full 25,380 utterance
train set. This sprint trained a small head on 5,160 utterances
with a frozen 95M front end. The gap is expected and stated.

Latency on this VM, 2 torch threads, waveform in memory.
2 s chunk median: B0 0.216 s, N1 0.175 s, N2 0.176 s.
The bf16 full-depth front end is faster than the fp32
truncated baseline here. Prosody extraction cost is not in
these numbers. That is a flagged gap for fusion systems.

Licence: facebook/wav2vec2-base is Apache-2.0. ASVspoof 2019
LA is ODC-By, attribution required. Head weights and back end
code are ours. Nothing checked blocks shipping N2-LRP inside
an Apache-2.0 product with notices kept. WavLM was rejected,
licence sources conflict. XLS-R 300M is Apache-2.0 and
stronger on published numbers. It was not run. Cost and
latency do not fit this sprint or a phone call.

Field harness, same sprint: constructed calls from real
utterances through the Twilio adapter in loopback, one-command
demo at scripts/fieldtest/run_demo.sh. Baseline scorer warned
on 3 of 6 spoof scenarios at the usable threshold, missed both
mid-call switches and the codec case, 0 false warns in 39.6 s
of bona fide speech, abstention 9.2 percent, median time to
warn 3.5 s. Existing pipeline scorer warned on 4 of 6 with
3 false warns, precision 0.57. Constructed calls are not real
calls. No live carrier was run.

## Decision

Record the full-depth codec-augmented detector as the shadow
candidate for telephony conditions. Do not promote it.

- Clean audio: B0P stays ahead. No superiority claim.
- Codec audio: N2-LRP point estimates lead. That is the phone
  call condition, and it earns shadow evaluation, not adoption.
- Liveness accumulator ships separately in ADR-053, shadow.

## Adoption gate

1. Train on the full 25,380 utterance train set.
2. Fine-tune top transformer layers with the head, train only,
   selection on dev. This is the published recipe shape at
   base size.
3. Rebalance codec augmentation against clean copies, selected
   on dev clean plus a dev codec subset.
4. Measure prosody channel latency. Add it to fusion cost.
5. Wire the winner as chunk scorer for the ADR-053 liveness
   accumulator and rerun the switch test. LFCC chunk EER was
   25.0 percent on unseen attacks. That floor must go.
6. Field test with Malik: labelled call-centre audio, segment
   ground truth, false warnings per hour at a frozen threshold.

FPR at 95 percent TPR is 9 to 16 percent on clean test.
That is far from a call-blocking operating point. Accuracy is
the blocker, not licence.
