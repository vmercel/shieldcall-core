# ADR-053: liveness evidence accumulator in shadow, asymmetric cap

## Status

Accepted (2027-01-01), shadow mode only. No live decision path
changes. CSCF stays the production fusion. No threshold, weight,
or gate value in the live path moves.

## Why

Prof Hafiz Malik, December 30, 2026: liveness detection is
analysing a live conversation chunk by chunk and accumulating the
score into a dial. Labelled clips train deepfake detection. They
do not prove liveness. A call can start real and switch to fake
in the middle, so a detector that decides once at call start is
defeated by design. He also named microphone movement: a real
head moves, distance to the microphone changes, the voice fades
and shifts. Synthetic audio fed into a call stays glued.

Mercel directed on 2027-01-01 that ShieldCall needs superior
detection. This ADR records the first measured liveness slice
and a design flaw it found in our own accumulator shape.

## What was measured

Protocol written before test scoring. Chunk scorer: 1.0 s chunks,
mean per-frame GMM log-likelihood ratio from the Dec 24 LFCC GMM
pair, Platt map and warn threshold from dev only. Chunk quality:
dev AUC 0.925, EER 14.2 percent. Test AUC 0.834, EER 25.0
percent on unseen attacks A07 to A19. That chunk scorer is weak
on unseen attacks and is not the product detector. It is the
floor the liveness layer was measured on.

Spliced calls: real bona fide and spoof utterances, speaker
matched, 8 s plus 8 s, switch after chunk 8, 400 calls per
condition. Controlled construction, not real calls.

- Bona fide to spoof: detected by 2 s in 3.5 percent, by 4 s in
  13.5 percent, by 8 s in 42.3 percent. Median delay among
  detected calls 6 s. Never detected 55.5 percent. Pre-switch
  false warn 2.3 percent.
- Bona fide to bona fide control: false warn 1.8 percent.
- Spoof to spoof: warn 88.0 percent, median time to warn 4 s.
- Spoof to bona fide: clear by end 94.8 percent.
- Dev contrast: switch detection 99.7 percent, median delay 3 s.
  Dev attacks were seen in training. The gap is attack
  generalisation, measured.

Two failures, named plainly.

1. The chunk scorer reads several unseen attacks as real. Median
   chunk LLR is negative for A10, A12, A16, and A07. Accumulation
   then builds confidence the wrong way.
2. The symmetric evidence cap. The accumulator copied the
   beta 0.9, cap plus or minus 8 shape from or_fusion.py. Eight
   seconds of real speech drives the state to minus 8, and fake
   speech must climb out before it can warn. Same fake speech:
   88.0 percent warn from call start, 42.3 percent after a switch.

Exploratory replay of saved test LLRs, settings picked after
seeing test, design guidance only: negative cap minus 2 instead
of minus 8 gives switch detection 83.3 percent, median delay
3 s, bona fide false warn 3.5 percent. This must be retuned on
unseen-attack development data or field data and frozen before a
fresh held-out test. It also flags the symmetric cap in
or_fusion.py as wrong for a switch threat model. That module is
not changed by this ADR. Changing it needs its own measured gate.

Microphone movement feature: standard deviation of the 0.51 s
smoothed loudness contour at speech frames, from waveform.
Test AUC 0.650, EER 38.1 percent alone. Bona fide median
5.57 dB, spoof 4.62 dB. Added to the utterance chunk score it
moved AUC 0.861 to 0.876 and EER 22.1 to 20.9 percent. Small
real gain on this corpus. ASVspoof bona fide is studio read
speech. Handheld calls, AGC, codecs, and synthetic speech with
gain drift added on purpose are unmeasured. That is a field
test question for Malik, not a claim.

## Decision

Ship shieldcall/fusion/liveness.py in shadow mode.

- LivenessAccumulator: leaky sequential evidence with separate
  positive and negative caps, abstention band, insufficient
  state under 3 chunks, dial as a display map only.
- loudness_contour_std: the microphone movement feature above.
- 12 tests in tests/test_liveness.py.
- Nothing imports this module in the live path yet.

## Adoption gate

No production use until all of these hold.

1. A frame level SSL chunk scorer replaces the LFCC GMM floor,
   or the detector sprint winner is wired as the chunk scorer.
2. Beta, caps, and warn threshold are tuned on unseen-attack
   development data or Malik field test data, frozen, and
   measured once on held-out calls.
3. False warnings per hour and time to warn are measured in the
   call-centre field harness, then in Malik field conditions
   with segment ground truth, mid-call switches on one channel,
   and a gain-drift-added synthetic condition.

## Limits

Spliced studio utterances are not calls. No real scam speech,
no handheld microphone, no carrier codec path, no packet
signals in this measurement. Intent and VoIP packet signals,
both Malik asks, are not in this slice.
