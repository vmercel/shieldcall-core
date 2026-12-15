# ADR-036: The residual-lift acceptance test on the larger held-out corpus

## Status

Accepted (2026-12-15). Follows ADR-035, which made the
fusion residual lift ablatable, pre-registered the
acceptance test an adoption decision must pass, and
judged that test on the 16-clip-per-kind lab corpus for
the record only: the bona fide maximum fell and the
maximum-row separation grew, but the median-row
separation shrank slightly (0.0159 to 0.0142), so the
test was not met and the production default stayed at
the historical lift weight of 0.65. ADR-035 left one
named next step that needs no new data: run the same
test on a larger corpus. The other two named steps stay
gated. Retuning the residual heuristic needs labelled
real spoof audio, and the belief update consuming the
BOCPD posterior waits on the ADR-030 splice gate.

## Context

Mini LibriSpeech dev-clean-2 on the lab machine holds
26 speakers. The ADR-032 to ADR-035 protocol fits the
acoustic scorer on 8 speakers and tests on 8 further
speakers, 2 utterances each, leaving 10 speakers unused.
A larger test corpus is therefore available without
downloading anything and without touching licensed
ASVspoof data: all 18 speakers the scorer was not fitted
on, 2 utterances each, 36 bona fide clips and their 36
LPC counterparts. That is 2.25 times the ADR-035 test
corpus, with the extra clips coming from new speakers
rather than more utterances from the same speakers.

Two confounds must be held still, or the comparison
with ADR-035 means nothing:

1. **The scorer fit.** If the larger run also refits
   the scorer on more training clips, a changed verdict
   could come from the fit rather than the test corpus.
   The fit stays exactly the ADR-035 fit: the same
   8 training speakers, 2 utterances each, seed 0.
2. **The acceptance test.** The four ADR-035 conditions
   and their clip-level medians are unchanged. Moving
   the goalposts after a near miss would void the
   pre-registration.

One weakness of the clip-level medians is worth
reporting alongside, not instead: utterances from one
speaker are not independent, so 36 clips overstate the
evidence if a few speakers dominate. A speaker-level
sensitivity check (per-speaker medians first, then the
median across speakers) shows whether the separations
survive that aggregation. It does not replace the
registered test.

The spoof side is still the LPC vocoder, not real spoof
audio. A larger LPC corpus can settle whether the
ADR-035 median-row shrink was small-corpus noise. It
cannot show the lift carries no signal on real calls,
which is the reason ADR-035 rejected removing it
outright. So even a met test here is recorded as
evidence towards adoption, and the production default
does not move in this slice: changing the default is
its own decision, taken with the larger-corpus numbers
in hand and the real-spoof gap stated.

## Decision

1. **The measure script gains `--test-speakers`**
   (default 8, the ADR-035 protocol, so existing runs
   reproduce). Values below 1 are refused. The scorer
   is always fitted on the original 8 training speakers
   at 2 utterances each, seed 0. The loader shuffles
   speakers at seed 0, takes the first 8 as training
   speakers whatever the test size, and collects the
   training clips before the test clips, so the fit is
   the ADR-035 fit exactly and every test speaker is
   held out from it. The report carries the train/test
   speaker overlap, which must be empty. The report states
   the protocol it ran, including the test speaker and
   clip counts.

2. **Clips carry their speaker.** `ClipDecomposition`
   gains an optional `speaker_id`; `decompose_corpus`
   fills it from the bona fide clip and gives the LPC
   counterpart the same speaker, since it is derived
   from that clip. Existing constructions without a
   speaker keep working and simply contribute no
   speaker-level row.

3. **Speaker-level sensitivity in the ablation summary.**
   Each kind reports the number of speakers and the
   speaker-level median maximum and median effective
   synth, lift on and off, beside the clip-level
   medians. The ADR-035 acceptance verdict is computed
   from the clip-level medians exactly as before.

4. **Run the registered test at 18 test speakers** and
   record the numbers, whichever way they fall. The
   production default, CSCF, and every weight stay
   untouched in this slice.

## Alternatives considered

**More utterances per speaker instead of more speakers.**
Rejected as the primary enlargement: it grows the clip
count without growing the speaker count, which is the
independence the medians lack, and changing utterances
per speaker in the shared loader would also change the
training collection and therefore the scorer fit.

**Refit the scorer on all but the test speakers.**
Rejected for this slice: it confounds corpus size with
fit quality, as above. A better-fitted scorer is a
separate question with its own measurement.

**Adopt weight 0 if the larger test is met, in the same
slice.** Rejected. ADR-035's test was written for a
larger *or* real-spoof corpus, and this corpus is
larger but still LPC. Recording the result first and
deciding adoption separately keeps the decision
attackable on the numbers rather than bundled into the
measurement commit.

## Consequences

The ADR-035 near miss gets a verdict on every held-out
speaker the lab corpus has, with the scorer and the
test held still, and with a speaker-level check on
whether the separations are speaker-driven. What still
cannot be claimed afterwards: anything about real spoof
audio, real calls, or the residual heuristic's direction
beyond this corpus. The heuristic retune and the BOCPD
belief update stay gated on labelled data that does not
exist in the repo.

## Verification

Tests cover: the script refusing a test-speaker count
below 1 without writing a file; speaker-level medians
aggregating per speaker before across speakers, with
speakerless clips contributing no speaker row; and the
existing ADR-035 acceptance behaviour unchanged. The
full core suite must stay green. No licensed ASVspoof
data is touched, no model is downloaded, and no live
call is scored.

Measured with
`scripts/measure_residual_lift_ablation.py
--test-speakers 18` on the lab machine (36 bona fide
test clips from 18 held-out speakers and their 36 LPC
counterparts, seed 0, scorer fit unchanged from
ADR-035, train/test speaker overlap empty). Medians
across clips, lift on then off:

Bona fide: first speech row 0.601 to 0.460, median
row 0.659 to 0.592, maximum row 0.894 to 0.700.
Spoof: first row 0.666 to 0.559, median row 0.686 to
0.628, maximum row 0.898 to 0.718. The replication
diff is 0.0 on all 72 clips.

Against the pre-registered ADR-035 test, all four
conditions hold on this larger corpus: the bona fide
maximum falls (0.894 to 0.700), the maximum-row
separation grows (0.0040 to 0.0174), the median-row
separation grows (0.0273 to 0.0366, where the
16-clip corpus had shrunk it from 0.0159 to 0.0142),
and the replication is exact. The test is **met** on
the larger corpus.

The speaker-level sensitivity check agrees in
direction: maximum-row separation 0.0045 with the
lift to 0.0257 without, median-row separation 0.0304
to 0.0317, so the clip-level result is not carried
by a few speakers contributing more clips.

Recorded as measured, with the limit stated in the
decision: the spoof side is still LPC, not real
spoof audio, so this settles the small-corpus
question ADR-035 left open and is evidence towards
adopting weight 0, not proof the lift carries no
signal on real calls. The production default does
not move in this slice; adoption is the next
decision, taken on these numbers. The bona fide
first speech row without the lift sits at 0.460,
below the level ADR-033 showed flipping the belief
past the gate in one step, which is the user-visible
reason the adoption decision matters.

Full core suite: 1011 passed, 3 skipped (was 1008
passed, 3 skipped; 3 new tests). ShieldCallAI
untouched this session.
