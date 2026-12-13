# ADR-034: Decomposing the percept amplification

## Status

Accepted (2026-12-13). Follows ADR-033, which located
the closed-loop false challenges in the acoustic
percept and left one measured gap unexplained:
whole-clip scorer scores for bona fide speech sit
near 0.54, while the per-step synth percepts the
planner sees reach a median maximum near 0.90. This
slice decomposes that gap stage by stage. It measures
only: the scorer, the fusion, the pipeline, the
planner, and every default are untouched, CSCF stays
the production fusion, and no value is retuned.

## Context

ADR-033 named three candidate stages for the next
fix, in no decided order: the LPC scorer, the
per-step acoustic mapping, or the one-step belief
flip. Choosing between them needs the amplification
located, because each candidate implies a different
fix and a different acceptance test. Three stages sit
between the whole-clip figure and the percept, and
they were confounded in the ADR-033 numbers:

1. Aggregation. The whole-clip figure is a mean over
   speech frames of the full clip. The closed loop
   truncates clips to 2.5 s, and the planner's percept
   is a per-step value, so a maximum over steps is
   being compared with a mean over frames.
2. Cue composition. The frame score blends a residual
   cue (weight 0.45) and a prototype cue (weight
   0.55). Which cue carries bona fide speech over 0.5
   was not separated in ADR-033.
3. Fusion mapping. The percept is not the frame
   score. Fusion takes 0.55 of the peak over the last
   15 speech frames plus 0.45 of the last frame, then
   lifts the result toward the residual cue again:
   max(blend, 0.65 * residual + 0.35 * blend). The
   residual cue therefore enters twice, once inside
   the frame score and once in the lift.

One confound is already ruled out by inspection: the
lab clips load at 8 kHz, the pipeline's target rate,
so the whole-clip and pipeline stages frame the same
rate. The decomposition still holds the audio
constant so no stage comparison depends on that.

## Decision

1. **Stage decomposition on the same audio.**
   `shieldcall/eval/percept_amplification.py` adds
   `decompose_clip`, which reports for one clip: the
   whole-clip mean (full clip, as in ADR-033); the
   frame mean, 90th percentile, and maximum on the
   2.5 s truncation, with residual and prototype cue
   means; and the pipeline fuse rows on that
   truncation, each decomposed into last frame, peak
   over the last 15 speech frames, peak blend,
   residual cue, and effective synth after the
   residual lift. Per clip it reports the first
   speech row (the row ADR-033 showed firing the
   challenge), the maximum row, the median effective
   synth, the median peak lift (blend minus last),
   the median residual lift (effective minus blend),
   and the share of speech rows where the residual
   lift binds.

2. **Replication cross-checked against the pipeline.**
   The fuse-row components replicate the fusion
   effective-synth arithmetic from the acoustic scores
   the pipeline emits, mirroring the sticky speech
   handling, and every row is compared with the
   acoustic_synth_prob the pipeline itself reports.
   The largest gap is carried on the record as
   max_reported_diff, so a future fusion change that
   breaks the replication fails loudly in this
   measurement instead of passing silently. Shadow and
   passport are disabled for the pipeline stage: both
   are recorded only and never affect the risk
   (ADR-018, ADR-026).

3. **A lab script, no adoption.**
   `scripts/measure_percept_amplification.py` fits
   the scorer exactly as the ADR-032/033 scripts do
   (8 train / 8 test speakers, 2 utterances, LPC
   vocoder, seed 0, fit on train bona fide plus train
   LPC audio), decomposes all 16 test clips and their
   LPC counterparts, and prints a JSON report. It
   exits 1 when the speech data is missing and writes
   no file without --output. It judges no criterion
   and moves no default.

4. **No fix decided here.** The finding is recorded
   in the Verification section with clip counts beside
   every median. Which stage is addressed first, and
   under what acceptance test, stays a separate ADR,
   as ADR-033 required. A larger closed-loop suite or
   real spoof audio is still needed before any
   closed-loop rate is treated as a verdict, and the
   belief update consuming the BOCPD posterior still
   waits on the ADR-030 splice gate.

## Alternatives considered

**Fix the residual lift or the peak blend directly.**
Rejected for the same reason ADR-032 and ADR-033
rejected retuning: the corpus is 16 toy-scored clips,
and changing a fusion weight on it would fit the toy.
The decomposition first establishes how much each
stage contributes, so the fix, when it comes, has a
measured target.

**Compare only means at each stage.** Rejected: the
planner acts on per-step values and the challenge
fires on an early extreme, so the mean at each stage
would hide the selection effect that produces the
0.90 figure. First-speech and maximum rows are
reported beside the medians for that reason.

**Instrument the fusion engine with component
fields.** Rejected for this slice: it changes a live
dataclass to serve a measurement. Replication with a
cross-check against the reported value gives the same
numbers with no live-path change, and the cross-check
is itself a guard.

## Consequences

The 0.54 to 0.90 gap now has measured stage
contributions, recorded in the Verification section,
and the next ADR can name the stage it addresses and
the size of effect it must move. What cannot yet be
claimed: that any stage is at fault on real calls,
that any weight should change, or that a larger
corpus would split the contributions the same way.

## Verification

Tests in `tests/test_percept_amplification.py` cover:
the stage aggregates on a deterministic stub scorer;
the fuse-row replication agreeing with the pipeline's
reported acoustic_synth_prob on every row; the
residual lift binding and being measured; the 2.5 s
truncation bound; corpus summaries for both kinds;
bad-input refusal; and the script refusing bad
arguments without writing a file. The full core suite
must stay green. No licensed ASVspoof data is
touched, no model is downloaded, and no live call is
scored.

Measured with `scripts/measure_percept_amplification.py`
on the lab VM (16 bona fide test clips and their 16
LPC counterparts, seed 0):

The replication agrees with the pipeline exactly:
max_reported_diff is 0.0 on all 32 clips, so the
components below are the pipeline's own arithmetic,
not an approximation of it.

Bona fide (16 clips, medians across clips): the
whole-clip mean is 0.538 and the truncated frame
mean is 0.527, so truncation explains nothing. The
frame distribution is wide: 90th percentile 0.670,
maximum 0.713. The cue split is the first finding:
the residual cue mean is 0.708 while the prototype
cue mean is 0.376, so the residual heuristic alone
carries bona fide speech over 0.5 inside the frame
score (0.45 * 0.708 + 0.55 * 0.376 = 0.53). On the
spoof clips the residual cue mean is lower, 0.672,
while the prototype cue mean is higher, 0.434: on
this corpus the residual cue separates in the wrong
direction and the prototype cue separates weakly in
the right one. Neither separation is large, and the
corpus is toy-scored, but the direction is recorded
because it decides which cue a fix would touch.

The fusion mapping is the second finding. The median
effective synth over speech fuse rows is 0.676,
against a frame mean of 0.527: a typical row already
sits about 0.15 above the frame mean. The median
peak lift is 0.051 and the median residual lift is
0.085, and the residual lift binds on a median 62
percent of speech rows. The first speech row, the
row ADR-033 showed firing the challenge, has median
effective synth 0.666. The maximum row has median
effective synth 0.895, and its components show where
the last step comes from: last frame 0.697, peak
0.702, blend 0.699, residual cue 1.0. At the maximum
row the peak blend adds almost nothing over the last
frame; the residual lift adds 0.196, taking 0.699 to
0.895. Spoof clips show the same shape at slightly
higher levels (whole-clip mean 0.551, median
effective 0.692, maximum effective 0.902, maximum-row
blend 0.721 with residual cue 1.0), so the mapping
amplifies both kinds alike and preserves almost no
separation: 0.014 at the whole-clip mean, 0.008 at
the maximum row.

Attribution of the bona fide gap, 0.538 to 0.895:
selecting extreme frames accounts for the rise from
the frame mean 0.527 to the maximum-row blend 0.699,
and the residual lift accounts for the remaining
0.196. The peak blend is a smaller, typical-row
effect (median lift 0.051), not the source of the
0.90 figure. What follows is not decided here:
whether the residual heuristic, its double entry
through the fusion lift, or the one-step belief flip
is addressed first, each under its own ADR with its
own acceptance test; a larger suite or real spoof
audio before any rate is treated as a verdict; and
the belief update consuming the BOCPD posterior once
the ADR-030 splice gate holds.

Full core suite: 999 passed, 3 skipped (was 993 passed, 3 skipped; 6 new tests). ShieldCallAI
untouched this session.
