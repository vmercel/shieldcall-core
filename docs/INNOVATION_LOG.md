# Innovation Log

One entry per development day: what was built, what it makes
possible, the evidence, and what it does not show. Engineering work
is labelled as engineering; only items with a measured result that
beats a stated baseline are candidates for `docs/NOVELTY.md` or a
patent filing. Backlog: `docs/ROADMAP.md`.

## 2026-12-06: measured multi-call capacity on the Telnyx path

**Built.** An end-to-end Telnyx load harness
(`scripts/load_test_telnyx.py`) that streams concurrent calls into
the real sidecar at phone pace and times every decision; a
configurable call cap (`SHIELDCALL_MAX_CALLS`); call sharding across
worker processes (`SHIELDCALL_SHARDS`, ADR-028); and two exact
per-frame speedups (moments without scipy's wrappers, band-pass
designed once per rate).

**Why it matters.** Before today the only capacity figure was a
formula applied to one call's milliseconds per frame. It assumed
calls could use all cores; they could not. The sidecar now has a
measured, reproducible answer to "how many calls per host at what
latency", which is the first number a carrier pilot or a cloud
program asks for.

**Evidence** (one 4 vCPU host, client on the same host, 15 s calls,
steady state; `docs/results/load_telnyx_*.json`):

- Before: 1 call keeps pace (p99 14.8 ms). 2 calls: p99 393 ms, 32%
  of decisions past 20 ms. The process never used more than one core.
- After: 4 calls keep pace (p99 13.2 ms). 8 calls: median 7.6 ms,
  p99 22.0 ms, 1.5% past 20 ms. 12 calls fall behind (CPU bound).
- Per-call CPU: about 0.44 cores before, 0.29 after.
- Scores unchanged: the speedups equal scipy to rounding (bit for
  bit on scipy 1.18); a sharded call scores identically to an
  in-process call (tests).

**Does not show.** Anything about detection accuracy. Behaviour with
live ASR or a Tier 1 SSL model on the live path (both would raise
per-call CPU). Numbers on any other host. Multi-host routing.

**Classification.** Engineering (scalability), not a novelty claim.
It is the measurement base for ROADMAP C.1: proving the
risk-triggered cascade keeps an SSL detector affordable per call,
which is candidate invention B.4.

## 2026-12-07: next-generation ideas added to the roadmap

**Added.** Four ideas from Mercel, as `docs/ROADMAP.md` section D,
in build order: a confidence-gated cascade (always-on screener, heavy
detectors wake on an anomaly or a money request), codec-level
scoring of the compressed call stream before decode, an in-band
challenge-response (barge-in and response-timing tests, since
ultrasound does not survive a phone line), and, parked, optical
neural networks.

**Why it matters.** The cascade is how the strongest measured
detectors (Phase 8 and Phase 11) can go live at an affordable CPU per
call; codec-level scoring and in-band challenges are the two
directions with a plausible claim to novelty for voice, pending a
logged prior-art search.

**Evidence.** None yet; these are ideas. Cited work was checked:
DeepSFU (SIGCOMM 2026), the UCLA optical result (eLight 2026, with a
correction: 96.13 percent at 18 streams) and DeFakeQ (arXiv
2604.08847) are confirmed; blog and journal claims that could not be
checked are listed as unverified and not cited.

**Classification.** Planning. Nothing is claimed until a "done" line
in section D has a number in `docs/results/`.

## 2026-12-07: Tier 0 cascade tried, not adopted

Built on branch `claude/cascade-experiment` (no PR): skip feature
extraction on non-speech, score one speech frame in four, wake on a
fitted score, a CUSUM alarm, a HARVEST or PAYMENT stage, and warmup.
On 12 real-speech calls (Free Spoken Digit Dataset through G.711, LPC
and Griffin-Lim copies, benign and scam scripts) it cut pipeline CPU
per call by up to 69 percent with the same scam calls flagged, but LPC
AUC fell from 0.76 to 0.67 and calls per host did not rise. Tier 0 is
not yet a usable screener: its scores shift by speaker and the
uncalibrated CUSUM alarms about once a second on real speech. Results:
`docs/results/cascade_eval.json` on that branch.

## 2026-12-07: exact per-frame speedups

**Built.** The residual fingerprint is computed once per frame and
shared by the feature vector and the STRF cue (it was computed twice);
Hann windows and harmonic design matrices are built once per shape and
reused; two pairs of percentiles become one call each. Output is
frame-for-frame identical (16,188 frames of real and vocoded speech,
plus `tests/test_exact_speedups.py`).

**Evidence** (`docs/results/load_telnyx_exact_speedups.json`; a 2.1 GHz
Xeon, slower than the 2.3 GHz host of ADR-028, so the baseline was
rerun here; two interleaved runs each, 4 shards):

| Calls | PR 2: p50 / p99 ms, late | Now: p50 / p99 ms, late |
|---|---|---|
| 4 | 9.2 / 22.2, 1.3%; 9.0 / 20.4, 1.1% | 7.2 / 13.4, 0.1%; 6.5 / 11.3, 0.1% |
| 6 | 17.2 / 249, 47%; 15.7 / 297, 43% | 7.5 / 37.6, 1.7%; 6.9 / 55.4, 1.9% |
| 8 | 137 / 578, 93%; 162 / 511, 91% | 9.2 / 46.3, 6.9%; 8.0 / 17.1, 0.5% |
| 10 | 2071 / 7279, 100%; 1648 / 5809, 94% | 440 / 2579, 66%; 450 / 2100, 64% |

CPU per 20 ms packet 6.0 to 4.2 ms; server cores at 4 calls 1.68 to
1.26. On this machine 4 calls now keep pace (PR 2 did not) and 8 calls
are mostly on time (PR 2 was 91 to 93 percent late).

**Classification.** Engineering (scalability). No change to any score.
