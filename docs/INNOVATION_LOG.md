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
