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

## 2026-12-07: Tier 0 cascade experiment (ROADMAP D.1), not adopted

**Built** on branch `claude/cascade-experiment`, off by default
(`PipelineConfig.acoustic_cascade`, `SHIELDCALL_ACOUSTIC_CASCADE`): skip
feature extraction on non-speech, fully score one speech frame in four
and hold it between probes, wake to full rate for 2 s when the 0.5 s
mean score passes a threshold fitted on benign speakers (95th
percentile), on a CUSUM alarm (optional), at a HARVEST or PAYMENT
language stage, and during the first second. Also an exact speedup:
the residual fingerprint is computed once per frame instead of twice
(frame-for-frame identical output). `scripts/eval_cascade.py` compares
modes on real speech.

**Evidence** (`docs/results/cascade_eval.json`): 12 calls of about 20 s
from 4 speakers of the Free Spoken Digit Dataset through G.711, LPC and
Griffin-Lim copies as spoofs, benign and scam scripts as transcript
turns; threshold fitted on 2 other speakers.

| Mode | CPU ms per 20 ms | Awake on real speech | AUC LPC | AUC GL | Scam calls flagged | Benign calls flagged | Same top tier as always-on |
|---|---|---|---|---|---|---|---|
| Always-on (PR 2) | 4.68 | 100% | 0.757 | 0.278 | 10 of 12 | 9 of 12 | baseline |
| Skip silence only | 2.49 | 100% | 0.681 | 0.333 | 10 | 7 | 58 of 60 |
| Cascade, CUSUM wake on | 1.91 | 63% | 0.681 | 0.319 | 10 | 8 | 59 of 60 |
| Cascade, CUSUM wake off | 1.43 | 33% | 0.667 | 0.326 | 10 | 7 | 58 of 60 |
| Probe only, silence scored | 3.98 | 54% | 0.813 | 0.236 | 11 | 10 | 58 of 60 |

Load test, 4 shards on 4 vCPU (`load_telnyx_sharded_cascade*.json`): no
gain in calls per host. 8 calls p99 88 to 286 ms (always-on: 22 ms),
12 calls still behind (median 0.5 to 0.8 s versus 1.0 s), and the
sidecar never used more than 2.9 of 4 cores. The front process (JSON,
base64, G.711 decode, framing, the hop to the shards) is now the limit.

**Reading.** The cascade cuts pipeline CPU per call by up to 69 percent
and leaves the language-driven decisions alone (same scam calls flagged
and the same 3.1 s median time to flag), but it does not raise calls
per host while the front process is the bottleneck, and it lowers AUC
on the LPC condition (0.76 to 0.67, 12 calls per class, so the spread
is wide). Tier 0 is not yet a usable screener: its scores shift by
speaker, and the uncalibrated CUSUM alarms about once a second on real
speech, so the screen stays awake a third to most of the time. Not
adopted; no PR.

**Next.** (1) Move G.711 decode, framing and JSON into the shards so
the pipeline savings can show up as calls per host (ROADMAP C.2).
(2) A per-call relative wake rule and a CUSUM fitted on benign speech.
(3) The cascade that matters, Tier 1 wav2vec2 behind Tier 0, cannot run
here: this environment cannot reach Hugging Face for the backbone.
