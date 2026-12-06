# ADR-028: Calls sharded across processes, measured with a Telnyx load harness

## Status

Accepted (2026-12-06). Adds an end-to-end Telnyx load harness, a
configurable call cap, opt-in sharding of call pipelines across
worker processes, and two exact speedups on the per-frame path.
Every number below comes from runs of
`scripts/load_test_telnyx.py` on one 4 vCPU host (Intel Xeon
2.30 GHz, Python 3.13) with the client on the same host. Nothing
here changes a decision: the speedups equal the code they replace to
rounding (bit for bit on scipy 1.18, a few units in the last place
on scipy 1.15), and a sharded call scores exactly what an in-process
call scores (tests below). Defaults are unchanged: with neither
setting, the sidecar runs as before.

## Context

The capacity formula in `runtime/capacity.py` turns milliseconds per
frame into calls per core. It assumes the work for different calls
can run on different cores. It could not: the sidecar scored every
call inside the uvicorn event loop, so one process used at most one
core however many the host had, and two calls whose 20 ms Telnyx
packets arrived together queued behind each other. There was also no
measurement of the real path (websocket, JSON, base64, G.711 decode,
framing, scoring, fusion, agent, reply) under concurrent calls at
phone pace, and the call cap was hard-coded to 8.

## Decision

1. **Load harness** (`scripts/load_test_telnyx.py`). Starts the real
   sidecar under uvicorn, opens N calls through `POST /v1/calls`, and
   streams each into `/v1/ingest/telnyx` the way Telnyx Media
   Streaming does: `connected`, `start` (PCMU, 8 kHz, mono), one
   `media` message of 160 mu-law bytes every 20 ms on a wall-clock
   schedule, then `stop`. Calls start at staggered phases. Audio is
   voiced and syllable-paced so VAD and the acoustic path do real
   work. The metric is decision latency, send to event, per message.
   The budget is 20 ms (one packet interval); a level "keeps pace"
   when its steady-state p99 is within budget. The first second of
   each call is reported separately as warmup. Between levels the
   harness waits for the sidecar to go idle so one level's backlog
   cannot leak into the next, and once a level's median passes 1 s,
   higher levels are recorded as not run. Results go to
   `docs/results/load_telnyx_<label>.json` with host details, server
   and client CPU use.

2. **Call cap from the environment.** `SHIELDCALL_MAX_CALLS`
   (default 8, minimum 1). A malformed value refuses to boot rather
   than falling back to a cap the operator did not choose.

3. **Sharding** (`shieldcall/runtime/shards.py`,
   `SHIELDCALL_SHARDS=N`, default 0). N worker processes each own the
   pipelines of the calls placed on them. The front process keeps
   routes, auth, quota, admission, and each call's `CallSession`,
   `DefenseAgent` and trace. Only the pipeline moves, behind
   `RemotePipeline`, which offers the three methods a session calls,
   so `CallSession` is unchanged.
   - Affinity: a call stays on one shard from open to close; frames
     for one call are scored in order.
   - Placement: least-loaded shard, not a hash, so N calls on N
     shards use N cores.
   - One request per shard in flight; shards run in parallel because
     the websocket routes wait on them from a small thread pool
     (two threads per shard) instead of the event loop.
   - Fail-open: if no shard can take a call it is shed (MONITOR-only),
     and a dead shard fails only its own calls.
   - ASR is built per shard from the environment behind a per-shard
     breaker, because a live ASR client cannot cross a process
     boundary. The front breaker still gates transcripts.

4. **Exact per-frame speedups.** Profiling one call showed 40 percent
   of its CPU in scipy's array-API and nan-policy wrappers around
   `skew` and `kurtosis` on 40-sample frames.
   `acoustic.features.skew_kurtosis` computes the same moments in the
   input dtype with the same zero-variance rule. It matches scipy 1.18
   bit for bit and scipy 1.15 to a few units in the last place, which
   is how far those two scipy versions differ from each other
   (tests/test_fast_moments.py). The 300 to 3400 Hz band-pass
   was also redesigned on every push; it is now designed once per
   rate (`audio.preprocessor._telephone_band`).

## Results

Steady state (first second of each call excluded), 15 s calls, one
run per configuration. p99 is decision latency; "over 20 ms" is the
share of decisions past the budget.

| Configuration | Calls | p50 ms | p99 ms | Over 20 ms | Server cores | Keeps pace |
|---|---|---|---|---|---|---|
| Before: one process | 1 | 9.1 | 14.8 | 0.3% | 0.44 | yes |
| Before: one process | 2 | 9.6 | 393 | 32% | 0.86 | no |
| Before: one process | 4 | 4348 | 11940 | 100% | 0.98 | no |
| Sharding only (4 shards) | 2 | 11.4 | 17.5 | 0.3% | 1.11 | yes |
| Sharding only (4 shards) | 4 | 11.1 | 21.4 | 2.0% | 2.13 | no (edge) |
| Sharding only (4 shards) | 8 | 343 | 711 | 100% | 3.45 | no |
| Faster frames only, one process | 2 | 5.7 | 15.6 | 0.5% | 0.55 | yes |
| Faster frames only, one process | 4 | 101 | 381 | 76% | 0.95 | no |
| After: both (4 shards) | 1 | 7.0 | 14.1 | 0% | 0.34 | yes |
| After: both (4 shards) | 2 | 7.0 | 12.8 | 0% | 0.69 | yes |
| After: both (4 shards) | 4 | 6.2 | 13.2 | 0.3% | 1.17 | yes |
| After: both (4 shards) | 6 | 7.1 | 49.1 | 1.6% | 1.93 | no (tail) |
| After: both (4 shards) | 8 | 7.6 | 22.0 | 1.5% | 2.47 | no (edge) |
| After: both (4 shards) | 12 | 1024 | 2287 | 100% | 3.16 | no |

Reading it plainly:

- Before, one 4 vCPU sidecar kept pace with **one** call; two calls
  already put a third of decisions past 20 ms, and the process never
  used more than one core.
- After, the same host keeps pace with **four** calls at p99 13 ms.
  At six to eight calls the median stays near 7 ms but 1.5 percent
  of decisions pass 20 ms, so the cap should stay at 4 on this host
  for a p99 guarantee. Twelve calls exceed the host's CPU (3.2 cores
  used by the sidecar plus the client) and fall behind.
- Per-call CPU fell from about 0.44 to about 0.29 cores.
- Sharding adds about 1 ms of median latency on a single call (the
  process hop); that is the price of using the other cores.
- Also tried: 8 shards on 4 cores. No better (8 calls p99 36.5 ms,
  12 calls still behind), so shards should match cores.

Recommended for a 4 vCPU host: `SHIELDCALL_SHARDS=4`,
`SHIELDCALL_MAX_CALLS=4`. Rerun the harness on the target host
before setting either; these are one host's numbers.

## Alternatives considered

- **Threads.** The per-frame work is mostly Python, so the GIL
  serializes it. Rejected.
- **Several uvicorn workers.** Each worker would hold its own calls,
  but `POST /v1/calls` and the media websocket for the same call can
  land on different workers, and nothing routes by call id. That is
  the multi-host design (a call-affinity router), not a one-host fix.
  Kept on the roadmap.
- **Hash placement.** Simpler, but with few calls it can put two
  calls on one shard while another is idle. Least-loaded placement
  costs one counter per shard.

## Consequences

- With `SHIELDCALL_SHARDS` unset nothing changes: pipelines stay in
  process and pushes stay inline.
- Sharded, ASR breaker state is per shard. A failing ASR provider
  trips each shard's breaker separately.
- The Asterisk and SIPREC UDP listeners still push from their
  datagram callbacks on the event loop. They work sharded but do not
  get the thread-pool offload yet (roadmap).
- A dead shard is not restarted; its calls fail open and new calls
  avoid it (roadmap).
- The tail at six to eight calls comes from two calls sharing a
  shard and their packets colliding. Further gains are in cutting
  per-frame CPU and in moving G.711 decode and framing off the front
  process (roadmap).

## Verification

- `tests/test_shards.py` (14): sharded and in-process pipelines give
  identical risk on the same audio; least-loaded placement, affinity
  and release; an unknown call is an error, not a crash; a killed
  shard fails only its calls and new calls avoid it; a closed pool
  sheds; env settings refuse bad values; `SHIELDCALL_MAX_CALLS` sheds
  the next call; the Telnyx route streams end to end through shards
  and releases the shard on close; mu-law encoder round trip.
- `tests/test_fast_moments.py` (12): equality to rounding with
  `scipy.stats.skew` and `kurtosis` for float32 and float64 at frame
  and spectrum sizes, and nan on constant input; passes on scipy
  1.15.3 and 1.18.
- Full suite: 929 passed.
- Load runs: `python scripts/load_test_telnyx.py --label single`,
  `--shards 4 --label sharded`, and the same after the speedups
  (`single_fast`, `sharded_fast`). JSON in `docs/results/`.
