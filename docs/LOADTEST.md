# Sidecar load test

`scripts/loadtest_sidecar.py` drives the HTTP sidecar with closed-loop virtual callers. Each caller opens a call, posts 5 transcript turns, reads the decision, and closes the call. It reports requests per second and latency percentiles per route.

## Run

    export SHIELDCALL_SIDECAR_TOKEN=t SHIELDCALL_SIDECAR_QUOTA_PER_MIN=100000
    python scripts/run_sidecar.py &
    python scripts/loadtest_sidecar.py --token t --callers 16 --calls-per-caller 5

The new-call quota (default 60 per minute per token) must be raised for load tests, otherwise the test measures the rate limiter.

## Result, 2026-12-06

Setup: one uvicorn worker, 1 vCPU sandbox, loopback, text-only turns (no audio, no ASR). 5 calls per caller, 5 turns per call. No errors in any run.

| Callers | Requests | Req/s | Transcript p50 | p95 | p99 |
|---|---|---|---|---|---|
| 1 | 40 | 88.9 | 12.3 ms | 13.7 ms | 14.0 ms |
| 4 | 160 | 68.3 | 71.1 ms | 112.7 ms | 150.3 ms |
| 16 | 640 | 109.4 | 162.5 ms | 286.4 ms | 350.5 ms |

## Reading the numbers

- One worker on one core handles roughly 70 to 110 requests per second for transcript turns. Latency grows with concurrency, the expected queueing pattern for one CPU-bound process.
- Per-call state is held in process memory. Scaling out needs sticky routing by call id (hash at the load balancer) or a shared session store. Neither is implemented yet.
- Not measured: audio scoring, ASR, WebSocket streaming, multi-worker or multi-instance runs, real network latency. These numbers say nothing about production capacity.

## Next

Run with `uvicorn --workers N` behind a call-id-hashing proxy to measure scale-out; add an async scoring queue (backlog item 8).
