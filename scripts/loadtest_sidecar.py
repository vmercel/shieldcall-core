#!/usr/bin/env python3
"""Closed-loop load test for the sidecar HTTP API.

Each virtual caller opens a call, pushes N transcript turns, reads the
decision, and closes the call. Reports throughput and latency percentiles
per route. Run against a local or hosted sidecar:

    SHIELDCALL_SIDECAR_TOKEN=t python scripts/run_sidecar.py &
    python scripts/loadtest_sidecar.py --url http://127.0.0.1:8765 --token t \
        --callers 8 --turns 5 --json out.json

Note: POST /v1/calls is rate limited per token (SHIELDCALL_SIDECAR_QUOTA_PER_MIN,
default 60). Raise it on the server for load tests; 429 responses are counted.
"""
from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
import uuid

import httpx

TURNS = [
    "Hello, this is your bank's fraud department calling.",
    "We detected a suspicious charge on your account.",
    "To protect you I need you to confirm your card number.",
    "Please do not hang up, this is urgent.",
    "Now read me the code we just texted to you.",
]


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(p / 100 * len(xs)))] * 1000, 1)


def caller(base, headers, turns, lat, errs, lock):
    cid = f"load-{uuid.uuid4().hex[:10]}"
    with httpx.Client(base_url=base, headers=headers, timeout=30) as c:
        def call(name, method, path, **kw):
            t0 = time.perf_counter()
            try:
                r = c.request(method, path, **kw)
                dt = time.perf_counter() - t0
                with lock:
                    lat.setdefault(name, []).append(dt)
                    if r.status_code >= 400:
                        errs[r.status_code] = errs.get(r.status_code, 0) + 1
                return r
            except Exception as e:  # network error
                with lock:
                    errs[type(e).__name__] = errs.get(type(e).__name__, 0) + 1
                return None

        call("open", "POST", "/v1/calls", json={"call_id": cid})
        for i in range(turns):
            call("transcript", "POST", f"/v1/calls/{cid}/transcript",
                 json={"text": TURNS[i % len(TURNS)], "t": float(i * 4)})
        call("decision", "GET", f"/v1/calls/{cid}/decision")
        call("close", "DELETE", f"/v1/calls/{cid}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--token", required=True)
    ap.add_argument("--callers", type=int, default=8, help="concurrent virtual callers")
    ap.add_argument("--calls-per-caller", type=int, default=5)
    ap.add_argument("--turns", type=int, default=5)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    headers = {"Authorization": f"Bearer {a.token}"}
    lat, errs, lock = {}, {}, threading.Lock()

    def worker():
        for _ in range(a.calls_per_caller):
            caller(a.url, headers, a.turns, lat, errs, lock)

    t0 = time.perf_counter()
    ths = [threading.Thread(target=worker) for _ in range(a.callers)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    wall = time.perf_counter() - t0
    total = sum(len(v) for v in lat.values())
    res = {"callers": a.callers, "calls": a.callers * a.calls_per_caller, "turns": a.turns,
           "wall_s": round(wall, 2), "requests": total, "rps": round(total / wall, 1),
           "errors": errs, "routes": {}}
    for k, v in lat.items():
        res["routes"][k] = {"n": len(v), "p50_ms": pct(v, 50), "p95_ms": pct(v, 95),
                            "p99_ms": pct(v, 99), "mean_ms": round(statistics.mean(v) * 1000, 1)}
    print(json.dumps(res, indent=2))
    if a.json:
        open(a.json, "w").write(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
