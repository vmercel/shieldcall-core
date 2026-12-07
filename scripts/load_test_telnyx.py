#!/usr/bin/env python3
"""End-to-end Telnyx load test: concurrent calls at real phone pace.

Starts the real sidecar (uvicorn, the same app as run_sidecar.py) in a
child process, opens N calls through POST /v1/calls, then streams each
call into /v1/ingest/telnyx exactly as Telnyx Media Streaming does:
``connected``, ``start`` (PCMU, 8 kHz, mono), one ``media`` message of
160 mu-law bytes (20 ms) every 20 ms on a wall-clock schedule, then
``stop``. Calls start at staggered phases inside one 20 ms period, the
way independent calls arrive.

The measured number is decision latency: the time from sending a
media message to receiving the sidecar's event for it (the route
replies once per message that completed frames, in order). The
budget is one Telnyx packet interval, 20 ms: a decision slower than
that falls behind the call. The first second of every call is
excluded as warmup and reported separately.

Client and server share the host's cores; the client is one asyncio
loop doing JSON and base64 only, and its share is reported with the
results rather than hidden.

Usage:
    python scripts/load_test_telnyx.py --levels 1,2,4,8,16 --seconds 15
    python scripts/load_test_telnyx.py --shards 4 --label sharded

Writes docs/results/load_telnyx_<label>.json.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import platform
import resource
import socket
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

import _repo  # noqa: F401

from shieldcall.ingest.g711 import mulaw_encode

ROOT = Path(__file__).resolve().parents[1]
SR = 8000
PACKET_MS = 20
PACKET_SAMPLES = SR * PACKET_MS // 1000
BUDGET_MS = 20.0
WARMUP_PACKETS = 50  # first second of each call
SIDECAR_TOKEN = "loadtest-sidecar-token-0123456789abcdef"
TELNYX_TOKEN = "loadtest-telnyx-token-0123456789abcdef"


# -- audio ----------------------------------------------------------------


def speech_like(seconds: float, seed: int) -> np.ndarray:
    """Voiced, syllable-paced audio so VAD and the acoustic path do the
    work they do on a real call (silence would be cheaper to score).
    Glottal-like harmonics with a wandering pitch, three formant-ish
    resonances, 4 Hz syllable envelope with pauses, light noise."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    f0 = 110.0 + 60.0 * rng.random() + 20.0 * np.sin(2 * np.pi * 0.3 * t + rng.random() * 6)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    voiced = np.zeros(n)
    for k in range(1, 25):
        hk = k * f0
        gain = 1.0 / k
        for fc, bw in ((700.0, 130.0), (1200.0, 180.0), (2500.0, 250.0)):
            gain = gain + 0.6 * np.exp(-((hk - fc) ** 2) / (2 * bw**2))
        voiced += np.where(hk < 3600.0, gain, 0.0) * np.sin(k * phase)
    syll = 0.5 * (1 + np.sin(2 * np.pi * 4.0 * t + rng.random() * 6))
    pause = (np.sin(2 * np.pi * 0.25 * t + rng.random() * 6) > -0.6).astype(float)
    x = voiced * syll * pause + 0.02 * rng.standard_normal(n)
    x = 0.25 * x / (np.max(np.abs(x)) + 1e-9)
    return x.astype(np.float32)


def packets_for(seconds: float, seed: int) -> List[str]:
    audio = speech_like(seconds, seed)
    out = []
    for i in range(0, len(audio) - PACKET_SAMPLES + 1, PACKET_SAMPLES):
        out.append(base64.b64encode(mulaw_encode(audio[i : i + PACKET_SAMPLES])).decode())
    return out


# -- server ---------------------------------------------------------------


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def start_server(
    port: int, shards: int, max_calls: int, tmp: str, log_path: Path, extra_env: Optional[Dict[str, str]] = None
) -> subprocess.Popen:
    env = dict(os.environ)
    env.update(
        {
            "SHIELDCALL_SIDECAR_TOKEN": SIDECAR_TOKEN,
            "SHIELDCALL_TELNYX_TOKENS": f"loadtest:{TELNYX_TOKEN}",
            "SHIELDCALL_SIDECAR_QUOTA_PER_MIN": "0",
            "SHIELDCALL_QUOTA_DB_PATH": str(Path(tmp) / "quota.db"),
            "SHIELDCALL_MAX_CALLS": str(max_calls),
            "SHIELDCALL_SHARDS": str(shards),
            "PYTHONPATH": str(ROOT) + os.pathsep + env.get("PYTHONPATH", ""),
        }
    )
    env.pop("SHIELDCALL_ASR_PROVIDER", None)  # no network ASR in a load run
    env.update(extra_env or {})
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "shieldcall.serve.http_app:create_app",
        "--factory",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--log-level",
        "warning",
        "--ws-max-queue",
        "64",
    ]
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)
    import httpx

    deadline = time.time() + 120
    while time.time() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"sidecar exited with {proc.returncode}")
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=1.0)
            if r.status_code == 200:
                return proc
        except Exception:
            pass
        time.sleep(0.25)
    proc.kill()
    raise SystemExit("sidecar did not become healthy")


def wait_until_idle(pid: int, limit_s: float = 300.0) -> float:
    """Wait for the sidecar to finish any backlog from the previous
    level, so one level's overload never leaks into the next. Idle is
    under 0.05 cores over one second. Returns the seconds waited."""
    t0 = time.time()
    while time.time() - t0 < limit_s:
        c0 = server_cpu_seconds(pid)
        time.sleep(1.0)
        if server_cpu_seconds(pid) - c0 < 0.05:
            break
    return round(time.time() - t0, 1)


def server_cpu_seconds(pid: int) -> float:
    """User+system CPU of the sidecar and its children (shards), from /proc."""
    total = 0.0
    tick = os.sysconf("SC_CLK_TCK")
    pids = [pid]
    try:
        out = subprocess.run(
            ["pgrep", "-P", str(pid)], capture_output=True, text=True, check=False
        ).stdout.split()
        pids += [int(p) for p in out]
    except Exception:
        pass
    for p in pids:
        try:
            fields = Path(f"/proc/{p}/stat").read_text().rsplit(")", 1)[1].split()
            total += (int(fields[11]) + int(fields[12])) / tick
        except Exception:
            pass
    return total


# -- one call -------------------------------------------------------------


async def run_call(
    port: int, call_id: str, packets: List[str], phase_s: float, t_start: float
) -> Dict[str, Any]:
    from websockets.asyncio.client import connect

    url = f"ws://127.0.0.1:{port}/v1/ingest/telnyx?call_id={call_id}&token={TELNYX_TOKEN}"
    stream_id = f"st-{call_id}"
    sent: deque = deque()
    latencies: List[float] = []
    errors: List[str] = []
    last_event: Dict[str, Any] = {}
    shed_flag = False

    async with connect(url, compression=None, max_queue=None) as ws:
        await ws.send(json.dumps({"event": "connected", "version": "1.0.0"}))
        await ws.send(
            json.dumps(
                {
                    "event": "start",
                    "sequence_number": "1",
                    "start": {
                        "call_control_id": call_id,
                        "call_session_id": f"sess-{call_id}",
                        "from": "+15550000001",
                        "to": "+15550000002",
                        "media_format": {"encoding": "PCMU", "sample_rate": 8000, "channels": 1},
                    },
                    "stream_id": stream_id,
                }
            )
        )

        async def receiver() -> None:
            nonlocal last_event, shed_flag
            async for raw in ws:
                now = time.perf_counter()
                msg = json.loads(raw)
                if msg.get("type") == "error":
                    errors.append(str(msg.get("detail")))
                    continue
                if sent:
                    latencies.append((now - sent.popleft()) * 1000.0)
                last_event = msg
                shed_flag = shed_flag or bool(msg.get("shed"))

        rx = asyncio.create_task(receiver())
        t0 = t_start + phase_s
        for k, payload in enumerate(packets):
            due = t0 + k * PACKET_MS / 1000.0
            delay = due - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            msg = {
                "event": "media",
                "sequence_number": str(k + 2),
                "media": {
                    "track": "inbound",
                    "chunk": str(k + 1),
                    "timestamp": str(k * PACKET_SAMPLES),
                    "payload": payload,
                },
                "stream_id": stream_id,
            }
            sent.append(time.perf_counter())
            await ws.send(json.dumps(msg))
        # Let the last replies land, then stop like Telnyx does.
        for _ in range(200):
            if not sent:
                break
            await asyncio.sleep(0.01)
        await ws.send(
            json.dumps(
                {
                    "event": "stop",
                    "sequence_number": str(len(packets) + 2),
                    "stop": {"call_control_id": call_id},
                    "stream_id": stream_id,
                }
            )
        )
        try:
            await asyncio.wait_for(rx, timeout=10)
        except asyncio.TimeoutError:
            rx.cancel()
    return {
        "call_id": call_id,
        "latencies_ms": latencies,
        "unanswered": len(sent),
        "errors": errors,
        "shed": shed_flag,
        "last_tier": last_event.get("tier"),
    }


# -- one concurrency level ------------------------------------------------


def pct(a: np.ndarray, q: float) -> float:
    return round(float(np.percentile(a, q)), 3) if a.size else float("nan")


async def run_level(port: int, n_calls: int, seconds: float, proc_pid: int) -> Dict[str, Any]:
    import httpx

    headers = {"Authorization": f"Bearer {SIDECAR_TOKEN}"}
    call_ids = [f"v2:loadtest-{n_calls}-{i}-{int(time.time() * 1000) % 100000}" for i in range(n_calls)]
    async with httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{port}", headers=headers, timeout=120.0
    ) as client:
        sheds = 0
        for cid in call_ids:
            r = await client.post("/v1/calls", json={"call_id": cid})
            r.raise_for_status()
            sheds += int(bool(r.json().get("shed")))
        packets = [packets_for(seconds, seed=1000 * n_calls + i) for i in range(n_calls)]
        cpu0 = server_cpu_seconds(proc_pid)
        client_cpu0 = resource.getrusage(resource.RUSAGE_SELF)
        wall0 = time.perf_counter()
        t_start = time.perf_counter() + 0.5
        phases = [(i / max(n_calls, 1)) * PACKET_MS / 1000.0 for i in range(n_calls)]
        results = await asyncio.gather(
            *[run_call(port, cid, pk, ph, t_start) for cid, pk, ph in zip(call_ids, packets, phases)]
        )
        wall = time.perf_counter() - wall0
        client_cpu1 = resource.getrusage(resource.RUSAGE_SELF)
        cpu1 = server_cpu_seconds(proc_pid)
        for cid in call_ids:
            await client.delete(f"/v1/calls/{cid}")

    steady = np.array(
        [x for r in results for x in r["latencies_ms"][WARMUP_PACKETS:]], dtype=np.float64
    )
    warm = np.array(
        [x for r in results for x in r["latencies_ms"][:WARMUP_PACKETS]], dtype=np.float64
    )
    # Drift: does latency grow over the call (falling behind) or hold?
    firsts, lasts = [], []
    for r in results:
        lat = r["latencies_ms"][WARMUP_PACKETS:]
        q = len(lat) // 4
        if q:
            firsts += lat[:q]
            lasts += lat[-q:]
    drift = (
        round(float(np.median(lasts) - np.median(firsts)), 3) if firsts and lasts else float("nan")
    )
    client_cpu = (client_cpu1.ru_utime - client_cpu0.ru_utime) + (
        client_cpu1.ru_stime - client_cpu0.ru_stime
    )
    p99 = pct(steady, 99)
    out = {
        "calls": n_calls,
        "shed_calls": sheds + sum(1 for r in results if r["shed"]),
        "decisions": int(steady.size),
        "p50_ms": pct(steady, 50),
        "p95_ms": pct(steady, 95),
        "p99_ms": p99,
        "max_ms": round(float(steady.max()), 3) if steady.size else float("nan"),
        "over_budget_frac": round(float(np.mean(steady > BUDGET_MS)), 4) if steady.size else float("nan"),
        "drift_ms_last_minus_first_quarter": drift,
        "warmup_p99_ms": pct(warm, 99),
        "unanswered": int(sum(r["unanswered"] for r in results)),
        "errors": [e for r in results for e in r["errors"]][:5],
        "server_cpu_cores_used": round((cpu1 - cpu0) / wall, 3),
        "client_cpu_cores_used": round(client_cpu / wall, 3),
        "keeps_pace": bool(steady.size and p99 <= BUDGET_MS and not any(r["errors"] for r in results)),
    }
    return out


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--levels", default="1,2,4,8,16")
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--shards", type=int, default=0, help="SHIELDCALL_SHARDS (0 = in-process)")
    ap.add_argument("--max-calls", type=int, default=64)
    ap.add_argument("--label", default=None)
    ap.add_argument(
        "--env",
        action="append",
        default=[],
        help="extra NAME=VALUE for the sidecar, e.g. SHIELDCALL_ACOUSTIC_CASCADE=1 (repeatable)",
    )
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--skip-after-median-ms",
        type=float,
        default=1000.0,
        help="once a level's median latency exceeds this, higher levels are "
        "recorded as not run (they can only be worse, and their backlog "
        "takes minutes to drain)",
    )
    args = ap.parse_args()

    levels = [int(x) for x in args.levels.split(",") if x.strip()]
    skip_median_ms = args.skip_after_median_ms
    label = args.label or ("sharded" if args.shards else "single")
    port = free_port()
    with tempfile.TemporaryDirectory() as tmp:
        extra_env = dict(item.split("=", 1) for item in args.env)
        proc = start_server(port, args.shards, args.max_calls, tmp, Path(tmp) / "sidecar.log", extra_env)
        try:
            rows = []
            saturated_at = None
            for n in levels:
                if saturated_at is not None:
                    rows.append({"calls": n, "not_run": f"median above {skip_median_ms} ms at {saturated_at} calls"})
                    print(f"calls={n:>3}  not run (fell behind at {saturated_at} calls)", flush=True)
                    continue
                row = asyncio.run(run_level(port, n, args.seconds, proc.pid))
                row["idle_wait_s_after"] = wait_until_idle(proc.pid)
                rows.append(row)
                if row["p50_ms"] > skip_median_ms:
                    saturated_at = n
                print(
                    f"calls={n:>3}  p50={row['p50_ms']:>8} ms  p95={row['p95_ms']:>8} ms  "
                    f"p99={row['p99_ms']:>8} ms  over20={row['over_budget_frac']:<7} "
                    f"drift={row['drift_ms_last_minus_first_quarter']:>8} ms  "
                    f"server_cores={row['server_cpu_cores_used']:<6} "
                    f"keeps_pace={row['keeps_pace']}",
                    flush=True,
                )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()

    passing = [r["calls"] for r in rows if r.get("keeps_pace")]
    out = {
        "label": label,
        "date": time.strftime("%Y-%m-%d"),
        "host": {
            "cpus": os.cpu_count(),
            "cpu_model": cpu_model(),
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "settings": {
            "shards": args.shards,
            "max_calls": args.max_calls,
            "extra_env": args.env,
            "seconds_per_call": args.seconds,
            "packet_ms": PACKET_MS,
            "encoding": "PCMU",
            "budget_ms": BUDGET_MS,
            "warmup_packets_excluded": WARMUP_PACKETS,
            "asr": "none (passthrough); acoustic + fusion + agent + shadow observer only",
        },
        "levels": rows,
        "max_calls_keeping_pace": max(passing) if passing else 0,
        "note": (
            "Client and server share the host. Latency is send-to-event on loopback, "
            "so it includes JSON, base64, G.711 decode, framing, scoring, fusion, the "
            "agent step and the reply. Host-specific: rerun on the target host."
        ),
    }
    dest = Path(args.out) if args.out else ROOT / "docs" / "results" / f"load_telnyx_{label}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nmax calls keeping pace: {out['max_calls_keeping_pace']}")
    print(f"Wrote {dest}")


if __name__ == "__main__":
    main()
