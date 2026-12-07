"""Call sharding across worker processes (ADR-028).

One sidecar process used to score every call on the core that runs
its event loop: a 20 ms Telnyx packet costs about 6 ms of Python, so
two calls whose packets land together already miss the 20 ms budget
while the other cores sit idle. The GIL rules out threads as the fix.

A ``ShardPool`` starts N worker processes ("shards"). Each shard owns
the ``ShieldCallPipeline`` of every call placed on it, so the heavy
per-frame work for different calls runs on different cores at the
same time. The front process keeps everything else: the HTTP and
websocket routes, auth, quota, the per-call ``CallSession`` with its
``DefenseAgent`` and trace, and admission control. Only the pipeline
moves, behind ``RemotePipeline``, which has the three methods a
session calls (``push_audio``, ``push_transcript``,
``note_channel_envelope``), so ``CallSession`` is unchanged.

Invariants:

- A call lives on exactly one shard from open to close (affinity),
  so per-call state never crosses processes and frames for one call
  are scored in order.
- Calls are placed on the shard with the fewest open calls (ties to
  the lowest index), not by hash, so N calls on N shards use N cores.
- One request per shard is in flight at a time (a per-shard lock), so
  a shard never sees interleaved messages; different shards run in
  parallel because callers wait from separate threads.
- A shard that dies fails its calls, not the sidecar: the caller gets
  ``ShardError`` and the telephone call is untouched (fail-open).

What does not move: ASR. Each shard builds its own ASR bridge from the
environment (``make_asr_from_env``) behind its own circuit breaker,
because a live ASR client cannot be pickled across a process
boundary. The front process's breaker still gates transcripts before
they are sent.
"""

from __future__ import annotations

import atexit
import multiprocessing as mp
import threading
import traceback
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..pipeline import PipelineConfig, PipelineEvent

__all__ = ["RemotePipeline", "ShardError", "ShardPool"]


class ShardError(RuntimeError):
    """A shard refused or failed a request, or is no longer running."""


# -- worker side ------------------------------------------------------------


def _shard_main(conn, pipeline_config: PipelineConfig, breaker_args: Tuple[int, float]) -> None:
    """Shard process loop: one dict of pipelines, one request at a time."""
    # Imports inside the child keep the spawn start cheap to reason
    # about: nothing is inherited, everything is built here.
    from ..linguistic.provider import make_asr_from_env
    from ..pipeline import ShieldCallPipeline
    from .asr_gate import GatedASR
    from .breaker import CircuitBreaker

    breaker = CircuitBreaker(fail_threshold=breaker_args[0], reset_after_sec=breaker_args[1])
    pipelines: Dict[str, Any] = {}
    while True:
        try:
            op, call_id, payload = conn.recv()
        except (EOFError, OSError):
            break
        try:
            if op == "stop":
                conn.send(("ok", None))
                break
            if op == "ping":
                conn.send(("ok", len(pipelines)))
                continue
            if op == "open":
                if call_id not in pipelines:
                    pipelines[call_id] = ShieldCallPipeline(
                        pipeline_config, asr=GatedASR(make_asr_from_env(), breaker)
                    )
                conn.send(("ok", None))
                continue
            pipe = pipelines.get(call_id)
            if pipe is None:
                raise KeyError(f"call {call_id!r} is not open on this shard")
            if op == "push_audio":
                samples, sample_rate = payload
                conn.send(("ok", pipe.push_audio(samples, sample_rate)))
            elif op == "push_transcript":
                text, ts = payload
                conn.send(("ok", pipe.push_transcript(text, ts)))
            elif op == "note_channel_envelope":
                codec, rate = payload
                pipe.note_channel_envelope(declared_codec=codec, declared_rate=rate)
                conn.send(("ok", None))
            elif op == "close":
                pipelines.pop(call_id, None)
                try:
                    pipe.close()
                finally:
                    conn.send(("ok", None))
            else:
                raise ValueError(f"unknown shard op {op!r}")
        except Exception as exc:  # report, keep serving other calls
            try:
                conn.send(("err", f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}"))
            except Exception:
                break
    for pipe in pipelines.values():
        try:
            pipe.close()
        except Exception:
            pass


# -- front side ---------------------------------------------------------------


@dataclass
class _Shard:
    index: int
    process: Any
    conn: Any
    lock: threading.Lock
    calls: int = 0
    alive: bool = True


class ShardPool:
    """N shard processes holding call pipelines, placed least-loaded."""

    def __init__(
        self,
        n_shards: int,
        pipeline_config: PipelineConfig,
        *,
        breaker_fail_threshold: int = 5,
        breaker_reset_sec: float = 30.0,
        start_method: str = "spawn",
    ):
        if n_shards < 1:
            raise ValueError("n_shards must be >= 1")
        self.pipeline_config = pipeline_config
        ctx = mp.get_context(start_method)
        self._shards: List[_Shard] = []
        self._placement: Dict[str, int] = {}
        self._lock = threading.Lock()
        self._closed = False
        for i in range(n_shards):
            parent, child = ctx.Pipe(duplex=True)
            proc = ctx.Process(
                target=_shard_main,
                args=(child, pipeline_config, (breaker_fail_threshold, breaker_reset_sec)),
                name=f"shieldcall-shard-{i}",
                daemon=True,
            )
            proc.start()
            child.close()
            self._shards.append(_Shard(index=i, process=proc, conn=parent, lock=threading.Lock()))
        # Fail closed at startup: a pool whose shards cannot answer
        # must not accept calls.
        for shard in self._shards:
            self._request(shard, "ping", "", None)
        atexit.register(self.close)

    @property
    def n_shards(self) -> int:
        return len(self._shards)

    def shard_of(self, call_id: str) -> Optional[int]:
        with self._lock:
            return self._placement.get(call_id)

    def loads(self) -> List[int]:
        with self._lock:
            return [s.calls for s in self._shards]

    def open(self, call_id: str) -> "RemotePipeline":
        with self._lock:
            if self._closed:
                raise ShardError("shard pool is closed")
            idx = self._placement.get(call_id)
            if idx is None:
                live = [s for s in self._shards if s.alive]
                if not live:
                    raise ShardError("no shard is running")
                shard = min(live, key=lambda s: (s.calls, s.index))
                idx = shard.index
                self._placement[call_id] = idx
                shard.calls += 1
        try:
            self._request(self._shards[idx], "open", call_id, None)
        except ShardError:
            self._release(call_id)
            raise
        return RemotePipeline(self, idx, call_id)

    def release(self, call_id: str) -> None:
        """Close a call's pipeline on its shard and free its slot."""
        idx = self.shard_of(call_id)
        if idx is None:
            return
        try:
            self._request(self._shards[idx], "close", call_id, None)
        except ShardError:
            pass
        finally:
            self._release(call_id)

    def _release(self, call_id: str) -> None:
        with self._lock:
            idx = self._placement.pop(call_id, None)
            if idx is not None:
                self._shards[idx].calls = max(0, self._shards[idx].calls - 1)

    def call(self, idx: int, op: str, call_id: str, payload: Any) -> Any:
        return self._request(self._shards[idx], op, call_id, payload)

    def _request(self, shard: _Shard, op: str, call_id: str, payload: Any) -> Any:
        with shard.lock:
            if not shard.alive:
                raise ShardError(f"shard {shard.index} is not running")
            try:
                shard.conn.send((op, call_id, payload))
                status, value = shard.conn.recv()
            except (EOFError, OSError, BrokenPipeError) as exc:
                shard.alive = False
                raise ShardError(f"shard {shard.index} stopped: {exc}") from exc
        if status != "ok":
            raise ShardError(f"shard {shard.index} {op} failed: {value}")
        return value

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        for shard in self._shards:
            if shard.alive:
                try:
                    with shard.lock:
                        shard.conn.send(("stop", "", None))
                        if shard.conn.poll(5):
                            shard.conn.recv()
                except Exception:
                    pass
            shard.alive = False
            shard.process.join(timeout=5)
            if shard.process.is_alive():
                shard.process.terminate()
                shard.process.join(timeout=5)
            try:
                shard.conn.close()
            except Exception:
                pass


class RemotePipeline:
    """The session-facing face of a pipeline that lives on a shard.

    Has the three methods ``CallSession`` calls on its pipeline. Each
    call blocks the calling thread until the shard answers, so callers
    on an event loop run it in a worker thread (``asyncio.to_thread``).
    """

    def __init__(self, pool: ShardPool, shard_index: int, call_id: str):
        self.pool = pool
        self.shard_index = shard_index
        self.call_id = call_id

    def push_audio(self, samples: np.ndarray, sample_rate: int) -> List[PipelineEvent]:
        arr = np.ascontiguousarray(samples)
        return self.pool.call(self.shard_index, "push_audio", self.call_id, (arr, int(sample_rate)))

    def push_transcript(self, text: str, timestamp_sec: float):
        return self.pool.call(
            self.shard_index, "push_transcript", self.call_id, (str(text), float(timestamp_sec))
        )

    def note_channel_envelope(
        self, declared_codec: Optional[str] = None, declared_rate: Optional[int] = None
    ) -> None:
        self.pool.call(
            self.shard_index, "note_channel_envelope", self.call_id, (declared_codec, declared_rate)
        )

    def close(self) -> None:
        self.pool.release(self.call_id)
