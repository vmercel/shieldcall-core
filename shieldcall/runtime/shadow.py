"""Pipeline shadow wiring (TDD v2.0 section 10.3; ADR-018).

The cascade (ADR-016) and the factorial discourse model
(ADR-017) run beside the live pipeline in shadow: trigger
decisions and Tier 1 scores are recorded beside CSCF
verdicts, and factorial states are recorded beside SDTG
scores. Nothing here touches a live decision path. CSCF
stays the production fusion, and the factorial fraud
score is recorded, never fused.

Tier 1 runs on one background worker thread, so a slow
encoder can never delay the 10 ms acoustic cadence. The
calling thread decides the trigger and hands a triggered
window to the worker; the worker fills the Tier 1 fields
of the window record in place. A record read before the
worker finishes honestly shows no Tier 1 score yet.

A Tier 1 outage is recorded, never hidden and never
retried on every window: once scoring fails with
``Tier1UnavailableError``, or the scorer factory raises,
the outage is latched and later windows are recorded
with the same reason. No score is ever invented. Shadow
code must never fail a call, so every scorer exception
is caught and recorded.

A fitted calibration adopted by the operator (ADR-025)
is applied by the observer to scores that arrive
uncalibrated, in the record's channel cell, and its
source is recorded on the record. A scorer-calibrated
result is kept as scored and never calibrated a second
time.

The channel cell on a record comes from the caller:
a configured default cell, a per-window cell, or
(ADR-026) the Channel Passport estimate the pipeline
hands in. The observer also records the passport's
support score and abstention flag when the caller
supplies them. It decides nothing from any of them:
they never touch the trigger, the factorial state,
or the CSCF risk on the record.

Speaker labels: the factorial model needs a speaker
because only far-end turns can constitute a requested
action (ADR-017 item 4). ASR fragments carry ``remote``,
``local``, or ``unknown``; ``remote`` maps to far,
``local`` to near, and ``unknown`` to far, the safe
default ADR-017 states for a feed that does not
diarise. Turns with no speaker at all are far-end.
Unrecognised labels also default to far-end rather
than raising into the call path.
"""

from __future__ import annotations

import queue
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np

from ..acoustic.cascade import (
    CascadeConfig,
    CascadeDecision,
    CascadeTrigger,
    Phase8Tier1Scorer,
    Tier1Result,
    Tier1UnavailableError,
    WindowBuilder,
    prob_to_llr,
)
from ..fusion.engine import FusedRisk
from ..linguistic.factorial import (
    FactorialDiscourseModel,
    FactorialState,
    requested_action_active,
)

# Bounded so a stalled Tier 1 scorer cannot grow the queue
# without bound. A full queue drops the oldest unstarted
# window and counts it, rather than blocking the call.
DEFAULT_QUEUE_SIZE = 64

REASON_NO_SCORER = "no scorer configured"
REASON_TIER1_UNAVAILABLE = "tier1 unavailable"
REASON_TIER1_ERROR = "tier1 error"
REASON_QUEUE_FULL = "queue full; window dropped"
REASON_SHADOW_CLOSED = "shadow closed"

# Where a record's calibrated LLR came from (ADR-025). "none"
# means no calibration was applied; "scorer" means the Tier 1
# scorer supplied the LLR itself; "shadow" means the observer
# applied its fitted calibrator to an uncalibrated score.
# A scorer-calibrated result is never calibrated a second
# time by the observer.
TIER1_CALIBRATION_NONE = "none"
TIER1_CALIBRATION_SCORER = "scorer"
TIER1_CALIBRATION_SHADOW = "shadow"

# Channel cell used when no cell is supplied for a window
# (ADR-025). The calibrator maps it to the pooled map under
# the ADR-005 unknown-cell rule.
DEFAULT_CELL = "unknown"


def _validate_cell(cell: object, *, what: str = "cell") -> str:
    """A non-empty channel cell string; an empty one is refused.

    A blank cell silently scored under the pooled map would
    be indistinguishable from an honestly unknown channel,
    so it is an error at the boundary, not a default.
    """
    value = str(cell).strip()
    if not value:
        raise ValueError(f"{what} must be a non-empty string")
    return value

_FAR_SPEAKERS = {
    "far", "far_end", "far-end", "caller", "agent", "scammer", "remote",
}
_NEAR_SPEAKERS = {
    "near", "near_end", "near-end", "user", "callee", "protected", "local",
}


def map_speaker(speaker: str) -> str:
    """Map an ASR/pipeline speaker label to the factorial ``far``/``near`` role.

    Unrecognised labels default to far-end, the safe default
    ADR-017 states for a feed that does not diarise: a
    requested action must not be missed because a label
    was spelled differently.
    """
    lowered = str(speaker).strip().lower()
    if lowered in _NEAR_SPEAKERS:
        return "near"
    return "far"


@dataclass
class ShadowConfig:
    """Configuration for the shadow observer (ADR-018).

    ``seed`` controls the cascade audit draws. ``None``
    seeds from operating system entropy and is the only
    correct choice for production: a fixed seed would let
    a prober learn exactly which windows are audited
    (ADR-016 item 3). Fixed seeds are for tests and
    reproducible offline runs only.
    """

    window_sec: float = 2.0
    sample_rate: int = 8000
    tau0: float = 0.0
    seed: Optional[int] = None
    requested_action_threshold: float = 0.5
    queue_size: int = DEFAULT_QUEUE_SIZE
    # Channel cell every window is labelled with unless the
    # caller supplies one per window (ADR-025), or the
    # pipeline supplies an estimated one (ADR-026). "unknown"
    # means the channel is not known, and a fitted
    # calibrator maps it to the pooled map. A configured
    # cell other than "unknown" is a label the operator
    # knows (a trunk or test rig) and wins over an
    # estimate; the pipeline passes an estimated cell
    # only when this default is "unknown".
    default_cell: str = DEFAULT_CELL

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if not 0.0 <= self.requested_action_threshold <= 1.0:
            raise ValueError("requested_action_threshold must be in [0, 1]")
        if self.queue_size < 1:
            raise ValueError("queue_size must be at least 1")
        self.default_cell = _validate_cell(self.default_cell, what="default_cell")


@dataclass
class ShadowWindowRecord:
    """One completed window, with its shadow evidence.

    Created at decision time with the Tier 1 fields empty
    and the most recent CSCF risk attached. The background
    worker fills ``tier1_score``, ``tier1_llr``,
    ``tier1_calibrated``, and ``tier1_model_sha256`` in
    place when scoring succeeds, or
    ``tier1_unavailable_reason`` when it does not. A
    record read before the worker finishes shows no Tier 1
    score and no unavailability reason yet; that is the
    honest state, not a missing field.
    """

    window_index: int
    start_sec: float
    end_sec: float
    decision: CascadeDecision
    tier0_llr: float
    changepoint_latched: bool
    requested_action_latched: bool
    factorial_action: Optional[str]
    factorial_hazard: Optional[float]
    sdtg_stage: Optional[str]
    cscf_risk_score: Optional[float]
    cscf_tier: Optional[str]
    # Channel cell the window was scored under (ADR-025):
    # the per-window cell supplied to observe_frame, or the
    # observer's default cell. Downstream adapters read
    # this instead of being handed cells from outside.
    cell: str = DEFAULT_CELL
    # Channel Passport evidence for the window (ADR-026):
    # the support score rho and the abstention flag of
    # the latest passport emission when the window
    # completed. None when no passport had been emitted
    # yet, or the caller runs no passport. Recorded
    # only; the observer decides nothing from either.
    passport_rho: Optional[float] = None
    passport_out_of_support: Optional[bool] = None
    tier1_score: Optional[float] = None
    tier1_llr: Optional[float] = None
    tier1_calibrated: bool = False
    tier1_model_sha256: Optional[str] = None
    tier1_unavailable_reason: Optional[str] = None
    tier1_dropped: bool = False
    # Where the calibrated LLR came from, when one is
    # present: "scorer" (the scorer supplied it) or
    # "shadow" (the observer applied its fitted
    # calibrator); "none" when uncalibrated (ADR-025).
    tier1_calibration_source: str = TIER1_CALIBRATION_NONE
    # Set only when applying the observer's calibrator
    # failed: the score is then kept uncalibrated, never
    # lost and never given an invented LLR (ADR-025).
    tier1_calibration_error: Optional[str] = None
    # Wall-clock stamps for time-to-warning measurement
    # (ADR-019). Set from time.monotonic, never from audio
    # time. The Tier 1 stamp stays None on any record that
    # was never scored, so no latency is computed from it.
    decision_monotonic_sec: Optional[float] = None
    tier1_monotonic_sec: Optional[float] = None
    # BOCPD change-point evidence (ADR-024). The latched
    # posterior when a caller supplied one, and the source
    # that decided the change-point reason ("bocpd",
    # "cusum", or "none"). Absent on the pipeline path,
    # which still feeds the CUSUM alarm.
    changepoint_posterior: Optional[float] = None
    changepoint_source: str = "none"


# A scorer scores one window and returns a Tier1Result.
# Phase8Tier1Scorer matches this shape.
Tier1ScorerFn = Callable[[np.ndarray, int], Tier1Result]
ScorerFactory = Callable[[], object]


class ShadowObserver:
    """Shadow cascade + factorial state for one call.

    One instance serves one pipeline, which serves one
    call at a time (``reset`` starts a new call). Feed
    frames through :meth:`observe_frame` and transcript
    turns through :meth:`observe_turn`, in call order.
    Read completed windows from :attr:`windows` and
    factorial states from :attr:`factorial_states`.
    """

    def __init__(
        self,
        config: Optional[ShadowConfig] = None,
        *,
        scorer_factory: Optional[ScorerFactory] = None,
        tier1_scorer: Optional[object] = None,
        tier1_calibrator: Optional[object] = None,
    ):
        self.config = config or ShadowConfig()
        cascade_config = CascadeConfig(
            window_sec=self.config.window_sec,
            sample_rate=self.config.sample_rate,
            tau0=self.config.tau0,
            seed=self.config.seed,
        )
        self._builder = WindowBuilder(cascade_config)
        self._trigger = CascadeTrigger(cascade_config)
        self._factorial = FactorialDiscourseModel()
        self._scorer_factory = scorer_factory
        self._scorer = tier1_scorer
        self._scorer_tried = tier1_scorer is not None
        # Fitted per-cell calibrator adopted by the operator
        # (ADR-025): any object with llr(cell, score). Applied
        # only to scores that arrive uncalibrated, on the
        # worker thread; never over a scorer-calibrated LLR.
        # None means no fitted calibration is adopted, and
        # records stay uncalibrated exactly as in ADR-018.
        self._tier1_calibrator = tier1_calibrator
        self._tier1_unavailable_reason: Optional[str] = None
        self._llr_sum = 0.0
        self._llr_samples = 0
        self._changepoint_latched = False
        self._changepoint_posterior_latched: Optional[float] = None
        self._requested_action_latched = False
        self._last_factorial: Optional[FactorialState] = None
        self._last_sdtg_stage: Optional[str] = None
        self._last_cscf: Optional[FusedRisk] = None
        self._windows: List[ShadowWindowRecord] = []
        self._factorial_states: List[FactorialState] = []
        self._lock = threading.Lock()
        self._generation = 0
        self.dropped_windows = 0
        self._queue: "queue.Queue[Optional[Tuple[int, object, ShadowWindowRecord]]]" = queue.Queue(
            maxsize=self.config.queue_size
        )
        self._worker: Optional[threading.Thread] = None
        self._closed = False

    def set_tier1_scorer(self, scorer: object) -> None:
        """Install a Tier 1 scorer directly (tests and offline runs).

        Clears a latched outage: an operator who replaces a
        missing scorer expects scoring to resume. The scorer
        must expose ``score_window(samples, sample_rate)``
        returning a ``Tier1Result``.
        """
        self._scorer = scorer
        self._scorer_tried = True
        self._tier1_unavailable_reason = None

    def set_tier1_calibrator(self, calibrator: object) -> None:
        """Install a fitted Tier 1 calibrator (ADR-025).

        The calibrator must expose ``llr(cell, score)``.
        It is applied only to scores that arrive
        uncalibrated; a scorer-calibrated result is kept
        as scored. Installing one does not re-score
        windows already recorded.
        """
        self._tier1_calibrator = calibrator

    # -- feeding ------------------------------------------------------

    def observe_turn(
        self,
        text: str,
        timestamp_sec: float,
        speaker: str = "far",
        sdtg_stage: Optional[str] = None,
    ) -> FactorialState:
        """Feed one transcript turn; return the factorial state after it."""
        state = self._factorial.update(text, float(timestamp_sec), map_speaker(speaker))
        self._last_factorial = state
        self._factorial_states.append(state)
        if sdtg_stage is not None:
            self._last_sdtg_stage = str(sdtg_stage)
        if requested_action_active(state, self.config.requested_action_threshold):
            self._requested_action_latched = True
        return state

    def observe_frame(
        self,
        hop_samples: np.ndarray,
        is_speech: bool,
        t_sec: float,
        tier0_llr: float,
        changepoint_alarm: bool,
        cscf_risk: Optional[FusedRisk] = None,
        changepoint_posterior: Optional[float] = None,
        cell: Optional[str] = None,
        passport_rho: Optional[float] = None,
        passport_out_of_support: Optional[bool] = None,
    ) -> Optional[ShadowWindowRecord]:
        """Feed one hop of audio; return a record when a window completes.

        ``hop_samples`` is the newest hop of one pipeline
        frame (ADR-018: frames overlap, so only the newest
        hop advances the window). ``tier0_llr`` is the
        frame's Tier 0 LLR, from ``prob_to_llr`` on the
        STRF synthetic probability; it is accumulated over
        the speech hops of the window, weighted by sample
        count, and the window LLR is the mean. Non-speech
        hops contribute nothing to the window or the LLR.
        ``changepoint_posterior`` is the BOCPD change
        probability h_t (ADR-024) when a caller has one;
        the largest value in the window is latched, and
        supplying it together with a CUSUM alarm is
        refused by the trigger. The pipeline passes no
        posterior, so its CUSUM path is unchanged.
        ``cell`` is the window's channel cell (ADR-025):
        when None, the configured default cell is used.
        The cell is recorded on the window and used by a
        fitted calibrator; it is a configured label, or
        an estimate the caller (ADR-026, the pipeline)
        supplies. ``passport_rho`` and
        ``passport_out_of_support`` are the Channel
        Passport evidence for the window when the caller
        runs a passport (ADR-026); both are recorded
        only, and a rho outside [0, 1] is refused.
        """
        window_cell = (
            _validate_cell(cell) if cell is not None else self.config.default_cell
        )
        if passport_rho is not None:
            rho = float(passport_rho)
            if not math.isfinite(rho) or not 0.0 <= rho <= 1.0:
                raise ValueError("passport_rho must be in [0, 1]")
            passport_rho = rho
        if passport_out_of_support is not None:
            passport_out_of_support = bool(passport_out_of_support)
        if cscf_risk is not None:
            self._last_cscf = cscf_risk
        if changepoint_alarm:
            self._changepoint_latched = True
        if changepoint_posterior is not None:
            posterior = float(changepoint_posterior)
            if not (0.0 <= posterior <= 1.0):
                raise ValueError("changepoint_posterior must be in [0, 1]")
            current = self._changepoint_posterior_latched
            self._changepoint_posterior_latched = (
                posterior if current is None else max(current, posterior)
            )
        arr = np.asarray(hop_samples, dtype=np.float32)
        if bool(is_speech) and arr.size:
            self._llr_sum += float(tier0_llr) * int(arr.size)
            self._llr_samples += int(arr.size)
        window = self._builder.add(arr, bool(is_speech), float(t_sec))
        if window is None:
            return None
        mean_llr = self._llr_sum / self._llr_samples if self._llr_samples else 0.0
        decision = self._trigger.decide(
            mean_llr,
            changepoint=self._changepoint_latched,
            requested_action=self._requested_action_latched,
            changepoint_posterior=self._changepoint_posterior_latched,
        )
        factorial = self._last_factorial
        cscf = self._last_cscf
        record = ShadowWindowRecord(
            window_index=window.window_index,
            start_sec=float(window.start_sec),
            end_sec=float(window.end_sec),
            decision=decision,
            tier0_llr=float(mean_llr),
            changepoint_latched=self._changepoint_latched,
            requested_action_latched=self._requested_action_latched,
            factorial_action=factorial.action if factorial is not None else None,
            factorial_hazard=factorial.hazard if factorial is not None else None,
            sdtg_stage=self._last_sdtg_stage,
            cscf_risk_score=float(cscf.risk_score) if cscf is not None else None,
            cscf_tier=str(cscf.tier) if cscf is not None else None,
            cell=window_cell,
            passport_rho=passport_rho,
            passport_out_of_support=passport_out_of_support,
            decision_monotonic_sec=time.monotonic(),
            changepoint_posterior=decision.changepoint_posterior,
            changepoint_source=decision.changepoint_source,
        )
        self._llr_sum = 0.0
        self._llr_samples = 0
        self._changepoint_latched = False
        self._changepoint_posterior_latched = None
        self._requested_action_latched = False
        with self._lock:
            self._windows.append(record)
        if decision.triggered:
            self._submit(window, record)
        else:
            record.tier1_unavailable_reason = "not triggered"
        return record

    # -- background Tier 1 --------------------------------------------

    def _submit(self, window: object, record: ShadowWindowRecord) -> None:
        if self._closed:
            record.tier1_unavailable_reason = REASON_SHADOW_CLOSED
            record.tier1_dropped = True
            self.dropped_windows += 1
            return
        if self._scorer is None and self._scorer_factory is None:
            record.tier1_unavailable_reason = REASON_NO_SCORER
            return
        if self._tier1_unavailable_reason is not None:
            record.tier1_unavailable_reason = self._tier1_unavailable_reason
            return
        if self._worker is None:
            self._worker = threading.Thread(
                target=self._worker_loop, name="shieldcall-shadow-tier1", daemon=True
            )
            self._worker.start()
        item: Tuple[int, object, ShadowWindowRecord] = (self._generation, window, record)
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            # Drop the oldest unstarted window, not the new one,
            # and count it. The dropped record keeps its
            # decision; only its Tier 1 fields say it was
            # never scored, and why.
            try:
                _gen, _win, old = self._queue.get_nowait()
                with self._lock:
                    old.tier1_unavailable_reason = REASON_QUEUE_FULL
                    old.tier1_dropped = True
                self.dropped_windows += 1
                self._queue.task_done()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(item)
            except queue.Full:  # pragma: no cover - single-threaded race only
                record.tier1_unavailable_reason = REASON_QUEUE_FULL
                record.tier1_dropped = True
                self.dropped_windows += 1

    def _get_scorer(self) -> Optional[object]:
        if self._scorer is not None:
            return self._scorer
        if self._scorer_tried:
            return None
        self._scorer_tried = True
        factory = self._scorer_factory
        if factory is None:
            return None
        try:
            self._scorer = factory()
        except Tier1UnavailableError as exc:
            self._tier1_unavailable_reason = REASON_TIER1_UNAVAILABLE
            self._scorer = None
            return None
        except Exception:
            self._tier1_unavailable_reason = REASON_TIER1_ERROR
            self._scorer = None
            return None
        return self._scorer

    def _worker_loop(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                generation, window, record = item
                if generation != self._generation:
                    # Stale call: the record belongs to a
                    # discarded call's list. Never fill it.
                    continue
                self._score_window(window, record, generation)
            finally:
                self._queue.task_done()

    def _score_window(
        self, window: object, record: ShadowWindowRecord, generation: int
    ) -> None:
        if self._tier1_unavailable_reason is not None:
            with self._lock:
                record.tier1_unavailable_reason = self._tier1_unavailable_reason
            return
        scorer = self._get_scorer()
        if scorer is None:
            with self._lock:
                record.tier1_unavailable_reason = (
                    self._tier1_unavailable_reason or REASON_NO_SCORER
                )
            return
        try:
            result = scorer.score_window(window.samples, self.config.sample_rate)  # type: ignore[attr-defined]
        except Tier1UnavailableError:
            self._tier1_unavailable_reason = REASON_TIER1_UNAVAILABLE
            with self._lock:
                record.tier1_unavailable_reason = REASON_TIER1_UNAVAILABLE
            return
        except Exception:
            with self._lock:
                record.tier1_unavailable_reason = REASON_TIER1_ERROR
            return
        if generation != self._generation:
            # The call ended while Tier 1 was scoring. The
            # result belongs to the discarded call: drop it
            # rather than filling a record no one reads.
            return
        # Calibration is applied exactly once (ADR-025). A
        # scorer-calibrated result is kept as scored: the
        # observer's fitted maps are never applied over a
        # fitted LLR. Otherwise the observer's calibrator,
        # when one is adopted, maps the raw score in the
        # record's cell. A calibrator failure keeps the
        # score uncalibrated and records the error; it
        # never loses the score or invents an LLR.
        llr = result.llr
        calibrated = bool(result.calibrated)
        source = TIER1_CALIBRATION_SCORER if calibrated else TIER1_CALIBRATION_NONE
        calibration_error: Optional[str] = None
        calibrator = self._tier1_calibrator
        if not calibrated and calibrator is not None:
            try:
                candidate = float(calibrator.llr(record.cell, float(result.score)))  # type: ignore[attr-defined]
            except Exception as exc:
                calibration_error = f"tier1 calibration failed: {exc}"
            else:
                if math.isfinite(candidate):
                    llr = candidate
                    calibrated = True
                    source = TIER1_CALIBRATION_SHADOW
                else:
                    calibration_error = (
                        "tier1 calibration returned a non-finite LLR"
                    )
        with self._lock:
            record.tier1_score = float(result.score)
            record.tier1_llr = None if llr is None else float(llr)
            record.tier1_calibrated = calibrated
            record.tier1_calibration_source = source
            record.tier1_calibration_error = calibration_error
            record.tier1_model_sha256 = result.model_sha256
            record.tier1_monotonic_sec = time.monotonic()

    # -- reading and lifecycle ----------------------------------------

    @property
    def windows(self) -> List[ShadowWindowRecord]:
        with self._lock:
            return list(self._windows)

    @property
    def factorial_states(self) -> List[FactorialState]:
        return list(self._factorial_states)

    @property
    def last_factorial(self) -> Optional[FactorialState]:
        return self._last_factorial

    def drain_shadow(self, timeout_sec: float = 5.0) -> bool:
        """Wait until every queued window has been scored or dropped.

        Returns True when the queue is empty, False on
        timeout. Callers that need complete shadow records
        (tests, offline runs) use this instead of sleeping.
        """
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        while self._queue.unfinished_tasks > 0:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.005)
        return True

    def reset(self) -> None:
        """Start a new call: fresh windows, trigger, and factorial state.

        Queued windows from the previous call are dropped by
        generation, never scored into the new call's records.
        A latched Tier 1 outage and a constructed scorer are
        kept: a missing backbone stays missing across calls,
        and reloading it per call would repeat a doomed load.
        The worker thread is kept alive.
        """
        self._generation += 1
        self._builder.reset()
        self._trigger.reset()
        self._factorial.reset()
        self._llr_sum = 0.0
        self._llr_samples = 0
        self._changepoint_latched = False
        self._changepoint_posterior_latched = None
        self._requested_action_latched = False
        self._last_factorial = None
        self._last_sdtg_stage = None
        self._last_cscf = None
        with self._lock:
            self._windows = []
        self._factorial_states = []
        self.dropped_windows = 0

    def close(self) -> None:
        """Stop the background worker. Idempotent."""
        if self._closed:
            return
        self._closed = True
        if self._worker is not None:
            self._queue.put(None)
            self._worker.join(timeout=5.0)
            self._worker = None


def scorer_factory_for_model(model_path: str) -> ScorerFactory:
    """Build a lazy Phase 8 Tier 1 scorer factory for a model file.

    The factory is called at most once, by the background
    worker, on the first triggered window. Construction
    reads the model file and raises
    ``Tier1UnavailableError`` when it is missing or
    unreadable, which the observer latches as an outage.
    The backbone loads from the local cache only, exactly
    as ADR-016 specifies; scoring never downloads.
    """

    def factory() -> Phase8Tier1Scorer:
        return Phase8Tier1Scorer(str(model_path))

    return factory


__all__ = [
    "DEFAULT_CELL",
    "DEFAULT_QUEUE_SIZE",
    "REASON_NO_SCORER",
    "REASON_QUEUE_FULL",
    "REASON_SHADOW_CLOSED",
    "REASON_TIER1_ERROR",
    "REASON_TIER1_UNAVAILABLE",
    "TIER1_CALIBRATION_NONE",
    "TIER1_CALIBRATION_SCORER",
    "TIER1_CALIBRATION_SHADOW",
    "ShadowConfig",
    "ShadowObserver",
    "ShadowWindowRecord",
    "map_speaker",
    "prob_to_llr",
    "scorer_factory_for_model",
]
