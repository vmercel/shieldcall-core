"""
ShieldCall streaming pipeline  -  single entrypoint for dual-stream detection.

Wires preprocessor  ->  acoustic + linguistic  ->  CSCF fusion  ->  adaptation hooks
into one low-latency call loop suitable for embedding in a local service
or mobile FFI later.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Iterator, List, Optional, Tuple

import numpy as np

from .audio.preprocessor import TelephonyPreprocessor, Frame
from .audio.channel import ChannelConfig
from .acoustic.scorer import AcousticDeepfakeScorer, AcousticScore
from .acoustic.cascade import prob_to_llr
from .acoustic.passport import ChannelPassport, PassportVector
from .linguistic.factorial import FactorialState

if TYPE_CHECKING:
    # Imported lazily in __init__: importing the runtime package
    # at module level would cycle (runtime imports the pipeline).
    from .runtime.shadow import ShadowObserver, ShadowWindowRecord
from .linguistic.scorer import LinguisticFraudScorer, LinguisticScore
from .linguistic.asr_bridge import ASRBridge, PassthroughASR, TranscriptFragment
from .fusion.engine import FusionEngine, FusedRisk
from .fusion.coupling import StageAlignedCoupling
from .acoustic.changepoint import StreamingCUSUM
from .adaptation.hooks import AdaptationBuffer, AdaptationExample
from .adaptation.coverage import CoverageDebtTracker


@dataclass
class PipelineConfig:
    target_sr: int = 8000
    frame_ms: float = 25.0
    hop_ms: float = 10.0
    acoustic_weight: float = 0.40
    linguistic_weight: float = 0.60
    suspicious_threshold: float = 0.35
    high_risk_threshold: float = 0.62
    use_conformal: bool = True
    channel: Optional[ChannelConfig] = None
    fuse_every_n_frames: int = 5
    # Shadow wiring (ADR-018): the cascade and the factorial
    # discourse model run beside CSCF and are recorded, never
    # fused. False restores the pre-ADR-018 pipeline exactly.
    shadow_enabled: bool = True
    # Neutral LLR point, not a fitted operating point (ADR-016).
    # Set from benign shadow traffic before any live use.
    shadow_tau0: float = 0.0
    # Audit seed: None seeds from OS entropy, the only correct
    # choice for production. Fixed seeds are for tests only.
    shadow_audit_seed: Optional[int] = None
    # Phase 8 model file for Tier 1. None means no scorer is
    # configured: triggered windows are recorded with the
    # reason, and no score is invented.
    shadow_tier1_model_path: Optional[str] = None
    shadow_requested_action_threshold: float = 0.5
    # Fitted per-cell Tier 1 calibration adopted in shadow
    # (ADR-025): path to the JSON maps file written by the
    # ADR-023 script. None means no fitted calibration is
    # adopted and shadow records stay uncalibrated, as
    # before. A path that cannot be read or whose maps
    # are refused fails construction, so the pipeline
    # never runs uncalibrated under a calibration request.
    shadow_tier1_calibration_path: Optional[str] = None
    # Channel cell every shadow window is labelled with
    # (ADR-025). A configured label for a trunk or test
    # rig whose channel is known; a value other than
    # "unknown" wins over the Channel Passport estimate
    # (ADR-026). "unknown" maps to the pooled map, and
    # lets an estimated cell label the window instead.
    shadow_cell: str = "unknown"
    # Channel Passport (ADR-026): one passport runs beside
    # CSCF on the raw input, estimating the channel cell
    # per call. False restores the ADR-025 pipeline
    # exactly: no passport runs and shadow windows carry
    # the configured cell only.
    passport_enabled: bool = True
    # Declared codec and rate the passport starts each
    # call with (ADR-026). None means undeclared: the
    # passport never invents one. Runtime envelope notes
    # via note_channel_envelope override these for one
    # call and revert to them on reset.
    passport_declared_codec: Optional[str] = None
    passport_declared_rate: Optional[int] = None
    # Tier 0 cascade (experimental, ROADMAP D.1). False scores
    # every frame exactly as before. True screens speech by
    # fully scoring one frame in every cascade_probe_every
    # and holding that score between probes, skips feature
    # extraction on non-speech frames, and wakes to full-rate
    # scoring for cascade_hold_sec after the mean of the
    # scored probabilities over the last
    # cascade_wake_window_sec reaches cascade_wake_prob
    # (one high frame is not enough), after a CUSUM alarm,
    # while the
    # language stream is at a requested-action stage
    # (HARVEST, PAYMENT), and for the first
    # cascade_warmup_sec of the call.
    acoustic_cascade: bool = False
    cascade_probe_every: int = 4
    cascade_wake_prob: float = 0.45
    cascade_hold_sec: float = 2.0
    cascade_warmup_sec: float = 1.0
    cascade_wake_window_sec: float = 0.5
    cascade_wake_min_scores: int = 3
    # Wake on a CUSUM alarm. The CUSUM reference is not fitted to
    # benign traffic yet (ADR-016), so on real speech it alarms
    # about once a second; False leaves wakes to the score and
    # the language stage until it is.
    cascade_wake_on_cusum: bool = True
    # False keeps feature extraction on non-speech frames, so the
    # scorer's history (and its prototype embedding) matches the
    # always-on path; True skips it (cheaper, changes the history).
    cascade_skip_silence: bool = True
    cascade_wake_stages: Tuple[str, ...] = ("HARVEST", "PAYMENT")


@dataclass
class PipelineEvent:
    frame: Optional[Frame]
    acoustic: Optional[AcousticScore]
    linguistic: Optional[LinguisticScore]
    risk: Optional[FusedRisk]
    transcripts: List[TranscriptFragment] = field(default_factory=list)
    # Shadow-only (ADR-018): factorial state after this event's
    # turns, and the cascade window record when a window
    # completed on this frame. Neither affects the risk.
    factorial: Optional[FactorialState] = None
    shadow_window: Optional[ShadowWindowRecord] = None
    # Channel Passport (ADR-026): the latest vector
    # emitted up to this frame, or None when no 500 ms
    # window has completed yet. Recorded only; it never
    # affects the risk on this event.
    passport: Optional[PassportVector] = None


class ShieldCallPipeline:
    """End-to-end streaming dual-stream detection engine."""

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        asr: Optional[ASRBridge] = None,
    ):
        self.config = config or PipelineConfig()
        self.preprocessor = TelephonyPreprocessor(
            target_sr=self.config.target_sr,
            frame_ms=self.config.frame_ms,
            hop_ms=self.config.hop_ms,
            channel_config=self.config.channel,
        )
        self.acoustic = AcousticDeepfakeScorer()
        self.linguistic = LinguisticFraudScorer()
        self.fusion = FusionEngine(
            acoustic_weight=self.config.acoustic_weight,
            linguistic_weight=self.config.linguistic_weight,
            suspicious_threshold=self.config.suspicious_threshold,
            high_risk_threshold=self.config.high_risk_threshold,
            use_conformal=self.config.use_conformal,
        )
        self.asr: ASRBridge = asr or PassthroughASR()
        self.adaptation_buffer = AdaptationBuffer()
        self.coverage = CoverageDebtTracker()
        self.cusum = StreamingCUSUM()
        self.sapc = StageAlignedCoupling()
        self._last_risk: Optional[FusedRisk] = None
        self._reset_cascade()
        # Channel Passport (ADR-026): one passport per
        # call, fed from the raw input in push_audio.
        # Created by _reset_passport so reset() rebuilds
        # exactly the same starting state.
        self._passport: Optional[ChannelPassport] = None
        self._passport_pending: List[PassportVector] = []
        self._passport_history: List[PassportVector] = []
        self._last_passport: Optional[PassportVector] = None
        self._passport_sr: Optional[int] = None
        # Envelope notes for the next call (ADR-026): a note
        # made before any audio is fed survives the reset
        # that starts the call; once audio has been fed,
        # the next reset clears them. See _reset_passport.
        self._passport_pending_envelope: Optional[Tuple[Optional[str], Optional[int]]] = None
        self._passport_pending_packets: Optional[Tuple[int, int, int]] = None
        self._passport_fed = False
        self._reset_passport()
        self.shadow: Optional[ShadowObserver] = None
        if self.config.shadow_enabled:
            # Lazy import: the runtime package imports this
            # module, so a top-level import would cycle.
            from .runtime.shadow import (
                ShadowConfig,
                ShadowObserver,
                scorer_factory_for_model,
            )
            from .eval.tier1_calibration import load_tier1_calibrator

            factory = None
            if self.config.shadow_tier1_model_path is not None:
                factory = scorer_factory_for_model(
                    self.config.shadow_tier1_model_path
                )
            calibrator = None
            if self.config.shadow_tier1_calibration_path is not None:
                # Fail-closed: a missing or refused maps file
                # raises here, before any call is scored.
                calibrator = load_tier1_calibrator(
                    self.config.shadow_tier1_calibration_path
                )
            self.shadow = ShadowObserver(
                ShadowConfig(
                    window_sec=2.0,
                    sample_rate=self.config.target_sr,
                    tau0=self.config.shadow_tau0,
                    seed=self.config.shadow_audit_seed,
                    requested_action_threshold=self.config.shadow_requested_action_threshold,
                    default_cell=self.config.shadow_cell,
                ),
                scorer_factory=factory,
                tier1_calibrator=calibrator,
            )

    @property
    def shadow_windows(self) -> List[ShadowWindowRecord]:
        """Completed cascade windows, in order (empty when shadow is off)."""
        return self.shadow.windows if self.shadow is not None else []

    @property
    def last_factorial(self) -> Optional[FactorialState]:
        """Latest factorial state, or None when shadow is off / no turn yet."""
        return self.shadow.last_factorial if self.shadow is not None else None

    @property
    def last_passport(self) -> Optional[PassportVector]:
        """Latest Channel Passport vector, or None when none emitted yet."""
        return self._last_passport

    @property
    def passport_history(self) -> List[PassportVector]:
        """Passport vectors emitted this call, in order (a copy)."""
        return list(self._passport_history)

    def _reset_passport(self) -> None:
        """Start a fresh passport for a new call (ADR-026).

        The buffer, history, and latest vector are
        discarded. Envelope notes revert to the
        configured values once audio has been fed for
        the previous call, so no channel state crosses
        calls; a note made before any audio is fed is
        a note for the next call, so it survives the
        reset that starts that call (which is what
        ``stream`` does) and is carried into the fresh
        passport.
        """
        if self._passport_fed:
            self._passport_pending_envelope = None
            self._passport_pending_packets = None
        pending_envelope = self._passport_pending_envelope
        if pending_envelope is not None:
            declared_codec, declared_rate = pending_envelope
        else:
            declared_codec = self.config.passport_declared_codec
            declared_rate = self.config.passport_declared_rate
        if self.config.passport_enabled:
            self._passport = ChannelPassport(
                declared_codec=declared_codec,
                declared_rate=declared_rate,
            )
            if self._passport_pending_packets is not None:
                total, lost, concealed = self._passport_pending_packets
                self._passport.note_packets(total, lost, concealed)
        else:
            self._passport = None
        self._passport_pending = []
        self._passport_history = []
        self._last_passport = None
        self._passport_sr = None
        self._passport_fed = False

    def _feed_passport(self, samples: np.ndarray, sample_rate: int) -> None:
        """Feed raw input audio to the Channel Passport (ADR-026).

        The tap is before the preprocessor: bandlimiting
        and normalisation would erase the channel evidence
        the passport measures. Audio is fed in hop-sized
        slices at the input rate, so a large chunk emits
        every complete 500 ms window in order. A
        sample-rate change rebuilds the buffered passport
        under the new rate rather than mixing rates in
        one window; emissions already made are kept.
        """
        if self._passport is None:
            return
        arr = np.asarray(samples)
        if arr.size == 0:
            return
        # The first audio fed for a call consumes any
        # pending envelope notes: the next reset reverts
        # them to the configured values.
        self._passport_fed = True
        self._passport_pending_envelope = None
        self._passport_pending_packets = None
        if arr.ndim > 1:
            # Mirror the preprocessor: one mono stream.
            arr = arr.mean(axis=-1)
        sr = int(sample_rate)
        if self._passport_sr is not None and sr != self._passport_sr:
            self._passport = ChannelPassport(
                declared_codec=self._passport.declared_codec,
                declared_rate=self._passport.declared_rate,
            )
        self._passport_sr = sr
        hop_len = max(1, int(round(sr * self.config.hop_ms / 1000.0)))
        for start in range(0, len(arr), hop_len):
            chunk = np.array(arr[start : start + hop_len], dtype=np.float64, copy=True)
            emitted = self._passport.update(chunk, sr)
            if emitted is not None:
                self._passport_pending.append(emitted)

    def note_channel_envelope(
        self,
        declared_codec: Optional[str] = None,
        declared_rate: Optional[int] = None,
    ) -> None:
        """Record the wire codec/rate for this call (ADR-026).

        Forwards to the passport's note_envelope; the
        declared codec is what the cell rules use when
        present, and is never invented. No-op when the
        passport is disabled. A note made before any
        audio is fed is kept for the next call across
        the reset that starts it; once audio has been
        fed, the next reset reverts to the configured
        values.
        """
        if self._passport is not None:
            self._passport.note_envelope(declared_codec, declared_rate)
            self._passport_pending_envelope = (
                self._passport.declared_codec,
                self._passport.declared_rate,
            )

    def note_channel_packets(
        self, total: int, lost: int = 0, concealed: int = 0
    ) -> None:
        """Record envelope packet counts for this call (ADR-026).

        Forwards to the passport's note_packets; the
        counts apply to the next passport window, then
        reset inside the passport. No-op when the
        passport is disabled. Like the envelope note,
        counts noted before any audio is fed are kept
        for the next call across its starting reset.
        """
        if self._passport is not None:
            self._passport.note_packets(total, lost, concealed)
            if self._passport_pending_packets is None:
                self._passport_pending_packets = (total, lost, concealed)
            else:
                prev_total, prev_lost, prev_concealed = (
                    self._passport_pending_packets
                )
                self._passport_pending_packets = (
                    prev_total + total,
                    prev_lost + lost,
                    prev_concealed + concealed,
                )

    def drain_shadow(self, timeout_sec: float = 5.0) -> bool:
        """Wait for queued Tier 1 windows to finish; True when drained."""
        return self.shadow.drain_shadow(timeout_sec) if self.shadow is not None else True

    def close(self) -> None:
        """Stop the shadow worker thread, if one was started. Idempotent."""
        if self.shadow is not None:
            self.shadow.close()

    def reset(self) -> None:
        self.preprocessor.reset()
        self.acoustic.reset()
        self.linguistic.reset()
        self.fusion.reset()
        self.asr.reset()
        self.coverage.reset()
        self.cusum.reset()
        self.sapc.reset()
        self._last_risk = None
        self._reset_passport()
        self._reset_cascade()
        if self.shadow is not None:
            self.shadow.reset()

    # -- Tier 0 cascade (experimental) ------------------------------------

    def _reset_cascade(self) -> None:
        self._casc_last: Optional[AcousticScore] = None
        self._casc_awake_until = -1.0
        self._casc_speech_frames = 0
        self._casc_stage = "BENIGN"
        self._casc_recent: List[Tuple[float, float]] = []
        self._casc_stats = {
            "frames": 0,
            "speech_frames": 0,
            "scored_frames": 0,
            "held_frames": 0,
            "wakes": 0,
            "awake_frames": 0,
        }

    def cascade_stats(self) -> dict:
        """Counters for the Tier 0 cascade: how many frames were fully
        scored, held between probes, or skipped as non-speech."""
        return dict(self._casc_stats)

    def _wake(self, t: float) -> None:
        if t >= self._casc_awake_until:
            self._casc_stats["wakes"] += 1
        self._casc_awake_until = max(self._casc_awake_until, t + self.config.cascade_hold_sec)

    def _cascade_score(self, frame: Frame) -> Tuple[AcousticScore, bool]:
        """One frame through the screener. Returns the score and
        whether it was fully computed (only computed scores update
        CUSUM and coverage; held scores feed fusion as the last
        evidence, as a sticky speech score already does)."""
        cfg = self.config
        stats = self._casc_stats
        stats["frames"] += 1
        t = float(frame.timestamp_sec)
        if not frame.is_speech and not cfg.cascade_skip_silence:
            return self.acoustic.score_frame(frame), True
        if not frame.is_speech:
            # Non-speech never reaches feature extraction. The
            # always-on scorer returns probability 0 here too.
            return (
                AcousticScore(
                    timestamp_sec=t,
                    frame_index=frame.frame_index,
                    synthetic_prob=0.0,
                    confidence=0.0,
                    is_speech=False,
                    features=np.zeros(0, dtype=np.float32),
                ),
                True,
            )
        stats["speech_frames"] += 1
        self._casc_speech_frames += 1
        awake = (
            t < cfg.cascade_warmup_sec
            or t < self._casc_awake_until
            or self._casc_stage in cfg.cascade_wake_stages
        )
        probe = self._casc_speech_frames % max(1, cfg.cascade_probe_every) == 0
        if awake:
            stats["awake_frames"] += 1
        if awake or probe or self._casc_last is None:
            ac = self.acoustic.score_frame(frame)
            stats["scored_frames"] += 1
            recent = self._casc_recent
            recent.append((t, float(ac.synthetic_prob)))
            horizon = t - cfg.cascade_wake_window_sec
            while recent and recent[0][0] < horizon:
                recent.pop(0)
            if len(recent) >= cfg.cascade_wake_min_scores and (
                sum(p for _, p in recent) / len(recent) >= cfg.cascade_wake_prob
            ):
                self._wake(t)
            self._casc_last = ac
            return ac, True
        stats["held_frames"] += 1
        held = replace(self._casc_last, timestamp_sec=t, frame_index=frame.frame_index)
        return held, False

    def push_audio(self, samples: np.ndarray, sample_rate: int) -> List[PipelineEvent]:
        events: List[PipelineEvent] = []
        # Raw tap for the Channel Passport (ADR-026): before
        # the preprocessor resamples, bandlimits, and
        # normalises the audio away from the channel.
        self._feed_passport(samples, sample_rate)
        frames = self.preprocessor.push(samples, sample_rate)
        for frame in frames:
            events.append(self._process_frame(frame))
        return events

    def push_transcript(self, text: str, timestamp_sec: float) -> LinguisticScore:
        frag = self.asr.push_text(text, timestamp_sec)
        score = self.linguistic.update(frag.text, frag.timestamp_sec)
        self.fusion.update_linguistic(score)
        self._casc_stage = str(score.discourse_stage)
        if self.shadow is not None:
            # No speaker is supplied on this path; far-end is
            # the safe default (ADR-018).
            self.shadow.observe_turn(
                frag.text, frag.timestamp_sec, "far", score.discourse_stage
            )
        return score

    def _attach_handoff(self, risk: FusedRisk) -> FusedRisk:
        coup = self.sapc.evaluate()
        risk.handoff_statistic = coup.statistic
        risk.handoff_pvalue = coup.p_value
        risk.handoff_score = coup.score
        # Timing evidence is extra, not a replacement for CSCF.
        # Only raise risk when the permutation test is in the tail.
        if coup.p_value < 0.15 and coup.statistic >= 0.35:
            risk.risk_score = max(risk.risk_score, coup.score)
            if risk.risk_score >= self.config.high_risk_threshold:
                risk.tier = "HIGH_RISK"
            elif risk.risk_score >= self.config.suspicious_threshold and risk.tier == "SAFE":
                risk.tier = "SUSPICIOUS"
        return risk

    def _process_frame(self, frame: Frame) -> PipelineEvent:
        if self.config.acoustic_cascade:
            ac, computed = self._cascade_score(frame)
        else:
            ac, computed = self.acoustic.score_frame(frame), True
        self.fusion.update_acoustic(ac)
        alarm = False
        if ac.is_speech and computed:
            cusum_alarm = self.cusum.update(ac.synthetic_prob, frame.timestamp_sec)
            if cusum_alarm is not None:
                alarm = True
                self.sapc.observe_alarm(cusum_alarm.timestamp_sec)
                if self.config.acoustic_cascade and self.config.cascade_wake_on_cusum:
                    self._wake(float(frame.timestamp_sec))

        if ac.embedding is not None and ac.is_speech and computed:
            gap = self.acoustic.memory.coverage_gap(ac.embedding)
            self.coverage.observe_gap(gap)

        transcripts = self.asr.push_audio(frame.samples, frame.sample_rate, frame.timestamp_sec)
        li_score: Optional[LinguisticScore] = None
        factorial: Optional[FactorialState] = None
        for frag in transcripts:
            li_score = self.linguistic.update(frag.text, frag.timestamp_sec)
            self.fusion.update_linguistic(li_score)
            self.sapc.observe_stage(li_score.discourse_stage, frag.timestamp_sec)
            self._casc_stage = str(li_score.discourse_stage)
            if self.shadow is not None:
                factorial = self.shadow.observe_turn(
                    frag.text, frag.timestamp_sec, frag.speaker, li_score.discourse_stage
                )

        risk: Optional[FusedRisk] = None
        if frame.frame_index % self.config.fuse_every_n_frames == 0:
            risk = self._attach_handoff(self.fusion.fuse(frame.timestamp_sec))
            self._last_risk = risk

        shadow_window: Optional[ShadowWindowRecord] = None
        passport: Optional[PassportVector] = None
        if self._passport_pending:
            # Every emission up to this frame, in order;
            # the latest is the one this frame carries and
            # the one a completing window is labelled from.
            for emitted in self._passport_pending:
                self._passport_history.append(emitted)
                self._last_passport = emitted
                passport = emitted
            self._passport_pending = []
        if self.shadow is not None:
            # Frames overlap (25 ms frame, 10 ms hop), so only
            # the newest hop advances the shadow window; the
            # whole frame would double-count audio (ADR-018).
            hop_len = max(1, self.preprocessor.hop_len)
            hop = frame.samples[-hop_len:] if len(frame.samples) > hop_len else frame.samples
            hop_t = frame.timestamp_sec + (len(frame.samples) - len(hop)) / frame.sample_rate
            # Channel Passport evidence (ADR-026): the
            # configured cell wins when it is known; the
            # estimate labels the window only when the
            # configured cell is "unknown". Rho and the
            # abstention flag are recorded either way.
            window_cell: Optional[str] = None
            passport_rho: Optional[float] = None
            passport_out_of_support: Optional[bool] = None
            if self._last_passport is not None:
                passport_rho = float(self._last_passport.rho)
                passport_out_of_support = self._last_passport.is_out_of_support()
                if self.config.shadow_cell == "unknown":
                    window_cell = self._last_passport.cell
            shadow_window = self.shadow.observe_frame(
                hop,
                ac.is_speech,
                hop_t,
                prob_to_llr(ac.synthetic_prob),
                alarm,
                risk,
                cell=window_cell,
                passport_rho=passport_rho,
                passport_out_of_support=passport_out_of_support,
            )

        return PipelineEvent(
            frame=frame,
            acoustic=ac,
            linguistic=li_score,
            risk=risk,
            transcripts=transcripts,
            factorial=factorial,
            shadow_window=shadow_window,
            passport=passport,
        )

    def stream(
        self, samples: np.ndarray, sample_rate: int, chunk_ms: float = 100.0
    ) -> Iterator[PipelineEvent]:
        self.reset()
        chunk_len = max(1, int(sample_rate * chunk_ms / 1000.0))
        for start in range(0, len(samples), chunk_len):
            chunk = samples[start : start + chunk_len]
            for ev in self.push_audio(chunk, sample_rate):
                yield ev

    def adapt(
        self,
        features: np.ndarray,
        is_synthetic: bool,
        source: str = "human_review",
        family: str = "unknown",
    ) -> None:
        gap_before = self.acoustic.memory.coverage_gap(features)
        self.acoustic.adapt(features, is_synthetic)
        gap_after = self.acoustic.memory.coverage_gap(features)
        self.adaptation_buffer.add(
            AdaptationExample(
                features=features,
                is_synthetic=is_synthetic,
                source=source,
                family=family,
            )
        )
        self.coverage.register_adaptation(family, is_synthetic, gap_before, gap_after)

    @property
    def last_risk(self) -> Optional[FusedRisk]:
        return self._last_risk
