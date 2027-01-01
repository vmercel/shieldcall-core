"""One call, one session. State never crosses call_id."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ..agent.agent import Decision, DefenseAgent
from ..agent.hypotheses import Action
from ..ingest.accounting import PacketAccounting
from ..ingest.frame import MediaFrame
from ..pipeline import PipelineConfig, PipelineEvent, ShieldCallPipeline
from .breaker import CircuitBreaker


@dataclass
class SessionEvent:
    pipeline: Optional[PipelineEvent]
    decision: Optional[Decision]
    shed: bool
    asr_bypassed: bool


@dataclass
class CallSession:
    call_id: str
    pipeline: ShieldCallPipeline
    agent: DefenseAgent
    breaker: CircuitBreaker
    shed: bool = False
    frames: int = 0
    decisions: int = 0
    last_action: Action = Action.MONITOR
    closed: bool = False
    last_text: str = ""
    n_turns: int = 0
    # Transcripts refused by the consent scope gate
    # (ADR-052): counted, never stored.
    language_blocked_turns: int = 0
    _trace: List[Decision] = field(default_factory=list)

    @property
    def consent_scope(self) -> Optional[str]:
        """The bound consent scope, or None when unbound."""
        return self.pipeline.consent_scope

    def bind_consent_scope(self, scope: Optional[str]) -> None:
        """Bind the adapter-validated consent scope (ADR-052).

        Forwarded to the pipeline, which only ever narrows.
        When the bind restricts language, any stored
        transcript text is cleared with the pipeline state.
        """
        self.pipeline.bind_consent_scope(scope)
        if not self.pipeline.language_authorized:
            self.last_text = ""

    def push_audio(self, samples: np.ndarray, sample_rate: int) -> List[SessionEvent]:
        if self.closed:
            raise RuntimeError(f"session {self.call_id} is closed")
        if self.shed:
            # Fail-open: do not spend CPU, do not interrupt the call.
            return [SessionEvent(None, None, shed=True, asr_bypassed=True)]
        asr_ok = self.breaker.allow()
        if not asr_ok:
            # Freeze linguistic input; acoustic still runs via pipeline,
            # but we skip injecting new text. Audio ASR is gated below.
            pass
        events: List[SessionEvent] = []
        for ev in self.pipeline.push_audio(samples, sample_rate):
            self.frames += 1
            decision = None
            asr_bypassed = (not asr_ok) or not self.pipeline.language_authorized
            if ev.risk is not None:
                perc = self.agent.perceive_risk(ev.risk)
                decision = self.agent.step(perc)
                self.last_action = decision.action
                self.decisions += 1
                self._trace.append(decision)
            events.append(SessionEvent(ev, decision, shed=False, asr_bypassed=asr_bypassed))
        return events

    def push_frames(
        self,
        frames: List[MediaFrame],
        packet_accounting: Optional[PacketAccounting] = None,
    ) -> List[SessionEvent]:
        """Push one ingest batch, noting its envelope and packet
        accounting first (ADR-027, ADR-028).

        The Channel Passport needs the declared codec and
        rate before the audio they describe, so the first
        frame in the batch carrying a known codec or rate
        is noted through ``note_channel_envelope`` (known
        parts only; an empty codec or a zero rate means
        unknown, never a guess). The packet accounting for
        the batch is noted through
        ``note_channel_packets`` before the audio too, so
        the counts land in the passport window the batch's
        audio completes; a batch with no frames but a
        non-empty accounting still notes it and returns no
        events, since a gap that produced no frame is
        still a loss the next window must see. The
        concatenated samples are then pushed at the first
        frame's sample rate. No track filtering is added:
        the caller supplies the scored leg, as with
        ``push_audio``. The ``discontinuous`` flags are not
        consumed here; loss comes only from the accounting
        the adapter derived from its own protocol, never
        from a flag. An empty batch with no accounting is
        a no-op. Closed and shed behaviour match
        ``push_audio`` exactly, and neither the envelope
        nor the accounting is noted for either.
        """
        if self.closed:
            raise RuntimeError(f"session {self.call_id} is closed")
        if self.shed:
            return [SessionEvent(None, None, shed=True, asr_bypassed=True)]
        if packet_accounting is not None and packet_accounting.total > 0:
            self.pipeline.note_channel_packets(
                packet_accounting.total,
                packet_accounting.lost,
                packet_accounting.concealed,
            )
        if not frames:
            return []
        for frame in frames:
            codec = frame.source_codec or ""
            rate = int(frame.source_rate) if frame.source_rate else 0
            if codec or rate:
                self.pipeline.note_channel_envelope(
                    declared_codec=codec or None,
                    declared_rate=rate or None,
                )
                break
        samples = np.concatenate([f.samples for f in frames])
        return self.push_audio(samples, int(frames[0].sample_rate) or 8000)

    def push_transcript(self, text: str, timestamp_sec: float) -> None:
        if self.closed or self.shed:
            return
        if not self.pipeline.language_authorized:
            # ADR-052: counted, not stored, not scored,
            # and the ASR breaker is not touched.
            self.language_blocked_turns += 1
            return
        if not self.breaker.allow():
            self.breaker.record_failure()
            return
        try:
            self.last_text = text
            self.n_turns += 1
            self.pipeline.push_transcript(text, timestamp_sec)
            self.breaker.record_success()
        except Exception:
            self.breaker.record_failure()
            raise

    def close(self) -> List[Decision]:
        self.closed = True
        return list(self._trace)
