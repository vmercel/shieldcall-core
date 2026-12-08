"""Speaker-embedding source feeding ephemeral voice continuity.

TDD v2.0 section 6.7, ADR-029. A compact speaker embedding
e_t, from the same early SSL layers as Tier 1, pooled over
1 s, is compared by ``VoiceContinuity`` (ADR-024) with a
call-local reference formed from the first 6 s of far-end
speech. This module is the source ADR-024 said did not
exist: it wraps the Phase 8 Tier 1 scorer's backbone, so
no second encoder is built and no new model is chosen.

The embedding is an ADR-029 parameter, not a TDD
quotation: for each selected transformer layer, the time
mean of the hidden states over the step, concatenated
across layers and L2 normalised. The standard-deviation
half of the hidden-state statistics is not used. Whether
this embedding discriminates one voice from another is
unmeasured: no kappa threshold, no splice-set AUC, and
no verdict is produced here. The source fails closed
when the backbone is absent, exactly as Tier 1 does, and
never substitutes STRF features or any other evidence.

Labels follow the repo convention where they apply.
Nothing here touches a live decision path: CSCF stays
the production fusion, the pipeline and shadow are
untouched, and the CUSUM alarm stays the change-point
source until splice evidence says otherwise.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np

from .bocpd import VoiceContinuity
from .cascade import (
    CascadeConfig,
    Phase8Tier1Scorer,
    Tier1UnavailableError,
    WindowBuilder,
)

# TDD section 6.7: embeddings pooled over 1 s, reference
# from the first 6 s of far-end speech (ADR-024 defaults).
DEFAULT_STEP_SEC = 1.0
DEFAULT_REFERENCE_STEPS = 6
# Sample rates the scorer accepts (ADR-016); the source
# adds no resampling of its own.
ACCEPTED_SAMPLE_RATES = (8000, 16000)
# Minimum audio a step needs, mirroring the scorer: a
# 1 s step is the operating point, this is only a guard.
MIN_STEP_SAMPLES_16K = 8000


class SslSpeakerEmbeddingSource:
    """Speaker embeddings from the Tier 1 SSL backbone (ADR-029).

    The source wraps a ``Phase8Tier1Scorer`` and reads its
    hidden-state statistics through the scorer's public
    ``hidden_statistics`` method, so the backbone, the
    layer truncation, the per-window normalisation, and
    the local-cache-only load policy are shared with Tier
    1 scoring, not duplicated. Any object with a
    ``hidden_statistics(samples, sample_rate)`` method
    returning the (1 + max layer) by (2 x hidden width)
    layout and a ``layers`` tuple may stand in for the
    scorer in tests and offline runs.

    Embeddings are fresh arrays, retained by no one here:
    session memory only, never stored, never compared
    across calls. That guarantee lives with the caller
    and with ``VoiceContinuity``; this class keeps no
    embedding after returning it.
    """

    def __init__(
        self,
        scorer: object,
        layers: Optional[Sequence[int]] = None,
    ):
        self._scorer = scorer
        scorer_layers = getattr(scorer, "layers", None)
        if layers is None:
            if scorer_layers is None:
                raise ValueError(
                    "layers must be supplied when the scorer carries no layers"
                )
            chosen = tuple(int(v) for v in scorer_layers)
        else:
            chosen = tuple(int(v) for v in layers)
        if not chosen:
            raise ValueError("layers must not be empty")
        if len(set(chosen)) != len(chosen):
            raise ValueError("layers must not repeat a layer")
        for layer in chosen:
            if layer < 1:
                raise ValueError("layers must be transformer layers (at least 1)")
            if scorer_layers is not None and layer not in tuple(
                int(v) for v in scorer_layers
            ):
                raise ValueError(
                    f"layer {layer} is not carried by the scorer"
                )
        self._layers = tuple(sorted(chosen))
        self._dimension: Optional[int] = None

    @property
    def layers(self) -> Tuple[int, ...]:
        return self._layers

    @property
    def dimension(self) -> Optional[int]:
        """Embedding dimension, once the first embedding has been made."""
        return self._dimension

    @property
    def backbone(self) -> str:
        return str(getattr(self._scorer, "backbone_id", "unknown"))

    @property
    def model_sha256(self) -> Optional[str]:
        value = getattr(self._scorer, "model_sha256", None)
        return None if value is None else str(value)

    @classmethod
    def from_model_path(
        cls,
        model_path: str,
        *,
        backbone_id: str = "facebook/wav2vec2-base",
        cache_dir: Optional[str] = None,
        layers: Optional[Sequence[int]] = None,
    ) -> "SslSpeakerEmbeddingSource":
        """Build a source over a Phase 8 head file.

        The head file is read by the scorer; a missing or
        unreadable file raises ``Tier1UnavailableError``.
        The backbone is still loaded lazily, on the first
        embedding, from the local cache only.
        """
        scorer = Phase8Tier1Scorer(
            str(model_path),
            backbone_id=backbone_id,
            cache_dir=cache_dir,
        )
        return cls(scorer, layers=layers)

    def embed(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        """One pooled, unit-norm embedding for a step of audio.

        ``samples`` is mono audio at 8000 or 16000 Hz,
        at least 0.5 s. Raises ``Tier1UnavailableError``
        when the backbone is absent, never a fallback
        embedding, and ``ValueError`` for bad audio, a
        zero-norm embedding, or a dimension change.
        """
        arr = np.asarray(samples, dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("samples must be a non-empty one-dimensional array")
        if not bool(np.isfinite(arr).all()):
            raise ValueError("samples must be finite")
        if int(sample_rate) not in ACCEPTED_SAMPLE_RATES:
            raise ValueError(
                "sample_rate must be 8000 or 16000; other rates are refused, "
                "never silently resampled"
            )
        if int(sample_rate) == 8000 and arr.size < MIN_STEP_SAMPLES_16K // 2:
            raise ValueError("window is too short to embed: need at least 0.5 s")
        if int(sample_rate) == 16000 and arr.size < MIN_STEP_SAMPLES_16K:
            raise ValueError("window is too short to embed: need at least 0.5 s")
        hidden = np.asarray(
            self._scorer.hidden_statistics(samples, int(sample_rate)),  # type: ignore[attr-defined]
            dtype=np.float64,
        )
        if hidden.ndim != 2 or hidden.shape[0] <= max(self._layers):
            raise Tier1UnavailableError(
                "backbone hidden-state layout does not carry the requested layers"
            )
        width = int(hidden.shape[1])
        if width == 0 or width % 2 != 0:
            raise Tier1UnavailableError(
                "backbone hidden-state width is not an even positive number"
            )
        half = width // 2
        parts = [hidden[layer, :half] for layer in self._layers]
        vec = np.concatenate(parts).astype(np.float64)
        norm = float(np.linalg.norm(vec))
        if norm == 0.0 or not math.isfinite(norm):
            raise ValueError("embedding has zero or non-finite norm")
        if self._dimension is None:
            self._dimension = int(vec.size)
        elif int(vec.size) != self._dimension:
            raise ValueError("embedding dimension changed across calls")
        return vec / norm


class SpeakerContinuityFeed:
    """Feed 1 s steps of far-end speech into ``VoiceContinuity``.

    One instance serves one call. Feed frames through
    :meth:`observe`, in call order; a completed 1 s step
    of speech is embedded and handed to the continuity
    object, which returns kappa once its 6 s reference
    is complete. Non-speech frames contribute nothing,
    so a step is 1 s of far-end speech, not wall time.

    A backbone outage latches, as a Tier 1 outage
    latches in shadow: the first
    ``Tier1UnavailableError`` sets
    ``unavailable_reason`` and later steps return None
    without calling the source again. A step that fails
    for its own data (a zero-norm embedding, a dimension
    change) is skipped and counted, not latched.

    The feed is synchronous: one backbone pass per
    second of speech. Callers must run it off the
    10 ms acoustic cadence. It decides nothing and
    records nothing beyond its counters: kappa is
    returned to the caller, who owns any further use.
    """

    def __init__(
        self,
        source: SslSpeakerEmbeddingSource,
        *,
        step_sec: float = DEFAULT_STEP_SEC,
        sample_rate: int = 8000,
        reference_steps: int = DEFAULT_REFERENCE_STEPS,
    ):
        if not math.isfinite(float(step_sec)) or float(step_sec) <= 0:
            raise ValueError("step_sec must be a positive finite number")
        if int(sample_rate) not in ACCEPTED_SAMPLE_RATES:
            raise ValueError(
                "sample_rate must be 8000 or 16000; other rates are refused, "
                "never silently resampled"
            )
        if not isinstance(reference_steps, int) or reference_steps < 1:
            raise ValueError("reference_steps must be an int of at least 1")
        self.source = source
        self.step_sec = float(step_sec)
        self.sample_rate = int(sample_rate)
        self.reference_steps = int(reference_steps)
        self._builder = WindowBuilder(
            CascadeConfig(window_sec=self.step_sec, sample_rate=self.sample_rate)
        )
        self._continuity = VoiceContinuity(
            reference_steps=self.reference_steps,
            step_sec=self.step_sec,
        )
        self._unavailable_reason: Optional[str] = None
        self._steps_completed = 0
        self._steps_skipped = 0

    @property
    def reference_complete(self) -> bool:
        return self._continuity.reference_complete

    @property
    def steps_seen(self) -> int:
        return self._continuity.steps_seen

    @property
    def steps_completed(self) -> int:
        """Steps embedded (and handed to continuity) in this call."""
        return self._steps_completed

    @property
    def steps_skipped(self) -> int:
        """Steps skipped for a data-dependent failure in this call."""
        return self._steps_skipped

    @property
    def unavailable_reason(self) -> Optional[str]:
        """Latched backbone outage reason, or None while the source runs."""
        return self._unavailable_reason

    def observe(
        self, samples: np.ndarray, is_speech: bool, t_sec: float
    ) -> Optional[float]:
        """Feed one frame; return kappa when a 1 s step completes.

        Returns None while the reference is forming, on
        non-speech frames, when no step completes, when a
        step is skipped, and after a latched outage. A
        ``ValueError`` from the window builder (bad audio
        or timestamp) propagates: it is a caller error,
        not a source outage.
        """
        window = self._builder.add(
            np.asarray(samples), bool(is_speech), float(t_sec)
        )
        if window is None:
            return None
        if self._unavailable_reason is not None:
            return None
        try:
            embedding = self.source.embed(window.samples, self.sample_rate)
        except Tier1UnavailableError as exc:
            self._unavailable_reason = str(exc) or "tier1 unavailable"
            return None
        except ValueError:
            self._steps_skipped += 1
            return None
        self._steps_completed += 1
        return self._continuity.observe(embedding)

    def reset(self) -> int:
        """Start a new call: discard a partial step, zeroize the reference.

        Returns the dropped partial-step sample count. A
        latched backbone outage is kept: a missing
        backbone stays missing across calls. Step
        counters restart for the new call.
        """
        dropped = self._builder.reset()
        self._continuity.reset()
        self._steps_completed = 0
        self._steps_skipped = 0
        return int(dropped)


__all__ = [
    "ACCEPTED_SAMPLE_RATES",
    "DEFAULT_REFERENCE_STEPS",
    "DEFAULT_STEP_SEC",
    "MIN_STEP_SAMPLES_16K",
    "SpeakerContinuityFeed",
    "SslSpeakerEmbeddingSource",
]
