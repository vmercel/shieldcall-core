"""Signed risk events (TDD v2.0 section 13.1, ADR-041).

Threat A9 is warning spoofing: imitate or replay a ShieldCall
warning to gain trust. The TDD answer (TB2) is that every
RiskEvent is signed by the worker key and the app verifies it
before rendering. This module is that contract: the RiskEvent
type (fields 1 to 19), its canonical signed bytes, an Ed25519
signer, a reasoned replay-aware verifier, and the section
13.1 emission policy.

Canonical bytes, not JSON: a domain separator, then fields
1 to 19 in order, each prefixed with its field number.
Strings are a big-endian u32 length plus UTF-8, media_ts_us
is u64, tier and stage are u32, floats are big-endian
float32 (the TDD wire type), repeated fields are a u32 count
plus each element. Any language can reproduce these bytes
exactly, which JSON float formatting does not guarantee.

Fail behaviour: constructing an invalid event raises
ValueError; a bad signing configuration raises
SignedEventError; verification never raises for a bad
envelope, it returns a refused decision with a reason code.
Only accepted events advance the per-session replay
watermark, so a forged future-dated event cannot lock out
the real stream.

Env (serving layer):
  SHIELDCALL_EVENT_SIGNING_KEY_B64   base64 32-byte Ed25519
                                     seed. Unset means no
                                     signing (routes unchanged).
  SHIELDCALL_MODEL_HASH              I8 provenance triple;
  SHIELDCALL_LEXICON_LOCK            all three required when
  SHIELDCALL_CALIB_VERSION           signing is configured.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import math
import os
import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, Iterable, Mapping, Optional, Tuple

__all__ = [
    "DOMAIN_SEPARATOR",
    "HEARTBEAT_US",
    "PROBABILITY_MOVE",
    "EventProvenance",
    "EventSigner",
    "EventVerifier",
    "RiskEvent",
    "SignedEventError",
    "SignedRiskEvent",
    "Tier",
    "VerifyDecision",
    "key_id_for",
    "should_emit",
    "signer_config_from_env",
]

DOMAIN_SEPARATOR = b"shieldcall.risk_event.v1\x00"
# TDD 13.1: emit on change, and at least once per second.
HEARTBEAT_US = 1_000_000
PROBABILITY_MOVE = 0.05

ENV_SIGNING_KEY = "SHIELDCALL_EVENT_SIGNING_KEY_B64"
ENV_MODEL_HASH = "SHIELDCALL_MODEL_HASH"
ENV_LEXICON_LOCK = "SHIELDCALL_LEXICON_LOCK"
ENV_CALIB_VERSION = "SHIELDCALL_CALIB_VERSION"


class SignedEventError(RuntimeError):
    """Signing is configured but unusable. Callers must treat
    this as refusal, never as "serve unsigned"."""


class Tier(IntEnum):
    """TDD 13.1 RiskEvent.Tier, values as specified."""

    SAFE = 0
    SUSPICIOUS = 1
    HIGH_RISK = 2
    ABSTAIN = 3


def _float32(value: float) -> float:
    return struct.unpack(">f", struct.pack(">f", float(value)))[0]


def _check_probability(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    v = float(value)
    if not math.isfinite(v) or not 0.0 <= v <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")
    return _float32(v)


def _check_non_negative_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return value


def _check_string(name: str, value: str, *, required: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string, got {value!r}")
    if required and not value.strip():
        raise ValueError(f"{name} must not be empty")
    return value


@dataclass(frozen=True)
class RiskEvent:
    """TDD 13.1 RiskEvent fields 1 to 19 (signature is 20).

    Provenance (model_hash, lexicon_lock, calib_version) is
    required non-empty (invariant I8): an event that cannot
    name what produced it is not signable. severity,
    requested_action, and explanation_id may be zero or empty
    where the producing pipeline does not assess them yet;
    signing an honest empty beats signing an invented value.
    """

    session_id: str
    media_ts_us: int
    tier: Tier
    p_threat: float
    lo: float
    hi: float
    p_voice: float
    p_script: float
    severity: float
    stage: int
    requested_action: str
    tactics: Tuple[str, ...]
    belief: Tuple[float, ...]
    action: str
    explanation_id: str
    channel_cell: str
    model_hash: str
    lexicon_lock: str
    calib_version: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "session_id", _check_string("session_id", self.session_id, required=True)
        )
        object.__setattr__(
            self, "media_ts_us", _check_non_negative_int("media_ts_us", self.media_ts_us)
        )
        try:
            tier = Tier(self.tier)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"unknown tier {self.tier!r}") from exc
        object.__setattr__(self, "tier", tier)
        for name in ("p_threat", "lo", "hi", "p_voice", "p_script", "severity"):
            object.__setattr__(self, name, _check_probability(name, getattr(self, name)))
        if self.lo > self.hi:
            raise ValueError(f"lo {self.lo} above hi {self.hi}")
        object.__setattr__(self, "stage", _check_non_negative_int("stage", self.stage))
        for name in ("requested_action", "action", "explanation_id", "channel_cell"):
            object.__setattr__(self, name, _check_string(name, getattr(self, name)))
        tactics = tuple(
            _check_string("tactics[]", t, required=True) for t in self.tactics
        )
        object.__setattr__(self, "tactics", tactics)
        belief = tuple(_check_probability("belief[]", b) for b in self.belief)
        object.__setattr__(self, "belief", belief)
        for name in ("model_hash", "lexicon_lock", "calib_version"):
            object.__setattr__(
                self, name, _check_string(name, getattr(self, name), required=True)
            )

    def canonical_bytes(self) -> bytes:
        """The exact bytes the signature covers (ADR-041)."""
        out = bytearray(DOMAIN_SEPARATOR)

        def put_string(number: int, value: str) -> None:
            raw = value.encode("utf-8")
            out.append(number)
            out.extend(struct.pack(">I", len(raw)))
            out.extend(raw)

        def put_float(number: int, value: float) -> None:
            out.append(number)
            out.extend(struct.pack(">f", value))

        put_string(1, self.session_id)
        out.append(2)
        out += struct.pack(">Q", self.media_ts_us)
        out.append(3)
        out += struct.pack(">I", int(self.tier))
        put_float(4, self.p_threat)
        put_float(5, self.lo)
        put_float(6, self.hi)
        put_float(7, self.p_voice)
        put_float(8, self.p_script)
        put_float(9, self.severity)
        out.append(10)
        out += struct.pack(">I", self.stage)
        put_string(11, self.requested_action)
        out.append(12)
        out += struct.pack(">I", len(self.tactics))
        for tactic in self.tactics:
            raw = tactic.encode("utf-8")
            out += struct.pack(">I", len(raw))
            out += raw
        out.append(13)
        out += struct.pack(">I", len(self.belief))
        for mass in self.belief:
            out += struct.pack(">f", mass)
        put_string(14, self.action)
        put_string(15, self.explanation_id)
        put_string(16, self.channel_cell)
        put_string(17, self.model_hash)
        put_string(18, self.lexicon_lock)
        put_string(19, self.calib_version)
        return bytes(out)

    def to_dict(self) -> Dict[str, object]:
        return {
            "session_id": self.session_id,
            "media_ts_us": self.media_ts_us,
            "tier": self.tier.name,
            "p_threat": self.p_threat,
            "lo": self.lo,
            "hi": self.hi,
            "p_voice": self.p_voice,
            "p_script": self.p_script,
            "severity": self.severity,
            "stage": self.stage,
            "requested_action": self.requested_action,
            "tactics": list(self.tactics),
            "belief": list(self.belief),
            "action": self.action,
            "explanation_id": self.explanation_id,
            "channel_cell": self.channel_cell,
            "model_hash": self.model_hash,
            "lexicon_lock": self.lexicon_lock,
            "calib_version": self.calib_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "RiskEvent":
        if not isinstance(data, Mapping):
            raise ValueError("event must be an object")
        tier_raw = data.get("tier")
        if isinstance(tier_raw, str):
            try:
                tier = Tier[tier_raw]
            except KeyError as exc:
                raise ValueError(f"unknown tier {tier_raw!r}") from exc
        else:
            tier = tier_raw  # validated in __post_init__
        tactics = data.get("tactics")
        belief = data.get("belief")
        if not isinstance(tactics, (list, tuple)) or not isinstance(
            belief, (list, tuple)
        ):
            raise ValueError("tactics and belief must be lists")
        return cls(
            session_id=data.get("session_id"),  # type: ignore[arg-type]
            media_ts_us=data.get("media_ts_us"),  # type: ignore[arg-type]
            tier=tier,  # type: ignore[arg-type]
            p_threat=data.get("p_threat"),  # type: ignore[arg-type]
            lo=data.get("lo"),  # type: ignore[arg-type]
            hi=data.get("hi"),  # type: ignore[arg-type]
            p_voice=data.get("p_voice"),  # type: ignore[arg-type]
            p_script=data.get("p_script"),  # type: ignore[arg-type]
            severity=data.get("severity"),  # type: ignore[arg-type]
            stage=data.get("stage"),  # type: ignore[arg-type]
            requested_action=data.get("requested_action"),  # type: ignore[arg-type]
            tactics=tuple(tactics),
            belief=tuple(belief),  # type: ignore[arg-type]
            action=data.get("action"),  # type: ignore[arg-type]
            explanation_id=data.get("explanation_id"),  # type: ignore[arg-type]
            channel_cell=data.get("channel_cell"),  # type: ignore[arg-type]
            model_hash=data.get("model_hash"),  # type: ignore[arg-type]
            lexicon_lock=data.get("lexicon_lock"),  # type: ignore[arg-type]
            calib_version=data.get("calib_version"),  # type: ignore[arg-type]
        )


def key_id_for(public_key_bytes: bytes) -> str:
    """Fingerprint naming a pinned key in the envelope."""
    return hashlib.sha256(public_key_bytes).hexdigest()[:16]


@dataclass(frozen=True)
class SignedRiskEvent:
    event: RiskEvent
    key_id: str
    signature: bytes

    def to_dict(self) -> Dict[str, object]:
        return {
            "alg": "Ed25519",
            "key_id": self.key_id,
            "event": self.event.to_dict(),
            "signature": base64.b64encode(self.signature).decode("ascii"),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "SignedRiskEvent":
        if not isinstance(data, Mapping):
            raise ValueError("envelope must be an object")
        if data.get("alg") != "Ed25519":
            raise ValueError(f"unsupported alg {data.get('alg')!r}")
        key_id = data.get("key_id")
        if not isinstance(key_id, str) or not key_id:
            raise ValueError("key_id must be a non-empty string")
        signature_raw = data.get("signature")
        if not isinstance(signature_raw, str):
            raise ValueError("signature must be base64")
        try:
            signature = base64.b64decode(signature_raw, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("signature is not valid base64") from exc
        if len(signature) != 64:
            raise ValueError("Ed25519 signature must be 64 bytes")
        return cls(
            event=RiskEvent.from_dict(data.get("event")),  # type: ignore[arg-type]
            key_id=key_id,
            signature=signature,
        )


def _ed25519_private(seed: bytes):
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey,
        )
    except ImportError as exc:  # pragma: no cover - serve deps pin it
        raise SignedEventError(
            "cryptography is required for signed events "
            "(requirements-serve.txt)"
        ) from exc
    return Ed25519PrivateKey.from_private_bytes(seed)


def _ed25519_public(public_key_bytes: bytes):
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PublicKey,
        )
    except ImportError as exc:  # pragma: no cover - serve deps pin it
        raise SignedEventError(
            "cryptography is required for signed events "
            "(requirements-serve.txt)"
        ) from exc
    return Ed25519PublicKey.from_public_bytes(public_key_bytes)


class EventSigner:
    """Worker-side signer. The seed never leaves the worker."""

    def __init__(self, seed: bytes) -> None:
        if not isinstance(seed, (bytes, bytearray)) or len(seed) != 32:
            raise SignedEventError("Ed25519 seed must be 32 bytes")
        self._private = _ed25519_private(bytes(seed))
        from cryptography.hazmat.primitives import serialization

        self.public_key_bytes = self._private.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        self.key_id = key_id_for(self.public_key_bytes)

    @classmethod
    def generate(cls) -> Tuple["EventSigner", bytes]:
        """Fresh signer plus its seed, for operator keygen only."""
        seed = os.urandom(32)
        return cls(seed), seed

    def sign(self, event: RiskEvent) -> SignedRiskEvent:
        signature = self._private.sign(event.canonical_bytes())
        return SignedRiskEvent(event=event, key_id=self.key_id, signature=signature)


@dataclass(frozen=True)
class VerifyDecision:
    allowed: bool
    reason: str  # ok | malformed | unknown_key | bad_signature |
    #              wrong_session | stale_or_replay
    event: Optional[RiskEvent] = None


class EventVerifier:
    """App-side verifier over pinned public keys.

    ``public_keys`` maps key_id to the raw 32-byte public key
    pinned out of band. Replay state is per session and only
    advances on accepted events. One verifier per app (or per
    call): a fresh verifier has no watermark, which is correct
    at call start and wrong mid-call, so do not recreate it
    per event.
    """

    def __init__(self, public_keys: Mapping[str, bytes]) -> None:
        self._keys: Dict[str, object] = {}
        for key_id, raw in public_keys.items():
            if not isinstance(raw, (bytes, bytearray)) or len(raw) != 32:
                raise SignedEventError(
                    f"pinned key {key_id!r} must be 32 raw bytes"
                )
            if key_id_for(bytes(raw)) != key_id:
                raise SignedEventError(
                    f"key_id {key_id!r} does not match its public key"
                )
            self._keys[key_id] = _ed25519_public(bytes(raw))
        self._watermark: Dict[str, int] = {}

    @classmethod
    def from_public_keys(cls, raw_keys: Iterable[bytes]) -> "EventVerifier":
        return cls({key_id_for(bytes(k)): bytes(k) for k in raw_keys})

    def verify(
        self,
        envelope: object,
        *,
        expected_session_id: Optional[str] = None,
    ) -> VerifyDecision:
        try:
            signed = (
                envelope
                if isinstance(envelope, SignedRiskEvent)
                else SignedRiskEvent.from_dict(envelope)  # type: ignore[arg-type]
            )
        except (ValueError, TypeError, AttributeError):
            return VerifyDecision(False, "malformed")
        public = self._keys.get(signed.key_id)
        if public is None:
            return VerifyDecision(False, "unknown_key")
        from cryptography.exceptions import InvalidSignature

        try:
            public.verify(signed.signature, signed.event.canonical_bytes())
        except InvalidSignature:
            return VerifyDecision(False, "bad_signature")
        event = signed.event
        if (
            expected_session_id is not None
            and event.session_id != expected_session_id
        ):
            return VerifyDecision(False, "wrong_session")
        last = self._watermark.get(event.session_id)
        if last is not None and event.media_ts_us <= last:
            return VerifyDecision(False, "stale_or_replay")
        self._watermark[event.session_id] = event.media_ts_us
        return VerifyDecision(True, "ok", event)


def should_emit(
    previous: Optional[RiskEvent],
    candidate: RiskEvent,
    *,
    last_emit_media_ts_us: Optional[int] = None,
) -> bool:
    """TDD 13.1 emission policy: on change, else heartbeat."""
    if previous is None or last_emit_media_ts_us is None:
        return True
    if candidate.tier != previous.tier or candidate.action != previous.action:
        return True
    for name in ("p_threat", "p_voice", "p_script", "severity"):
        if abs(getattr(candidate, name) - getattr(previous, name)) > PROBABILITY_MOVE:
            return True
    return candidate.media_ts_us - last_emit_media_ts_us >= HEARTBEAT_US


@dataclass(frozen=True)
class EventProvenance:
    model_hash: str
    lexicon_lock: str
    calib_version: str


def signer_config_from_env(
    env: Optional[Mapping[str, str]] = None,
) -> Optional[Tuple[EventSigner, EventProvenance]]:
    """Signer plus provenance from the environment, or None.

    Unset signing key means signing is off. A set key with
    missing provenance, provenance without a key, or a bad
    seed raises SignedEventError: partial configuration must
    refuse, never degrade to unsigned or invented provenance.
    """
    source = os.environ if env is None else env
    key_b64 = (source.get(ENV_SIGNING_KEY) or "").strip()
    provenance = {
        ENV_MODEL_HASH: (source.get(ENV_MODEL_HASH) or "").strip(),
        ENV_LEXICON_LOCK: (source.get(ENV_LEXICON_LOCK) or "").strip(),
        ENV_CALIB_VERSION: (source.get(ENV_CALIB_VERSION) or "").strip(),
    }
    if not key_b64:
        if any(provenance.values()):
            raise SignedEventError(
                "event provenance is set but "
                f"{ENV_SIGNING_KEY} is not; refusing partial "
                "signed-event configuration"
            )
        return None
    missing = [name for name, value in provenance.items() if not value]
    if missing:
        raise SignedEventError(
            f"{ENV_SIGNING_KEY} is set but {', '.join(missing)} "
            "missing; refusing to sign events without I8 provenance"
        )
    try:
        seed = base64.b64decode(key_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise SignedEventError(f"{ENV_SIGNING_KEY} is not valid base64") from exc
    return EventSigner(seed), EventProvenance(
        model_hash=provenance[ENV_MODEL_HASH],
        lexicon_lock=provenance[ENV_LEXICON_LOCK],
        calib_version=provenance[ENV_CALIB_VERSION],
    )
