"""Asterisk External Media UDP listener (TDD v2.0 §4, ADR-009).

Asterisk sends External Media audio as plain RTP over UDP, which
does not fit the FastAPI app, so the listener is a standalone
asyncio DatagramProtocol: one `AsteriskUdpListener` binds one UDP
port per call, feeds each datagram to its `AsteriskRtpStream`, and
hands the resulting frames to an `on_frames` callback.
`attach_asterisk_listener` wires that callback to a SidecarRuntime
session exactly like the Twilio websocket route (`sess.push_frames`,
which notes the frame envelope and the packet accounting before
pushing the audio), and
refuses to start when the call does not already exist (P2-6b: no
implicit call creation).

RTP has no authentication, and this module says so plainly. Anyone
who can reach the UDP port can inject audio, and a datagram carries
no call identifier, so the binding between a UDP flow and a
ShieldCall call is the port itself. The controls are network-level,
not protocol: the listener binds a per-call port, the operator
firewalls that port to the Asterisk host only, and the listener
accepts an optional `allowed_peer` (Asterisk's ip:port) from which
datagrams from any other source are dropped and counted. Without
`allowed_peer` or a firewall rule, the port must be treated as
untrusted. This is a property of RTP, not a gap this module can
close.

The listener is receive-only: it never sends RTP back to Asterisk.
The ARI `direction` is still `both` (the API allows no other
value); Asterisk tolerates a peer that only listens.

Consent (ADR-048): RTP carries no operator parameter object, so
the operator presents the call's consent ledger ref at attach
time. `attach_asterisk_listener` is the serving-layer entry, the
equivalent of the websocket ingest routes: it resolves the
ledger from SHIELDCALL_CONSENT_DB_PATH unless one is passed
explicitly, refuses the attach when a configured ledger cannot
be opened, and the stream refuses construction without a valid
record, so no port is bound for an unconsented session. The
listener itself takes the ledger explicitly and reads no
environment, like the adapters.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..governance.consent import (
    ConsentLedger,
    ConsentLedgerError,
    consent_db_path_from_env,
)
from ..ingest.accounting import PacketAccounting
from ..ingest.asterisk import AsteriskError, AsteriskRtpStream
from ..ingest.frame import MediaFrame
from ..runtime.runtime import SidecarRuntime

log = logging.getLogger(__name__)

_consent_ledger_instance: Optional[ConsentLedger] = None
_consent_ledger_path: Optional[str] = None

def _consent_ledger() -> Optional[ConsentLedger]:
    """Consent ledger for attach_asterisk_listener (ADR-048).

    Mirrors the HTTP app's resolver: SHIELDCALL_CONSENT_DB_PATH
    set means a stream must present a valid consent_ref at
    attach or it never starts; unset means no ledger, and the
    ref is recorded, not validated. A configured path that
    cannot be opened raises ConsentLedgerError on every attach:
    a broken ledger must not degrade to no ledger. Cached per
    path, rebuilt when the path changes, so tests can set the
    env per case. This is a separate cached instance from the
    HTTP app's, on the same file when both are configured;
    validation queries the database each time, so a revocation
    through either instance is seen by the other.
    """
    global _consent_ledger_instance, _consent_ledger_path
    path = consent_db_path_from_env()
    if path != _consent_ledger_path:
        # Open first, cache second: a path that fails to open
        # must raise on every attach, not cache as "no ledger"
        # after the first failure.
        instance = ConsentLedger(path) if path is not None else None
        if _consent_ledger_instance is not None:
            _consent_ledger_instance.close()
        _consent_ledger_instance = instance
        _consent_ledger_path = path
    return _consent_ledger_instance

FrameSink = Callable[[str, List[MediaFrame], Optional[PacketAccounting]], None]
"""Called with (call_id, frames, accounting) for every batch of
frames the adapter produces, and with (call_id, [], accounting)
when a datagram carried packet accounting but no complete
frame. The accounting argument is None when the batch carried
none. Runs in the event loop; keep it fast."""


class AsteriskUdpListener(asyncio.DatagramProtocol):
    """One UDP listener for one Asterisk External Media stream.

    - call_id: the pre-opened ShieldCall call id (the operator
      opens the call with the externalMedia channelId).
    - format: "ulaw" or "alaw" (the format the ARI channel was
      created with).
    - host/port: the UDP socket to bind. One listener per call:
      the port is what binds a datagram flow to this call.
    - on_frames: sink for decoded frames. If None, frames are
      decoded and counted but dropped (useful for a smoke test).
    - allowed_peer: if set, only datagrams from this (host, port)
      are accepted; anything else is dropped and counted. Set it
      to the Asterisk host's address whenever it is known.
    - consent_ref / consent_ledger: the call's consent ledger
      ref and ledger (ADR-048). With a ledger, construction is
      refused without a valid record, so no listener exists to
      bind. Without one, the ref is recorded, not validated.
    """

    def __init__(
        self,
        call_id: str,
        format: str = "ulaw",
        host: str = "0.0.0.0",
        port: int = 0,
        on_frames: Optional[FrameSink] = None,
        track: str = "inbound",
        channel_id: Optional[str] = None,
        allowed_peer: Optional[Tuple[str, int]] = None,
        consent_ref: Optional[str] = None,
        consent_ledger: Any = None,
    ):
        self.call_id = call_id
        self.format = format
        self.host = host
        self.port = port
        self.on_frames = on_frames
        self.allowed_peer = allowed_peer
        self.stream = AsteriskRtpStream(
            call_id,
            format=format,
            track=track,
            channel_id=channel_id,
            consent_ref=consent_ref,
            consent_ledger=consent_ledger,
        )
        self.transport: Optional[asyncio.DatagramTransport] = None
        self.error: Optional[AsteriskError] = None
        self._dropped_wrong_peer = 0

    # -- lifecycle ------------------------------------------------------

    async def start(self) -> "AsteriskUdpListener":
        """Bind the UDP socket. Raises if already started."""
        if self.transport is not None:
            raise RuntimeError("AsteriskUdpListener already started")
        loop = asyncio.get_running_loop()
        transport, _ = await loop.create_datagram_endpoint(
            lambda: self, local_addr=(self.host, self.port)
        )
        self.transport = transport
        sockname = transport.get_extra_info("sockname")
        log.info("asterisk listener bound for call %s on %s", self.call_id, sockname)
        return self

    def stop(self) -> None:
        """Close the UDP socket. Idempotent."""
        if self.transport is not None:
            self.transport.close()
            self.transport = None

    @property
    def is_running(self) -> bool:
        return self.transport is not None and not self.transport.is_closing()

    @property
    def bound_port(self) -> Optional[int]:
        if self.transport is None:
            return None
        sockname = self.transport.get_extra_info("sockname")
        return sockname[1] if sockname else None

    def stats(self) -> Dict[str, int]:
        stats = self.stream.stats()
        stats["dropped_wrong_peer"] = self._dropped_wrong_peer
        return stats

    # -- DatagramProtocol ----------------------------------------------

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self.transport = transport  # type: ignore[assignment]

    def datagram_received(self, data: bytes, addr: Tuple[str, int]) -> None:
        if self.error is not None:
            return
        if self.allowed_peer is not None and addr != self.allowed_peer:
            self._dropped_wrong_peer += 1
            return
        try:
            frames = self.stream.handle_datagram(data)
            accounting = self.stream.take_packet_accounting()
        except AsteriskError as exc:
            # Fail closed, like the Twilio route: a protocol
            # violation ends the stream rather than being guessed
            # past. The socket is closed so no further audio from
            # this flow is accepted.
            self.error = exc
            log.warning(
                "asterisk stream for call %s stopped on protocol error: %s",
                self.call_id,
                exc,
            )
            self.stop()
            return
        if (frames or accounting is not None) and self.on_frames is not None:
            self.on_frames(self.call_id, frames, accounting)

    def error_received(self, exc: Exception) -> None:
        log.warning("asterisk listener for call %s socket error: %s", self.call_id, exc)

    def connection_lost(self, exc: Optional[Exception]) -> None:
        self.transport = None


async def attach_asterisk_listener(
    rt: SidecarRuntime,
    call_id: str,
    format: str = "ulaw",
    host: str = "0.0.0.0",
    port: int = 0,
    track: str = "inbound",
    channel_id: Optional[str] = None,
    allowed_peer: Optional[Tuple[str, int]] = None,
    consent_ref: Optional[str] = None,
    consent_ledger: Any = None,
) -> AsteriskUdpListener:
    """Start a UDP listener feeding one pre-opened call's session.

    Mirrors the Twilio route: frames are concatenated and pushed
    into the session's pipeline at 8 kHz, and the listener refuses
    to start when the call does not already exist. Returns the
    started listener; the caller owns stopping it.

    Consent (ADR-048): `consent_ref` is the call's consent ledger
    ref, presented by the operator because RTP carries no
    operator parameter object. The ledger is resolved from
    SHIELDCALL_CONSENT_DB_PATH unless `consent_ledger` is passed
    explicitly; passing None does not turn off environment
    enforcement, because that is a deployment decision, not a
    per-call one (the websocket routes behave the same). Order:
    unknown call first (P2-6b), then the ledger, then stream
    construction, then the bind, so a refused consent binds no
    port. A configured ledger that cannot be opened raises
    ConsentLedgerError rather than serving without the gate.
    """
    sess = rt.get_call(call_id)
    if sess is None:
        raise ValueError(f"unknown call_id {call_id!r}: open the call first")
    if consent_ledger is None:
        try:
            consent_ledger = _consent_ledger()
        except ConsentLedgerError as exc:
            log.error("consent ledger unavailable: %s", exc)
            raise

    def _push(_call_id: str, frames: List[MediaFrame], accounting=None) -> None:
        live = rt.get_call(call_id)
        if live is None:
            return
        t0 = time.perf_counter()
        live.push_frames(frames, accounting)
        rt.observe_frame_ms((time.perf_counter() - t0) * 1000.0)

    listener = AsteriskUdpListener(
        call_id,
        format=format,
        host=host,
        port=port,
        on_frames=_push,
        track=track,
        channel_id=channel_id,
        allowed_peer=allowed_peer,
        consent_ref=consent_ref,
        consent_ledger=consent_ledger,
    )
    # ADR-052: bind the validated scope after stream
    # construction and before the port is bound, so no
    # datagram can reach the pipeline ahead of it.
    sess.bind_consent_scope(listener.stream.consent_scope)
    await listener.start()
    return listener
