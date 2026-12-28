"""Asterisk External Media (RTP) adapter (TDD v2.0 §4, ADR-009).

Translates Asterisk ARI External Media RTP datagrams into the
canonical 10 ms frame envelope. Pure and transport-agnostic: it
takes raw UDP datagrams and returns frames. It opens no socket,
holds no credential, and knows nothing about ARI or HTTP. The
serving layer owns the UDP socket; see
shieldcall.serve.asterisk_udp for the listener that drives this
class.

Protocol (Asterisk docs, "Channels - Asterisk REST Interface",
POST /channels/externalMedia, since 16.6.0/17.1.0, read
2026-11-18; wire behaviour from production External Media reports,
consistent with RFC 3550):
- The operator creates an External Media channel with
  transport=udp, encapsulation=rtp, connection_type=client,
  direction=both, format=ulaw (or alaw), and external_host set to
  the listener's ip:port. Asterisk then sends RTP v2 datagrams to
  that port: one fixed SSRC per call, sequence numbers starting at
  0 and incrementing by 1 per packet, timestamps starting at 0 and
  incrementing by the payload size in samples (160 per 20 ms
  packet at 8 kHz), 160-byte payloads for ulaw/alaw.
- Only codecs with a static RTP payload type work over RTP
  external media (ulaw PT 0, alaw PT 8, gsm PT 3): there is no SDP
  exchange in which to negotiate a dynamic type, so slin16
  (dynamic PT 118) is not supported over RTP at all. This adapter
  pins format to ulaw or alaw and refuses anything else.
- RTP carries no call identifier and no credential. The binding
  between a UDP flow and a ShieldCall call is the port it arrives
  on: the listener is constructed per call, and the operator opens
  the call with the externalMedia channelId as the call_id. The
  first packet pins the SSRC; a different SSRC later is a
  different stream, not a continuation.

The RTP parsing and continuity discipline live in the shared
shieldcall.ingest.rtp module (used by the SIPREC adapter too);
this module is only the Asterisk binding: format names, the
error type, and the stream class.

Consent (ADR-048): RTP carries no operator parameter object, so
the operator presents the consent ledger ref when constructing
the stream (and the listener), which is this adapter's session
open. With a consent ledger supplied, construction is refused
unless that ref validates for acoustic scope, so no listener
exists and no port is bound without a record (TDD sections 4
and 14.2); the first datagram re-validates, so a revocation
between construction and media starting is refused before any
frame is produced. RTP carries no call numbers, so unlike
Telnyx (ADR-046) the record cannot be bound to a leg of the
call, and the gate does not authenticate the RTP flow: the
ADR-009 network controls still apply. Without a ledger, the
ref is recorded on the stream, never validated, and
consent_scope stays None so the recording cannot be mistaken
for a check.
"""

from __future__ import annotations

from typing import Any, List, Optional

from ..governance.consent import SCOPE_ACOUSTIC, ConsentLedgerError
from .frame import MediaFrame
from .g711 import alaw_decode, mulaw_decode
from .rtp import RtpError, RtpStream

SAMPLE_RATE = 8000
"""Asterisk External Media audio is 8 kHz (ulaw/alaw)."""

# Static RTP payload types (RFC 3551) for the formats Asterisk can
# send over RTP external media. GSM (PT 3) is listed by Asterisk but
# is not decoded here: the operator must use ulaw or alaw.
FORMATS = {"ulaw": 0, "alaw": 8}
TRACK_INBOUND = "inbound"
TRACK_OUTBOUND = "outbound"
TRACKS = (TRACK_INBOUND, TRACK_OUTBOUND)


class AsteriskError(RtpError):
    """An Asterisk RTP protocol violation: malformed datagram, wrong
    state, unsupported format, or an SSRC change. The caller should
    close the stream; the adapter never guesses its way past one."""


class AsteriskRtpStream(RtpStream):
    """One Asterisk External Media RTP stream, from first packet to
    `stop()`.

    - call_id: the pre-opened ShieldCall call id. The operator opens
      the call with the externalMedia channelId, and the listener
      binds that channel's UDP port to this stream.
    - format: "ulaw" (PT 0) or "alaw" (PT 8). Anything else is
      refused at construction: the adapter does not guess what a
      codec it was not told to expect sounds like.
    - track: the leg this channel carries ("inbound" by default:
      the remote caller, the leg ShieldCall scores). One
      externalMedia channel carries one leg; the operator creates
      one listener per leg.
    - channel_id: the externalMedia channel id; becomes the frame
      stream_sid. Defaults to call_id.
    - consent_ref: the consent ledger ref for this call,
      presented by the operator at construction because RTP
      carries no operator parameter object (ADR-048).
    - consent_ledger: a governance ConsentLedger, or None. With
      one, `consent_ref` must validate for acoustic scope at
      construction, and again at the first datagram, or the
      session is refused. Without one, the ref is recorded,
      not validated.
    """

    def __init__(
        self,
        call_id: str,
        format: str = "ulaw",
        track: str = TRACK_INBOUND,
        channel_id: Optional[str] = None,
        consent_ref: Optional[str] = None,
        consent_ledger: Any = None,
    ):
        if format not in FORMATS:
            raise AsteriskError(
                f"unsupported Asterisk format {format!r} (want 'ulaw' or 'alaw')"
            )
        if track not in TRACKS:
            raise AsteriskError(f"unknown track {track!r}")
        if consent_ref is not None and not isinstance(consent_ref, str):
            raise AsteriskError("consent_ref must be a string")
        decode = mulaw_decode if format == "ulaw" else alaw_decode
        super().__init__(
            call_id,
            stream_sid=channel_id or call_id,
            track=track,
            payload_type=FORMATS[format],
            decode=decode,
            source="asterisk",
            ssrc_change="error",
            error_cls=AsteriskError,
            source_codec="PCMU" if format == "ulaw" else "PCMA",
            source_rate=SAMPLE_RATE,
        )
        self.format = format
        self.consent_ref = consent_ref
        self.consent_scope: Optional[str] = None
        self._consent_ledger = consent_ledger
        if consent_ledger is not None:
            # Construction is this adapter's session open
            # (ADR-048 item 2): refuse here, before any listener
            # exists or port is bound, rather than after audio
            # arrives. The object is not handed out on refusal.
            self.consent_scope = self._validate_consent()

    def handle_datagram(self, data: bytes) -> List[MediaFrame]:
        if not self.started and not self.stopped and self._consent_ledger is not None:
            # The media session opens at the first datagram
            # (SSRC pin, ADR-009), which can be some time after
            # construction: the operator attaches the listener,
            # then creates the External Media channel. Re-check
            # so a revocation or expiry in that gap is refused
            # before any frame is produced (ADR-048 item 3).
            # Later datagrams are not re-checked: revocation
            # mid-stream takes effect at the next session open
            # (TDD 14.2), as on every other adapter.
            try:
                self.consent_scope = self._validate_consent()
            except AsteriskError:
                # Terminal, like the Vonage reconnect refusal:
                # no further datagram is scored under a record
                # that no longer holds. The listener's
                # fail-closed path closes the socket on this
                # error; a direct caller gets after-stop
                # refusals from here on.
                self.stop()
                raise
        return super().handle_datagram(data)

    def _validate_consent(self) -> Optional[str]:
        """Validate the presented ref against the ledger
        (ADR-048). Returns the validated scope. Raises
        AsteriskError on a refused record or an unreachable
        ledger.

        No subject binding: an RTP datagram carries no call
        numbers, and a number asserted by the same operator
        presenting the ref would prove nothing (ADR-048
        item 4)."""
        try:
            decision = self._consent_ledger.validate(
                self.consent_ref, required_scope=SCOPE_ACOUSTIC
            )
        except ConsentLedgerError as exc:
            # "Cannot check" is not authorized (ADR-040 item 3).
            raise AsteriskError(f"consent check unavailable: {exc}") from exc
        if not decision.allowed:
            raise AsteriskError(
                f"consent_ref refused ({decision.reason}): no valid "
                "consent record, so no session exists (ADR-048)"
            )
        record = decision.record
        return record.scope if record is not None else None
