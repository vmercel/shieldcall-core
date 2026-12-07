"""Per-adapter packet accounting (ADR-028).

One uniform shape for the packet deltas the Channel Passport
needs: the packets a sender should have sent for a batch
(``total``), the packets known never to have arrived (``lost``),
and the packets the sender replaced with concealment audio
(``concealed``). The passport's loss rate is
``(lost + concealed) / total`` (ADR-007), so the total must be
the expected count, received plus lost, never the received
count alone: a received-only denominator would understate the
rate on every lossy call.

Each adapter derives its delta from its own protocol truth
(see ADR-028 for the per-adapter rules) and exposes it through
``take_packet_accounting()``: the delta since the last take,
or ``None`` when nothing was handled. Adapters whose protocol
gives the scored leg no packet denominator (Vonage,
FreeSWITCH, Amazon Connect) implement the same method
returning ``None`` always, so the absence is explicit rather
than a missing attribute. No adapter reports concealment in
this slice: none of the protocols signals it.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PacketAccounting:
    """Expected, lost, and concealed packet counts for one batch.

    ``total`` is the packets expected (received plus lost);
    ``lost`` the packets known never to have arrived;
    ``concealed`` the packets replaced with concealment audio
    (zero for every adapter in this slice). A lost-plus-
    concealed count above the total, or any negative count,
    is refused: a malformed accounting must never reach the
    passport and silently become a loss rate above 1.
    """

    total: int
    lost: int
    concealed: int = 0

    def __post_init__(self) -> None:
        for name, value in (
            ("total", self.total),
            ("lost", self.lost),
            ("concealed", self.concealed),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"PacketAccounting {name} must be an int, got {value!r}")
            if value < 0:
                raise ValueError(f"PacketAccounting {name} must not be negative, got {value}")
        if self.lost + self.concealed > self.total:
            raise ValueError(
                f"PacketAccounting lost+concealed ({self.lost + self.concealed}) "
                f"exceeds total ({self.total})"
            )

    @property
    def loss_rate(self) -> float:
        """The packet loss rate this accounting implies, in [0, 1].

        0.0 when nothing was expected; the passport computes
        the same ratio from the counts it is given, this is
        only the accounting's own statement of it.
        """
        if self.total <= 0:
            return 0.0
        return (self.lost + self.concealed) / self.total
