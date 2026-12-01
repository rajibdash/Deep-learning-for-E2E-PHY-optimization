"""Online monitoring of a deployed autoencoder link.

The monitor consumes received vectors, optionally with the known transmitted
messages (pilots), keeps a sliding window and reports

* the pilot bit error rate with a 95 % interval,
* an Eb/N0 estimate from the residual between received vectors and codewords,

and raises alerts when the link has left the conditions the model was
validated for:

* ``ber_degraded`` - the lower limit of the pilot BER interval exceeds
  ``ber_factor`` times the validated BER at the reference Eb/N0;
* ``ebn0_drop``    - the Eb/N0 estimate is more than ``ebn0_drop_db`` below the reference.

With pilots the residual is taken to the transmitted codeword and the Eb/N0
estimate is unbiased. Without pilots it is taken to the *decided* codeword;
decision errors then shrink the residual, so the estimate is optimistic at low
Eb/N0 and only ``ebn0_drop`` is evaluated.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from e2e_phy.bits import popcount
from e2e_phy.models.runtime import AutoencoderRuntime
from e2e_phy.simulation.metrics import Curve, wilson_interval


@dataclass(frozen=True)
class MonitorStatus:
    messages: int
    pilot_messages: int
    ber: float | None
    ber_ci: tuple[float, float] | None
    expected_ber: float
    estimated_ebn0_db: float | None
    reference_ebn0_db: float
    alerts: tuple[str, ...] = field(default_factory=tuple)

    @property
    def healthy(self) -> bool:
        return not self.alerts

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["healthy"] = self.healthy
        return data


def expected_ber_from_curve(curve: Curve, ebn0_db: float) -> float:
    """Validated BER at ``ebn0_db`` taken from an evaluation curve."""
    point = curve.at(ebn0_db)
    if point is None:
        raise ValueError(f"the validation curve has no point at {ebn0_db:g} dB")
    return float(point.ber)


class LinkMonitor:
    def __init__(
        self,
        runtime: AutoencoderRuntime,
        *,
        reference_ebn0_db: float,
        expected_ber: float,
        window: int = 5000,
        min_messages: int = 500,
        ber_factor: float = 3.0,
        ebn0_drop_db: float = 1.5,
    ) -> None:
        if window < 1 or min_messages < 1:
            raise ValueError("window and min_messages must be positive")
        if not 0.0 <= expected_ber <= 1.0:
            raise ValueError("expected_ber must be a probability")
        if ber_factor <= 1.0 or ebn0_drop_db <= 0.0:
            raise ValueError("ber_factor must exceed 1 and ebn0_drop_db must be positive")
        self.runtime = runtime
        self.reference_ebn0_db = float(reference_ebn0_db)
        self.expected_ber = float(expected_ber)
        self.window = window
        self.min_messages = min_messages
        self.ber_factor = ber_factor
        self.ebn0_drop_db = ebn0_drop_db
        # Per batch: messages, pilot messages, pilot bit errors, pilot message errors, squared residual.
        self._batches: deque[tuple[int, int, int, int, float]] = deque()
        self._messages = 0

    def reset(self) -> None:
        self._batches.clear()
        self._messages = 0

    def observe(self, received: np.ndarray, sent: np.ndarray | None = None) -> MonitorStatus:
        """Add a batch of received vectors (and, for pilots, the transmitted messages)."""
        received = np.asarray(received, dtype=np.float32)
        decided = self.runtime.decode(received)
        count = int(received.shape[0])
        if sent is not None:
            sent = np.asarray(sent)
            if sent.shape != (count,):
                raise ValueError("sent must hold one message per received vector")
            reference = self.runtime.encode(sent)
            wrong_bits = popcount(sent ^ decided)
            pilots, bit_errors, message_errors = count, int(wrong_bits.sum()), int(np.count_nonzero(wrong_bits))
        else:
            reference = self.runtime.codebook[decided]
            pilots, bit_errors, message_errors = 0, 0, 0
        residual = float(np.sum((received - reference).astype(np.float64) ** 2))
        self._batches.append((count, pilots, bit_errors, message_errors, residual))
        self._messages += count
        while len(self._batches) > 1 and self._messages - self._batches[0][0] >= self.window:
            self._messages -= self._batches.popleft()[0]
        return self.status()

    def status(self) -> MonitorStatus:
        system = self.runtime.system
        messages = sum(batch[0] for batch in self._batches)
        pilots = sum(batch[1] for batch in self._batches)
        bit_errors = sum(batch[2] for batch in self._batches)
        message_errors = sum(batch[3] for batch in self._batches)
        residual = sum(batch[4] for batch in self._batches)

        estimate = None
        if messages and residual > 0.0:
            variance = residual / (messages * system.real_dims)
            estimate = -10.0 * math.log10(2.0 * float(system.bits_per_channel_use) * variance)

        ber = interval = None
        if pilots:
            ber = bit_errors / (pilots * system.k)
            # Bits of one message fail together, so messages are the independent trials: the
            # Wilson interval of the message error rate is scaled by the observed fraction of
            # wrong bits per wrong message. Without errors the BER is bounded by the MER limit.
            lo, hi = wilson_interval(message_errors, pilots)
            scale = bit_errors / (message_errors * system.k) if message_errors else 1.0
            interval = (lo * scale, min(1.0, hi * scale))

        alerts = []
        if messages >= self.min_messages:
            if pilots >= self.min_messages and interval is not None:
                if interval[0] > self.ber_factor * self.expected_ber:
                    alerts.append("ber_degraded")
            if estimate is not None and estimate < self.reference_ebn0_db - self.ebn0_drop_db:
                alerts.append("ebn0_drop")
        return MonitorStatus(
            messages=messages,
            pilot_messages=pilots,
            ber=ber,
            ber_ci=interval,
            expected_ber=self.expected_ber,
            estimated_ebn0_db=estimate,
            reference_ebn0_db=self.reference_ebn0_db,
            alerts=tuple(alerts),
        )
