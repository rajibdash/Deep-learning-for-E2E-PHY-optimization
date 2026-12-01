"""Closed-form error rates of uncoded transmission over AWGN."""

from __future__ import annotations

import math
from typing import Iterable

from e2e_phy.baselines.modulation import Modulation


def q_function(x: float) -> float:
    """Gaussian tail probability ``Q(x) = P(N(0, 1) > x)``."""
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def uncoded_ber(modulation_order: int, ebn0_db: float) -> float:
    """Exact bit error rate of Gray-mapped BPSK or square QAM with nearest-level detection.

    Each real dimension carries a Gray-mapped PAM signal, so the result is the
    average, over transmitted levels and decision regions, of the fraction of
    label bits that differ.
    """
    modulation = Modulation(modulation_order)
    ebn0 = 10.0 ** (ebn0_db / 10.0)
    sigma = math.sqrt(1.0 / (2.0 * modulation.bits_per_symbol * ebn0))
    d = modulation.half_distance
    levels = modulation.levels
    total = 0.0
    for sent in range(levels):
        amplitude = (2 * sent - (levels - 1)) * d
        for decided in range(levels):
            if decided == sent:
                continue
            lower = -math.inf if decided == 0 else (2 * decided - levels) * d
            upper = math.inf if decided == levels - 1 else (2 * decided - levels + 2) * d
            probability = q_function((lower - amplitude) / sigma) - q_function((upper - amplitude) / sigma)
            differing = bin(int(modulation.gray_labels[sent] ^ modulation.gray_labels[decided])).count("1")
            total += probability * differing
    return total / (levels * modulation.bits_per_dim)


def uncoded_ber_curve(modulation_order: int, ebn0_db: Iterable[float]) -> list[float]:
    return [uncoded_ber(modulation_order, value) for value in ebn0_db]


def antipodal_ber(ebn0_db: float) -> float:
    """``Q(sqrt(2 Eb/N0))``: uncoded BPSK, and QPSK per bit."""
    return q_function(math.sqrt(2.0 * 10.0 ** (ebn0_db / 10.0)))


def independent_error_rate(per_bit_error_rate: float, num_bits: int) -> float:
    """Probability that at least one of ``num_bits`` independent bits is wrong."""
    return -math.expm1(num_bits * math.log1p(-per_bit_error_rate))
