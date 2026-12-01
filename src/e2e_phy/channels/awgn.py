"""AWGN channel and the Eb/N0 to noise-variance mapping used throughout.

Transmit vectors are real with ``2n`` components (I and Q of ``n`` complex
channel uses) and energy ``||x||^2 = n``, i.e. unit energy per complex channel
use. With ``k`` information bits per message the energy per bit is
``Eb = n / k`` and the noise variance per real dimension is ``N0 / 2``, hence

    beta = 1 / (2 * (k / n) * Eb/N0).

``k / n`` is the number of information bits per complex channel use. It equals
``R`` in Section III-A of the paper (``beta = (2 R Eb/N0)^-1``) and
``R * k_mod`` in Section III-B (``beta = (2 R k_mod Eb/N0)^-1``). The same
expression holds for a conventional system with unit-energy symbols.
"""

from __future__ import annotations

import math

import numpy as np


def db_to_linear(value_db: float) -> float:
    return 10.0 ** (float(value_db) / 10.0)


def noise_variance(ebn0_db: float, bits_per_channel_use: float) -> float:
    """Noise variance ``beta`` per real dimension for unit energy per complex channel use."""
    if bits_per_channel_use <= 0:
        raise ValueError("bits_per_channel_use must be positive")
    return 1.0 / (2.0 * float(bits_per_channel_use) * db_to_linear(ebn0_db))


def noise_std(ebn0_db: float, bits_per_channel_use: float) -> float:
    return math.sqrt(noise_variance(ebn0_db, bits_per_channel_use))


class AWGNChannel:
    """Memoryless real AWGN channel ``y = x + w`` with ``w ~ N(0, beta)`` per dimension."""

    def __init__(self, bits_per_channel_use: float) -> None:
        if bits_per_channel_use <= 0:
            raise ValueError("bits_per_channel_use must be positive")
        self.bits_per_channel_use = float(bits_per_channel_use)

    def noise_variance(self, ebn0_db: float) -> float:
        return noise_variance(ebn0_db, self.bits_per_channel_use)

    def __call__(self, x: np.ndarray, ebn0_db: float, rng: np.random.Generator) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        std = np.float32(math.sqrt(self.noise_variance(ebn0_db)))
        return x + std * rng.standard_normal(x.shape, dtype=np.float32)
