"""Gray-mapped BPSK and square QAM with hard and soft demodulation.

Square QAM is treated as two independent Gray-mapped PAM signals (I and Q),
BPSK as a single one. A signal is therefore a real array with one column per
real dimension, and symbols have unit average energy.
"""

from __future__ import annotations

import math

import numpy as np

MODULATION_NAMES = {2: "BPSK", 4: "QPSK", 16: "16-QAM", 64: "64-QAM", 256: "256-QAM"}


class Modulation:
    def __init__(self, order: int) -> None:
        if order not in MODULATION_NAMES:
            raise ValueError(f"unsupported modulation order {order}; choose from {sorted(MODULATION_NAMES)}")
        self.order = order
        self.name = MODULATION_NAMES[order]
        self.bits_per_symbol = order.bit_length() - 1
        self.dims_per_symbol = 1 if order == 2 else 2
        self.bits_per_dim = self.bits_per_symbol // self.dims_per_symbol
        self.levels = 1 << self.bits_per_dim
        # Level i has amplitude (2i - (L - 1)) * d and Gray label i ^ (i >> 1).
        self.half_distance = math.sqrt(3.0 / (self.dims_per_symbol * (self.levels**2 - 1)))
        index = np.arange(self.levels)
        self.amplitudes = ((2 * index - (self.levels - 1)) * self.half_distance).astype(np.float32)
        self.gray_labels = index ^ (index >> 1)
        self._index_of_label = np.argsort(self.gray_labels)
        shifts = np.arange(self.bits_per_dim - 1, -1, -1)
        self._label_bits = ((self.gray_labels[:, None] >> shifts) & 1).astype(np.uint8)
        self._weights = (1 << shifts).astype(np.int64)

    def num_dims(self, num_bits: int) -> int:
        if num_bits % self.bits_per_symbol:
            raise ValueError(f"{num_bits} bits do not fill whole {self.name} symbols")
        return num_bits // self.bits_per_dim

    def modulate(self, bits: np.ndarray) -> np.ndarray:
        """Map ``(B, L)`` bits to ``(B, L / bits_per_dim)`` real amplitudes."""
        bits = np.atleast_2d(np.asarray(bits))
        dims = self.num_dims(bits.shape[1])
        labels = bits.reshape(bits.shape[0], dims, self.bits_per_dim).astype(np.int64) @ self._weights
        return self.amplitudes[self._index_of_label[labels]]

    def hard_decisions(self, received: np.ndarray) -> np.ndarray:
        """Nearest-level decisions, returned as ``(B, dims * bits_per_dim)`` bits."""
        received = np.atleast_2d(np.asarray(received))
        index = np.floor((received / self.half_distance + self.levels) / 2.0).astype(np.int64)
        np.clip(index, 0, self.levels - 1, out=index)
        return self._label_bits[index].reshape(received.shape[0], -1)

    def llr(self, received: np.ndarray, noise_variance: float, method: str = "exact") -> np.ndarray:
        """Per-bit log-likelihood ratios ``log P(b=0 | y) / P(b=1 | y)``.

        ``method`` is ``"exact"`` (log-sum-exp over the levels) or ``"maxlog"``.
        """
        if method not in ("exact", "maxlog"):
            raise ValueError("method must be 'exact' or 'maxlog'")
        received = np.atleast_2d(np.asarray(received, dtype=np.float32))
        flat = received.reshape(-1, 1)
        exponent = -((flat - self.amplitudes[None, :]) ** 2) / np.float32(2.0 * noise_variance)
        llrs = np.empty((flat.shape[0], self.bits_per_dim), dtype=np.float32)
        for position in range(self.bits_per_dim):
            zero = self._label_bits[:, position] == 0
            llrs[:, position] = _reduce(exponent[:, zero], method) - _reduce(exponent[:, ~zero], method)
        return llrs.reshape(received.shape[0], -1)


def _reduce(values: np.ndarray, method: str) -> np.ndarray:
    peak = values.max(axis=1)
    if method == "maxlog":
        return peak
    return peak + np.log(np.exp(values - peak[:, None]).sum(axis=1))
