"""Conversions between message indices and bit vectors.

A message ``s`` in ``{0, ..., M-1}`` is identified with the ``k = log2(M)``
bit vector of its binary expansion, most significant bit first.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

MAX_BITS = 16


def messages_to_bits(messages: np.ndarray, k: int) -> np.ndarray:
    """Return the ``(N, k)`` uint8 bit matrix of integer ``messages`` (MSB first)."""
    messages = np.asarray(messages)
    shifts = np.arange(k - 1, -1, -1, dtype=np.int64)
    return ((messages[..., None].astype(np.int64) >> shifts) & 1).astype(np.uint8)


def bits_to_messages(bits: np.ndarray) -> np.ndarray:
    """Inverse of :func:`messages_to_bits`; accepts booleans or 0/1 integers."""
    bits = np.asarray(bits)
    k = bits.shape[-1]
    weights = np.left_shift(1, np.arange(k - 1, -1, -1, dtype=np.int64))
    return bits.astype(np.int64) @ weights


@lru_cache(maxsize=1)
def _popcount_table() -> np.ndarray:
    values = np.arange(1 << MAX_BITS, dtype=np.uint32)
    table = np.zeros(values.shape, dtype=np.uint8)
    for shift in range(MAX_BITS):
        table += ((values >> shift) & 1).astype(np.uint8)
    return table


def popcount(values: np.ndarray) -> np.ndarray:
    """Number of set bits of each element; values must be below ``2**16``."""
    return _popcount_table()[np.asarray(values)]


def all_messages(k: int) -> np.ndarray:
    """All ``2**k`` message indices in increasing order."""
    return np.arange(1 << k, dtype=np.int64)
