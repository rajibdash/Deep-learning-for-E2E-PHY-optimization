"""Rate-1/n binary convolutional codes.

A code is defined by its constraint length ``K`` and ``n`` generator
polynomials written in octal, with the most significant bit multiplying the
current input bit. The encoder state is the ``m = K - 1`` most recent input
bits with the newest bit in the most significant position.
"""

from __future__ import annotations

import heapq
from fractions import Fraction
from typing import Sequence

import numpy as np


class ConvolutionalCode:
    def __init__(self, generators: Sequence[int], constraint_length: int) -> None:
        generators = tuple(int(g) for g in generators)
        if constraint_length < 2:
            raise ValueError("constraint_length must be >= 2")
        if len(generators) < 2:
            raise ValueError("a rate-1/n code needs at least two generators")
        if len(generators) > 8:
            raise ValueError("at most eight generators are supported")
        for g in generators:
            if not 0 < g < (1 << constraint_length):
                raise ValueError(f"generator {oct(g)} does not fit constraint length {constraint_length}")
        self.generators = generators
        self.constraint_length = constraint_length
        self.memory = constraint_length - 1
        self.num_outputs = len(generators)
        self.num_states = 1 << self.memory
        self.rate = Fraction(1, self.num_outputs)

        states = np.arange(self.num_states, dtype=np.int64)
        self.next_state = np.empty((self.num_states, 2), dtype=np.int64)
        self.output_bits = np.empty((self.num_states, 2, self.num_outputs), dtype=np.uint8)
        for u in (0, 1):
            register = (u << self.memory) | states
            self.next_state[:, u] = register >> 1
            for j, g in enumerate(generators):
                self.output_bits[:, u, j] = _parity(register & g)
        weights = 1 << np.arange(self.num_outputs - 1, -1, -1, dtype=np.int64)
        # Branch label as an integer in [0, 2**n) with the first output bit most significant.
        self.output = self.output_bits.astype(np.int64) @ weights

    def encode(self, bits: np.ndarray, terminate: bool = True) -> np.ndarray:
        """Encode a batch ``(B, K_info)`` of blocks from the all-zero state.

        With ``terminate`` the encoder is driven back to the all-zero state by
        ``memory`` tail bits, giving ``n * (K_info + memory)`` coded bits.
        """
        bits = np.atleast_2d(np.asarray(bits, dtype=np.uint8))
        batch = bits.shape[0]
        m = self.memory
        tail = m if terminate else 0
        padded = np.zeros((batch, m + bits.shape[1] + tail), dtype=np.uint8)
        padded[:, m : m + bits.shape[1]] = bits
        steps = bits.shape[1] + tail
        coded = np.zeros((batch, steps, self.num_outputs), dtype=np.uint8)
        for j, g in enumerate(self.generators):
            for delay in range(self.constraint_length):
                if (g >> (self.memory - delay)) & 1:
                    coded[:, :, j] ^= padded[:, m - delay : m - delay + steps]
        return coded.reshape(batch, steps * self.num_outputs)

    def coded_length(self, info_bits: int, terminate: bool = True) -> int:
        return self.num_outputs * (info_bits + (self.memory if terminate else 0))

    def free_distance(self) -> int:
        """Minimum Hamming weight of a path that leaves and re-enters the zero state."""
        weight = self.output_bits.sum(axis=2).astype(np.int64)
        start = int(self.next_state[0, 1])
        best = {start: int(weight[0, 1])}
        queue = [(best[start], start)]
        while queue:
            distance, state = heapq.heappop(queue)
            if state == 0:
                return distance
            if distance > best.get(state, distance):
                continue
            for u in (0, 1):
                nxt = int(self.next_state[state, u])
                candidate = distance + int(weight[state, u])
                if candidate < best.get(nxt, candidate + 1):
                    best[nxt] = candidate
                    heapq.heappush(queue, (candidate, nxt))
        raise RuntimeError("catastrophic or disconnected trellis")


def _parity(values: np.ndarray) -> np.ndarray:
    values = values.copy()
    parity = np.zeros(values.shape, dtype=np.uint8)
    while values.any():
        parity ^= (values & 1).astype(np.uint8)
        values >>= 1
    return parity
