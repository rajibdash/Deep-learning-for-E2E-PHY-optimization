"""Batched Viterbi decoder for rate-1/n convolutional codes.

The decoder maximises the correlation ``sum_i (1 - 2 c_i) L_i`` between a
candidate codeword ``c`` and per-bit reliabilities ``L`` whose sign favours
``c_i = 0`` when positive. Feeding log-likelihood ratios gives soft-decision
decoding; feeding ``+1 / -1`` hard decisions makes the metric an affine
function of the Hamming distance and gives hard-decision decoding.
"""

from __future__ import annotations

import numpy as np

from e2e_phy.baselines.convolutional import ConvolutionalCode


class ViterbiDecoder:
    def __init__(self, code: ConvolutionalCode) -> None:
        self.code = code
        m = code.memory
        self._half = code.num_states // 2
        # Next state s has the input bit as its most significant bit and the two
        # predecessors 2j and 2j + 1 with j = s mod 2**(m-1): a radix-2 butterfly.
        j = np.arange(self._half, dtype=np.int64)
        predecessors = np.stack([2 * j, 2 * j + 1], axis=1)
        self._branch_label = (code.output[predecessors, 0], code.output[predecessors, 1])
        self._low_mask = self._half - 1
        self._shift = m - 1
        patterns = np.arange(1 << code.num_outputs, dtype=np.int64)
        shifts = np.arange(code.num_outputs - 1, -1, -1, dtype=np.int64)
        self._signs = (1.0 - 2.0 * ((patterns[:, None] >> shifts) & 1)).astype(np.float32)

    def decode(self, reliabilities: np.ndarray, terminated: bool = True) -> np.ndarray:
        """Decode ``(B, n * T)`` reliabilities to ``(B, T - m)`` bits (``(B, T)`` if not terminated)."""
        code = self.code
        reliabilities = np.atleast_2d(np.asarray(reliabilities, dtype=np.float32))
        batch = reliabilities.shape[0]
        if reliabilities.shape[1] % code.num_outputs:
            raise ValueError("number of reliabilities must be a multiple of the number of code outputs")
        steps = reliabilities.shape[1] // code.num_outputs
        if terminated and steps < code.memory:
            raise ValueError("terminated block is shorter than the code memory")

        branch = reliabilities.reshape(batch, steps, code.num_outputs) @ self._signs.T
        metric = np.full((batch, code.num_states), -np.inf)
        metric[:, 0] = 0.0
        survivors = np.empty((steps, batch, code.num_states), dtype=np.uint8)
        label0, label1 = self._branch_label
        for t in range(steps):
            step_metric = branch[:, t, :]
            pairs = metric.reshape(batch, self._half, 2)
            candidates = np.concatenate([pairs + step_metric[:, label0], pairs + step_metric[:, label1]], axis=1)
            choice = candidates[:, :, 1] > candidates[:, :, 0]
            metric = np.where(choice, candidates[:, :, 1], candidates[:, :, 0])
            survivors[t] = choice

        state = np.zeros(batch, dtype=np.int64) if terminated else metric.argmax(axis=1)
        rows = np.arange(batch)
        decoded = np.empty((batch, steps), dtype=np.uint8)
        for t in range(steps - 1, -1, -1):
            decoded[:, t] = state >> self._shift
            state = ((state & self._low_mask) << 1) | survivors[t, rows, state]
        return decoded[:, : steps - code.memory] if terminated else decoded
