"""Measured processing time of the NumPy implementations in this package.

These are wall-clock timings of two specific software implementations on the
machine that runs them: a batched matrix-product autoencoder and a Viterbi
decoder whose trellis recursion is a Python loop. They show what the serving
path costs here. They are not evidence about optimised or hardware
implementations; for an implementation-independent comparison use the
operation counts in :mod:`e2e_phy.complexity.counts`.
"""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np

from e2e_phy.baselines.system import ConventionalSystem
from e2e_phy.baselines.viterbi import ViterbiDecoder
from e2e_phy.channels.awgn import noise_std
from e2e_phy.models.runtime import AutoencoderRuntime


def _best_time(function: Callable[[], Any], repeats: int) -> float:
    best = float("inf")
    for _ in range(repeats):
        started = time.perf_counter()
        function()
        best = min(best, time.perf_counter() - started)
    return best


def measure_latency(
    runtime: AutoencoderRuntime,
    chain: ConventionalSystem | None = None,
    *,
    block_length_bits: int = 800,
    ebn0_db: float = 5.0,
    repeats: int = 20,
    seed: int = 0,
) -> dict[str, Any]:
    """Best-of-``repeats`` time to process one message and one block of information bits."""
    system = runtime.system
    rng = np.random.default_rng(seed)
    per_block = system.messages_per_block(block_length_bits)
    std = np.float32(noise_std(ebn0_db, float(system.bits_per_channel_use)))
    runtime.prepare()  # build the lookup table outside the timed region

    def workload(count: int) -> tuple[np.ndarray, np.ndarray]:
        messages = rng.integers(0, system.M, size=count)
        received = runtime.encode(messages) + std * rng.standard_normal((count, system.real_dims), dtype=np.float32)
        return messages, received

    one_message, one_received = workload(1)
    block_messages, block_received = workload(per_block)
    result: dict[str, Any] = {
        "block_length_bits": block_length_bits,
        "messages_per_block": per_block,
        "autoencoder": {
            "encode_one_message_us": 1e6 * _best_time(lambda: runtime.encode(one_message), repeats),
            "decode_one_message_us": 1e6 * _best_time(lambda: runtime.decode(one_received), repeats),
            "encode_block_us": 1e6 * _best_time(lambda: runtime.encode(block_messages), repeats),
            "decode_block_us": 1e6 * _best_time(lambda: runtime.decode(block_received), repeats),
        },
    }
    if chain is not None and chain.code is not None:
        decoder = ViterbiDecoder(chain.code)
        info = rng.integers(0, 2, size=(1, chain.info_block_length), dtype=np.uint8)
        signal = chain.transmit(info)
        variance = float(noise_std(ebn0_db, float(chain.bits_per_channel_use)) ** 2)
        received = signal + np.float32(np.sqrt(variance)) * rng.standard_normal(signal.shape, dtype=np.float32)
        viterbi_repeats = max(3, repeats // 5)
        result["conventional"] = {
            "encode_block_us": 1e6 * _best_time(lambda: chain.transmit(info), viterbi_repeats),
            "decode_block_hard_us": 1e6
            * _best_time(lambda: chain.receive(received, variance, "hard", decoder), viterbi_repeats),
            "decode_block_soft_us": 1e6
            * _best_time(lambda: chain.receive(received, variance, "soft", decoder), viterbi_repeats),
        }
    return result
