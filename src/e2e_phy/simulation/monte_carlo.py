"""Monte Carlo evaluation of an autoencoder over the AWGN channel.

For every Eb/N0 the simulator draws uniform random messages, looks up their
transmit vectors, adds noise of variance ``beta = 1 / (2 (k/n) Eb/N0)`` per real
dimension and decodes. Three error rates are reported:

* BER  - fraction of wrong information bits,
* MER  - fraction of wrong messages,
* BLER - fraction of blocks of ``ceil(K / k)`` consecutive messages (``K``
  information bits, as in the conventional system) with at least one wrong message.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from e2e_phy.bits import popcount
from e2e_phy.channels.awgn import noise_std
from e2e_phy.config import EvaluationConfig
from e2e_phy.models.runtime import AutoencoderRuntime
from e2e_phy.seeding import point_rng
from e2e_phy.simulation.metrics import Curve, ErrorCounter, PointResult, wilson_interval


def autoencoder_label(runtime: AutoencoderRuntime) -> str:
    system = runtime.system
    rate = f"{system.code_rate.numerator}/{system.code_rate.denominator}"
    return f"Autoencoder: M={system.M}, R={rate}, Mmod={system.modulation_order}"


def simulate_autoencoder(
    runtime: AutoencoderRuntime,
    ebn0_db: Sequence[float],
    *,
    num_messages: int,
    seed: int,
    batch_size: int = 100_000,
    block_length_bits: int = 800,
    target_bit_errors: int = 0,
    max_messages: int | None = None,
    name: str = "autoencoder",
    label: str | None = None,
    progress: Callable[[str], None] | None = None,
) -> Curve:
    system = runtime.system
    per_block = system.messages_per_block(block_length_bits)
    batch = max(per_block, batch_size // per_block * per_block)
    min_messages = -(-num_messages // per_block) * per_block
    limit = max(min_messages, -(-(max_messages or num_messages) // per_block) * per_block)
    codebook = runtime.codebook
    bits_per_use = float(system.bits_per_channel_use)

    points = []
    for value in ebn0_db:
        rng = point_rng(seed, value)
        std = np.float32(noise_std(value, bits_per_use))
        counter = ErrorCounter(bits_per_unit=system.k)
        blocks = block_errors = 0
        while counter.units < min_messages or (counter.bit_errors < target_bit_errors and counter.units < limit):
            remaining = (min_messages if counter.units < min_messages else limit) - counter.units
            size = min(batch, remaining)
            sent = rng.integers(0, system.M, size=size)
            received = codebook[sent] + std * rng.standard_normal((size, system.real_dims), dtype=np.float32)
            wrong_bits = popcount(sent ^ runtime.decode(received))
            counter.update(wrong_bits)
            blocks += size // per_block
            block_errors += int(np.count_nonzero(wrong_bits.reshape(-1, per_block).any(axis=1)))
        points.append(
            PointResult(
                ebn0_db=float(value),
                ber=counter.ber,
                ber_ci=counter.ber_interval(),
                bits=counter.bits,
                bit_errors=counter.bit_errors,
                bler=block_errors / blocks,
                bler_ci=wilson_interval(block_errors, blocks),
                blocks=blocks,
                block_errors=block_errors,
                mer=counter.unit_error_rate,
                mer_ci=counter.unit_interval(),
                messages=counter.units,
                message_errors=counter.unit_errors,
            )
        )
        if progress is not None:
            progress(
                f"{name} Eb/N0={value:g} dB BER={counter.ber:.3e} MER={counter.unit_error_rate:.3e} "
                f"({counter.bit_errors} bit errors, {counter.units} messages)"
            )
    meta = {
        "seed": seed,
        "block_length_bits": block_length_bits,
        "messages_per_block": per_block,
        "system": system.tag,
    }
    return Curve(
        name=name,
        label=label or autoencoder_label(runtime),
        kind="simulation",
        points=tuple(points),
        meta=meta,
    )


def evaluate_autoencoder(
    runtime: AutoencoderRuntime,
    evaluation: EvaluationConfig,
    *,
    progress: Callable[[str], None] | None = None,
) -> Curve:
    """Evaluate ``runtime`` as specified by an :class:`EvaluationConfig`."""
    return simulate_autoencoder(
        runtime,
        evaluation.ebn0_db,
        num_messages=evaluation.num_messages,
        seed=evaluation.seed,
        batch_size=evaluation.batch_size,
        block_length_bits=evaluation.block_length_bits,
        target_bit_errors=evaluation.target_bit_errors,
        max_messages=evaluation.max_messages,
        progress=progress,
    )


def quick_error_rates(
    runtime: AutoencoderRuntime, ebn0_db: float, num_messages: int, seed: int = 0
) -> tuple[float, float]:
    """BER and MER at a single Eb/N0 from one fixed-seed batch; used for training diagnostics."""
    system = runtime.system
    rng = point_rng(seed, ebn0_db, stream=1)
    std = np.float32(noise_std(ebn0_db, float(system.bits_per_channel_use)))
    sent = rng.integers(0, system.M, size=num_messages)
    received = runtime.codebook[sent] + std * rng.standard_normal((num_messages, system.real_dims), dtype=np.float32)
    wrong_bits = popcount(sent ^ runtime.decode(received))
    return float(wrong_bits.sum()) / (num_messages * system.k), float(np.count_nonzero(wrong_bits)) / num_messages
