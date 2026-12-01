"""Monte Carlo simulation of the conventional system of Fig. 1.

Chain: information block -> convolutional encoder -> Gray modulator -> AWGN ->
demodulator (hard decisions or LLRs) -> Viterbi decoder.

``Eb`` is the transmitted energy per *information* bit, so the tail bits that
terminate the trellis and any padding to a whole symbol are paid for: with
``K`` information bits carried by ``S`` unit-energy symbols the noise variance
per real dimension is ``1 / (2 (K / S) Eb/N0)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Sequence

import numpy as np

from e2e_phy.baselines.convolutional import ConvolutionalCode
from e2e_phy.baselines.modulation import Modulation
from e2e_phy.baselines.theory import uncoded_ber_curve
from e2e_phy.baselines.viterbi import ViterbiDecoder
from e2e_phy.channels.awgn import noise_variance
from e2e_phy.config import ConventionalConfig, SystemConfig
from e2e_phy.seeding import point_rng
from e2e_phy.simulation.metrics import Curve, ErrorCounter, PointResult, theory_curve


@dataclass(frozen=True)
class ConventionalSystem:
    """A coded (or, with ``code=None``, uncoded) transmission chain."""

    modulation: Modulation
    info_block_length: int
    code: ConvolutionalCode | None = None
    terminate: bool = True
    llr_method: str = "exact"

    @property
    def coded_length(self) -> int:
        if self.code is None:
            return self.info_block_length
        return self.code.coded_length(self.info_block_length, self.terminate)

    @property
    def padded_length(self) -> int:
        """Coded length rounded up to a whole number of modulation symbols."""
        per_symbol = self.modulation.bits_per_symbol
        return -(-self.coded_length // per_symbol) * per_symbol

    @property
    def num_symbols(self) -> int:
        return self.padded_length // self.modulation.bits_per_symbol

    @property
    def bits_per_channel_use(self) -> Fraction:
        """Information bits per transmitted symbol, including tail and padding overhead."""
        return Fraction(self.info_block_length, self.num_symbols)

    def transmit(self, info_bits: np.ndarray) -> np.ndarray:
        coded = info_bits if self.code is None else self.code.encode(info_bits, self.terminate)
        if self.padded_length != coded.shape[1]:
            padded = np.zeros((coded.shape[0], self.padded_length), dtype=np.uint8)
            padded[:, : coded.shape[1]] = coded
            coded = padded
        return self.modulation.modulate(coded)

    def receive(
        self,
        received: np.ndarray,
        noise_var: float,
        decision: str,
        decoder: ViterbiDecoder | None = None,
    ) -> np.ndarray:
        if decision == "hard":
            hard = self.modulation.hard_decisions(received)[:, : self.coded_length]
            if self.code is None:
                return hard
            reliabilities = 1.0 - 2.0 * hard.astype(np.float32)
        elif decision == "soft":
            reliabilities = self.modulation.llr(received, noise_var, self.llr_method)[:, : self.coded_length]
            if self.code is None:
                return (reliabilities < 0).astype(np.uint8)
        else:
            raise ValueError("decision must be 'hard' or 'soft'")
        decoder = decoder or ViterbiDecoder(self.code)
        return decoder.decode(reliabilities, terminated=self.terminate)


def build_conventional_system(system: SystemConfig, conventional: ConventionalConfig) -> ConventionalSystem:
    """The conventional equivalent of an autoencoder configuration."""
    code = ConvolutionalCode(conventional.generators_for(system.code_rate), conventional.constraint_length)
    return ConventionalSystem(
        modulation=Modulation(system.modulation_order),
        info_block_length=conventional.info_block_length,
        code=code,
        terminate=conventional.terminate,
        llr_method=conventional.llr,
    )


def simulate_chain(
    chain: ConventionalSystem,
    ebn0_db: Sequence[float],
    decision: str,
    *,
    num_bits: int,
    seed: int,
    batch_blocks: int = 500,
    target_bit_errors: int = 0,
    max_bits: int | None = None,
    name: str = "conventional",
    label: str = "conventional",
    progress: Callable[[str], None] | None = None,
) -> Curve:
    """Estimate BER and BLER of ``chain`` at each Eb/N0."""
    block = chain.info_block_length
    decoder = ViterbiDecoder(chain.code) if chain.code is not None else None
    min_blocks = -(-num_bits // block)
    max_blocks = max(min_blocks, -(-(max_bits or num_bits) // block))
    points = []
    for value in ebn0_db:
        rng = point_rng(seed, value)
        variance = noise_variance(value, float(chain.bits_per_channel_use))
        std = np.float32(np.sqrt(variance))
        counter = ErrorCounter(bits_per_unit=block)
        while counter.units < min_blocks or (counter.bit_errors < target_bit_errors and counter.units < max_blocks):
            remaining = (min_blocks if counter.units < min_blocks else max_blocks) - counter.units
            batch = min(batch_blocks, remaining)
            info = rng.integers(0, 2, size=(batch, block), dtype=np.uint8)
            signal = chain.transmit(info)
            received = signal + std * rng.standard_normal(signal.shape, dtype=np.float32)
            decoded = chain.receive(received, variance, decision, decoder)
            counter.update((decoded != info).sum(axis=1))
        points.append(
            PointResult(
                ebn0_db=float(value),
                ber=counter.ber,
                ber_ci=counter.ber_interval(),
                bits=counter.bits,
                bit_errors=counter.bit_errors,
                bler=counter.unit_error_rate,
                bler_ci=counter.unit_interval(),
                blocks=counter.units,
                block_errors=counter.unit_errors,
            )
        )
        if progress is not None:
            progress(
                f"{name} Eb/N0={value:g} dB BER={counter.ber:.3e} ({counter.bit_errors} errors, {counter.bits} bits)"
            )
    meta = {
        "decision": decision,
        "modulation": chain.modulation.name,
        "info_block_length": block,
        "coded": chain.code is not None,
        "seed": seed,
    }
    if chain.code is not None:
        meta.update(
            generators_octal=[oct(g) for g in chain.code.generators],
            constraint_length=chain.code.constraint_length,
            terminated=chain.terminate,
            llr=chain.llr_method,
        )
    return Curve(name=name, label=label, kind="simulation", points=tuple(points), meta=meta)


def simulate_conventional(
    system: SystemConfig,
    conventional: ConventionalConfig,
    ebn0_db: Sequence[float],
    *,
    progress: Callable[[str], None] | None = None,
) -> list[Curve]:
    """Hard/soft-decision coded curves plus the closed-form uncoded reference."""
    chain = build_conventional_system(system, conventional)
    rate = f"{system.code_rate.numerator}/{system.code_rate.denominator}"
    curves = []
    for decision in conventional.decisions:
        curves.append(
            simulate_chain(
                chain,
                ebn0_db,
                decision,
                num_bits=conventional.num_bits,
                seed=conventional.seed,
                batch_blocks=conventional.batch_blocks,
                target_bit_errors=conventional.target_bit_errors,
                max_bits=conventional.max_bits,
                name=f"cc_{decision}",
                label=f"R={rate} {decision} decoding CC, {chain.modulation.name}",
                progress=progress,
            )
        )
    curves.append(uncoded_reference(system.modulation_order, ebn0_db))
    return curves


def uncoded_reference(modulation_order: int, ebn0_db: Sequence[float]) -> Curve:
    name = Modulation(modulation_order).name
    return theory_curve("uncoded", f"{name} uncoded", ebn0_db, uncoded_ber_curve(modulation_order, ebn0_db))
