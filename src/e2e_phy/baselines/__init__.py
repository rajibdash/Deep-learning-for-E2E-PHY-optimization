"""Conventional coded baseline: convolutional code, Gray modulation, Viterbi decoding."""

from e2e_phy.baselines.convolutional import ConvolutionalCode
from e2e_phy.baselines.modulation import Modulation
from e2e_phy.baselines.system import (
    ConventionalSystem,
    build_conventional_system,
    simulate_chain,
    simulate_conventional,
    uncoded_reference,
)
from e2e_phy.baselines.theory import antipodal_ber, q_function, uncoded_ber, uncoded_ber_curve
from e2e_phy.baselines.viterbi import ViterbiDecoder

__all__ = [
    "ConventionalSystem",
    "ConvolutionalCode",
    "Modulation",
    "ViterbiDecoder",
    "antipodal_ber",
    "build_conventional_system",
    "q_function",
    "simulate_chain",
    "simulate_conventional",
    "uncoded_ber",
    "uncoded_ber_curve",
    "uncoded_reference",
]
