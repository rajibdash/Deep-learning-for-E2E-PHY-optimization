"""Health checks of a learned code.

A transmitter that maps two messages to (almost) the same channel symbols has
lost information that no receiver can recover. This is the dominant training
failure of the narrow low-complexity layout, so every trained model is checked
for it: the model is *healthy* when the receiver recovers every message in the
absence of noise.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from e2e_phy.bits import all_messages, popcount
from e2e_phy.config import SystemConfig
from e2e_phy.models.runtime import AutoencoderRuntime

MAX_EXACT_PAIRWISE = 4096


@dataclass(frozen=True)
class CodebookDiagnostics:
    min_distance: float
    min_distance_exact: bool
    reference_distance: float
    mean_energy: float
    max_energy: float
    noise_free_message_errors: int
    noise_free_bit_errors: int

    @property
    def healthy(self) -> bool:
        return self.noise_free_message_errors == 0

    def to_dict(self) -> dict[str, float | int | bool]:
        return {**asdict(self), "healthy": self.healthy}


def antipodal_reference_distance(system: SystemConfig) -> float:
    """Minimum distance ``2 sqrt(n / k)`` of signalling every bit antipodally with equal energy.

    For ``k = 2n`` this is the distance of Gray-mapped QPSK on each channel use.
    """
    return 2.0 * math.sqrt(system.n / system.k)


def minimum_distance(codebook: np.ndarray, seed: int = 0) -> tuple[float, bool]:
    """Smallest Euclidean distance between two codewords and whether it is exact.

    Beyond ``MAX_EXACT_PAIRWISE`` codewords a random subset is searched, which
    gives an upper bound on the true minimum.
    """
    exact = codebook.shape[0] <= MAX_EXACT_PAIRWISE
    if not exact:
        chosen = np.random.default_rng(seed).choice(codebook.shape[0], MAX_EXACT_PAIRWISE, replace=False)
        codebook = codebook[np.sort(chosen)]
    points = codebook.astype(np.float64)
    squared = np.sum(points * points, axis=1)
    smallest = math.inf
    for start in range(0, points.shape[0], 512):
        stop = min(start + 512, points.shape[0])
        d2 = squared[start:stop, None] + squared[None, :] - 2.0 * points[start:stop] @ points.T
        d2[np.arange(stop - start), np.arange(start, stop)] = np.inf
        smallest = min(smallest, float(d2.min()))
    return math.sqrt(max(smallest, 0.0)), exact


def codebook_diagnostics(runtime: AutoencoderRuntime) -> CodebookDiagnostics:
    system = runtime.system
    codebook = runtime.codebook
    distance, exact = minimum_distance(codebook)
    energy = np.sum(codebook.astype(np.float64) ** 2, axis=1)
    messages = all_messages(system.k)
    wrong_bits = popcount(messages ^ runtime.decode(codebook))
    return CodebookDiagnostics(
        min_distance=distance,
        min_distance_exact=exact,
        reference_distance=antipodal_reference_distance(system),
        mean_energy=float(energy.mean()),
        max_energy=float(energy.max()),
        noise_free_message_errors=int(np.count_nonzero(wrong_bits)),
        noise_free_bit_errors=int(wrong_bits.sum()),
    )
