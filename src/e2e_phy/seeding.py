"""Reproducible random streams.

Every Eb/N0 point draws from its own stream derived from ``(seed, Eb/N0)``, so
a point's result does not depend on which other points are simulated.
"""

from __future__ import annotations

import numpy as np

_EBN0_OFFSET_MDB = 1_000_000


def point_rng(seed: int, ebn0_db: float, stream: int = 0) -> np.random.Generator:
    """Generator for one operating point; ``stream`` separates independent uses."""
    key = int(round(float(ebn0_db) * 1000.0)) + _EBN0_OFFSET_MDB
    if key < 0:
        raise ValueError("Eb/N0 below -1000 dB is not supported")
    return np.random.default_rng(np.random.SeedSequence([int(seed), key, int(stream)]))


def named_rng(seed: int, name: str) -> np.random.Generator:
    """Generator for a named purpose, e.g. ``named_rng(seed, "training-data")``."""
    return np.random.default_rng(np.random.SeedSequence([int(seed), *name.encode("utf-8")]))
