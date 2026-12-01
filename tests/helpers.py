"""Helpers shared by the tests.

``build_antipodal_runtime`` builds, by hand, weights for the low-complexity
layout that signal every bit antipodally on its own real dimension. Its exact
error rate is ``Q(sqrt(2 Eb/N0))``, which gives the simulator a closed-form
target without any training.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from e2e_phy.config import SystemConfig
from e2e_phy.models.runtime import AutoencoderRuntime, DenseWeights

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = REPO_ROOT / "configs"


def build_antipodal_runtime(k: int = 8) -> AutoencoderRuntime:
    """Low-complexity model with k = 2n (R = 1/2, 16-QAM equivalent) that maps bit b to (2b - 1) / sqrt(2)."""
    system = SystemConfig(model_type="low_complexity", k=k, code_rate="1/2", modulation_order=16)
    assert system.real_dims == k and system.n_coded == 2 * k
    eye = np.eye(k, dtype=np.float32)
    zero = np.zeros((k, k), dtype=np.float32)
    transmitter = [
        DenseWeights(np.hstack([eye, zero]), np.zeros(2 * k), "relu"),
        DenseWeights(np.vstack([eye, zero]), np.zeros(k), "relu"),
        DenseWeights(eye, np.zeros(k), "relu"),
        DenseWeights(2.0 * eye, -np.ones(k), "linear"),
    ]
    # The receiver keeps its ReLU layer in the linear range with a large bias and removes it again.
    receiver = [
        DenseWeights(eye, np.full(k, 10.0), "relu"),
        DenseWeights(np.hstack([eye, zero]), np.concatenate([np.full(k, -10.0), np.zeros(k)]), "linear"),
        DenseWeights(np.vstack([eye, zero]), np.zeros(k), "sigmoid"),
    ]
    return AutoencoderRuntime(system, transmitter, receiver)
