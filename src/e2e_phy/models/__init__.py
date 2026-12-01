"""Autoencoder architectures, NumPy inference runtime and code diagnostics.

The Keras model lives in :mod:`e2e_phy.models.keras_model` and is imported only
when a model is trained.
"""

from e2e_phy.models.architecture import Architecture, DenseSpec, build_architecture
from e2e_phy.models.diagnostics import CodebookDiagnostics, antipodal_reference_distance, codebook_diagnostics
from e2e_phy.models.runtime import AutoencoderRuntime, BundleError, DenseWeights

__all__ = [
    "Architecture",
    "AutoencoderRuntime",
    "BundleError",
    "CodebookDiagnostics",
    "DenseSpec",
    "DenseWeights",
    "antipodal_reference_distance",
    "build_architecture",
    "codebook_diagnostics",
]
