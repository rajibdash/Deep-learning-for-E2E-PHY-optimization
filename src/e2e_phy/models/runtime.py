"""Framework-free inference runtime for a trained autoencoder.

The runtime holds the dense-layer weights as NumPy arrays and implements the
transmitter (messages to normalised channel symbols), the receiver network and
the comparator of Fig. 2. Evaluation, serving and monitoring all run on this
object, so the artifact that is measured is the artifact that is deployed.

A bundle on disk is a directory with ``weights.npz`` and ``model.json``; the
JSON records the system parameters, the layer layout and a SHA-256 of the
weights file that is verified on load.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from e2e_phy.bits import all_messages, bits_to_messages, messages_to_bits
from e2e_phy.config import SystemConfig, to_plain
from e2e_phy.models.architecture import Architecture, build_architecture

BUNDLE_FORMAT = "e2e_phy.autoencoder"
BUNDLE_VERSION = 1
WEIGHTS_FILE = "weights.npz"
MODEL_FILE = "model.json"
_EPSILON = 1e-12


class BundleError(ValueError):
    """Raised when a model bundle is missing, corrupt or inconsistent."""


@dataclass(frozen=True)
class DenseWeights:
    kernel: np.ndarray
    bias: np.ndarray
    activation: str


def _forward(layers: Sequence[DenseWeights], values: np.ndarray, *, final_activation: bool) -> np.ndarray:
    last = len(layers) - 1
    for index, layer in enumerate(layers):
        values = values @ layer.kernel + layer.bias
        if layer.activation == "relu":
            values = np.maximum(values, 0.0, out=values)
        elif index == last and final_activation:
            values = _activate(values, layer.activation)
    return values


def _activate(values: np.ndarray, activation: str) -> np.ndarray:
    if activation == "sigmoid":
        return 1.0 / (1.0 + np.exp(-values))
    if activation == "softmax":
        shifted = np.exp(values - values.max(axis=-1, keepdims=True))
        return shifted / shifted.sum(axis=-1, keepdims=True)
    return values


class AutoencoderRuntime:
    def __init__(
        self,
        system: SystemConfig,
        transmitter: Sequence[DenseWeights],
        receiver: Sequence[DenseWeights],
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.system = system
        self.architecture: Architecture = build_architecture(system)
        self.transmitter = tuple(_as_float32(layer) for layer in transmitter)
        self.receiver = tuple(_as_float32(layer) for layer in receiver)
        self.metadata = dict(metadata or {})
        _check_layers(self.architecture.transmitter, self.transmitter)
        _check_layers(self.architecture.receiver, self.receiver)

    # ----------------------------------------------------------------- transmitter
    @cached_property
    def codebook(self) -> np.ndarray:
        """Normalised transmit vectors of all ``M`` messages, shape ``(M, 2n)``."""
        system = self.system
        first, rest = self.transmitter[0], self.transmitter[1:]
        if system.model_type == "low_complexity":
            inputs = messages_to_bits(all_messages(system.k), system.k).astype(np.float32)
            hidden = inputs @ first.kernel + first.bias
        else:
            # A one-hot input selects one row of the first kernel.
            hidden = first.kernel + first.bias
        if first.activation == "relu":
            hidden = np.maximum(hidden, 0.0)
        raw = _forward(rest, hidden, final_activation=False) if rest else hidden
        return self._normalise(raw)

    def prepare(self) -> "AutoencoderRuntime":
        """Build the codebook now rather than on first use, e.g. before timing or concurrent serving."""
        _ = self.codebook
        return self

    def _normalise(self, raw: np.ndarray) -> np.ndarray:
        n = self.system.n
        energy = np.sum(raw.astype(np.float64) ** 2, axis=1, keepdims=True)
        if self.system.normalization == "energy":
            scaled = math.sqrt(n) * raw / np.sqrt(np.maximum(energy, _EPSILON))
        else:
            # Average-power constraint over equiprobable messages: E||x||^2 = n.
            scaled = raw * math.sqrt(n / max(float(energy.mean()), _EPSILON))
        return np.ascontiguousarray(scaled, dtype=np.float32)

    def encode(self, messages: np.ndarray) -> np.ndarray:
        """Transmit vectors ``(N, 2n)`` for integer messages in ``[0, M)``."""
        messages = np.asarray(messages)
        if not np.issubdtype(messages.dtype, np.integer):
            raise ValueError("messages must be integers")
        if messages.size and (messages.min() < 0 or messages.max() >= self.system.M):
            raise ValueError(f"messages must lie in [0, {self.system.M})")
        return self.codebook[messages]

    def encode_bits(self, bits: np.ndarray) -> np.ndarray:
        """Transmit vectors for ``(N, k)`` bit vectors."""
        bits = np.asarray(bits)
        if bits.ndim != 2 or bits.shape[1] != self.system.k:
            raise ValueError(f"bits must have shape (N, {self.system.k})")
        if not np.isin(bits, (0, 1)).all():
            raise ValueError("bits must be 0 or 1")
        return self.codebook[bits_to_messages(bits)]

    # -------------------------------------------------------------------- receiver
    def _received(self, received: np.ndarray) -> np.ndarray:
        received = np.asarray(received, dtype=np.float32)
        if received.ndim != 2 or received.shape[1] != self.system.real_dims:
            raise ValueError(f"received must have shape (N, {self.system.real_dims})")
        return received

    def receiver_logits(self, received: np.ndarray) -> np.ndarray:
        """Pre-activation outputs of the last receiver layer."""
        return _forward(self.receiver, self._received(received), final_activation=False)

    def soft_outputs(self, received: np.ndarray) -> np.ndarray:
        """Sigmoid bit probabilities ``(N, k)`` or softmax message probabilities ``(N, M)``."""
        return _forward(self.receiver, self._received(received), final_activation=True)

    def decode(self, received: np.ndarray) -> np.ndarray:
        """Estimated messages. Thresholding the sigmoid at 0.5 equals a sign test on the logit."""
        logits = self.receiver_logits(received)
        if self.system.model_type == "low_complexity":
            return bits_to_messages(logits >= 0.0)
        return logits.argmax(axis=1).astype(np.int64)

    def decode_bits(self, received: np.ndarray) -> np.ndarray:
        """Estimated bit vectors ``(N, k)``: the comparator output of Fig. 2."""
        logits = self.receiver_logits(received)
        if self.system.model_type == "low_complexity":
            return (logits >= 0.0).astype(np.uint8)
        return messages_to_bits(logits.argmax(axis=1), self.system.k)

    # ----------------------------------------------------------------- persistence
    @property
    def parameter_count(self) -> int:
        return sum(layer.kernel.size + layer.bias.size for layer in self.transmitter + self.receiver)

    def _arrays(self) -> dict[str, np.ndarray]:
        arrays: dict[str, np.ndarray] = {}
        for spec, layer in zip(self.architecture.dense_layers, self.transmitter + self.receiver, strict=True):
            arrays[f"{spec.name}.kernel"] = layer.kernel
            arrays[f"{spec.name}.bias"] = layer.bias
        return arrays

    def save(self, directory: str | Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        weights_path = directory / WEIGHTS_FILE
        with open(weights_path, "wb") as handle:
            np.savez(handle, **self._arrays())
        document = {
            "format": BUNDLE_FORMAT,
            "format_version": BUNDLE_VERSION,
            "system": to_plain(self.system),
            "layers": [
                {"name": s.name, "inputs": s.inputs, "units": s.units, "activation": s.activation}
                for s in self.architecture.dense_layers
            ],
            "parameters": self.parameter_count,
            "weights_sha256": file_sha256(weights_path),
            "metadata": to_plain(self.metadata),
        }
        (directory / MODEL_FILE).write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return directory

    @classmethod
    def load(cls, directory: str | Path) -> "AutoencoderRuntime":
        directory = Path(directory)
        model_path, weights_path = directory / MODEL_FILE, directory / WEIGHTS_FILE
        if not model_path.is_file() or not weights_path.is_file():
            raise BundleError(f"{directory} is not a model bundle ({MODEL_FILE} and {WEIGHTS_FILE} required)")
        try:
            document = json.loads(model_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise BundleError(f"{model_path} is not valid JSON") from exc
        if document.get("format") != BUNDLE_FORMAT or document.get("format_version") != BUNDLE_VERSION:
            raise BundleError(f"unsupported bundle format in {model_path}")
        if file_sha256(weights_path) != document.get("weights_sha256"):
            raise BundleError(f"checksum mismatch for {weights_path}")
        try:
            system = SystemConfig(**document["system"])
        except (KeyError, TypeError, ValueError) as exc:
            raise BundleError(f"invalid system description in {model_path}: {exc}") from exc
        architecture = build_architecture(system)
        with np.load(weights_path, allow_pickle=False) as arrays:
            try:
                layers = [
                    DenseWeights(arrays[f"{spec.name}.kernel"], arrays[f"{spec.name}.bias"], spec.activation)
                    for spec in architecture.dense_layers
                ]
            except KeyError as exc:
                raise BundleError(f"missing array {exc} in {weights_path}") from exc
        split = len(architecture.transmitter)
        try:
            return cls(system, layers[:split], layers[split:], document.get("metadata"))
        except ValueError as exc:
            raise BundleError(str(exc)) from exc


def _as_float32(layer: DenseWeights) -> DenseWeights:
    return DenseWeights(
        np.ascontiguousarray(layer.kernel, dtype=np.float32),
        np.ascontiguousarray(layer.bias, dtype=np.float32),
        layer.activation,
    )


def _check_layers(specs: Sequence[Any], layers: Sequence[DenseWeights]) -> None:
    if len(specs) != len(layers):
        raise ValueError(f"expected {len(specs)} dense layers, got {len(layers)}")
    for spec, layer in zip(specs, layers, strict=True):
        if layer.kernel.shape != (spec.inputs, spec.units) or layer.bias.shape != (spec.units,):
            raise ValueError(
                f"layer {spec.name}: expected kernel {(spec.inputs, spec.units)} and bias {(spec.units,)}, "
                f"got {layer.kernel.shape} and {layer.bias.shape}"
            )
        if layer.activation != spec.activation:
            raise ValueError(f"layer {spec.name}: expected activation {spec.activation}, got {layer.activation}")
        if not (np.isfinite(layer.kernel).all() and np.isfinite(layer.bias).all()):
            raise ValueError(f"layer {spec.name} contains non-finite weights")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
