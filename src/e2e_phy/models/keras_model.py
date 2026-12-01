"""Keras implementation of the two autoencoders, used for training only.

The model follows :mod:`e2e_phy.models.architecture`. It is written against
``keras.ops`` and ``keras.random`` (Keras 3) and has been exercised with the
TensorFlow backend.

Initialisation
--------------
``keras_default`` keeps Glorot-uniform kernels and zero biases. With it the
low-complexity layout rarely trains: its ReLU layers are exactly as wide as the
signal (``2n``), a zero-bias unit is inactive for about half of the messages,
and whatever a unit discards cannot be recovered by a later layer, so the
transmitter starts many-to-one and the optimiser gets stuck with one or two
information bits lost.

``data_dependent`` starts the network in its linear regime instead. Kernels are
orthogonal; each ReLU bias is set from the finite set of all messages so that
every unit is active for every message; the bias of the last transmitter layer
centres the codebook; the first receiver layer is kept active for codewords
plus three noise standard deviations. The transmitter is then one-to-one from
the first step and every bit has a gradient path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import keras
import numpy as np
from keras import layers, ops

from e2e_phy.bits import all_messages, messages_to_bits
from e2e_phy.config import SystemConfig
from e2e_phy.models.architecture import Architecture, DenseSpec, build_architecture
from e2e_phy.models.runtime import AutoencoderRuntime, DenseWeights

_EPSILON = 1e-12
_RECEIVER_NOISE_MARGIN = 3.0
_ACTIVE_MARGIN = 0.1


class OneHot(layers.Layer):
    """Integer message index to one-hot vector of length ``depth``."""

    def __init__(self, depth: int, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.depth = depth

    def call(self, inputs):
        return ops.one_hot(ops.cast(inputs, "int32"), self.depth, dtype=self.compute_dtype)

    def compute_output_shape(self, input_shape):
        return (*input_shape, self.depth)

    def get_config(self):
        return {**super().get_config(), "depth": self.depth}


class EnergyNormalization(layers.Layer):
    """Transmit energy constraint for ``n`` complex channel uses.

    ``energy`` scales every message to ``||x||^2 = n``. ``average_power``
    scales the batch so that the mean of ``||x||^2`` is ``n``.
    """

    def __init__(self, num_channel_uses: int, mode: str = "energy", **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if mode not in ("energy", "average_power"):
            raise ValueError("mode must be 'energy' or 'average_power'")
        self.num_channel_uses = num_channel_uses
        self.mode = mode

    def call(self, inputs):
        energy = ops.sum(ops.square(inputs), axis=-1, keepdims=True)
        if self.mode == "average_power":
            energy = ops.mean(energy)
        return inputs * ops.sqrt(self.num_channel_uses / ops.maximum(energy, _EPSILON))

    def get_config(self):
        return {**super().get_config(), "num_channel_uses": self.num_channel_uses, "mode": self.mode}


class AWGNNoise(layers.Layer):
    """Adds zero-mean Gaussian noise of standard deviation ``stddev`` on every call."""

    def __init__(self, stddev: float, seed: int | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.stddev = float(stddev)
        self.seed = seed
        self.seed_generator = keras.random.SeedGenerator(seed)

    def call(self, inputs):
        noise = keras.random.normal(ops.shape(inputs), stddev=self.stddev, dtype=inputs.dtype, seed=self.seed_generator)
        return inputs + noise

    def get_config(self):
        return {**super().get_config(), "stddev": self.stddev, "seed": self.seed}


@dataclass
class KerasAutoencoder:
    system: SystemConfig
    architecture: Architecture
    model: keras.Model
    transmitter_layers: list[layers.Dense]
    receiver_layers: list[layers.Dense]
    initialization: str

    def to_runtime(self, metadata: dict[str, Any] | None = None) -> AutoencoderRuntime:
        """Snapshot the current weights into a NumPy runtime."""

        def snapshot(specs: tuple[DenseSpec, ...], dense: list[layers.Dense]) -> list[DenseWeights]:
            pairs = zip(specs, dense, strict=True)
            return [DenseWeights(*layer.get_weights(), spec.activation) for spec, layer in pairs]

        return AutoencoderRuntime(
            self.system,
            snapshot(self.architecture.transmitter, self.transmitter_layers),
            snapshot(self.architecture.receiver, self.receiver_layers),
            metadata,
        )


def resolve_initialization(system: SystemConfig, initialization: str) -> str:
    if initialization == "auto":
        return "data_dependent" if system.model_type == "low_complexity" else "keras_default"
    if initialization not in ("data_dependent", "keras_default"):
        raise ValueError(f"unknown initialization {initialization!r}")
    return initialization


def build_keras_autoencoder(
    system: SystemConfig,
    noise_stddev: float,
    *,
    seed: int = 0,
    initialization: str = "auto",
) -> KerasAutoencoder:
    """Build transmitter, normalisation, noise layer and receiver as one trainable model."""
    architecture = build_architecture(system)
    initialization = resolve_initialization(system, initialization)
    seeds = iter(np.random.SeedSequence([int(seed), 0xA11CE]).generate_state(len(architecture.dense_layers) + 1))

    def dense(spec: DenseSpec) -> layers.Dense:
        layer_seed = int(next(seeds))
        if initialization == "data_dependent":
            kernel = keras.initializers.Orthogonal(seed=layer_seed)
        else:
            kernel = keras.initializers.GlorotUniform(seed=layer_seed)
        return layers.Dense(spec.units, activation=spec.activation, kernel_initializer=kernel, name=spec.name)

    if system.model_type == "low_complexity":
        inputs = keras.Input(shape=(system.k,), name="bits")
        hidden = inputs
    else:
        inputs = keras.Input(shape=(), dtype="int32", name="message")
        hidden = OneHot(system.M, name="one_hot")(inputs)

    transmitter_layers = [dense(spec) for spec in architecture.transmitter]
    for layer in transmitter_layers:
        hidden = layer(hidden)
    hidden = EnergyNormalization(system.n, system.normalization, name="normalization")(hidden)
    hidden = AWGNNoise(noise_stddev, seed=int(next(seeds)), name="noise")(hidden)
    receiver_layers = [dense(spec) for spec in architecture.receiver]
    for layer in receiver_layers:
        hidden = layer(hidden)

    autoencoder = KerasAutoencoder(
        system=system,
        architecture=architecture,
        model=keras.Model(inputs, hidden, name=system.tag),
        transmitter_layers=transmitter_layers,
        receiver_layers=receiver_layers,
        initialization=initialization,
    )
    if initialization == "data_dependent":
        _initialize_linear_regime(autoencoder, noise_stddev)
    return autoencoder


def _initialize_linear_regime(autoencoder: KerasAutoencoder, noise_stddev: float) -> None:
    """Set biases so that every ReLU is active on all messages and the codebook is centred."""
    system = autoencoder.system
    hidden: np.ndarray | None = None
    if system.model_type == "low_complexity":
        hidden = messages_to_bits(all_messages(system.k), system.k).astype(np.float32)

    def activate(layer: layers.Dense, values: np.ndarray | None, margin_per_unit: np.ndarray | None) -> np.ndarray:
        kernel, _ = layer.get_weights()
        # A one-hot input selects one kernel row, so the rows are the pre-activations.
        pre = kernel if values is None else values @ kernel
        margin = _ACTIVE_MARGIN * float(pre.std(axis=0).mean()) if margin_per_unit is None else margin_per_unit
        bias = (margin - pre.min(axis=0)).astype(np.float32)
        layer.set_weights([kernel, bias])
        return pre + bias

    for layer in autoencoder.transmitter_layers[:-1]:
        hidden = activate(layer, hidden, None)

    last = autoencoder.transmitter_layers[-1]
    kernel, _ = last.get_weights()
    raw = hidden @ kernel
    bias = (-raw.mean(axis=0)).astype(np.float32)
    last.set_weights([kernel, bias])
    raw = raw + bias
    energy = np.sum(raw.astype(np.float64) ** 2, axis=1, keepdims=True)
    if system.normalization == "average_power":
        energy = energy.mean()
    hidden = (raw * np.sqrt(system.n / np.maximum(energy, _EPSILON))).astype(np.float32)

    first = True
    for spec, layer in zip(autoencoder.architecture.receiver, autoencoder.receiver_layers, strict=True):
        if spec.activation != "relu":
            break
        margin = None
        if first:
            kernel, _ = layer.get_weights()
            margin = _RECEIVER_NOISE_MARGIN * noise_stddev * np.linalg.norm(kernel, axis=0)
            first = False
        hidden = activate(layer, hidden, margin)
