"""Layer layouts of the two autoencoders.

This module is the single source of truth for the architectures. The Keras
model, the NumPy runtime, the parameter counts (Table II) and the operation
counts (Table IV) are all derived from the :class:`Architecture` built here.

Baseline layout (Section II-A, after O'Shea and Hoydis), output dimensions
``{M, M, M, 2n, 2n, 2n, M, M, M}``::

    Input(M) - Dense-ReLU(M) - Dense-ReLU(M) - Dense-Linear(2n) - Normalization
      - Noise - Dense-ReLU(M) - Dense-ReLU(M) - Dense-Softmax(M)

Low-complexity layout (Section II-B, Table I)::

    Input(k) - Dense-ReLU(n_coded) - Dense-ReLU(2n) - Dense-ReLU(2n) - Dense-Linear(2n)
      - Normalization - Noise - Dense-ReLU(2n) - Dense-Linear(n_coded) - Dense-Sigmoid(k)
"""

from __future__ import annotations

from dataclasses import dataclass

from e2e_phy.config import SystemConfig

ACTIVATION_LABELS = {"relu": "ReLU", "linear": "Linear", "sigmoid": "Sigmoid", "softmax": "Softmax"}


@dataclass(frozen=True)
class DenseSpec:
    name: str
    inputs: int
    units: int
    activation: str

    @property
    def parameters(self) -> int:
        return (self.inputs + 1) * self.units

    @property
    def label(self) -> str:
        return f"Dense-{ACTIVATION_LABELS[self.activation]}"


@dataclass(frozen=True)
class Architecture:
    model_type: str
    input_dim: int
    output_dim: int
    real_dims: int
    transmitter: tuple[DenseSpec, ...]
    receiver: tuple[DenseSpec, ...]
    loss: str

    @property
    def dense_layers(self) -> tuple[DenseSpec, ...]:
        return self.transmitter + self.receiver

    @property
    def transmitter_parameters(self) -> int:
        return sum(layer.parameters for layer in self.transmitter)

    @property
    def receiver_parameters(self) -> int:
        return sum(layer.parameters for layer in self.receiver)

    @property
    def parameters(self) -> int:
        return self.transmitter_parameters + self.receiver_parameters

    def layer_table(self) -> list[dict[str, object]]:
        """Rows in the order of Tables I and II: layer, output dimension, parameters."""
        rows: list[dict[str, object]] = [{"layer": "Input", "output_dim": self.input_dim, "parameters": 0}]
        rows += [_row(layer) for layer in self.transmitter]
        rows.append({"layer": "Normalization", "output_dim": self.real_dims, "parameters": 0})
        rows.append({"layer": "Noise", "output_dim": self.real_dims, "parameters": 0})
        rows += [_row(layer) for layer in self.receiver]
        return rows


def _row(layer: DenseSpec) -> dict[str, object]:
    return {"layer": layer.label, "output_dim": layer.units, "parameters": layer.parameters}


def _chain(prefix: str, inputs: int, layers: list[tuple[int, str]]) -> tuple[DenseSpec, ...]:
    specs = []
    for index, (units, activation) in enumerate(layers, start=1):
        specs.append(DenseSpec(f"{prefix}_dense_{index}", inputs, units, activation))
        inputs = units
    return tuple(specs)


def build_architecture(system: SystemConfig) -> Architecture:
    two_n = system.real_dims
    if system.model_type == "low_complexity":
        k, n_coded = system.k, system.n_coded
        return Architecture(
            model_type=system.model_type,
            input_dim=k,
            output_dim=k,
            real_dims=two_n,
            transmitter=_chain("tx", k, [(n_coded, "relu"), (two_n, "relu"), (two_n, "relu"), (two_n, "linear")]),
            receiver=_chain("rx", two_n, [(two_n, "relu"), (n_coded, "linear"), (k, "sigmoid")]),
            loss="binary_crossentropy",
        )
    m = system.M
    return Architecture(
        model_type=system.model_type,
        input_dim=m,
        output_dim=m,
        real_dims=two_n,
        transmitter=_chain("tx", m, [(m, "relu"), (m, "relu"), (two_n, "linear")]),
        receiver=_chain("rx", two_n, [(m, "relu"), (m, "relu"), (m, "softmax")]),
        loss="categorical_crossentropy",
    )
