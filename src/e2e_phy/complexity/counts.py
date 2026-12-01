"""Training and processing complexity (Section III-C, Tables II and IV).

Operation counts follow the conventions of Table IV: a dense layer with ``i``
inputs and ``u`` units costs ``i * u`` multiplications, ``u * (i + 1)``
additions and ``u`` transfer-function evaluations. The Viterbi decoder is
counted as ``4 * R * N * 2**m`` operations per block of ``N`` coded bits for a
rate-``R`` code of memory ``m`` (reference [16] of the paper).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from e2e_phy.config import ConventionalConfig, SystemConfig
from e2e_phy.models.architecture import Architecture, build_architecture


@dataclass(frozen=True)
class LayerOperations:
    layer: str
    output_dim: int
    multiplications: int
    additions: int
    transfer_functions: int

    @property
    def total(self) -> int:
        return self.multiplications + self.additions + self.transfer_functions


def layer_operations(architecture: Architecture) -> list[LayerOperations]:
    """Per-message operation counts of every dense layer, transmitter then receiver."""
    return [
        LayerOperations(
            layer=spec.label,
            output_dim=spec.units,
            multiplications=spec.inputs * spec.units,
            additions=spec.units * (spec.inputs + 1),
            transfer_functions=spec.units,
        )
        for spec in architecture.dense_layers
    ]


def viterbi_operations(code_rate: Fraction, coded_block_length: int, memory: int) -> int:
    """``4 R N 2^m`` operations to decode one block of ``coded_block_length`` coded bits."""
    operations = 4 * Fraction(code_rate) * coded_block_length * (1 << memory)
    return int(operations)


def parameter_comparison(system: SystemConfig) -> dict[str, Any]:
    """Learnable parameters of both layouts for the same ``(k, R, M_mod)``."""
    counts = {}
    for model_type in ("baseline", "low_complexity"):
        architecture = build_architecture(dataclasses.replace(system, model_type=model_type))
        counts[model_type] = {"parameters": architecture.parameters, "input_dim": architecture.input_dim}
    counts["reduction_factor"] = counts["baseline"]["parameters"] / counts["low_complexity"]["parameters"]
    return counts


def complexity_report(system: SystemConfig, conventional: ConventionalConfig) -> dict[str, Any]:
    """Parameter and operation counts of ``system`` next to its conventional equivalent."""
    architecture = build_architecture(system)
    operations = layer_operations(architecture)
    per_message = {
        "multiplications": sum(o.multiplications for o in operations),
        "additions": sum(o.additions for o in operations),
        "transfer_functions": sum(o.transfer_functions for o in operations),
    }
    per_message["total"] = sum(per_message.values())
    messages_per_block = system.messages_per_block(conventional.info_block_length)
    memory = conventional.constraint_length - 1
    tail = memory if conventional.terminate else 0
    coded_block_length = int((conventional.info_block_length + tail) / system.code_rate)
    viterbi = viterbi_operations(system.code_rate, coded_block_length, memory)
    autoencoder_per_block = per_message["total"] * messages_per_block
    return {
        "model_type": system.model_type,
        "parameters": {
            "total": architecture.parameters,
            "transmitter": architecture.transmitter_parameters,
            "receiver": architecture.receiver_parameters,
            "input_dim": architecture.input_dim,
        },
        "layers": architecture.layer_table(),
        "parameter_comparison": parameter_comparison(system),
        "operations": {
            "per_layer": [{**dataclasses.asdict(o), "total": o.total} for o in operations],
            "per_message": per_message,
            "per_information_bit": per_message["total"] / system.k,
            "messages_per_block": messages_per_block,
            "autoencoder_per_block": autoencoder_per_block,
            "viterbi_per_block": viterbi,
            "viterbi_coded_block_length": coded_block_length,
            "viterbi_memory": memory,
            "autoencoder_to_viterbi_ratio": autoencoder_per_block / viterbi,
        },
    }
