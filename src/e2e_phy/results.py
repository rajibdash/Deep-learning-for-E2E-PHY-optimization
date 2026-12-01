"""Container for everything measured in one experiment, and its flat metric view.

Metric names used by the tracker and the quality gates:

* ``ae.ber@5``, ``ae.mer@10``, ``ae.bler@8`` - autoencoder error rates at an Eb/N0,
  with ``_lo`` / ``_hi`` suffixed variants for the 95 % interval (``ae.ber_hi@10``);
* ``cc_hard.ber@5``, ``cc_soft.bler@7``, ``uncoded.ber@4`` - conventional curves;
* ``ae.ebn0_for_ber_1e-3`` - interpolated Eb/N0 (dB) at which a curve reaches a BER;
* ``params.total`` and ``ops.*`` - complexity; ``train.*`` - the selected training attempt.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from e2e_phy.config import ExperimentConfig
from e2e_phy.simulation.metrics import Curve, required_ebn0_db

BER_TARGETS = (1e-2, 1e-3, 1e-4, 1e-5)
_CURVE_PREFIX = {"autoencoder": "ae"}


@dataclass
class ExperimentResults:
    config: ExperimentConfig
    autoencoder: Curve
    conventional: dict[str, Curve] = field(default_factory=dict)
    complexity: dict[str, Any] = field(default_factory=dict)
    training: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def curves(self) -> list[Curve]:
        return [self.autoencoder, *self.conventional.values()]

    def metrics(self) -> dict[str, float]:
        metrics: dict[str, float] = {}
        for curve in self.curves():
            prefix = _CURVE_PREFIX.get(curve.name, curve.name)
            for point in curve.points:
                at = f"@{point.ebn0_db:g}"
                for metric in ("ber", "mer", "bler"):
                    value = point.value(metric)
                    if value is None:
                        continue
                    metrics[f"{prefix}.{metric}{at}"] = float(value)
                    interval = point.interval(metric)
                    if interval is not None:
                        metrics[f"{prefix}.{metric}_lo{at}"] = float(interval[0])
                        metrics[f"{prefix}.{metric}_hi{at}"] = float(interval[1])
            for target in BER_TARGETS:
                needed = required_ebn0_db(curve, target)
                if needed is not None:
                    metrics[f"{prefix}.ebn0_for_ber_{target:.0e}"] = needed
        if self.complexity:
            metrics["params.total"] = float(self.complexity["parameters"]["total"])
            operations = self.complexity["operations"]
            metrics["ops.per_message"] = float(operations["per_message"]["total"])
            metrics["ops.autoencoder_per_block"] = float(operations["autoencoder_per_block"])
            metrics["ops.viterbi_per_block"] = float(operations["viterbi_per_block"])
            metrics["ops.autoencoder_to_viterbi_ratio"] = float(operations["autoencoder_to_viterbi_ratio"])
        if self.training:
            selected = self.training["attempts"][self.training["selected_attempt"]]
            metrics["train.loss"] = float(selected["loss"])
            metrics["train.ber"] = float(selected["ber"])
            metrics["train.healthy"] = float(bool(selected["healthy"]))
            metrics["train.attempts"] = float(len(self.training["attempts"]))
            metrics["train.total_steps"] = float(self.training["total_steps"])
        if self.diagnostics:
            metrics["code.min_distance"] = float(self.diagnostics["min_distance"])
            metrics["code.noise_free_message_errors"] = float(self.diagnostics["noise_free_message_errors"])
            metrics["code.mean_energy"] = float(self.diagnostics["mean_energy"])
        return metrics

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "autoencoder": self.autoencoder.to_dict(),
            "conventional": {name: curve.to_dict() for name, curve in self.conventional.items()},
            "complexity": self.complexity,
            "training": self.training,
            "diagnostics": self.diagnostics,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExperimentResults":
        return cls(
            config=ExperimentConfig.from_dict(data["config"]),
            autoencoder=Curve.from_dict(data["autoencoder"]),
            conventional={name: Curve.from_dict(curve) for name, curve in data.get("conventional", {}).items()},
            complexity=dict(data.get("complexity", {})),
            training=dict(data.get("training", {})),
            diagnostics=dict(data.get("diagnostics", {})),
        )

    def save(self, path: str | Path) -> Path:
        return write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentResults":
        return cls.from_dict(read_json(path))


def write_json(path: str | Path, data: Any) -> Path:
    """Write JSON atomically: a reader never sees a partially written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
