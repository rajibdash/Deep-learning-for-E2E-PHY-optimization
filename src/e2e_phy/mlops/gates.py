"""Quality gates: declarative pass/fail checks on experiment metrics.

A gate file is YAML with a ``gates`` list. Every gate has a ``name``, a
``type`` and a ``metric`` (see :mod:`e2e_phy.results` for metric names)::

    gates:
      - {name: healthy,       type: min,           metric: train.healthy, threshold: 1}
      - {name: parameters,    type: equals,        metric: params.total,  value: 776}
      - {name: ber_at_10_db,  type: max,           metric: ae.ber_hi@10,  threshold: 2.0e-5}
      - {name: no_regression, type: no_regression, metric: ae.ber@8,      tolerance: 1.25}
      - name: beats_uncoded
        type: max_ratio
        metric: ae.ber@4
        reference_metric: uncoded.ber@4
        threshold: 1.0

``no_regression`` compares with the metrics of a reference model, normally the
production version in the registry, and passes when there is none. A gate whose
metric is missing fails unless it is marked ``optional: true``.

When no gates are given, :data:`DEFAULT_GATES` apply: the learned code must be
decodable without noise and must not be clearly worse than the production
model. Pass an empty list to run without any gate.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

GATE_TYPES = ("max", "min", "equals", "max_ratio", "no_regression")
_REQUIRED = {
    "max": ("threshold",),
    "min": ("threshold",),
    "equals": ("value",),
    "max_ratio": ("reference_metric", "threshold"),
    "no_regression": (),
}
_ALLOWED = {"name", "type", "metric", "optional", "threshold", "value", "tolerance", "reference_metric"}

DEFAULT_GATES: tuple[dict[str, Any], ...] = (
    {"name": "model_is_healthy", "type": "min", "metric": "train.healthy", "threshold": 1},
    {
        "name": "no_regression_at_8db",
        "type": "no_regression",
        "metric": "ae.ber@8",
        "tolerance": 1.25,
        "optional": True,
    },
)


class GateError(ValueError):
    """Raised for a malformed gate specification."""


def validate_gates(gates: Any) -> list[dict[str, Any]]:
    if not isinstance(gates, Sequence) or isinstance(gates, (str, bytes)):
        raise GateError("gates must be a list")
    validated = []
    names = set()
    for index, gate in enumerate(gates):
        if not isinstance(gate, Mapping):
            raise GateError(f"gate #{index + 1} must be a mapping")
        unknown = sorted(set(gate) - _ALLOWED)
        if unknown:
            raise GateError(f"gate #{index + 1} has unknown key(s) {unknown}")
        for key in ("name", "type", "metric"):
            if not isinstance(gate.get(key), str) or not gate[key]:
                raise GateError(f"gate #{index + 1} needs a non-empty '{key}'")
        if gate["type"] not in GATE_TYPES:
            raise GateError(f"gate '{gate['name']}' has unknown type {gate['type']!r}; choose from {GATE_TYPES}")
        for key in _REQUIRED[gate["type"]]:
            if key not in gate:
                raise GateError(f"gate '{gate['name']}' of type {gate['type']} needs '{key}'")
        if gate["name"] in names:
            raise GateError(f"duplicate gate name {gate['name']!r}")
        names.add(gate["name"])
        validated.append(dict(gate))
    return validated


def load_gates(path: str | Path) -> list[dict[str, Any]]:
    try:
        document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise GateError(f"gate file not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise GateError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(document, Mapping) or "gates" not in document:
        raise GateError(f"{path} must contain a 'gates' list")
    return validate_gates(document["gates"])


def _evaluate(
    gate: Mapping[str, Any], metrics: Mapping[str, float], reference: Mapping[str, float] | None
) -> tuple[bool, str]:
    kind, metric = gate["type"], gate["metric"]
    value = metrics.get(metric)
    if value is None or not math.isfinite(value):
        if gate.get("optional", False):
            return True, f"{metric} not available (optional gate)"
        return False, f"{metric} not available"
    if kind == "max":
        return value <= gate["threshold"], f"{metric} = {value:.4g}, required <= {gate['threshold']:.4g}"
    if kind == "min":
        return value >= gate["threshold"], f"{metric} = {value:.4g}, required >= {gate['threshold']:.4g}"
    if kind == "equals":
        tolerance = float(gate.get("tolerance", 0.0))
        passed = abs(value - gate["value"]) <= tolerance
        suffix = f" (tolerance {tolerance:g})" if tolerance else ""
        return passed, f"{metric} = {value:.6g}, required == {gate['value']:.6g}{suffix}"
    if kind == "max_ratio":
        other = metrics.get(gate["reference_metric"])
        if other is None or not math.isfinite(other) or other <= 0:
            return False, f"{gate['reference_metric']} not available or not positive"
        ratio = value / other
        return ratio <= gate["threshold"], (
            f"{metric} / {gate['reference_metric']} = {ratio:.4g}, required <= {gate['threshold']:.4g}"
        )
    tolerance = float(gate.get("tolerance", 1.0))
    previous = (reference or {}).get(metric)
    if previous is None or not math.isfinite(previous):
        return True, f"{metric} = {value:.4g}; no reference model to compare with"
    return value <= previous * tolerance, (
        f"{metric} = {value:.4g}, reference {previous:.4g}, required <= {tolerance:g} x reference"
    )


def evaluate_gates(
    gates: Sequence[Mapping[str, Any]],
    metrics: Mapping[str, float],
    reference: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate all gates; the result is JSON-serialisable and ``passed`` is their conjunction."""
    outcomes = []
    for gate in validate_gates(gates):
        passed, detail = _evaluate(gate, metrics, reference)
        outcomes.append({"name": gate["name"], "type": gate["type"], "passed": bool(passed), "detail": detail})
    return {"passed": all(outcome["passed"] for outcome in outcomes), "gates": outcomes}
