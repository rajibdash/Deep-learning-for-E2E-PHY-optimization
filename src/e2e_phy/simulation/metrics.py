"""Error statistics, confidence intervals and result containers.

Bit errors are not independent: an autoencoder decides all ``k`` bits of a
message jointly and a Viterbi decoder produces error bursts within a block.
:class:`ErrorCounter` therefore treats the message (or block) as the
independent unit and derives the BER interval from the variance of the
per-unit error count instead of a binomial model on bits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

import numpy as np

Z_95 = 1.959963984540054


def wilson_interval(errors: int, trials: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if trials <= 0:
        return (0.0, 1.0)
    p = errors / trials
    denom = 1.0 + z * z / trials
    centre = (p + z * z / (2.0 * trials)) / denom
    half = z * math.sqrt(p * (1.0 - p) / trials + z * z / (4.0 * trials * trials)) / denom
    # The limits are exactly 0 and 1 at the boundaries; rounding must not move them.
    lower = 0.0 if errors == 0 else max(0.0, centre - half)
    upper = 1.0 if errors == trials else min(1.0, centre + half)
    return (lower, upper)


@dataclass
class ErrorCounter:
    """Accumulates bit errors over independent units of ``bits_per_unit`` bits."""

    bits_per_unit: int
    units: int = 0
    bit_errors: int = 0
    squared_errors: int = 0
    unit_errors: int = 0

    def update(self, errors_per_unit: np.ndarray) -> None:
        errors = np.asarray(errors_per_unit, dtype=np.int64).ravel()
        self.units += int(errors.size)
        self.bit_errors += int(errors.sum())
        self.squared_errors += int((errors * errors).sum())
        self.unit_errors += int(np.count_nonzero(errors))

    @property
    def bits(self) -> int:
        return self.units * self.bits_per_unit

    @property
    def ber(self) -> float:
        return self.bit_errors / self.bits if self.bits else float("nan")

    @property
    def unit_error_rate(self) -> float:
        return self.unit_errors / self.units if self.units else float("nan")

    def unit_interval(self, z: float = Z_95) -> tuple[float, float]:
        return wilson_interval(self.unit_errors, self.units, z)

    def ber_interval(self, z: float = Z_95) -> tuple[float, float]:
        """Cluster-robust interval for the BER.

        With no observed error the upper limit is the Wilson bound of the unit
        error rate, which dominates the BER because an erroneous unit has at
        most ``bits_per_unit`` wrong bits.
        """
        if self.units == 0:
            return (0.0, 1.0)
        if self.bit_errors == 0:
            return (0.0, self.unit_interval(z)[1])
        if self.units == 1:
            return (0.0, 1.0)
        mean = self.bit_errors / self.units
        variance = (self.squared_errors - self.units * mean * mean) / (self.units - 1)
        half = z * math.sqrt(max(variance, 0.0) / self.units) / self.bits_per_unit
        return (max(0.0, self.ber - half), min(1.0, self.ber + half))


@dataclass(frozen=True)
class PointResult:
    """Error rates at one Eb/N0. Counts are zero for closed-form curves."""

    ebn0_db: float
    ber: float
    ber_ci: tuple[float, float]
    bits: int = 0
    bit_errors: int = 0
    bler: float | None = None
    bler_ci: tuple[float, float] | None = None
    blocks: int = 0
    block_errors: int = 0
    mer: float | None = None
    mer_ci: tuple[float, float] | None = None
    messages: int = 0
    message_errors: int = 0

    def value(self, metric: str) -> float | None:
        return getattr(self, metric)

    def interval(self, metric: str) -> tuple[float, float] | None:
        return getattr(self, f"{metric}_ci")

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {}
        for key, value in self.__dict__.items():
            data[key] = list(value) if isinstance(value, tuple) else value
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PointResult":
        values = dict(data)
        for key in ("ber_ci", "bler_ci", "mer_ci"):
            if values.get(key) is not None:
                values[key] = tuple(values[key])
        return cls(**values)


@dataclass(frozen=True)
class Curve:
    """A named error-rate curve over Eb/N0."""

    name: str
    label: str
    kind: str
    points: tuple[PointResult, ...]
    meta: dict[str, Any] = field(default_factory=dict)

    def ebn0_db(self) -> list[float]:
        return [p.ebn0_db for p in self.points]

    def values(self, metric: str = "ber") -> list[float | None]:
        return [p.value(metric) for p in self.points]

    def at(self, ebn0_db: float, tolerance: float = 1e-9) -> PointResult | None:
        for point in self.points:
            if abs(point.ebn0_db - ebn0_db) <= tolerance:
                return point
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "kind": self.kind,
            "meta": dict(self.meta),
            "points": [p.to_dict() for p in self.points],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Curve":
        return cls(
            name=data["name"],
            label=data["label"],
            kind=data["kind"],
            points=tuple(PointResult.from_dict(p) for p in data["points"]),
            meta=dict(data.get("meta", {})),
        )


def theory_curve(name: str, label: str, ebn0_db: Iterable[float], ber: Iterable[float]) -> Curve:
    points = tuple(
        PointResult(ebn0_db=float(e), ber=float(b), ber_ci=(float(b), float(b)))
        for e, b in zip(ebn0_db, ber, strict=True)
    )
    return Curve(name=name, label=label, kind="theory", points=points)


def required_ebn0_db(curve: Curve, target: float, metric: str = "ber") -> float | None:
    """Eb/N0 at which ``metric`` first falls to ``target``.

    Interpolates ``log10(metric)`` linearly between neighbouring points. Returns
    ``None`` when the target is not bracketed by two points with non-zero rates.
    """
    previous: tuple[float, float] | None = None
    for point in curve.points:
        value = point.value(metric)
        if value is None or value <= 0.0:
            return None
        if value <= target:
            if previous is None:
                return point.ebn0_db if value == target else None
            x0, y0 = previous
            x1, y1 = point.ebn0_db, math.log10(value)
            if y1 == y0:
                return x1
            return x0 + (math.log10(target) - y0) * (x1 - x0) / (y1 - y0)
        previous = (point.ebn0_db, math.log10(value))
    return None
