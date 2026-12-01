"""Typed, validated experiment configuration.

The system parameters follow Section II of the paper:

* ``k = log2(M)`` information bits per message,
* ``n_coded = k / R`` coded bits per message for code rate ``R``,
* ``n = n_coded / k_mod`` complex channel uses, ``k_mod = log2(M_mod)``.

Every configuration has a stable content digest so that runs, cached pipeline
stages and registered models can be traced back to their inputs.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

MODEL_TYPES = ("low_complexity", "baseline")
NORMALIZATIONS = ("energy", "average_power")
INITIALIZATIONS = ("auto", "data_dependent", "keras_default")
DECISIONS = ("hard", "soft")
LLR_METHODS = ("exact", "maxlog")
MAX_K = 16

# Rate-1/n codes with constraint length 7 (octal) and free distances 10, 15 and
# 20. The paper only states "CC with constrain length 7"; these choices reproduce
# the baseline curves of its Figs. 3-5 (see docs/DESIGN.md).
DEFAULT_GENERATORS: dict[Fraction, tuple[int, ...]] = {
    Fraction(1, 2): (0o133, 0o171),
    Fraction(1, 3): (0o133, 0o145, 0o175),
    Fraction(1, 4): (0o117, 0o127, 0o155, 0o171),
}


class ConfigError(ValueError):
    """Raised when a configuration is inconsistent or malformed."""


def parse_rate(value: Any) -> Fraction:
    """Parse a code rate such as ``"1/2"``, ``0.5`` or ``Fraction(1, 2)``."""
    if isinstance(value, Fraction):
        rate = value
    elif isinstance(value, bool):
        raise ConfigError(f"invalid code rate: {value!r}")
    elif isinstance(value, str):
        try:
            rate = Fraction(value.strip())
        except (ValueError, ZeroDivisionError) as exc:
            raise ConfigError(f"invalid code rate: {value!r}") from exc
    elif isinstance(value, (int, float)):
        rate = Fraction(value).limit_denominator(64)
    else:
        raise ConfigError(f"invalid code rate: {value!r}")
    if not 0 < rate <= 1:
        raise ConfigError(f"code rate must be in (0, 1], got {rate}")
    return rate


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class SystemConfig:
    """Communication-system parameters shared by the autoencoder and its conventional equivalent."""

    model_type: str = "low_complexity"
    k: int = 8
    code_rate: Fraction = Fraction(1, 2)
    modulation_order: int = 16
    normalization: str = "energy"

    def __post_init__(self) -> None:
        object.__setattr__(self, "code_rate", parse_rate(self.code_rate))
        _require(self.model_type in MODEL_TYPES, f"system.model_type must be one of {MODEL_TYPES}")
        _require(self.normalization in NORMALIZATIONS, f"system.normalization must be one of {NORMALIZATIONS}")
        _require(_is_int(self.k) and 1 <= self.k <= MAX_K, f"system.k must be an integer in [1, {MAX_K}]")
        order = self.modulation_order
        _require(
            _is_int(order) and order >= 2 and order & (order - 1) == 0,
            "system.modulation_order must be a power of two >= 2",
        )
        n_coded = Fraction(self.k) / self.code_rate
        _require(
            n_coded.denominator == 1,
            f"n_coded = k/R = {n_coded} must be an integer (k={self.k}, R={self.code_rate})",
        )
        n = n_coded / self.k_mod
        _require(
            n.denominator == 1,
            f"n = n_coded/k_mod = {n} must be an integer (n_coded={n_coded}, k_mod={self.k_mod})",
        )

    @property
    def M(self) -> int:  # noqa: N802 - the paper's symbol
        """Number of distinct messages."""
        return 1 << self.k

    @property
    def k_mod(self) -> int:
        """Bits per modulation symbol of the equivalent conventional system."""
        return self.modulation_order.bit_length() - 1

    @property
    def n_coded(self) -> int:
        """Coded bits per message."""
        return int(Fraction(self.k) / self.code_rate)

    @property
    def n(self) -> int:
        """Complex channel uses per message."""
        return self.n_coded // self.k_mod

    @property
    def real_dims(self) -> int:
        """Real dimensions at the transmitter output: ``2n``."""
        return 2 * self.n

    @property
    def bits_per_channel_use(self) -> Fraction:
        """``k / n = R * k_mod`` information bits per complex channel use."""
        return Fraction(self.k, self.n)

    def messages_per_block(self, block_length_bits: int) -> int:
        """Messages needed to carry a block of ``block_length_bits`` information bits."""
        return -(-block_length_bits // self.k)

    @property
    def tag(self) -> str:
        prefix = "lcae" if self.model_type == "low_complexity" else "ae"
        return f"{prefix}_k{self.k}_r{self.code_rate.numerator}-{self.code_rate.denominator}_m{self.modulation_order}"


@dataclass(frozen=True)
class TrainingConfig:
    """Training hyper-parameters; defaults follow Section III-B of the paper."""

    ebn0_db: float = 5.0
    num_messages: int = 1_000_000
    epochs: int = 100
    batch_size: int = 1000
    learning_rate: float = 1e-3
    initialization: str = "auto"
    seed: int = 0
    max_restarts: int = 3
    diagnostics_messages: int = 100_000

    def __post_init__(self) -> None:
        _require(_is_int(self.num_messages) and self.num_messages >= 1, "training.num_messages must be >= 1")
        _require(_is_int(self.epochs) and self.epochs >= 1, "training.epochs must be >= 1")
        _require(_is_int(self.batch_size) and self.batch_size >= 1, "training.batch_size must be >= 1")
        _require(self.learning_rate > 0, "training.learning_rate must be > 0")
        _require(
            self.initialization in INITIALIZATIONS,
            f"training.initialization must be one of {INITIALIZATIONS}",
        )
        _require(_is_int(self.seed) and self.seed >= 0, "training.seed must be a non-negative integer")
        _require(_is_int(self.max_restarts) and self.max_restarts >= 0, "training.max_restarts must be >= 0")
        _require(
            _is_int(self.diagnostics_messages) and self.diagnostics_messages >= 1,
            "training.diagnostics_messages must be >= 1",
        )

    @property
    def steps(self) -> int:
        """Gradient steps of one full-length attempt."""
        return self.epochs * -(-self.num_messages // self.batch_size)


@dataclass(frozen=True)
class EvaluationConfig:
    """Monte Carlo evaluation of the autoencoder (paper: 1e6 messages per point, 0-10 dB).

    With ``target_bit_errors > 0`` a point keeps sampling beyond ``num_messages``
    until that many bit errors are seen or ``max_messages`` is reached.
    """

    ebn0_db: tuple[float, ...] = tuple(float(v) for v in range(11))
    num_messages: int = 1_000_000
    max_messages: int | None = None
    target_bit_errors: int = 0
    batch_size: int = 100_000
    block_length_bits: int = 800
    seed: int = 20200120

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "ebn0_db", tuple(float(v) for v in self.ebn0_db))
        except (TypeError, ValueError) as exc:
            raise ConfigError("evaluation.ebn0_db must be a list of numbers") from exc
        _require(len(self.ebn0_db) >= 1, "evaluation.ebn0_db must not be empty")
        _require(len(set(self.ebn0_db)) == len(self.ebn0_db), "evaluation.ebn0_db must not contain duplicates")
        _require(_is_int(self.num_messages) and self.num_messages >= 1, "evaluation.num_messages must be >= 1")
        _require(_is_int(self.batch_size) and self.batch_size >= 1, "evaluation.batch_size must be >= 1")
        _require(
            _is_int(self.block_length_bits) and self.block_length_bits >= 1,
            "evaluation.block_length_bits must be >= 1",
        )
        _require(
            _is_int(self.target_bit_errors) and self.target_bit_errors >= 0,
            "evaluation.target_bit_errors must be >= 0",
        )
        _require(_is_int(self.seed) and self.seed >= 0, "evaluation.seed must be a non-negative integer")
        _require(
            self.max_messages is None or self.max_messages >= self.num_messages,
            "evaluation.max_messages must be >= evaluation.num_messages",
        )


@dataclass(frozen=True)
class ConventionalConfig:
    """Conventional system of Fig. 1: convolutional code, modulation, Viterbi decoding."""

    enabled: bool = True
    info_block_length: int = 800
    constraint_length: int = 7
    generators: tuple[int, ...] | None = None
    decisions: tuple[str, ...] = ("hard", "soft")
    terminate: bool = True
    llr: str = "exact"
    num_bits: int = 8_000_000
    max_bits: int | None = None
    target_bit_errors: int = 0
    batch_blocks: int = 500
    seed: int = 20191119

    def __post_init__(self) -> None:
        _require(not isinstance(self.decisions, str), "conventional.decisions must be a list")
        object.__setattr__(self, "decisions", tuple(self.decisions))
        if self.generators is not None:
            object.__setattr__(self, "generators", tuple(_parse_octal(g) for g in self.generators))
        _require(
            _is_int(self.info_block_length) and self.info_block_length >= 1,
            "conventional.info_block_length must be >= 1",
        )
        _require(
            _is_int(self.constraint_length) and 2 <= self.constraint_length <= 12,
            "conventional.constraint_length must be in [2, 12]",
        )
        _require(
            all(d in DECISIONS for d in self.decisions),
            f"conventional.decisions must be drawn from {DECISIONS}",
        )
        _require(self.llr in LLR_METHODS, f"conventional.llr must be one of {LLR_METHODS}")
        _require(_is_int(self.num_bits) and self.num_bits >= 1, "conventional.num_bits must be >= 1")
        _require(_is_int(self.batch_blocks) and self.batch_blocks >= 1, "conventional.batch_blocks must be >= 1")
        _require(
            _is_int(self.target_bit_errors) and self.target_bit_errors >= 0,
            "conventional.target_bit_errors must be >= 0",
        )
        _require(_is_int(self.seed) and self.seed >= 0, "conventional.seed must be a non-negative integer")
        _require(
            self.max_bits is None or self.max_bits >= self.num_bits,
            "conventional.max_bits must be >= conventional.num_bits",
        )

    def generators_for(self, code_rate: Fraction) -> tuple[int, ...]:
        """Generator polynomials for ``code_rate``: the explicit ones, or the default K=7 code."""
        if self.generators is not None:
            _require(
                Fraction(1, len(self.generators)) == code_rate,
                f"{len(self.generators)} generators do not give code rate {code_rate}",
            )
            return self.generators
        _require(
            self.constraint_length == 7 and code_rate in DEFAULT_GENERATORS,
            f"no default generators for rate {code_rate} with constraint length "
            f"{self.constraint_length}; set conventional.generators",
        )
        return DEFAULT_GENERATORS[code_rate]


def _parse_octal(value: Any) -> int:
    """Generators are written in octal: YAML ``[133, 171]`` or strings such as ``"0o133"``."""
    if isinstance(value, str):
        text = value.strip().lower().removeprefix("0o")
    elif _is_int(value):
        text = str(value)
    else:
        raise ConfigError(f"invalid generator polynomial: {value!r}")
    try:
        return int(text, 8)
    except ValueError as exc:
        raise ConfigError(f"generator polynomial must be octal, got {value!r}") from exc


@dataclass(frozen=True)
class ExperimentConfig:
    """A complete, reproducible experiment definition."""

    name: str = "experiment"
    description: str = ""
    system: SystemConfig = field(default_factory=SystemConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    conventional: ConventionalConfig = field(default_factory=ConventionalConfig)

    def __post_init__(self) -> None:
        _require(
            isinstance(self.name, str) and bool(self.name) and "/" not in self.name and "\\" not in self.name,
            "name must be a non-empty string without path separators",
        )

    def to_dict(self) -> dict[str, Any]:
        data = to_plain(self)
        if self.conventional.generators is not None:
            # Written back in octal so that a saved configuration reloads to the same code.
            data["conventional"]["generators"] = [oct(g) for g in self.conventional.generators]
        return data

    def digest(self) -> str:
        """SHA-256 digest of the configuration content."""
        return digest_of(self.to_dict())

    def replace(self, **sections: Any) -> "ExperimentConfig":
        return dataclasses.replace(self, **sections)

    def with_overrides(self, overrides: Mapping[str, Any]) -> "ExperimentConfig":
        """Return a copy with nested ``{section: {key: value}}`` overrides applied."""
        return ExperimentConfig.from_dict(deep_merge(self.to_dict(), overrides))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExperimentConfig":
        _require(isinstance(data, Mapping), "configuration must be a mapping")
        data = dict(data)
        _reject_unknown("experiment", data, {f.name for f in dataclasses.fields(cls)})
        sections: dict[str, Any] = {}
        for name, section_cls in _SECTIONS.items():
            raw = data.get(name) or {}
            _require(isinstance(raw, Mapping), f"section '{name}' must be a mapping")
            _reject_unknown(name, raw, {f.name for f in dataclasses.fields(section_cls)})
            try:
                sections[name] = section_cls(**{key: _freeze(value) for key, value in raw.items()})
            except TypeError as exc:
                raise ConfigError(f"invalid section '{name}': {exc}") from exc
        scalars = {key: data[key] for key in ("name", "description") if key in data}
        return cls(**scalars, **sections)


_SECTIONS: dict[str, type] = {
    "system": SystemConfig,
    "training": TrainingConfig,
    "evaluation": EvaluationConfig,
    "conventional": ConventionalConfig,
}

# Scale presets shrink the training and Monte Carlo budgets and leave the system
# model untouched. "paper" applies no override.
SCALE_PRESETS: dict[str, dict[str, dict[str, Any]]] = {
    "paper": {},
    "fast": {
        "training": {"num_messages": 1_000_000, "epochs": 30, "batch_size": 1000},
        "evaluation": {"num_messages": 200_000, "target_bit_errors": 100, "max_messages": 2_000_000},
        "conventional": {"num_bits": 400_000, "target_bit_errors": 100, "max_bits": 4_000_000},
    },
    "smoke": {
        # 800 gradient steps: enough for the wide QPSK-equivalent layouts to become decodable,
        # far too few for the narrow 16-QAM-equivalent ones.
        "training": {
            "num_messages": 50_000,
            "epochs": 4,
            "batch_size": 250,
            "max_restarts": 0,
            "diagnostics_messages": 5_000,
        },
        "evaluation": {
            "num_messages": 20_000,
            "ebn0_db": [0.0, 4.0, 8.0],
            "batch_size": 20_000,
            "target_bit_errors": 0,
            "max_messages": None,
        },
        "conventional": {"num_bits": 16_000, "batch_blocks": 20, "target_bit_errors": 0, "max_bits": None},
    },
}


def _reject_unknown(section: str, data: Mapping[str, Any], known: set[str]) -> None:
    unknown = sorted(str(key) for key in set(data) - known)
    if unknown:
        raise ConfigError(f"unknown key(s) in '{section}': {unknown}; allowed: {sorted(known)}")


def _freeze(value: Any) -> Any:
    return tuple(value) if isinstance(value, list) else value


def to_plain(value: Any) -> Any:
    """Convert dataclasses, fractions, tuples and paths to JSON/YAML-friendly values."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: to_plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, Fraction):
        return f"{value.numerator}/{value.denominator}"
    if isinstance(value, (tuple, list)):
        return [to_plain(v) for v in value]
    if isinstance(value, Mapping):
        return {str(key): to_plain(v) for key, v in value.items()}
    if isinstance(value, Path):
        return str(value)
    return value


def digest_of(data: Any) -> str:
    """SHA-256 of the canonical JSON encoding of ``data``."""
    canonical = json.dumps(to_plain(data), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    merged = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def parse_overrides(assignments: Sequence[str]) -> dict[str, Any]:
    """Turn ``["training.epochs=5", "system.k=4"]`` into a nested mapping."""
    result: dict[str, Any] = {}
    for assignment in assignments:
        key, separator, raw = assignment.partition("=")
        _require(
            bool(separator) and bool(key.strip()),
            f"override must look like section.key=value, got {assignment!r}",
        )
        try:
            value = yaml.safe_load(raw)
        except yaml.YAMLError as exc:
            raise ConfigError(f"cannot parse override value in {assignment!r}") from exc
        node = result
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            _require(isinstance(node, dict), f"conflicting override path in {assignment!r}")
        node[parts[-1]] = value
    return result


def load_config_dict(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"configuration file not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    _require(isinstance(data, Mapping), f"{path} must contain a YAML mapping")
    return dict(data)


def build_config(
    base: Mapping[str, Any] | None = None,
    *,
    preset: str | None = None,
    overrides: Sequence[str] | Mapping[str, Any] = (),
) -> ExperimentConfig:
    """Compose a configuration: ``base`` < scale ``preset`` < explicit ``overrides``."""
    data: dict[str, Any] = dict(base or {})
    if preset is not None:
        _require(preset in SCALE_PRESETS, f"unknown preset {preset!r}; choose from {sorted(SCALE_PRESETS)}")
        data = deep_merge(data, SCALE_PRESETS[preset])
    if isinstance(overrides, Mapping):
        data = deep_merge(data, overrides)
    elif overrides:
        data = deep_merge(data, parse_overrides(overrides))
    return ExperimentConfig.from_dict(data)


def load_config(
    path: str | Path,
    *,
    preset: str | None = None,
    overrides: Sequence[str] | Mapping[str, Any] = (),
) -> ExperimentConfig:
    """Load a YAML experiment file and apply an optional preset and overrides."""
    return build_config(load_config_dict(path), preset=preset, overrides=overrides)


def save_config(config: ExperimentConfig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config.to_dict(), sort_keys=False), encoding="utf-8")
    return path
