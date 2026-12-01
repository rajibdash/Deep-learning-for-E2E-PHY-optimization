"""File-based model registry with versions, lifecycle stages and integrity checks.

Layout::

    <root>/<model>/index.json        all versions and their metadata
    <root>/<model>/v0001/            the model bundle (weights.npz, model.json) and MODEL_CARD.md

Stages: ``candidate`` -> ``staging`` -> ``production`` -> ``archived``. At most
one version is in ``staging`` and one in ``production``; promoting a version
archives the previous occupant. A version whose quality gates failed cannot be
promoted without ``force``. The registry assumes a single writer.
"""

from __future__ import annotations

import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

from e2e_phy.config import to_plain
from e2e_phy.mlops.environment import utc_now
from e2e_phy.mlops.tracking import check_name
from e2e_phy.models.runtime import MODEL_FILE, WEIGHTS_FILE, AutoencoderRuntime, file_sha256
from e2e_phy.results import read_json, write_json

STAGES = ("candidate", "staging", "production", "archived")
_EXCLUSIVE = ("staging", "production")


class RegistryError(RuntimeError):
    """Raised for unknown models or versions, invalid transitions and failed integrity checks."""


@dataclass(frozen=True)
class ModelVersion:
    name: str
    version: int
    stage: str
    created_utc: str
    directory: str
    weights_sha256: str
    parameters: int
    system: dict[str, Any]
    config_digest: str | None = None
    run_id: str | None = None
    gates_passed: bool | None = None
    description: str = ""
    metrics: dict[str, float] = field(default_factory=dict)
    transitions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ModelRegistry:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    # ------------------------------------------------------------------ reading
    def models(self) -> list[str]:
        return sorted(path.parent.name for path in self.root.glob("*/index.json"))

    def versions(self, name: str) -> list[ModelVersion]:
        path = self.root / check_name(name, "model name") / "index.json"
        if not path.is_file():
            return []
        return [ModelVersion(**entry) for entry in read_json(path)["versions"]]

    def get(self, name: str, version: int | None = None, stage: str | None = None) -> ModelVersion:
        """A specific version, the version in ``stage``, or the newest version."""
        versions = self.versions(name)
        if not versions:
            raise RegistryError(f"model {name!r} is not registered")
        if version is not None:
            for entry in versions:
                if entry.version == version:
                    return entry
            raise RegistryError(f"model {name!r} has no version {version}")
        if stage is not None:
            if stage not in STAGES:
                raise RegistryError(f"unknown stage {stage!r}; choose from {STAGES}")
            matching = [entry for entry in versions if entry.stage == stage]
            if not matching:
                raise RegistryError(f"model {name!r} has no version in stage {stage!r}")
            return matching[-1]
        return versions[-1]

    def find(self, name: str, stage: str) -> ModelVersion | None:
        """The version in ``stage`` or ``None``."""
        matching = [entry for entry in self.versions(name) if entry.stage == stage]
        return matching[-1] if matching else None

    def path(self, entry: ModelVersion) -> Path:
        return self.root / entry.name / entry.directory

    def verify(self, name: str, version: int) -> bool:
        """Whether the stored weights still match the checksum recorded at registration."""
        entry = self.get(name, version)
        weights = self.path(entry) / WEIGHTS_FILE
        return weights.is_file() and file_sha256(weights) == entry.weights_sha256

    def load(self, name: str, version: int | None = None, stage: str | None = None) -> AutoencoderRuntime:
        entry = self.get(name, version, stage)
        if not self.verify(name, entry.version):
            raise RegistryError(f"integrity check failed for {name} v{entry.version}")
        return AutoencoderRuntime.load(self.path(entry))

    # ------------------------------------------------------------------ writing
    def _write(self, name: str, versions: list[ModelVersion]) -> None:
        write_json(self.root / name / "index.json", {"name": name, "versions": [v.to_dict() for v in versions]})

    def register(
        self,
        bundle: str | Path,
        name: str,
        *,
        metrics: Mapping[str, float] | None = None,
        config_digest: str | None = None,
        run_id: str | None = None,
        gates_passed: bool | None = None,
        description: str = "",
        model_card: str | None = None,
    ) -> ModelVersion:
        """Copy a model bundle into the registry as a new ``candidate`` version.

        Registering the same weights for the same configuration again returns
        the existing version instead of creating a duplicate.
        """
        check_name(name, "model name")
        bundle = Path(bundle)
        runtime = AutoencoderRuntime.load(bundle)
        checksum = file_sha256(bundle / WEIGHTS_FILE)
        versions = self.versions(name)
        for entry in versions:
            if entry.weights_sha256 == checksum and entry.config_digest == config_digest:
                return entry
        number = versions[-1].version + 1 if versions else 1
        directory = f"v{number:04d}"
        target = self.root / name / directory
        target.mkdir(parents=True, exist_ok=False)
        for file_name in (WEIGHTS_FILE, MODEL_FILE):
            shutil.copy2(bundle / file_name, target / file_name)
        now = utc_now()
        entry = ModelVersion(
            name=name,
            version=number,
            stage="candidate",
            created_utc=now,
            directory=directory,
            weights_sha256=checksum,
            parameters=runtime.parameter_count,
            system=to_plain(runtime.system),
            config_digest=config_digest,
            run_id=run_id,
            gates_passed=gates_passed,
            description=description,
            metrics={key: float(value) for key, value in (metrics or {}).items()},
            transitions=[{"stage": "candidate", "time_utc": now, "reason": "registered"}],
        )
        if model_card is not None:
            (target / "MODEL_CARD.md").write_text(model_card, encoding="utf-8")
        self._write(name, [*versions, entry])
        return entry

    def transition(self, name: str, version: int, stage: str, *, reason: str = "", force: bool = False) -> ModelVersion:
        """Move a version to ``stage``, archiving the previous occupant of an exclusive stage."""
        if stage not in STAGES:
            raise RegistryError(f"unknown stage {stage!r}; choose from {STAGES}")
        current = self.get(name, version)
        if current.stage == stage:
            raise RegistryError(f"{name} v{version} is already in stage {stage!r}")
        if stage in _EXCLUSIVE and not force:
            if current.gates_passed is False:
                raise RegistryError(f"{name} v{version} failed its quality gates; use force to override")
            if not self.verify(name, version):
                raise RegistryError(f"integrity check failed for {name} v{version}")
        now = utc_now()
        updated: list[ModelVersion] = []
        result = current
        for entry in self.versions(name):
            data = entry.to_dict()
            if entry.version == version:
                data["stage"] = stage
                data["transitions"] = [*entry.transitions, {"stage": stage, "time_utc": now, "reason": reason}]
                result = ModelVersion(**data)
                updated.append(result)
            elif stage in _EXCLUSIVE and entry.stage == stage:
                data["stage"] = "archived"
                note = f"superseded by v{version}"
                data["transitions"] = [*entry.transitions, {"stage": "archived", "time_utc": now, "reason": note}]
                updated.append(ModelVersion(**data))
            else:
                updated.append(entry)
        self._write(name, updated)
        return result
