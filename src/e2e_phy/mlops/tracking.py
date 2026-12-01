"""File-based experiment tracking.

Layout under the tracker root::

    <experiment>/<run_id>/meta.json       identity, status, tags, environment
    <experiment>/<run_id>/params.json     flattened parameters
    <experiment>/<run_id>/metrics.jsonl   one JSON object per logged value
    <experiment>/<run_id>/artifacts/      copied files and directories

The tracker has no service dependency. Anything exposing ``start_run`` and a
run with ``log_params``, ``log_metric(s)``, ``log_artifact`` and ``finish`` can
replace it, for example an adapter around a hosted tracking server.
"""

from __future__ import annotations

import json
import math
import re
import secrets
import shutil
import time
from pathlib import Path
from typing import Any, Mapping

from e2e_phy.mlops.environment import capture_environment, utc_now
from e2e_phy.results import read_json, write_json

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def check_name(name: str, what: str = "name") -> str:
    """Names become directory names, so only letters, digits, dot, dash and underscore are allowed."""
    if not isinstance(name, str) or not _NAME.match(name) or ".." in name:
        raise ValueError(f"invalid {what} {name!r}: use letters, digits, '.', '-' and '_'")
    return name


def flatten(data: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """``{"a": {"b": 1}}`` to ``{"a.b": 1}``."""
    flat: dict[str, Any] = {}
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat.update(flatten(value, f"{name}."))
        else:
            flat[name] = value
    return flat


class Run:
    def __init__(self, path: Path, meta: dict[str, Any]) -> None:
        self.path = path
        self.meta = meta
        self._metrics = open(path / "metrics.jsonl", "a", encoding="utf-8")

    @property
    def run_id(self) -> str:
        return self.meta["run_id"]

    def log_params(self, params: Mapping[str, Any]) -> None:
        path = self.path / "params.json"
        current = read_json(path) if path.exists() else {}
        current.update(flatten(params))
        write_json(path, current)

    def log_metric(self, key: str, value: float, step: int | None = None) -> None:
        """Append one value. Non-finite values are stored as ``null``."""
        number = float(value)
        record = {"key": key, "value": number if math.isfinite(number) else None, "step": step, "time": time.time()}
        self._metrics.write(json.dumps(record) + "\n")
        self._metrics.flush()

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        for key, value in metrics.items():
            self.log_metric(key, value, step)

    def log_artifact(self, source: str | Path, name: str | None = None) -> Path:
        """Copy a file or directory into the run's ``artifacts`` folder."""
        source = Path(source)
        target = self.path / "artifacts" / (name or source.name)
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target, dirs_exist_ok=True)
        else:
            shutil.copy2(source, target)
        return target

    def set_tags(self, tags: Mapping[str, Any]) -> None:
        self.meta["tags"].update(tags)
        write_json(self.path / "meta.json", self.meta)

    def finish(self, status: str = "completed") -> None:
        if self._metrics.closed:
            return
        self._metrics.close()
        self.meta["status"] = status
        self.meta["finished_utc"] = utc_now()
        write_json(self.path / "meta.json", self.meta)

    def __enter__(self) -> "Run":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.finish("failed" if exc_type is not None else "completed")


class FileTracker:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def start_run(
        self,
        experiment: str,
        name: str | None = None,
        params: Mapping[str, Any] | None = None,
        tags: Mapping[str, Any] | None = None,
    ) -> Run:
        check_name(experiment, "experiment name")
        run_id = f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{secrets.token_hex(3)}"
        path = self.root / experiment / run_id
        path.mkdir(parents=True, exist_ok=False)
        meta = {
            "run_id": run_id,
            "experiment": experiment,
            "name": name or run_id,
            "status": "running",
            "started_utc": utc_now(),
            "finished_utc": None,
            "tags": dict(tags or {}),
            "environment": capture_environment(),
        }
        write_json(path / "meta.json", meta)
        run = Run(path, meta)
        if params:
            run.log_params(params)
        return run

    def list_runs(self, experiment: str | None = None) -> list[dict[str, Any]]:
        """Run metadata, oldest first."""
        pattern = f"{check_name(experiment, 'experiment name')}/*/meta.json" if experiment else "*/*/meta.json"
        runs = [read_json(path) for path in self.root.glob(pattern)]
        return sorted(runs, key=lambda meta: (meta["started_utc"], meta["run_id"]))

    def run_path(self, experiment: str, run_id: str) -> Path:
        path = self.root / check_name(experiment, "experiment name") / check_name(run_id, "run id")
        if not (path / "meta.json").is_file():
            raise FileNotFoundError(f"no run {run_id!r} in experiment {experiment!r}")
        return path

    def load_run(self, experiment: str, run_id: str) -> dict[str, Any]:
        """Metadata, parameters and the last logged value of every metric."""
        path = self.run_path(experiment, run_id)
        params_path = path / "params.json"
        return {
            "meta": read_json(path / "meta.json"),
            "params": read_json(params_path) if params_path.exists() else {},
            "metrics": latest_metrics(path / "metrics.jsonl"),
        }


def read_metrics(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def latest_metrics(path: str | Path) -> dict[str, float | None]:
    return {record["key"]: record["value"] for record in read_metrics(path)}
