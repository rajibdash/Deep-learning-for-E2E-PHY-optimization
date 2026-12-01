"""Staged, cached and tracked experiment pipeline.

Stages, in order::

    train -> evaluate -> baseline -> complexity -> analyze -> gate -> report -> register

Each stage writes its outputs under the run directory
``<output>/pipeline/<experiment>/<config digest>/`` together with a manifest
holding a fingerprint of its inputs and the SHA-256 of its outputs. A stage is
skipped when its manifest matches and its outputs are intact, so an interrupted
run resumes where it stopped and a change to, say, the gate file re-runs only
the stages that depend on it. Downstream fingerprints include upstream output
hashes, so retraining invalidates everything computed from the old weights.

A model is registered only when all quality gates pass. Without a gate file the
default gates of :mod:`e2e_phy.mlops.gates` apply.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from e2e_phy import __version__
from e2e_phy.analysis.claims import ClaimResult, evaluate_claims
from e2e_phy.analysis.report import write_report
from e2e_phy.baselines.system import simulate_conventional, uncoded_reference
from e2e_phy.complexity.counts import complexity_report
from e2e_phy.config import ExperimentConfig, digest_of, save_config, to_plain
from e2e_phy.mlops.environment import utc_now
from e2e_phy.mlops.gates import DEFAULT_GATES, evaluate_gates, validate_gates
from e2e_phy.mlops.model_card import render_model_card
from e2e_phy.mlops.registry import ModelRegistry, ModelVersion
from e2e_phy.mlops.tracking import FileTracker, Run
from e2e_phy.models.diagnostics import codebook_diagnostics
from e2e_phy.models.runtime import MODEL_FILE, WEIGHTS_FILE, AutoencoderRuntime, file_sha256
from e2e_phy.results import ExperimentResults, read_json, write_json
from e2e_phy.simulation.metrics import Curve
from e2e_phy.simulation.monte_carlo import evaluate_autoencoder

STAGES = ("train", "evaluate", "baseline", "complexity", "analyze", "gate", "report", "register")
Log = Callable[[str], None]


@dataclass
class PipelineOptions:
    output_dir: Path = Path("runs")
    # None selects the default gates; an empty list disables gating.
    gates: Sequence[dict[str, Any]] | None = None
    # Registry name; defaults to the experiment name.
    model_name: str | None = None
    register: bool = True
    force: bool = False
    track: bool = True


@dataclass
class PipelineResult:
    run_dir: Path
    results: ExperimentResults
    claims: list[ClaimResult]
    gates: dict[str, Any]
    passed: bool
    model_version: ModelVersion | None
    stages: dict[str, dict[str, Any]] = field(default_factory=dict)
    tracker_run_id: str | None = None

    @property
    def report_path(self) -> Path:
        return self.run_dir / "report" / "report.md"

    @property
    def model_dir(self) -> Path:
        return self.run_dir / "model"


class _Stages:
    """Runs stage actions with input fingerprints and output integrity checks."""

    def __init__(self, run_dir: Path, force: bool, log: Log) -> None:
        self.run_dir = run_dir
        self.force = force
        self.log = log
        self.summary: dict[str, dict[str, Any]] = {}

    def hash(self, relative: str) -> str:
        return file_sha256(self.run_dir / relative)

    def run(self, name: str, inputs: Any, outputs: Sequence[str], action: Callable[[], None]) -> bool:
        """Execute ``action`` unless a valid cached result exists. Returns whether it was cached."""
        manifest_path = self.run_dir / "stages" / f"{name}.json"
        fingerprint = digest_of({"stage": name, "package": __version__, "inputs": inputs})
        if not self.force and manifest_path.is_file():
            manifest = read_json(manifest_path)
            intact = all(
                (self.run_dir / relative).is_file() and self.hash(relative) == checksum
                for relative, checksum in manifest.get("outputs", {}).items()
            )
            if (
                manifest.get("fingerprint") == fingerprint
                and set(manifest.get("outputs", {})) == set(outputs)
                and intact
            ):
                self.log(f"[{name}] up to date")
                self.summary[name] = {"cached": True, "duration_s": 0.0}
                return True
        self.log(f"[{name}] running")
        started = time.perf_counter()
        action()
        duration = round(time.perf_counter() - started, 3)
        write_json(
            manifest_path,
            {
                "stage": name,
                "fingerprint": fingerprint,
                "finished_utc": utc_now(),
                "duration_s": duration,
                "outputs": {relative: self.hash(relative) for relative in outputs},
            },
        )
        self.summary[name] = {"cached": False, "duration_s": duration}
        return False


def run_directory(config: ExperimentConfig, output_dir: str | Path) -> Path:
    return Path(output_dir) / "pipeline" / config.name / config.digest()[:12]


def run_pipeline(config: ExperimentConfig, options: PipelineOptions | None = None, log: Log = print) -> PipelineResult:
    options = options or PipelineOptions()
    gates_spec = validate_gates(DEFAULT_GATES if options.gates is None else options.gates)
    run_dir = run_directory(config, options.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, run_dir / "config.yaml")
    registry = ModelRegistry(Path(options.output_dir) / "registry")
    model_name = options.model_name or config.name

    run: Run | None = None
    if options.track:
        tracker = FileTracker(Path(options.output_dir) / "tracking")
        run = tracker.start_run(
            config.name,
            params=config.to_dict(),
            tags={"config_digest": config.digest(), "run_dir": str(run_dir), "model_name": model_name},
        )
    try:
        result = _execute(config, options, gates_spec, run_dir, registry, model_name, run, log)
    except BaseException:
        if run is not None:
            run.finish("failed")
        raise
    if run is not None:
        run.log_metrics(result.results.metrics())
        run.log_artifact(run_dir / "results.json")
        run.log_artifact(run_dir / "report", "report")
        run.set_tags(
            {
                "gates_passed": result.passed,
                "cached_stages": [name for name, info in result.stages.items() if info.get("cached")],
                "model_version": result.model_version.version if result.model_version else None,
            }
        )
        run.finish("completed")
        result.tracker_run_id = run.run_id
    return result


def _execute(
    config: ExperimentConfig,
    options: PipelineOptions,
    gates_spec: list[dict[str, Any]],
    run_dir: Path,
    registry: ModelRegistry,
    model_name: str,
    run: Run | None,
    log: Log,
) -> PipelineResult:
    stages = _Stages(run_dir, options.force, log)
    system, training, evaluation, conventional = config.system, config.training, config.evaluation, config.conventional
    model_files = [f"model/{WEIGHTS_FILE}", f"model/{MODEL_FILE}"]

    def train() -> None:
        # Imported here so that every other stage works without TensorFlow.
        from e2e_phy.training import train_autoencoder

        def on_epoch(record: dict[str, Any]) -> None:
            if run is not None:
                step = record["attempt"] * training.epochs + record["epoch"]
                run.log_metrics({f"epoch.{key}": record[key] for key in ("loss", "ber", "min_distance")}, step)

        outcome = train_autoencoder(system, training, on_epoch=on_epoch, log=log)
        outcome.runtime.save(run_dir / "model")
        write_json(run_dir / "training.json", outcome.to_dict())

    stages.run(
        "train", {"system": to_plain(system), "training": to_plain(training)}, [*model_files, "training.json"], train
    )
    weights_hash = stages.hash(model_files[0])

    def evaluate() -> None:
        runtime = AutoencoderRuntime.load(run_dir / "model")
        curve = evaluate_autoencoder(runtime, evaluation, progress=log)
        write_json(
            run_dir / "autoencoder.json",
            {"curve": curve.to_dict(), "diagnostics": codebook_diagnostics(runtime).to_dict()},
        )

    stages.run(
        "evaluate", {"evaluation": to_plain(evaluation), "weights": weights_hash}, ["autoencoder.json"], evaluate
    )

    def baseline() -> None:
        if conventional.enabled:
            curves = simulate_conventional(system, conventional, evaluation.ebn0_db, progress=log)
        else:
            curves = [uncoded_reference(system.modulation_order, evaluation.ebn0_db)]
        write_json(run_dir / "conventional.json", {curve.name: curve.to_dict() for curve in curves})

    baseline_inputs = {
        "code_rate": to_plain(system.code_rate),
        "modulation_order": system.modulation_order,
        "conventional": config.to_dict()["conventional"],
        "ebn0_db": list(evaluation.ebn0_db),
    }
    stages.run("baseline", baseline_inputs, ["conventional.json"], baseline)

    def complexity() -> None:
        write_json(run_dir / "complexity.json", complexity_report(system, conventional))

    complexity_inputs = {"system": to_plain(system), "conventional": config.to_dict()["conventional"]}
    stages.run("complexity", complexity_inputs, ["complexity.json"], complexity)

    def load_results() -> ExperimentResults:
        evaluated = read_json(run_dir / "autoencoder.json")
        return ExperimentResults(
            config=config,
            autoencoder=Curve.from_dict(evaluated["curve"]),
            conventional={n: Curve.from_dict(c) for n, c in read_json(run_dir / "conventional.json").items()},
            complexity=read_json(run_dir / "complexity.json"),
            training=read_json(run_dir / "training.json"),
            diagnostics=evaluated["diagnostics"],
        )

    def analyze() -> None:
        results = load_results()
        results.save(run_dir / "results.json")
        write_json(run_dir / "claims.json", [claim.to_dict() for claim in evaluate_claims(results)])

    upstream = ["training.json", "autoencoder.json", "conventional.json", "complexity.json"]
    analyze_inputs = {"config": config.digest(), "upstream": {name: stages.hash(name) for name in upstream}}
    stages.run("analyze", analyze_inputs, ["results.json", "claims.json"], analyze)
    results = ExperimentResults.load(run_dir / "results.json")
    claims = [ClaimResult(**claim) for claim in read_json(run_dir / "claims.json")]

    production = registry.find(model_name, "production")
    reference = production.metrics if production is not None else None

    def gate() -> None:
        write_json(run_dir / "gates.json", evaluate_gates(gates_spec, results.metrics(), reference))

    gate_inputs = {"gates": gates_spec, "results": stages.hash("results.json"), "reference": reference}
    stages.run("gate", gate_inputs, ["gates.json"], gate)
    gates = read_json(run_dir / "gates.json")
    for outcome in gates["gates"]:
        log(f"[gate] {'pass' if outcome['passed'] else 'FAIL'}: {outcome['name']} - {outcome['detail']}")

    def report() -> None:
        runtime = AutoencoderRuntime.load(run_dir / "model")
        write_report(results, run_dir / "report", runtime=runtime, claims=claims, gates=gates)

    report_inputs = {
        "results": stages.hash("results.json"),
        "claims": stages.hash("claims.json"),
        "gates": stages.hash("gates.json"),
        "weights": weights_hash,
    }
    stages.run("report", report_inputs, ["report/report.md"], report)

    version: ModelVersion | None = None
    if not options.register:
        stages.summary["register"] = {"cached": False, "skipped": "registration disabled"}
    elif not gates["passed"]:
        stages.summary["register"] = {"cached": False, "skipped": "quality gates failed"}
        log("[register] skipped: quality gates failed")
    else:
        card = render_model_card(
            results,
            model_name=model_name,
            weights_sha256=weights_hash,
            gates=gates,
            run_id=run.run_id if run is not None else None,
        )
        version = registry.register(
            run_dir / "model",
            model_name,
            metrics=results.metrics(),
            config_digest=config.digest(),
            run_id=run.run_id if run is not None else None,
            gates_passed=True,
            description=config.description,
            model_card=card,
        )
        stages.summary["register"] = {"cached": False, "version": version.version}
        log(f"[register] {model_name} v{version.version} ({version.stage})")

    return PipelineResult(
        run_dir=run_dir,
        results=results,
        claims=claims,
        gates=gates,
        passed=bool(gates["passed"]),
        model_version=version,
        stages=stages.summary,
    )
