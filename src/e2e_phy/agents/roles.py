"""Evaluator, analyst and release agents."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from e2e_phy.agents.base import Agent
from e2e_phy.analysis.claims import ClaimResult, evaluate_claims, summarize_claims
from e2e_phy.baselines.system import simulate_conventional, uncoded_reference
from e2e_phy.complexity.counts import complexity_report
from e2e_phy.config import ExperimentConfig, digest_of, to_plain
from e2e_phy.mlops.gates import evaluate_gates
from e2e_phy.mlops.model_card import render_model_card
from e2e_phy.mlops.registry import ModelRegistry, ModelVersion
from e2e_phy.models.diagnostics import codebook_diagnostics
from e2e_phy.models.runtime import WEIGHTS_FILE, AutoencoderRuntime, file_sha256
from e2e_phy.results import ExperimentResults
from e2e_phy.simulation.metrics import Curve
from e2e_phy.simulation.monte_carlo import evaluate_autoencoder


class EvaluatorAgent(Agent):
    """Measures a trained model and its conventional equivalent on the full Eb/N0 grid."""

    name = "evaluator"

    def __init__(self, blackboard, log=None) -> None:
        super().__init__(blackboard, log)
        self._baselines: dict[str, dict[str, Curve]] = {}

    def _conventional(self, config: ExperimentConfig) -> dict[str, Curve]:
        """Baseline curves depend only on the system, not on the model, so they are simulated once."""
        key = digest_of(
            {
                "rate": to_plain(config.system.code_rate),
                "order": config.system.modulation_order,
                "conventional": config.to_dict()["conventional"],
                "ebn0_db": list(config.evaluation.ebn0_db),
            }
        )
        if key not in self._baselines:
            if config.conventional.enabled:
                curves = simulate_conventional(config.system, config.conventional, config.evaluation.ebn0_db)
            else:
                curves = [uncoded_reference(config.system.modulation_order, config.evaluation.ebn0_db)]
            self._baselines[key] = {curve.name: curve for curve in curves}
            self.say("baseline", f"simulated {len(curves)} conventional reference curves")
        return self._baselines[key]

    def evaluate(
        self, runtime: AutoencoderRuntime, config: ExperimentConfig, training: Mapping[str, Any] | None = None
    ) -> ExperimentResults:
        curve = evaluate_autoencoder(runtime, config.evaluation)
        results = ExperimentResults(
            config=config,
            autoencoder=curve,
            conventional=self._conventional(config),
            complexity=complexity_report(config.system, config.conventional),
            training=dict(training or {}),
            diagnostics=codebook_diagnostics(runtime).to_dict(),
        )
        first, last = curve.points[0], curve.points[-1]
        self.say(
            "evaluation",
            f"BER {first.ber:.2e} at {first.ebn0_db:g} dB and {last.ber:.2e} at {last.ebn0_db:g} dB "
            f"({last.bit_errors} bit errors in {last.messages} messages at the last point)",
            ber={f"{p.ebn0_db:g}": p.ber for p in curve.points},
        )
        return results


@dataclass
class Assessment:
    recommendation: str
    reasons: list[str]
    healthy: bool
    gates: dict[str, Any]
    claims: list[ClaimResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.recommendation == "release"


class AnalystAgent(Agent):
    """Judges a result against the quality gates and the paper's claims.

    Recommendation: ``release`` when every gate passes, otherwise ``retry`` with
    the failing gates as reasons. Whether the code must be decodable without
    noise is itself a gate (it is one of the default gates).
    """

    name = "analyst"

    def assess(
        self,
        results: ExperimentResults,
        gates: Sequence[Mapping[str, Any]],
        reference_metrics: Mapping[str, float] | None = None,
    ) -> Assessment:
        metrics = results.metrics()
        outcome = evaluate_gates(gates, metrics, reference_metrics)
        claims = evaluate_claims(results)
        wrong = results.diagnostics.get("noise_free_message_errors")
        healthy = wrong == 0
        reasons = [f"gate '{g['name']}' failed: {g['detail']}" for g in outcome["gates"] if not g["passed"]]
        recommendation = "retry" if reasons else "release"
        counts = summarize_claims(claims)
        verdicts = ", ".join(f"{count} {name}" for name, count in counts.items() if count and name != "not_applicable")
        self.say(
            "assessment",
            f"recommendation: {recommendation}"
            + (f" ({'; '.join(reasons)})" if reasons else " (all gates pass)")
            + ("" if healthy else f"; {wrong} messages are decoded wrongly without noise")
            + (f"; paper claims: {verdicts}" if verdicts else ""),
            recommendation=recommendation,
            healthy=healthy,
            reasons=reasons,
            gates=outcome,
            claims=[claim.to_dict() for claim in claims if claim.verdict != "not_applicable"],
        )
        return Assessment(recommendation, reasons, healthy, outcome, claims)


class ReleaseAgent(Agent):
    """Registers an accepted model and moves it to the configured stage."""

    name = "release"

    def __init__(self, blackboard, registry: ModelRegistry, model_name: str, stage: str = "staging", log=None) -> None:
        super().__init__(blackboard, log)
        if stage not in ("candidate", "staging", "production"):
            raise ValueError("release stage must be candidate, staging or production")
        self.registry = registry
        self.model_name = model_name
        self.stage = stage

    def reference_metrics(self) -> dict[str, float] | None:
        production = self.registry.find(self.model_name, "production")
        return production.metrics if production is not None else None

    def release(self, bundle: str | Path, results: ExperimentResults, assessment: Assessment) -> ModelVersion:
        if not assessment.passed:
            raise ValueError("only a model recommended for release can be released")
        checksum = file_sha256(Path(bundle) / WEIGHTS_FILE)
        card = render_model_card(results, model_name=self.model_name, weights_sha256=checksum, gates=assessment.gates)
        version = self.registry.register(
            bundle,
            self.model_name,
            metrics=results.metrics(),
            config_digest=results.config.digest(),
            gates_passed=True,
            description=results.config.description,
            model_card=card,
        )
        if version.stage != self.stage and self.stage != "candidate":
            version = self.registry.transition(
                self.model_name, version.version, self.stage, reason="released by agent campaign"
            )
        self.say(
            "release",
            f"{self.model_name} v{version.version} is in stage '{version.stage}'",
            model=self.model_name,
            version=version.version,
            stage=version.stage,
        )
        return version
