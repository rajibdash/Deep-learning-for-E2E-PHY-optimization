"""Campaign orchestrator: an observe - decide - act loop over the specialised agents.

A campaign searches training hyper-parameters and seeds for one system
configuration under a training budget, validates the winner and releases it::

    plan -> train (successive halving) -> evaluate -> analyze -> release
                 ^                                      |
                 +------ plan (fresh seeds) <- retry ---+

Each step is chosen by a policy from the legal actions of the current state
and recorded on the blackboard, which is saved as ``trace.json``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml

from e2e_phy.agents.base import Blackboard, Budget, Log
from e2e_phy.agents.planner import PlannerAgent, Trial, validate_search_space
from e2e_phy.agents.policy import CampaignState, Decision, RuleBasedPolicy, legal_actions
from e2e_phy.agents.roles import AnalystAgent, Assessment, EvaluatorAgent, ReleaseAgent
from e2e_phy.agents.trainer import TrainerAgent, TrainingOutcome
from e2e_phy.analysis.report import write_report
from e2e_phy.config import ConfigError, ExperimentConfig, build_config, load_config_dict
from e2e_phy.mlops.gates import DEFAULT_GATES, load_gates, validate_gates
from e2e_phy.mlops.registry import ModelRegistry, ModelVersion
from e2e_phy.mlops.tracking import FileTracker, check_name
from e2e_phy.results import ExperimentResults

_KEYS = {
    "name",
    "experiment",
    "preset",
    "overrides",
    "search_space",
    "seeds_per_point",
    "max_points",
    "objective",
    "budget",
    "halving",
    "max_rounds",
    "refine_points",
    "gates",
    "release",
}


@dataclass(frozen=True)
class CampaignConfig:
    name: str
    experiment: ExperimentConfig
    search_space: dict[str, tuple[Any, ...]]
    training_steps: int
    seeds_per_point: int = 2
    max_points: int = 8
    objective_ebn0_db: tuple[float, ...] = (4.0, 8.0)
    objective_messages: int = 100_000
    first_rung_epochs: int = 3
    reduction: int = 3
    max_rounds: int = 2
    refine_points: int = 2
    gates: tuple[dict[str, Any], ...] = DEFAULT_GATES
    model_name: str | None = None
    release_stage: str = "staging"

    def __post_init__(self) -> None:
        check_name(self.name, "campaign name")
        validate_search_space(self.search_space)
        for label, value in (
            ("budget.training_steps", self.training_steps),
            ("max_rounds", self.max_rounds),
            ("refine_points", self.refine_points),
            ("objective.messages", self.objective_messages),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ConfigError(f"{label} must be a positive integer")
        if not self.objective_ebn0_db:
            raise ConfigError("objective.ebn0_db must not be empty")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], base_dir: str | Path | None = None) -> "CampaignConfig":
        unknown = sorted(set(data) - _KEYS)
        if unknown:
            raise ConfigError(f"unknown campaign key(s) {unknown}; allowed: {sorted(_KEYS)}")
        for key in ("name", "experiment", "search_space", "budget"):
            if key not in data:
                raise ConfigError(f"campaign needs '{key}'")
        base_dir = Path(base_dir) if base_dir is not None else Path.cwd()

        experiment = data["experiment"]
        if isinstance(experiment, str):
            experiment = load_config_dict(_resolve(experiment, base_dir))
        config = build_config(experiment, preset=data.get("preset"), overrides=data.get("overrides") or {})

        # No "gates" key selects the default gates; an empty list disables gating.
        gates = data.get("gates", list(DEFAULT_GATES))
        gates = load_gates(_resolve(gates, base_dir)) if isinstance(gates, str) else validate_gates(gates or [])

        objective, halving, release = data.get("objective") or {}, data.get("halving") or {}, data.get("release") or {}
        budget = data["budget"]
        if not isinstance(budget, Mapping) or "training_steps" not in budget:
            raise ConfigError("budget needs 'training_steps'")
        optional = {
            "seeds_per_point": data.get("seeds_per_point"),
            "max_points": data.get("max_points"),
            "objective_ebn0_db": tuple(float(v) for v in objective["ebn0_db"]) if "ebn0_db" in objective else None,
            "objective_messages": objective.get("messages"),
            "first_rung_epochs": halving.get("first_rung_epochs"),
            "reduction": halving.get("reduction"),
            "max_rounds": data.get("max_rounds"),
            "refine_points": data.get("refine_points"),
            "model_name": release.get("model_name"),
            "release_stage": release.get("stage"),
        }
        return cls(
            name=data["name"],
            experiment=config,
            search_space=validate_search_space(data["search_space"]),
            training_steps=budget["training_steps"],
            gates=tuple(gates),
            **{key: value for key, value in optional.items() if value is not None},
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "CampaignConfig":
        path = Path(path)
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ConfigError(f"campaign file not found: {path}") from exc
        except yaml.YAMLError as exc:
            raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
        if not isinstance(data, Mapping):
            raise ConfigError(f"{path} must contain a YAML mapping")
        return cls.from_dict(data, base_dir=path.parent)


def _resolve(reference: str, base_dir: Path) -> Path:
    """A path in a campaign file is relative to that file, or else to the working directory."""
    candidate = base_dir / reference
    return candidate if candidate.exists() else Path(reference)


@dataclass
class CampaignResult:
    name: str
    run_dir: Path
    rounds: int
    steps_used: int
    decisions: list[Decision]
    stop_reason: str
    results: ExperimentResults | None = None
    assessment: Assessment | None = None
    released: ModelVersion | None = None
    leaderboards: list[list[dict[str, Any]]] = field(default_factory=list)

    @property
    def succeeded(self) -> bool:
        return self.released is not None


class Orchestrator:
    def __init__(
        self,
        campaign: CampaignConfig,
        output_dir: str | Path = "runs",
        *,
        policy: Any | None = None,
        log: Log | None = print,
    ) -> None:
        self.campaign = campaign
        self.output_dir = Path(output_dir)
        self.run_dir = self.output_dir / "campaigns" / campaign.name
        self.policy = policy or RuleBasedPolicy()
        self.log = log
        self.blackboard = Blackboard()
        self.budget = Budget(campaign.training_steps)
        config = campaign.experiment
        self.planner = PlannerAgent(
            self.blackboard,
            campaign.search_space,
            seeds_per_point=campaign.seeds_per_point,
            max_points=campaign.max_points,
            seed=config.training.seed,
            log=log,
        )
        self.trainer = TrainerAgent(
            self.blackboard,
            config.system,
            config.training,
            self.budget,
            objective_ebn0_db=campaign.objective_ebn0_db,
            objective_messages=campaign.objective_messages,
            first_rung_epochs=campaign.first_rung_epochs,
            reduction=campaign.reduction,
            log=log,
        )
        self.evaluator = EvaluatorAgent(self.blackboard, log)
        self.analyst = AnalystAgent(self.blackboard, log)
        self.release = ReleaseAgent(
            self.blackboard,
            ModelRegistry(self.output_dir / "registry"),
            campaign.model_name or config.name,
            campaign.release_stage,
            log,
        )

    def run(self) -> CampaignResult:
        campaign = self.campaign
        config = campaign.experiment
        self.run_dir.mkdir(parents=True, exist_ok=True)
        tracker_run = FileTracker(self.output_dir / "tracking").start_run(
            campaign.name,
            params={"experiment": config.to_dict(), "search_space": campaign.search_space},
            tags={"kind": "agent_campaign", "config_digest": config.digest()},
        )
        round_index = 0
        trials: list[Trial] | None = None
        outcome: TrainingOutcome | None = None
        results: ExperimentResults | None = None
        assessment: Assessment | None = None
        released: ModelVersion | None = None
        decisions: list[Decision] = []
        leaderboards: list[list[dict[str, Any]]] = []
        summary = ""
        try:
            while True:
                state = CampaignState(
                    round=round_index,
                    max_rounds=campaign.max_rounds,
                    budget_remaining=self.budget.remaining,
                    budget_total=self.budget.training_steps,
                    planned=trials is not None,
                    trained=outcome is not None,
                    evaluated=results is not None,
                    assessed=assessment is not None,
                    recommendation=assessment.recommendation if assessment else None,
                    released=released is not None,
                    summary=summary,
                )
                legal = legal_actions(state)
                decision = self.policy.decide(state, legal)
                if decision.action not in legal:
                    decision = RuleBasedPolicy().decide(state, legal)
                decisions.append(decision)
                self.blackboard.post(
                    "orchestrator",
                    "decision",
                    action=decision.action,
                    reason=decision.reason,
                    source=decision.source,
                    legal=list(legal),
                    round=round_index,
                )
                if self.log is not None:
                    self.log(f"[orchestrator] {decision.action}: {decision.reason} ({decision.source})")

                if decision.action == "stop":
                    break
                if decision.action == "plan":
                    focus = None
                    if assessment is not None:
                        round_index += 1
                        focus = _best_points(leaderboards[-1], campaign.refine_points)
                        outcome = results = assessment = None
                    trials = self.planner.propose(config.training, round_index, focus)
                elif decision.action == "train":
                    outcome = self.trainer.run(trials or [], round_index)
                    leaderboards.append(outcome.leaderboard)
                    if outcome.runtime is None:
                        summary = "no trial could be trained"
                        break
                    outcome.runtime.save(self.run_dir / "model")
                    summary = f"best trial {outcome.best['trial_id']}, healthy={outcome.healthy}"
                elif decision.action == "evaluate":
                    results = self.evaluator.evaluate(outcome.runtime, config, outcome.training_record())
                    results.save(self.run_dir / "results.json")
                elif decision.action == "analyze":
                    assessment = self.analyst.assess(results, campaign.gates, self.release.reference_metrics())
                    write_report(
                        results,
                        self.run_dir / "report",
                        runtime=outcome.runtime,
                        claims=assessment.claims,
                        gates=assessment.gates,
                    )
                    summary = f"recommendation {assessment.recommendation}; " + "; ".join(assessment.reasons)
                elif decision.action == "release":
                    released = self.release.release(self.run_dir / "model", results, assessment)
        except BaseException:
            self.blackboard.save(self.run_dir / "trace.json")
            tracker_run.finish("failed")
            raise

        result = CampaignResult(
            name=campaign.name,
            run_dir=self.run_dir,
            rounds=round_index + 1,
            steps_used=self.budget.used_steps,
            decisions=decisions,
            stop_reason=decisions[-1].reason if decisions else "",
            results=results,
            assessment=assessment,
            released=released,
            leaderboards=leaderboards,
        )
        self.blackboard.save(self.run_dir / "trace.json")
        (self.run_dir / "summary.md").write_text(render_summary(campaign, result), encoding="utf-8")
        if results is not None:
            tracker_run.log_metrics(results.metrics())
        tracker_run.log_metric("campaign.steps_used", self.budget.used_steps)
        tracker_run.log_metric("campaign.rounds", result.rounds)
        tracker_run.log_artifact(self.run_dir / "trace.json")
        tracker_run.log_artifact(self.run_dir / "summary.md")
        tracker_run.set_tags({"released": released is not None, "stop_reason": result.stop_reason})
        tracker_run.finish("completed")
        return result


def _best_points(leaderboard: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """Hyper-parameter points of the best trials, without repetition."""
    points: list[dict[str, Any]] = []
    for row in leaderboard:
        if row["overrides"] not in points:
            points.append(row["overrides"])
        if len(points) == count:
            break
    return points


def render_summary(campaign: CampaignConfig, result: CampaignResult) -> str:
    lines = [
        f"# Campaign summary: {campaign.name}",
        "",
        f"- System: `{campaign.experiment.system.tag}`",
        f"- Search space: {dict(campaign.search_space)} with {campaign.seeds_per_point} seeds per point",
        f"- Objective: mean log10 BER at {list(campaign.objective_ebn0_db)} dB",
        f"- Training budget: {result.steps_used} of {campaign.training_steps} gradient steps used",
        f"- Rounds: {result.rounds} of {campaign.max_rounds}",
        f"- Outcome: {'released' if result.released else 'not released'} ({result.stop_reason})",
        "",
        "## Decisions",
        "",
        "| # | Action | Source | Reason |",
        "|---|---|---|---|",
    ]
    lines += [f"| {i} | {d.action} | {d.source} | {d.reason} |" for i, d in enumerate(result.decisions, start=1)]
    for index, leaderboard in enumerate(result.leaderboards):
        lines += [
            "",
            f"## Round {index} leaderboard",
            "",
            "Objective and health are those measured after the last epoch a trial was trained for.",
            "",
            "| Trial | Hyper-parameters | Epochs | Healthy | Objective | Eliminated in rung |",
            "|---|---|---|---|---|---|",
        ]
        for row in leaderboard:
            eliminated = "-" if row["eliminated_in_rung"] is None else row["eliminated_in_rung"]
            lines.append(
                f"| {row['trial_id']} | {row['overrides']} | {row['epochs']} | "
                f"{'yes' if row['healthy'] else 'no'} | {row['objective']:.3f} | {eliminated} |"
            )
    if result.assessment is not None:
        lines += ["", "## Assessment", "", f"Recommendation: **{result.assessment.recommendation}**", ""]
        lines += [f"- {reason}" for reason in result.assessment.reasons] or ["- all gates pass"]
    if result.released is not None:
        lines += [
            "",
            "## Release",
            "",
            f"`{result.released.name}` v{result.released.version}, stage `{result.released.stage}`, "
            f"weights SHA-256 `{result.released.weights_sha256}`.",
        ]
    return "\n".join(lines) + "\n"
