"""Trainer agent: budget-aware successive halving over training trials.

All trials start training. After each rung every surviving trial is scored on
the campaign objective, the best ``1 / reduction`` survive and the rung length
grows by ``reduction``. The last survivor is then trained up to the full number
of epochs. Poor initialisations are thus abandoned after a few epochs instead
of consuming a full run each, and the training budget (gradient steps) is never
exceeded.

Score (lower is better): unhealthy models rank after healthy ones; within each
group the mean ``log10`` BER over the objective Eb/N0 values decides. All trials
are scored at the same operating points and with the same noise, regardless of
the Eb/N0 they train at.
"""

from __future__ import annotations

import gc
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

from e2e_phy.agents.base import Agent, Budget
from e2e_phy.agents.planner import Trial
from e2e_phy.config import SystemConfig, TrainingConfig
from e2e_phy.models.diagnostics import codebook_diagnostics
from e2e_phy.models.runtime import AutoencoderRuntime
from e2e_phy.simulation.monte_carlo import quick_error_rates

_OBJECTIVE_SEED = 7


def objective_value(
    runtime: AutoencoderRuntime, ebn0_db: Sequence[float], messages: int
) -> tuple[float, dict[str, float]]:
    """Mean ``log10`` BER over the objective points; a zero count is floored at half an error."""
    floor = 0.5 / (messages * runtime.system.k)
    rates = {f"{value:g}": quick_error_rates(runtime, value, messages, _OBJECTIVE_SEED)[0] for value in ebn0_db}
    return sum(math.log10(max(rate, floor)) for rate in rates.values()) / len(rates), rates


@dataclass
class Candidate:
    trial: Trial
    trainer: Any
    epochs: int = 0
    healthy: bool = False
    objective: float = math.inf
    ber: dict[str, float] = field(default_factory=dict)
    eliminated_in_rung: int | None = None

    @property
    def score(self) -> tuple[bool, float]:
        return (not self.healthy, self.objective)

    def row(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial.trial_id,
            "seed": self.trial.seed,
            "overrides": self.trial.overrides,
            "epochs": self.epochs,
            "healthy": self.healthy,
            "objective": self.objective,
            "ber": self.ber,
            "eliminated_in_rung": self.eliminated_in_rung,
        }


@dataclass
class TrainingOutcome:
    runtime: AutoencoderRuntime | None
    best: dict[str, Any] | None
    summary: dict[str, Any] | None
    history: list[dict[str, Any]]
    leaderboard: list[dict[str, Any]]
    steps_used: int

    @property
    def healthy(self) -> bool:
        return bool(self.best and self.best["healthy"])

    def training_record(self) -> dict[str, Any]:
        """The winner in the format of :meth:`e2e_phy.training.TrainingResult.to_dict`."""
        if self.summary is None:
            return {}
        return {
            "selected_attempt": 0,
            "healthy": bool(self.summary["healthy"]),
            "total_steps": self.steps_used,
            "duration_s": self.summary["duration_s"],
            "attempts": [{"attempt": 0, **self.summary}],
            "history": self.history,
        }


class TrainerAgent(Agent):
    name = "trainer"

    def __init__(
        self,
        blackboard,
        system: SystemConfig,
        base_training: TrainingConfig,
        budget: Budget,
        *,
        objective_ebn0_db: Sequence[float],
        objective_messages: int = 100_000,
        first_rung_epochs: int = 3,
        reduction: int = 3,
        log=None,
    ) -> None:
        super().__init__(blackboard, log)
        if first_rung_epochs < 1 or reduction < 2:
            raise ValueError("first_rung_epochs must be >= 1 and reduction >= 2")
        self.system = system
        self.base_training = base_training
        self.budget = budget
        self.objective_ebn0_db = tuple(objective_ebn0_db)
        self.objective_messages = objective_messages
        self.first_rung_epochs = first_rung_epochs
        self.reduction = reduction

    def _advance(self, candidate: Candidate, epochs: int) -> int:
        """Train up to ``epochs`` more epochs within the budget, then rescore. Returns epochs trained."""
        trainer = candidate.trainer
        wanted = min(epochs, self.base_training.epochs - trainer.epochs_done)
        affordable = self.budget.affordable_epochs(trainer.steps_per_epoch, wanted)
        if affordable > 0:
            self.budget.charge(affordable * trainer.steps_per_epoch)
            trainer.train(affordable)
        runtime = trainer.snapshot()
        candidate.epochs = trainer.epochs_done
        candidate.healthy = codebook_diagnostics(runtime).healthy
        candidate.objective, candidate.ber = objective_value(runtime, self.objective_ebn0_db, self.objective_messages)
        return affordable

    def run(self, trials: Sequence[Trial], round_index: int = 0) -> TrainingOutcome:
        # Imported here so that the agents package can be used for planning and analysis without TensorFlow.
        from e2e_phy.training import AutoencoderTrainer

        used_before = self.budget.used_steps
        candidates = [
            Candidate(
                trial, AutoencoderTrainer(self.system, trial.training_config(self.base_training), seed=trial.seed)
            )
            for trial in trials
        ]
        if not candidates:
            return TrainingOutcome(None, None, None, [], [], 0)
        alive = list(candidates)
        epochs, rung = self.first_rung_epochs, 0
        while True:
            trained = sum(self._advance(candidate, epochs) for candidate in alive)
            alive.sort(key=lambda candidate: candidate.score)
            leader = alive[0]
            self.say(
                "rung",
                f"round {round_index} rung {rung}: {len(alive)} trials, leader {leader.trial.trial_id} "
                f"({'healthy' if leader.healthy else 'not healthy'}, objective {leader.objective:.3f}), "
                f"{self.budget.remaining} steps left",
                round=round_index,
                rung=rung,
                leaderboard=[candidate.row() for candidate in alive],
            )
            if len(alive) == 1 or trained == 0:
                break
            keep = max(1, math.ceil(len(alive) / self.reduction))
            for candidate in alive[keep:]:
                candidate.eliminated_in_rung = rung
                candidate.trainer = None
            alive = alive[:keep]
            gc.collect()
            if len(alive) == 1:
                break  # the survivor is trained to the end below
            epochs *= self.reduction
            rung += 1

        best = alive[0]
        remaining_epochs = self.base_training.epochs - best.trainer.epochs_done
        if remaining_epochs > 0 and self._advance(best, remaining_epochs) > 0:
            self.say(
                "final",
                f"round {round_index}: {best.trial.trial_id} trained to {best.trainer.epochs_done} epochs "
                f"({'healthy' if best.healthy else 'not healthy'}, objective {best.objective:.3f})",
                round=round_index,
                candidate=best.row(),
            )
        outcome = TrainingOutcome(
            runtime=best.trainer.export(),
            best=best.row(),
            summary=best.trainer.summary(),
            history=list(best.trainer.history),
            leaderboard=[candidate.row() for candidate in sorted(candidates, key=lambda c: c.score)],
            steps_used=self.budget.used_steps - used_before,
        )
        for candidate in candidates:
            candidate.trainer = None
        gc.collect()
        return outcome
