"""Planner agent: turns a search space into concrete training trials.

The search space maps training hyper-parameters to candidate values, e.g.
``{"ebn0_db": [3, 5, 7], "learning_rate": [0.001, 0.003]}``. Every point of the
Cartesian product is run with ``seeds_per_point`` independent initialisations,
because for this model the seed matters as much as the hyper-parameters. When
the grid exceeds ``max_points`` a seeded random subset is used.

In a refinement round the planner keeps the best points of the previous round
and proposes fresh seeds for them.
"""

from __future__ import annotations

import dataclasses
import itertools
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from e2e_phy.agents.base import Agent
from e2e_phy.config import ConfigError, TrainingConfig

SEARCHABLE = ("ebn0_db", "learning_rate", "batch_size", "initialization")


@dataclass(frozen=True)
class Trial:
    trial_id: str
    seed: int
    overrides: dict[str, Any]

    def training_config(self, base: TrainingConfig) -> TrainingConfig:
        """The trial's training settings; restarts are disabled because the trainer agent manages seeds."""
        return dataclasses.replace(base, **self.overrides, seed=self.seed, max_restarts=0)


def validate_search_space(search_space: Mapping[str, Sequence[Any]]) -> dict[str, tuple[Any, ...]]:
    validated = {}
    for key, values in search_space.items():
        if key not in SEARCHABLE:
            raise ConfigError(f"search space key {key!r} is not searchable; choose from {SEARCHABLE}")
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or len(values) == 0:
            raise ConfigError(f"search space values for {key!r} must be a non-empty list")
        validated[key] = tuple(values)
    return validated


class PlannerAgent(Agent):
    name = "planner"

    def __init__(
        self,
        blackboard,
        search_space: Mapping[str, Sequence[Any]],
        *,
        seeds_per_point: int = 2,
        max_points: int = 8,
        seed: int = 0,
        log=None,
    ) -> None:
        super().__init__(blackboard, log)
        if seeds_per_point < 1 or max_points < 1:
            raise ConfigError("seeds_per_point and max_points must be >= 1")
        self.search_space = validate_search_space(search_space)
        self.seeds_per_point = seeds_per_point
        self.max_points = max_points
        self.seed = seed

    def grid(self) -> list[dict[str, Any]]:
        keys = list(self.search_space)
        grid = itertools.product(*(self.search_space[key] for key in keys))
        points = [dict(zip(keys, values, strict=True)) for values in grid]
        if len(points) > self.max_points:
            chosen = np.random.default_rng(self.seed).choice(len(points), self.max_points, replace=False)
            points = [points[index] for index in sorted(chosen)]
        return points

    def propose(
        self, base: TrainingConfig, round_index: int, focus: Sequence[Mapping[str, Any]] | None = None
    ) -> list[Trial]:
        """Trials for one round: the whole grid, or fresh seeds for the ``focus`` points."""
        points = [dict(point) for point in focus] if focus else self.grid()
        for point in points:
            # Fail here, before any compute is spent, if a value is invalid.
            dataclasses.replace(base, **point)
        trials = []
        for point_index, point in enumerate(points):
            for replica in range(self.seeds_per_point):
                seed = base.seed + 1000 * round_index + self.seeds_per_point * point_index + replica
                trials.append(Trial(f"r{round_index}-p{point_index}-s{seed}", seed, point))
        mode = "refining the best points with fresh seeds" if focus else "covering the search grid"
        self.say(
            "plan",
            f"round {round_index}: {len(trials)} trials over {len(points)} hyper-parameter points, {mode}",
            round=round_index,
            trials=[dataclasses.asdict(trial) for trial in trials],
        )
        return trials
