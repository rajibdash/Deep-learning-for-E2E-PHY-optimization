"""Seed-sensitivity study: how often does training reach a healthy model?

For every initialisation scheme and seed one model is trained for a fixed
number of epochs and its health and BER are recorded. This quantifies the
training instability of the narrow low-complexity layout and the effect of the
data-dependent initialisation.
"""

from __future__ import annotations

import dataclasses
import gc
from typing import Any, Callable, Sequence

from e2e_phy.config import SystemConfig, TrainingConfig
from e2e_phy.training.trainer import AutoencoderTrainer


def initialization_study(
    system: SystemConfig,
    training: TrainingConfig,
    seeds: Sequence[int],
    *,
    initializations: Sequence[str] = ("keras_default", "data_dependent"),
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Train ``len(seeds)`` models per initialisation for ``training.epochs`` epochs."""
    runs = []
    for initialization in initializations:
        settings = dataclasses.replace(training, initialization=initialization, max_restarts=0)
        for seed in seeds:
            trainer = AutoencoderTrainer(system, settings, seed=seed)
            history = trainer.train(settings.epochs)
            first_healthy = next((record["epoch"] for record in history if record["healthy"]), None)
            summary = trainer.summary()
            runs.append({**summary, "initialization": initialization, "first_healthy_epoch": first_healthy})
            if log is not None:
                log(
                    f"{initialization:15s} seed {seed:3d}: loss {summary['loss']:.4f} "
                    f"BER@{settings.ebn0_db:g}dB {summary['ber']:.2e} d_min {summary['min_distance']:.2f} "
                    f"{'healthy' if summary['healthy'] else 'NOT healthy'}"
                    + (f" (from epoch {first_healthy})" if first_healthy else "")
                )
            del trainer
            gc.collect()
    summary_rows = []
    for initialization in initializations:
        selected = [run for run in runs if run["initialization"] == initialization]
        healthy = [run for run in selected if run["healthy"]]
        summary_rows.append(
            {
                "initialization": initialization,
                "runs": len(selected),
                "healthy": len(healthy),
                "median_ber_healthy": _median([run["ber"] for run in healthy]),
                "median_ber_all": _median([run["ber"] for run in selected]),
            }
        )
    return {
        "system": system.tag,
        "epochs": training.epochs,
        "steps_per_run": training.steps,
        "training_ebn0_db": training.ebn0_db,
        "seeds": list(seeds),
        "summary": summary_rows,
        "runs": runs,
    }


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else 0.5 * (ordered[middle - 1] + ordered[middle])
