"""Training of the autoencoders (Section III of the paper).

Procedure: draw ``num_messages`` uniform random messages once, then run
``epochs`` passes over them in mini-batches with Adam, minimising binary
cross-entropy (low-complexity model) or categorical cross-entropy (baseline
model) through the AWGN layer at a fixed training Eb/N0.

After every epoch the current weights are snapshotted into a NumPy runtime and
checked: minimum codeword distance, noise-free decoding errors, and BER/MER at
the training Eb/N0 from a fixed-seed batch. A run whose final model is not
healthy (see :mod:`e2e_phy.models.diagnostics`) is repeated with the next seed,
up to ``max_restarts`` times, and the best attempt is returned.
"""

from __future__ import annotations

import gc
import math
import time
from dataclasses import dataclass
from typing import Any, Callable

import keras
import numpy as np

from e2e_phy import __version__
from e2e_phy.bits import messages_to_bits
from e2e_phy.channels.awgn import noise_std
from e2e_phy.config import SystemConfig, TrainingConfig, to_plain
from e2e_phy.models.diagnostics import codebook_diagnostics
from e2e_phy.models.keras_model import build_keras_autoencoder
from e2e_phy.models.runtime import AutoencoderRuntime
from e2e_phy.seeding import named_rng
from e2e_phy.simulation.monte_carlo import quick_error_rates

EpochCallback = Callable[[dict[str, Any]], None]
_DIAGNOSTICS_SEED = 0


class TrainingError(RuntimeError):
    """Raised when training produces a non-finite loss."""


def training_data(system: SystemConfig, num_messages: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Model inputs and targets for ``num_messages`` uniform random messages."""
    messages = named_rng(seed, "training-data").integers(0, system.M, size=num_messages)
    if system.model_type == "low_complexity":
        bits = messages_to_bits(messages, system.k).astype(np.float32)
        return bits, bits
    indices = messages.astype(np.int32)
    return indices, indices


class AutoencoderTrainer:
    """One model under training. :meth:`train` may be called repeatedly to continue."""

    def __init__(
        self,
        system: SystemConfig,
        training: TrainingConfig,
        *,
        seed: int | None = None,
        on_epoch: EpochCallback | None = None,
    ) -> None:
        self.system = system
        self.training = training
        self.seed = training.seed if seed is None else int(seed)
        self.on_epoch = on_epoch
        self.noise_stddev = noise_std(training.ebn0_db, float(system.bits_per_channel_use))
        self.autoencoder = build_keras_autoencoder(
            system, self.noise_stddev, seed=self.seed, initialization=training.initialization
        )
        self._inputs, self._targets = training_data(system, training.num_messages, self.seed)
        self.steps_per_epoch = -(-training.num_messages // training.batch_size)
        if system.model_type == "low_complexity":
            loss: keras.losses.Loss = keras.losses.BinaryCrossentropy()
        else:
            loss = keras.losses.SparseCategoricalCrossentropy()
        self.autoencoder.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=training.learning_rate),
            loss=loss,
            steps_per_execution=min(100, self.steps_per_epoch),
        )
        self._shuffle = named_rng(self.seed, "shuffle")
        self.history: list[dict[str, Any]] = []
        self.elapsed_s = 0.0

    @property
    def epochs_done(self) -> int:
        return len(self.history)

    @property
    def steps_done(self) -> int:
        return self.epochs_done * self.steps_per_epoch

    def snapshot(self, metadata: dict[str, Any] | None = None) -> AutoencoderRuntime:
        return self.autoencoder.to_runtime(metadata)

    def diagnose(self) -> dict[str, Any]:
        """Health of the current weights and error rates at the training Eb/N0."""
        runtime = self.snapshot()
        diagnostics = codebook_diagnostics(runtime)
        ber, mer = quick_error_rates(
            runtime, self.training.ebn0_db, self.training.diagnostics_messages, _DIAGNOSTICS_SEED
        )
        return {
            "ber": ber,
            "mer": mer,
            "min_distance": diagnostics.min_distance,
            "noise_free_message_errors": diagnostics.noise_free_message_errors,
            "healthy": diagnostics.healthy,
        }

    def train(self, epochs: int) -> list[dict[str, Any]]:
        """Run ``epochs`` further passes over the training set and return their records."""
        model = self.autoencoder.model
        records = []
        for _ in range(epochs):
            order = self._shuffle.permutation(self._inputs.shape[0])
            started = time.perf_counter()
            result = model.fit(
                self._inputs[order],
                self._targets[order],
                batch_size=self.training.batch_size,
                epochs=1,
                shuffle=False,
                verbose=0,
            )
            self.elapsed_s += time.perf_counter() - started
            loss = float(result.history["loss"][-1])
            if not math.isfinite(loss):
                raise TrainingError(f"non-finite loss after epoch {self.epochs_done + 1}")
            record = {
                "epoch": self.epochs_done + 1,
                "loss": loss,
                **self.diagnose(),
                "elapsed_s": round(self.elapsed_s, 3),
            }
            self.history.append(record)
            records.append(record)
            if self.on_epoch is not None:
                self.on_epoch(record)
        return records

    def summary(self) -> dict[str, Any]:
        """State of this model: seed, progress and the latest diagnostics."""
        latest = self.history[-1] if self.history else {"loss": float("nan"), **self.diagnose()}
        return {
            "seed": self.seed,
            "initialization": self.autoencoder.initialization,
            "epochs": self.epochs_done,
            "steps": self.steps_done,
            "duration_s": round(self.elapsed_s, 3),
            **{
                key: latest[key]
                for key in ("loss", "ber", "mer", "min_distance", "noise_free_message_errors", "healthy")
            },
        }

    def export(self) -> AutoencoderRuntime:
        """Runtime carrying the provenance of this training run."""
        metadata = {
            "training": to_plain(self.training),
            "result": self.summary(),
            "package_version": __version__,
            "keras_version": keras.__version__,
            "keras_backend": keras.backend.backend(),
        }
        return self.snapshot(metadata)


def attempt_score(summary: dict[str, Any]) -> tuple[bool, float, float]:
    """Sort key for attempts: healthy first, then lower BER, then lower loss."""
    return (not summary["healthy"], float(summary["ber"]), float(summary["loss"]))


@dataclass
class TrainingResult:
    runtime: AutoencoderRuntime
    history: list[dict[str, Any]]
    attempts: list[dict[str, Any]]
    selected_attempt: int

    @property
    def selected(self) -> dict[str, Any]:
        return self.attempts[self.selected_attempt]

    @property
    def healthy(self) -> bool:
        return bool(self.selected["healthy"])

    @property
    def total_steps(self) -> int:
        return sum(int(attempt["steps"]) for attempt in self.attempts)

    @property
    def duration_s(self) -> float:
        return float(sum(attempt["duration_s"] for attempt in self.attempts))

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_attempt": self.selected_attempt,
            "healthy": self.healthy,
            "total_steps": self.total_steps,
            "duration_s": round(self.duration_s, 3),
            "attempts": self.attempts,
            "history": self.history,
        }


def train_autoencoder(
    system: SystemConfig,
    training: TrainingConfig,
    *,
    on_epoch: EpochCallback | None = None,
    log: Callable[[str], None] | None = None,
) -> TrainingResult:
    """Train with automatic restarts; ``on_epoch`` receives each record with its ``attempt``."""
    attempts: list[dict[str, Any]] = []
    best: tuple[AutoencoderRuntime, list[dict[str, Any]]] | None = None
    selected = 0
    for attempt in range(training.max_restarts + 1):
        callback = None
        if on_epoch is not None:
            callback = lambda record, attempt=attempt: on_epoch({"attempt": attempt, **record})  # noqa: E731
        trainer = AutoencoderTrainer(system, training, seed=training.seed + attempt, on_epoch=callback)
        trainer.train(training.epochs)
        summary = {"attempt": attempt, **trainer.summary()}
        attempts.append(summary)
        if best is None or attempt_score(summary) < attempt_score(attempts[selected]):
            best = (trainer.export(), list(trainer.history))
            selected = attempt
        if log is not None:
            state = "healthy" if summary["healthy"] else "NOT healthy"
            log(
                f"attempt {attempt} (seed {summary['seed']}): loss={summary['loss']:.4f} "
                f"BER@{training.ebn0_db:g}dB={summary['ber']:.3e} d_min={summary['min_distance']:.3f} "
                f"noise-free message errors={summary['noise_free_message_errors']} -> {state}"
            )
        del trainer
        gc.collect()
        if summary["healthy"]:
            break
    assert best is not None
    return TrainingResult(runtime=best[0], history=best[1], attempts=attempts, selected_attempt=selected)
