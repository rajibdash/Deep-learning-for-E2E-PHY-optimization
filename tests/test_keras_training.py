"""Tests that need Keras: the model, its initialisation and the training loop."""

import dataclasses

import numpy as np
import pytest

keras = pytest.importorskip("keras")

from e2e_phy.baselines import build_conventional_system  # noqa: E402
from e2e_phy.bits import all_messages, messages_to_bits  # noqa: E402
from e2e_phy.config import SystemConfig, TrainingConfig, load_config  # noqa: E402
from e2e_phy.models import build_architecture, codebook_diagnostics  # noqa: E402
from e2e_phy.models.keras_model import (  # noqa: E402
    AWGNNoise,
    EnergyNormalization,
    build_keras_autoencoder,
    resolve_initialization,
)
from e2e_phy.simulation.monte_carlo import evaluate_autoencoder  # noqa: E402
from e2e_phy.training import AutoencoderTrainer, train_autoencoder, training_data  # noqa: E402
from e2e_phy.training.stability import initialization_study  # noqa: E402
from helpers import CONFIGS  # noqa: E402

LOW = SystemConfig(model_type="low_complexity", k=8, code_rate="1/2", modulation_order=16)
EASY = SystemConfig(model_type="low_complexity", k=4, code_rate="1/2", modulation_order=4)
ONE_HOT = SystemConfig(model_type="baseline", k=4, code_rate="1/2", modulation_order=2)


@pytest.mark.parametrize("system", [LOW, ONE_HOT, SystemConfig(model_type="baseline", k=8, modulation_order=16)])
def test_keras_model_has_the_analytic_parameter_count(system):
    autoencoder = build_keras_autoencoder(system, 0.3, seed=0)
    assert autoencoder.model.count_params() == build_architecture(system).parameters
    assert autoencoder.to_runtime().parameter_count == build_architecture(system).parameters


def test_initialization_defaults_follow_the_model_type():
    assert resolve_initialization(LOW, "auto") == "data_dependent"
    assert resolve_initialization(ONE_HOT, "auto") == "keras_default"
    assert resolve_initialization(LOW, "keras_default") == "keras_default"
    with pytest.raises(ValueError):
        resolve_initialization(LOW, "lucky")


def test_normalization_layer_enforces_the_energy_constraint():
    values = np.random.default_rng(0).standard_normal((64, 8)).astype(np.float32) * 3.0
    per_message = np.asarray(EnergyNormalization(4, "energy")(values))
    assert np.allclose(np.sum(per_message**2, axis=1), 4.0, atol=1e-4)
    on_average = np.asarray(EnergyNormalization(4, "average_power")(values))
    energy = np.sum(on_average**2, axis=1)
    assert energy.mean() == pytest.approx(4.0, rel=1e-4) and energy.std() > 0.1
    with pytest.raises(ValueError):
        EnergyNormalization(4, "peak")


def test_noise_layer_has_the_requested_power_and_is_seeded():
    zeros = np.zeros((50_000, 8), dtype=np.float32)
    first = np.asarray(AWGNNoise(0.5, seed=3)(zeros))
    assert float(first.std()) == pytest.approx(0.5, rel=0.02)
    assert np.array_equal(first, np.asarray(AWGNNoise(0.5, seed=3)(zeros)))
    assert not np.array_equal(first, np.asarray(AWGNNoise(0.5, seed=4)(zeros)))


def test_runtime_snapshot_reproduces_the_keras_forward_pass():
    # Without channel noise the Keras model output must equal the NumPy runtime on its own codebook.
    for system in (LOW, ONE_HOT):
        autoencoder = build_keras_autoencoder(system, 0.0, seed=1, initialization="keras_default")
        runtime = autoencoder.to_runtime()
        messages = all_messages(system.k)
        if system.model_type == "low_complexity":
            inputs = messages_to_bits(messages, system.k).astype(np.float32)
        else:
            inputs = messages.astype(np.int32)
        expected = autoencoder.model.predict(inputs, verbose=0, batch_size=256)
        assert np.allclose(runtime.soft_outputs(runtime.codebook), expected, atol=1e-5)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_data_dependent_initialization_starts_one_to_one_and_centred(seed):
    autoencoder = build_keras_autoencoder(LOW, 0.28, seed=seed, initialization="data_dependent")
    hidden = messages_to_bits(all_messages(LOW.k), LOW.k).astype(np.float32)
    for layer in autoencoder.transmitter_layers[:-1]:
        kernel, bias = layer.get_weights()
        hidden = hidden @ kernel + bias
        assert hidden.min() > 0.0  # every ReLU is active for every message
    kernel, bias = autoencoder.transmitter_layers[-1].get_weights()
    assert np.allclose((hidden @ kernel + bias).mean(axis=0), 0.0, atol=1e-4)
    diagnostics = codebook_diagnostics(autoencoder.to_runtime())
    assert diagnostics.min_distance > 0.01  # no two messages share a transmit vector
    assert diagnostics.mean_energy == pytest.approx(LOW.n, rel=1e-4)


def test_training_data_is_seeded_and_typed():
    bits, targets = training_data(LOW, 1000, seed=5)
    assert bits.shape == (1000, 8) and bits.dtype == np.float32 and targets is bits
    assert set(np.unique(bits)) == {0.0, 1.0}
    assert np.array_equal(bits, training_data(LOW, 1000, seed=5)[0])
    assert not np.array_equal(bits, training_data(LOW, 1000, seed=6)[0])
    indices, _ = training_data(ONE_HOT, 1000, seed=5)
    assert indices.shape == (1000,) and indices.dtype == np.int32 and indices.max() < ONE_HOT.M


def test_trainer_can_be_continued_and_reports_every_epoch():
    training = TrainingConfig(num_messages=4000, epochs=2, batch_size=500, diagnostics_messages=2000)
    seen = []
    trainer = AutoencoderTrainer(LOW, training, seed=1, on_epoch=seen.append)
    trainer.train(1)
    trainer.train(2)
    assert trainer.epochs_done == 3 and trainer.steps_done == 3 * 8
    assert [record["epoch"] for record in seen] == [1, 2, 3]
    assert {"loss", "ber", "mer", "min_distance", "noise_free_message_errors", "healthy"} <= set(seen[0])
    exported = trainer.export()
    assert exported.metadata["result"]["epochs"] == 3 and exported.metadata["training"]["batch_size"] == 500


@pytest.mark.slow
@pytest.mark.parametrize("system", [EASY, ONE_HOT], ids=["low_complexity", "baseline"])
def test_training_learns_a_working_code(system):
    training = TrainingConfig(num_messages=100_000, epochs=10, batch_size=500, diagnostics_messages=20_000)
    result = train_autoencoder(system, training)
    first, last = result.history[0], result.history[-1]
    assert result.healthy
    assert last["loss"] < 0.5 * first["loss"]
    # Uncoded antipodal signalling has a BER of 6e-3 at the training Eb/N0 of 5 dB.
    assert last["ber"] < 2e-2
    assert result.runtime.system == system


def test_unhealthy_attempts_are_restarted_and_the_best_is_kept():
    # Two gradient steps cannot produce a decodable code, so every attempt is retried.
    training = TrainingConfig(
        num_messages=1000, epochs=1, batch_size=500, max_restarts=2, seed=10, diagnostics_messages=2000
    )
    result = train_autoencoder(LOW, training)
    assert [attempt["seed"] for attempt in result.attempts] == [10, 11, 12]
    assert not result.healthy
    scores = [(attempt["ber"], attempt["loss"]) for attempt in result.attempts]
    assert scores[result.selected_attempt] == min(scores)
    assert result.total_steps == 3 * 2
    assert result.to_dict()["attempts"][result.selected_attempt]["seed"] == result.runtime.metadata["result"]["seed"]


def test_no_restart_when_restarts_are_disabled():
    training = TrainingConfig(num_messages=1000, epochs=1, batch_size=500, max_restarts=0, diagnostics_messages=2000)
    assert len(train_autoencoder(LOW, training).attempts) == 1
    assert dataclasses.replace(training, epochs=3).steps == 6


def test_initialization_study_runs_every_seed_with_both_schemes():
    training = TrainingConfig(num_messages=1000, epochs=1, batch_size=500, diagnostics_messages=2000)
    lines = []
    study = initialization_study(LOW, training, seeds=[3, 4], log=lines.append)
    assert [(run["initialization"], run["seed"]) for run in study["runs"]] == [
        ("keras_default", 3),
        ("keras_default", 4),
        ("data_dependent", 3),
        ("data_dependent", 4),
    ]
    assert [row["initialization"] for row in study["summary"]] == ["keras_default", "data_dependent"]
    assert study["steps_per_run"] == 2 and study["seeds"] == [3, 4] and len(lines) == 4
    # Two gradient steps leave the receiver untrained: the study reports that instead of failing.
    assert all(
        row["runs"] == 2 and row["healthy"] == 0 and row["median_ber_healthy"] is None for row in study["summary"]
    )
    assert all(run["first_healthy_epoch"] is None for run in study["runs"])


@pytest.mark.slow
@pytest.mark.parametrize("path", sorted((CONFIGS / "experiments").glob("*.yaml")), ids=lambda p: p.stem)
def test_every_shipped_experiment_trains_and_evaluates_at_toy_scale(path):
    toy = {
        "training": {"num_messages": 500, "epochs": 1, "diagnostics_messages": 500},
        "evaluation": {"num_messages": 400, "ebn0_db": [3.0], "batch_size": 400},
    }
    config = load_config(path, preset="smoke", overrides=toy)
    result = train_autoencoder(config.system, config.training)
    assert result.runtime.parameter_count == build_architecture(config.system).parameters
    assert result.runtime.codebook.shape == (config.system.M, config.system.real_dims)
    point = evaluate_autoencoder(result.runtime, config.evaluation).points[0]
    assert 0.0 <= point.ber <= 1.0 and point.messages >= 400 and point.blocks >= 1
    chain = build_conventional_system(config.system, config.conventional)
    assert chain.code.rate == config.system.code_rate and chain.modulation.order == config.system.modulation_order
