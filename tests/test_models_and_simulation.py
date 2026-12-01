import dataclasses

import numpy as np
import pytest

from e2e_phy.baselines import antipodal_ber
from e2e_phy.baselines.theory import independent_error_rate
from e2e_phy.bits import all_messages, messages_to_bits
from e2e_phy.complexity import complexity_report, layer_operations, measure_latency, viterbi_operations
from e2e_phy.config import ConventionalConfig, EvaluationConfig, SystemConfig
from e2e_phy.models import (
    AutoencoderRuntime,
    BundleError,
    DenseWeights,
    build_architecture,
    codebook_diagnostics,
)
from e2e_phy.simulation.monte_carlo import evaluate_autoencoder, quick_error_rates, simulate_autoencoder
from helpers import build_antipodal_runtime


# ------------------------------------------------------------------ architecture (Tables I, II, IV)
def test_low_complexity_layout_is_table_i():
    architecture = build_architecture(SystemConfig(k=8, code_rate="1/2", modulation_order=16))
    rows = architecture.layer_table()
    assert [row["layer"] for row in rows] == [
        "Input", "Dense-ReLU", "Dense-ReLU", "Dense-ReLU", "Dense-Linear", "Normalization", "Noise",
        "Dense-ReLU", "Dense-Linear", "Dense-Sigmoid",
    ]  # fmt: skip
    k, n_coded, two_n = 8, 16, 8
    assert [row["output_dim"] for row in rows] == [k, n_coded, two_n, two_n, two_n, two_n, two_n, two_n, n_coded, k]
    assert architecture.loss == "binary_crossentropy"


def test_parameter_counts_quoted_in_section_iii_c():
    low = build_architecture(SystemConfig(model_type="low_complexity", k=8, code_rate="1/2", modulation_order=16))
    original = build_architecture(SystemConfig(model_type="baseline", k=8, code_rate="1/2", modulation_order=16))
    assert (low.parameters, low.input_dim) == (776, 8)
    assert (original.parameters, original.input_dim) == (267_528, 256)


@pytest.mark.parametrize(
    ("k", "expected"),
    [(1, [6, 6, 12, 10, 6, 6]), (8, [65792, 65792, 8224, 8448, 65792, 65792])],
)
def test_baseline_parameters_per_layer_are_table_ii(k, expected):
    architecture = build_architecture(SystemConfig(model_type="baseline", k=k, code_rate="1/2", modulation_order=2))
    assert [layer.parameters for layer in architecture.dense_layers] == expected
    assert [row["output_dim"] for row in architecture.layer_table()] == [
        2**k, 2**k, 2**k, 2 * 2 * k, 2 * 2 * k, 2 * 2 * k, 2**k, 2**k, 2**k
    ]  # fmt: skip


def test_operation_counts_are_table_iv():
    system = SystemConfig(k=8, code_rate="1/2", modulation_order=16)
    operations = layer_operations(build_architecture(system))
    k, n_coded, two_n = 8, 16, 8
    assert [o.multiplications for o in operations] == [
        k * n_coded, n_coded * two_n, two_n * two_n, two_n * two_n, two_n * two_n, two_n * n_coded, n_coded * k
    ]  # fmt: skip
    assert [o.additions for o in operations] == [
        n_coded * (k + 1), two_n * (n_coded + 1), two_n * (two_n + 1), two_n * (two_n + 1),
        two_n * (two_n + 1), n_coded * (two_n + 1), k * (n_coded + 1),
    ]  # fmt: skip
    assert [o.transfer_functions for o in operations] == [n_coded, two_n, two_n, two_n, two_n, n_coded, k]


def test_viterbi_complexity_and_same_range_comparison():
    assert viterbi_operations(SystemConfig().code_rate, 1612, 6) == 4 * 806 * 64
    report = complexity_report(SystemConfig(), ConventionalConfig())
    operations = report["operations"]
    assert operations["per_message"]["total"] == 704 + 776 + 72
    assert operations["autoencoder_per_block"] == 100 * 1552
    assert operations["viterbi_per_block"] == 206_336
    assert 0.1 < operations["autoencoder_to_viterbi_ratio"] < 10
    assert report["parameter_comparison"]["reduction_factor"] == pytest.approx(267_528 / 776)


# ------------------------------------------------------------------------------------ runtime
def test_codebook_meets_the_energy_constraint_and_decodes_without_noise(antipodal_runtime):
    system = antipodal_runtime.system
    codebook = antipodal_runtime.codebook
    assert codebook.shape == (system.M, system.real_dims) and codebook.dtype == np.float32
    assert np.allclose(np.sum(codebook.astype(np.float64) ** 2, axis=1), system.n, atol=1e-5)
    messages = all_messages(system.k)
    assert np.array_equal(antipodal_runtime.decode(codebook), messages)
    assert np.array_equal(antipodal_runtime.decode_bits(codebook), messages_to_bits(messages, system.k))
    assert np.array_equal(antipodal_runtime.encode_bits(messages_to_bits(messages, system.k)), codebook)
    probabilities = antipodal_runtime.soft_outputs(codebook)
    assert np.array_equal(probabilities >= 0.5, messages_to_bits(messages, system.k).astype(bool))
    assert antipodal_runtime.parameter_count == 776


def test_average_power_normalisation_fixes_the_mean_energy_only():
    reference = build_antipodal_runtime()
    system = dataclasses.replace(reference.system, normalization="average_power")
    last = reference.transmitter[-1]
    # Shift the constellation so that messages have unequal energy before normalisation.
    shifted = DenseWeights(last.kernel, last.bias + 0.5, last.activation)
    runtime = AutoencoderRuntime(system, [*reference.transmitter[:-1], shifted], reference.receiver)
    energy = np.sum(runtime.codebook.astype(np.float64) ** 2, axis=1)
    assert energy.mean() == pytest.approx(system.n, rel=1e-5)
    assert energy.max() - energy.min() > 0.5


def test_encode_rejects_invalid_input(antipodal_runtime):
    with pytest.raises(ValueError):
        antipodal_runtime.encode(np.array([256]))
    with pytest.raises(ValueError):
        antipodal_runtime.encode(np.array([0.5]))
    with pytest.raises(ValueError):
        antipodal_runtime.encode_bits(np.full((1, 8), 2))
    with pytest.raises(ValueError):
        antipodal_runtime.decode(np.zeros((1, 7)))


def test_wrong_weight_shapes_are_rejected(antipodal_runtime):
    broken = list(antipodal_runtime.receiver)
    broken[0] = DenseWeights(np.zeros((8, 7)), np.zeros(7), "relu")
    with pytest.raises(ValueError, match="rx_dense_1"):
        AutoencoderRuntime(antipodal_runtime.system, antipodal_runtime.transmitter, broken)


def test_bundle_round_trip_and_tamper_detection(antipodal_runtime, bundle_dir):
    loaded = AutoencoderRuntime.load(bundle_dir)
    assert loaded.system == antipodal_runtime.system
    assert np.array_equal(loaded.codebook, antipodal_runtime.codebook)
    received = np.random.default_rng(0).standard_normal((50, 8)).astype(np.float32)
    assert np.array_equal(loaded.receiver_logits(received), antipodal_runtime.receiver_logits(received))

    weights = bundle_dir / "weights.npz"
    corrupted = bytearray(weights.read_bytes())
    corrupted[len(corrupted) // 2] ^= 0xFF
    weights.write_bytes(bytes(corrupted))
    with pytest.raises(BundleError, match="checksum"):
        AutoencoderRuntime.load(bundle_dir)
    with pytest.raises(BundleError):
        AutoencoderRuntime.load(bundle_dir.parent / "missing")


def test_one_hot_runtime_uses_kernel_rows_as_first_layer_output():
    system = SystemConfig(model_type="baseline", k=2, code_rate="1/2", modulation_order=2)
    rng = np.random.default_rng(5)
    architecture = build_architecture(system)

    def random_layers(specs):
        return [
            DenseWeights(rng.standard_normal((s.inputs, s.units)), rng.standard_normal(s.units), s.activation)
            for s in specs
        ]

    runtime = AutoencoderRuntime(system, random_layers(architecture.transmitter), random_layers(architecture.receiver))
    hidden = np.eye(system.M, dtype=np.float32)
    for layer in runtime.transmitter:
        hidden = hidden @ layer.kernel + layer.bias
        if layer.activation == "relu":
            hidden = np.maximum(hidden, 0)
    expected = np.sqrt(system.n) * hidden / np.linalg.norm(hidden, axis=1, keepdims=True)
    assert np.allclose(runtime.codebook, expected, atol=1e-5)
    decoded = runtime.decode(runtime.codebook)
    assert decoded.shape == (system.M,) and decoded.min() >= 0 and decoded.max() < system.M
    assert np.allclose(runtime.soft_outputs(runtime.codebook).sum(axis=1), 1.0, atol=1e-5)


# -------------------------------------------------------------------------------- diagnostics
def test_diagnostics_of_a_healthy_and_a_collapsed_code(antipodal_runtime):
    healthy = codebook_diagnostics(antipodal_runtime)
    assert healthy.healthy and healthy.noise_free_message_errors == 0
    assert healthy.min_distance == pytest.approx(np.sqrt(2.0), rel=1e-5) == pytest.approx(healthy.reference_distance)
    assert healthy.mean_energy == pytest.approx(4.0, rel=1e-5)

    # Disconnect the first bit in the transmitter: message pairs that differ in it now collide.
    transmitter = list(antipodal_runtime.transmitter)
    kernel = transmitter[0].kernel.copy()
    kernel[0, :] = 0.0
    transmitter[0] = DenseWeights(kernel, transmitter[0].bias, "relu")
    collapsed = codebook_diagnostics(
        AutoencoderRuntime(antipodal_runtime.system, transmitter, antipodal_runtime.receiver)
    )
    assert not collapsed.healthy
    assert collapsed.min_distance == pytest.approx(0.0, abs=1e-6)
    assert collapsed.noise_free_message_errors == antipodal_runtime.system.M // 2


# -------------------------------------------------------------------------------- Monte Carlo
def test_simulated_error_rates_match_closed_form(antipodal_runtime):
    curve = simulate_autoencoder(antipodal_runtime, [4.0, 7.0], num_messages=300_000, seed=1)
    for point in curve.points:
        per_bit = antipodal_ber(point.ebn0_db)
        assert point.ber_ci[0] <= per_bit <= point.ber_ci[1]
        assert point.mer_ci[0] <= independent_error_rate(per_bit, 8) <= point.mer_ci[1]
        assert point.bler_ci[0] <= independent_error_rate(per_bit, 800) <= point.bler_ci[1]
        assert (point.messages, point.bits, point.blocks) == (300_000, 2_400_000, 3_000)
    assert curve.meta["messages_per_block"] == 100


def test_simulation_is_reproducible_and_points_are_independent(antipodal_runtime):
    def run(grid, seed=3):
        return simulate_autoencoder(antipodal_runtime, grid, num_messages=20_000, seed=seed)

    assert run([2.0, 6.0]) == run([2.0, 6.0])
    assert run([2.0, 6.0]).at(6.0) == run([6.0]).at(6.0)
    assert run([6.0], seed=4).at(6.0).bit_errors != run([6.0]).at(6.0).bit_errors


def test_adaptive_evaluation_samples_until_enough_errors(antipodal_runtime):
    evaluation = EvaluationConfig(
        ebn0_db=(8.0,), num_messages=10_000, target_bit_errors=200, max_messages=2_000_000, batch_size=10_000
    )
    point = evaluate_autoencoder(antipodal_runtime, evaluation).points[0]
    assert point.bit_errors >= 200 and 10_000 < point.messages <= 2_000_000
    capped = dataclasses.replace(evaluation, ebn0_db=(14.0,), max_messages=30_000)
    point = evaluate_autoencoder(antipodal_runtime, capped).points[0]
    assert point.messages == 30_000 and point.ber == 0.0 and point.ber_ci[1] > 0.0


def test_blocks_are_rounded_up_to_whole_messages():
    # k = 12 does not divide K = 800: a block is ceil(800 / 12) = 67 messages.
    system = SystemConfig(k=12, code_rate="1/2", modulation_order=16)
    assert system.messages_per_block(800) == 67


def test_quick_error_rates_are_deterministic(antipodal_runtime):
    first = quick_error_rates(antipodal_runtime, 5.0, 20_000)
    assert first == quick_error_rates(antipodal_runtime, 5.0, 20_000)
    assert first[0] == pytest.approx(antipodal_ber(5.0), rel=0.2)


def test_latency_measurement_reports_positive_times(antipodal_runtime):
    from e2e_phy.baselines import build_conventional_system

    chain = build_conventional_system(antipodal_runtime.system, ConventionalConfig())
    timing = measure_latency(antipodal_runtime, chain, repeats=3)
    assert timing["messages_per_block"] == 100
    assert all(value > 0 for value in timing["autoencoder"].values())
    assert all(value > 0 for value in timing["conventional"].values())
