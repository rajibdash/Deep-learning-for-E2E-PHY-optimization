import math

import numpy as np
import pytest

from e2e_phy.baselines import (
    ConventionalSystem,
    ConvolutionalCode,
    Modulation,
    ViterbiDecoder,
    antipodal_ber,
    build_conventional_system,
    simulate_chain,
    simulate_conventional,
    uncoded_ber,
)
from e2e_phy.config import DEFAULT_GENERATORS, ConventionalConfig, SystemConfig


@pytest.fixture(scope="module")
def code():
    return ConvolutionalCode((0o133, 0o171), 7)


@pytest.mark.parametrize(("rate", "free_distance"), [("1/2", 10), ("1/3", 15), ("1/4", 20)])
def test_default_codes_have_the_documented_free_distance(rate, free_distance):
    generators = ConventionalConfig().generators_for(SystemConfig(k=12, code_rate=rate, modulation_order=2).code_rate)
    assert generators == DEFAULT_GENERATORS[SystemConfig(k=12, code_rate=rate, modulation_order=2).code_rate]
    assert ConvolutionalCode(generators, 7).free_distance() == free_distance


def test_impulse_response_spells_out_the_generators(code):
    impulse = np.zeros((1, 7), dtype=np.uint8)
    impulse[0, 0] = 1
    coded = code.encode(impulse, terminate=False).reshape(7, 2)
    assert int("".join(map(str, coded[:, 0])), 2) == 0o133
    assert int("".join(map(str, coded[:, 1])), 2) == 0o171


def test_termination_appends_memory_tail_bits(code):
    assert code.encode(np.ones((3, 800), dtype=np.uint8)).shape == (3, 2 * 806)
    assert code.coded_length(800) == 1612 and code.coded_length(800, terminate=False) == 1600


@pytest.mark.parametrize("terminate", [True, False])
def test_viterbi_inverts_the_encoder_without_noise(code, terminate):
    info = np.random.default_rng(0).integers(0, 2, size=(20, 300), dtype=np.uint8)
    coded = code.encode(info, terminate=terminate)
    decoded = ViterbiDecoder(code).decode(1.0 - 2.0 * coded, terminated=terminate)
    assert np.array_equal(decoded, info)


def test_viterbi_corrects_any_four_channel_errors(code):
    # Free distance 10 guarantees correction of up to floor((10 - 1) / 2) = 4 errors.
    rng = np.random.default_rng(1)
    info = rng.integers(0, 2, size=(200, 120), dtype=np.uint8)
    coded = code.encode(info)
    for row in coded:
        row[rng.choice(coded.shape[1], size=4, replace=False)] ^= 1
    assert np.array_equal(ViterbiDecoder(code).decode(1.0 - 2.0 * coded), info)


def test_decoder_rejects_misaligned_input(code):
    with pytest.raises(ValueError):
        ViterbiDecoder(code).decode(np.zeros((1, 15)))


@pytest.mark.parametrize("order", [2, 4, 16, 64, 256])
def test_modulation_is_gray_mapped_with_unit_symbol_energy(order):
    modulation = Modulation(order)
    energy_per_dim = float(np.mean(modulation.amplitudes.astype(np.float64) ** 2))
    assert energy_per_dim * modulation.dims_per_symbol == pytest.approx(1.0, rel=1e-6)
    neighbours = modulation.gray_labels[:-1] ^ modulation.gray_labels[1:]
    assert all(bin(int(x)).count("1") == 1 for x in neighbours)
    bits = np.random.default_rng(order).integers(0, 2, size=(8, 24 * modulation.bits_per_symbol), dtype=np.uint8)
    signal = modulation.modulate(bits)
    assert signal.shape == (8, 24 * modulation.dims_per_symbol)
    assert np.array_equal(modulation.hard_decisions(signal), bits)


def test_llr_sign_agrees_with_hard_decisions_and_maxlog_is_close_at_high_snr():
    modulation = Modulation(16)
    rng = np.random.default_rng(3)
    bits = rng.integers(0, 2, size=(4, 400), dtype=np.uint8)
    received = modulation.modulate(bits) + 0.05 * rng.standard_normal((4, 200)).astype(np.float32)
    exact = modulation.llr(received, 0.05**2)
    assert np.array_equal((exact < 0).astype(np.uint8), modulation.hard_decisions(received))
    assert np.allclose(exact, modulation.llr(received, 0.05**2, "maxlog"), rtol=1e-3, atol=1e-2)
    with pytest.raises(ValueError):
        modulation.llr(received, 1.0, "approximate")


def test_unsupported_modulation_is_rejected():
    with pytest.raises(ValueError):
        Modulation(8)
    with pytest.raises(ValueError):
        Modulation(16).modulate(np.zeros((1, 6), dtype=np.uint8))


def test_uncoded_theory_matches_known_closed_forms():
    for ebn0_db in (0.0, 4.0, 9.0):
        expected = 0.5 * math.erfc(math.sqrt(10 ** (ebn0_db / 10)))
        assert uncoded_ber(2, ebn0_db) == pytest.approx(expected, rel=1e-12)
        assert uncoded_ber(4, ebn0_db) == pytest.approx(expected, rel=1e-12)
        assert antipodal_ber(ebn0_db) == pytest.approx(expected, rel=1e-12)
        # Exact Gray-mapped 16-QAM bit error rate.
        x = math.sqrt(0.4 * 10 ** (ebn0_db / 10))
        qam16 = 0.375 * math.erfc(x) + 0.25 * math.erfc(3 * x) - 0.125 * math.erfc(5 * x)
        assert uncoded_ber(16, ebn0_db) == pytest.approx(qam16, rel=1e-9)


@pytest.mark.parametrize("order", [2, 16])
def test_uncoded_simulation_agrees_with_theory(order):
    chain = ConventionalSystem(modulation=Modulation(order), info_block_length=1200)
    for decision in ("hard", "soft"):
        point = simulate_chain(chain, [6.0], decision, num_bits=600_000, seed=11).points[0]
        assert point.ber_ci[0] <= uncoded_ber(order, 6.0) <= point.ber_ci[1]


def test_energy_accounting_includes_tail_bits():
    chain = build_conventional_system(SystemConfig(), ConventionalConfig())
    assert chain.coded_length == 1612 and chain.num_symbols == 403
    assert float(chain.bits_per_channel_use) == pytest.approx(800 / 403)


def test_soft_decisions_beat_hard_decisions_and_coding_beats_uncoded():
    system = SystemConfig(k=8, code_rate="1/2", modulation_order=16)
    conventional = ConventionalConfig(num_bits=160_000, batch_blocks=100)
    curves = {curve.name: curve for curve in simulate_conventional(system, conventional, [5.0, 8.0])}
    hard, soft, uncoded = (curves[name] for name in ("cc_hard", "cc_soft", "uncoded"))
    # 5 dB: both decoders make errors and soft decisions are clearly better.
    assert soft.at(5.0).ber_ci[1] < hard.at(5.0).ber_ci[0]
    # 8 dB: the coded system has overtaken uncoded 16-QAM even with hard decisions.
    assert hard.at(8.0).ber_ci[1] < uncoded.at(8.0).ber
    assert all(soft.at(value).bler <= hard.at(value).bler for value in (5.0, 8.0))
    assert soft.meta["generators_octal"] == ["0o133", "0o171"]


def test_adaptive_stopping_extends_until_enough_errors_or_the_cap():
    chain = build_conventional_system(SystemConfig(), ConventionalConfig())
    fixed = simulate_chain(chain, [7.0], "hard", num_bits=8_000, seed=2, batch_blocks=10).points[0]
    assert fixed.bits == 8_000
    adaptive = simulate_chain(
        chain, [7.0], "hard", num_bits=8_000, seed=2, batch_blocks=10, target_bit_errors=150, max_bits=400_000
    ).points[0]
    assert adaptive.bit_errors >= 150 and 8_000 < adaptive.bits <= 400_000
    capped = simulate_chain(
        chain, [12.0], "soft", num_bits=8_000, seed=2, batch_blocks=10, target_bit_errors=50, max_bits=24_000
    ).points[0]
    assert capped.bits == 24_000 and capped.bit_errors < 50
