import math

import numpy as np
import pytest

from e2e_phy.bits import all_messages, bits_to_messages, messages_to_bits, popcount
from e2e_phy.channels import AWGNChannel, noise_variance
from e2e_phy.seeding import point_rng
from e2e_phy.simulation.metrics import (
    Curve,
    ErrorCounter,
    PointResult,
    required_ebn0_db,
    theory_curve,
    wilson_interval,
)


def test_bits_are_msb_first_and_round_trip():
    assert messages_to_bits(np.array([5]), 4).tolist() == [[0, 1, 0, 1]]
    messages = all_messages(10)
    assert np.array_equal(bits_to_messages(messages_to_bits(messages, 10)), messages)
    assert popcount(np.array([0, 1, 255, 65535])).tolist() == [0, 1, 8, 16]


@pytest.mark.parametrize(("rate", "k_mod"), [(0.5, 1), (0.25, 1), (0.5, 4), (0.5, 2)])
def test_noise_variance_matches_the_papers_expressions(rate, k_mod):
    ebn0_db = 5.0
    ebn0 = 10 ** (ebn0_db / 10)
    # Section III-A: beta = (2 R Eb/N0)^-1; Section III-B: beta = (2 R k_mod Eb/N0)^-1.
    assert noise_variance(ebn0_db, rate * k_mod) == pytest.approx(1.0 / (2 * rate * k_mod * ebn0))


def test_awgn_channel_adds_noise_of_the_right_power_and_is_seeded():
    channel = AWGNChannel(bits_per_channel_use=2.0)
    signal = np.zeros((200_000, 8), dtype=np.float32)
    received = channel(signal, 5.0, np.random.default_rng(0))
    assert received.dtype == np.float32
    assert float(received.var()) == pytest.approx(channel.noise_variance(5.0), rel=0.01)
    assert np.array_equal(received, channel(signal, 5.0, np.random.default_rng(0)))
    with pytest.raises(ValueError):
        AWGNChannel(0.0)


def test_point_streams_depend_only_on_seed_and_ebn0():
    assert point_rng(1, 5.0).integers(0, 1 << 30) == point_rng(1, 5.0).integers(0, 1 << 30)
    draws = {int(point_rng(seed, value).integers(0, 1 << 30)) for seed in (1, 2) for value in (-2.0, 5.0, 5.5)}
    assert len(draws) == 6


def test_wilson_interval_known_values():
    lo, hi = wilson_interval(0, 100)
    assert lo == 0.0 and hi == pytest.approx(0.0370, abs=5e-4)
    lo, hi = wilson_interval(5, 10)
    assert lo == pytest.approx(1.0 - hi) and lo == pytest.approx(0.2366, abs=5e-4)
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_error_counter_reduces_to_the_binomial_interval_for_single_bit_units():
    rng = np.random.default_rng(0)
    counter = ErrorCounter(bits_per_unit=1)
    counter.update(rng.random(50_000) < 0.02)
    p = counter.ber
    half = 1.96 * math.sqrt(p * (1 - p) / counter.bits)
    lo, hi = counter.ber_interval()
    assert (lo, hi) == pytest.approx((p - half, p + half), rel=1e-3)


def test_clustered_errors_widen_the_interval():
    # Same number of bit errors, either spread over units or concentrated in bursts of 8.
    spread, burst = ErrorCounter(bits_per_unit=8), ErrorCounter(bits_per_unit=8)
    spread_errors = np.zeros(8000, dtype=int)
    spread_errors[:800] = 1
    burst_errors = np.zeros(8000, dtype=int)
    burst_errors[:100] = 8
    spread.update(spread_errors)
    burst.update(burst_errors)
    assert spread.ber == burst.ber
    assert np.diff(burst.ber_interval())[0] > 2.0 * np.diff(spread.ber_interval())[0]
    assert (burst.unit_errors, spread.unit_errors) == (100, 800)


def test_no_observed_error_still_gives_an_upper_limit():
    counter = ErrorCounter(bits_per_unit=8)
    counter.update(np.zeros(1000, dtype=int))
    lo, hi = counter.ber_interval()
    assert lo == 0.0 and 0.0 < hi < 4.0 / 1000


def test_required_ebn0_interpolates_in_the_log_domain():
    curve = theory_curve("c", "c", [4.0, 6.0, 8.0], [1e-2, 1e-4, 1e-6])
    assert required_ebn0_db(curve, 1e-3) == pytest.approx(5.0)
    assert required_ebn0_db(curve, 1e-6) == pytest.approx(8.0)
    assert required_ebn0_db(curve, 1e-7) is None  # never reached
    assert required_ebn0_db(curve, 0.5) is None  # already below at the first point
    with_zero = theory_curve("c", "c", [4.0, 6.0], [1e-2, 0.0])
    assert required_ebn0_db(with_zero, 1e-5) is None  # a zero count carries no slope information


def test_curves_round_trip_through_json():
    point = PointResult(
        ebn0_db=3.0, ber=1e-2, ber_ci=(9e-3, 1.1e-2), bits=800, bit_errors=8, bler=0.5, bler_ci=(0.1, 0.9),
        blocks=2, block_errors=1, mer=0.07, mer_ci=(0.05, 0.1), messages=100, message_errors=7,
    )  # fmt: skip
    curve = Curve("autoencoder", "AE", "simulation", (point,), {"seed": 1})
    assert Curve.from_dict(curve.to_dict()) == curve
    assert curve.at(3.0) is point and curve.at(4.0) is None
    assert curve.values("mer") == [0.07]
