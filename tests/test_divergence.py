"""Divergence analysis against systems whose answers are known. All data synthetic."""

import numpy as np
import pytest

from divergence import distance, excess, growth_rate


def linear(x0, a, steps=60):
    return (x0 * a ** np.arange(steps))[:, None]


def logistic(x0, r=4.0, steps=60):
    out = [x0]
    for _ in range(steps - 1):
        out.append(r * out[-1] * (1 - out[-1]))
    return np.array(out)[:, None]


def test_linear_system_distance_and_growth_rate_are_exact():
    d = distance(linear(1.0 + 1e-6, 1.2), linear(1.0, 1.2))
    np.testing.assert_allclose(d, 1e-6 * 1.2 ** np.arange(60), rtol=1e-6)
    assert growth_rate(d, 1.0, low=1e-7, high=1.0) == pytest.approx(np.log(1.2), rel=1e-6)


def test_logistic_map_growth_rate_is_near_ln2():
    rng = np.random.default_rng(0)
    rates = [
        growth_rate(distance(logistic(x + 1e-12), logistic(x)), 1.0, low=1e-12, high=1e-2)
        for x in rng.uniform(0.1, 0.9, 200)
    ]
    assert np.median(rates) == pytest.approx(np.log(2), abs=0.08)


def ensemble(x0, rng, **kwargs):
    return [logistic(x0 + rng.uniform(-1e-6, 1e-6), **kwargs) for _ in range(8)]


def test_chaotic_divergence_from_a_tiny_offset_is_not_blamed_on_the_engine():
    # Same dynamics, "engine B" differs only by a 1e-7 offset: trajectories end up far apart.
    rng = np.random.default_rng(1)
    result = excess(logistic(0.3), logistic(0.3 + 1e-7), ensemble(0.3, rng), ensemble(0.3 + 1e-7, rng))
    assert result["cross_max"] > 0.5
    assert result["status"] == "within_baseline"


def test_a_real_dynamics_difference_is_detected_early():
    rng = np.random.default_rng(1)
    result = excess(logistic(0.3), logistic(0.3, r=3.9), ensemble(0.3, rng), ensemble(0.3, rng, r=3.9))
    assert result["status"] == "exceeds_baseline"
    assert result["first_excess_step"] <= 5


def test_bit_identical_repeats_give_no_baseline():
    a, b = linear(1.0, 1.1), linear(2.0, 1.1)
    result = excess(a, b, [a.copy()], [b.copy()])
    assert result["status"] == "no_sensitivity_baseline"
    assert result["first_excess_step"] is None


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        distance(np.zeros((3, 2)), np.zeros((4, 2)))


def test_excess_reports_known_growth_rates():
    a, b = linear(1.0, 1.2), linear(2.0, 1.2)
    result = excess(a, b, [linear(1.001, 1.2)], [linear(2.001, 1.2)], dt=1.0)
    assert result["cross_growth_per_s"] == pytest.approx(np.log(1.2), rel=1e-6)
    assert result["baseline_growth_per_s_median"] == pytest.approx(np.log(1.2), rel=1e-6)


def test_within_baseline_says_it_is_not_equivalence():
    rng = np.random.default_rng(1)
    same = excess(logistic(0.3), logistic(0.3 + 1e-7), ensemble(0.3, rng), ensemble(0.3 + 1e-7, rng))
    assert same["status"] == "within_baseline" and same["note"].startswith("Not equivalence")
    other = excess(logistic(0.3), logistic(0.3, r=3.9), ensemble(0.3, rng), ensemble(0.3, rng, r=3.9))
    assert "note" not in other
