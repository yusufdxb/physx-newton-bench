"""Repeat comparison on synthetic curves with known answers."""

import random

import pytest

from compare_repeats import (
    chi2_quantile,
    compare,
    permutation_p,
    pooled_sd,
    repeats_needed,
    repeats_range,
)


def run(condition, offset=0.0, seed=0, backend="newton", config="c", exact=True):
    curve = {i: i * 0.05 + offset for i in range(30)}
    return {"backend": backend, "seed": seed, "config": config, "condition": condition,
            "source": f"{condition}{offset}", "scalars": {"Train/mean_reward": curve}, "exact": exact}  # fmt: skip


def test_bit_identical_across_conditions_rules_out_a_load_effect():
    result = compare([run("loaded"), run("loaded"), run("idle")], delta=2.0)["newton"]
    assert result["seeds"][0]["bit_identical"]
    assert "load did not change results" in result["verdict"]


def test_bit_identical_under_one_condition_says_only_that():
    verdict = compare([run("loaded"), run("loaded")], delta=2.0)["newton"]["verdict"]
    assert "only under: loaded" in verdict


def test_one_differing_value_is_not_bit_identical():
    other = run("idle")
    other["scalars"]["Train/mean_reward"][3] += 1e-6
    entry = compare([run("idle"), other], delta=2.0)["newton"]["seeds"][0]
    assert not entry["bit_identical"] and entry["first_differing_iteration"] == 3


def noisy(shift):
    rng = random.Random(0)
    return [run("idle", rng.gauss(0, 1)) for _ in range(5)] + [
        run("loaded", rng.gauss(shift, 1)) for _ in range(5)
    ]


def test_a_real_load_shift_is_detected_and_noise_alone_is_not():
    assert "differ more than repeats" in compare(noisy(8.0), delta=2.0)["newton"]["verdict"]
    assert "no load effect detected" in compare(noisy(0.0), delta=2.0)["newton"]["verdict"]


def test_two_runs_per_condition_cannot_reach_significance():
    runs = [run("idle", 0.0), run("idle", 0.1), run("loaded", 9.0), run("loaded", 9.1)]
    result = compare(runs, delta=2.0)["newton"]
    assert result["by_metric"]["last_iteration"]["test"]["p"] is None
    assert "not testable" in result["verdict"]


def test_permutation_stays_within_a_seed():
    # seeds differ hugely, conditions do not: no effect
    strata = [
        {"idle": [0.0, 0.2, 0.4], "loaded": [0.1, 0.3, 0.5]},
        {"idle": [50.0, 50.2], "loaded": [50.1, 50.3]},
    ]
    assert permutation_p(strata)["p"] > 0.3


def test_spread_and_required_repeats():
    sd, dof = pooled_sd([[1.0, 3.0], [10.0, 12.0], [5.0]])
    assert (sd, dof) == (2**0.5, 2)
    assert repeats_needed(2.0, 2.0) == 16  # 2 * (1.96 + 0.8416)^2 = 15.7


def test_different_configs_are_not_compared():
    result = compare([run("idle"), run("loaded", config="d")], delta=2.0)["newton"]
    assert "different configs" in result["verdict"]


def test_repeats_are_planned_from_the_larger_spread():
    runs = [run("loaded", 0.0), run("loaded", 0.1), run("july", 6.0, exact=False)]
    result = compare(runs, delta=2.0)["newton"]
    result = result["by_metric"]["last_iteration"]
    spread = result["run_to_run_sd"]
    assert spread["all_repeats"]["sd"] > spread["within_condition"]["sd"]
    assert result["repeats_needed_per_condition"] == repeats_needed(spread["all_repeats"]["sd"], 2.0)


def test_both_reward_metrics_are_reported():
    entry = compare([run("idle")], delta=2.0)["newton"]["seeds"][0]["runs"][0]
    assert entry["last_iteration"] == pytest.approx(29 * 0.05)
    assert entry["last10_mean"] == pytest.approx(24.5 * 0.05)


def test_chi_square_quantiles_and_the_repeat_range():
    assert chi2_quantile(0.025, 3) == pytest.approx(0.2158, abs=1e-4)
    assert chi2_quantile(0.975, 3) == pytest.approx(9.3484, abs=1e-4)
    assert chi2_quantile(0.5, 2) == pytest.approx(1.3863, abs=1e-4)
    low, high = repeats_range(2.9679, 3, 2.0)
    assert (low, high) == (12, 481)


def test_every_engine_result_carries_its_scope():
    scope = compare([run("loaded"), run("loaded")], delta=2.0)["newton"]["scope"]
    assert scope["exploratory"] and "Not a property of the engine" in scope["note"]
    assert scope["repeats"] == 2
