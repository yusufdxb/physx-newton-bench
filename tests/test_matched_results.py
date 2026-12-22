"""The committed matched-sweep files agree with each other and with the README."""

import csv
import json

import pytest

from config_validator import BENCH_DIR
from report_matched_sweep import paired, training

RESULTS = BENCH_DIR / "results" / "matched_sweep"
README = " ".join((BENCH_DIR / "README.md").read_text().split())


def load(name):
    return json.loads((RESULTS / name).read_text())


def curves():
    out = {}
    with (RESULTS / "training_curves.csv").open() as handle:
        for row in csv.DictReader(handle):
            curve = out.setdefault((row["backend"], int(row["seed"])), {})
            curve[int(row["iteration"])] = float(row["mean_reward"])
    return out


def test_training_result_is_recomputed_from_the_committed_curves():
    fresh, committed = training(curves()), load("training.json")
    for key in ("physx_minus_newton", "without_seeds_known_before"):
        assert fresh[key]["iqm_difference"] == pytest.approx(committed[key]["iqm_difference"])
        assert fresh[key]["ci95"] == pytest.approx(committed[key]["ci95"])
    assert fresh["seeds_favouring_newton"] == [4, 6]
    result = committed["physx_minus_newton"]
    assert (
        f"IQM difference {result['iqm_difference']:.1f}, 95% interval {result['ci95'][0]:.1f} to "
        f"{result['ci95'][1]:.1f}, 10 seeds" in README
    )


def test_evaluation_comparisons_follow_from_the_per_seed_returns():
    result = load("evaluation.json")
    groups = result["groups"]
    for name, p_on, n_on in (("own_engine", "physx", "newton"), ("both_on_physx", "physx", "physx"),
                             ("both_on_newton", "newton", "newton")):  # fmt: skip
        fresh = paired(
            groups[f"physx_trained_on_{p_on}"]["return"]["per_seed"],
            groups[f"newton_trained_on_{n_on}"]["return"]["per_seed"],
        )
        committed = result["physx_minus_newton_trained"][name]
        assert fresh["ci95"] == pytest.approx(committed["ci95"])
        low, high = committed["ci95"]
        assert f"{committed['iqm_difference']:.1f} [{low:.1f}, {high:.1f}]" in README
    assert result["exploratory"] and result["episodes_per_checkpoint_and_engine"] == 256


def test_published_files_carry_no_paths_or_throughput():
    for path in RESULTS.iterdir():
        if path.suffix != ".png":
            text = path.read_text()
            assert "/home/" not in text and "total_fps" not in text and "wall_s" not in text, path.name
    assert load("provenance.json")["throughput"] == "not reported: machine busy"
