"""The committed matched-sweep files agree with each other, the README and docs/RESULTS.md."""

import csv
import json

import pytest

from config_validator import BENCH_DIR
from report_matched_sweep import paired, training

RESULTS = BENCH_DIR / "results" / "matched_sweep"
README = " ".join((BENCH_DIR / "README.md").read_text().split())
DETAILS = " ".join((BENCH_DIR / "docs" / "RESULTS.md").read_text().split())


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
    low, high = result["ci95"]
    assert (
        f"IQM difference {result['iqm_difference']:.1f}, 95% interval {low:.1f} to {high:.1f}, 10 seeds"
        in DETAILS
    )
    assert f"{result['iqm_difference']:.1f} ({low:.1f} to {high:.1f})" in README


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
        text = f"{committed['iqm_difference']:.1f} [{low:.1f}, {high:.1f}]"
        assert text in DETAILS
        # the README quotes the primary comparison
        assert (
            name != "own_engine" or f"{committed['iqm_difference']:.1f} ({low:.1f} to {high:.1f})" in README
        )
    assert result["exploratory"] and result["episodes_per_checkpoint_and_engine"] == 256


def test_published_files_carry_no_paths_or_throughput():
    for path in RESULTS.iterdir():
        if path.suffix != ".png":
            text = path.read_text()
            assert "/home/" not in text and "total_fps" not in text and "wall_s" not in text, path.name
    assert load("provenance.json")["throughput"] == "not reported: machine busy"


def test_results_doc_states_the_row_limit_and_fall_rates_that_the_files_hold():
    limit = load("provenance.json")["newton_nefc_overflow"]
    assert f"configured {limit['njmax_configured']}, {limit['njmax_in_effect']} in effect" in DETAILS
    assert all(run["rows_needed_max"] > limit["njmax_in_effect"] for run in limit["runs"].values())
    groups = load("evaluation.json")["groups"].values()
    means = [sum(g["fall_rate"]) / 10 for g in groups]
    worst = max(max(g["fall_rate"]) for g in groups)
    assert f"{min(means):.1%} to {max(means):.1%} of episodes" in DETAILS
    assert f"checkpoints reach {worst:.1%}" in DETAILS


def test_matched_result_comes_before_the_july_numbers():
    text = (BENCH_DIR / "docs" / "RESULTS.md").read_text()
    july = text.index("## July 2026 runs: stock configs, NOT matched")
    assert text.index("## Matched sweep") < july < text.index("247,140")
    assert "477,471" not in text[:july] and "committed run" not in text
    assert "247,140" not in README and "477,471" not in README  # unmatched numbers stay off the front page


def test_the_cited_live_check_record_is_committed():
    outcomes = [a["outcome"] for a in load("live_check.json")["attempts"]]
    assert outcomes == ["stopped: yield", "stopped: signal", "finished", "finished"]
