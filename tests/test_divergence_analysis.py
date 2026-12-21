from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import analyze_divergence as ad

REPO_ROOT = Path(__file__).resolve().parents[1]
PILLAR1_DIR = REPO_ROOT / "results" / "pillar1"
STRENGTHEN_DIR = REPO_ROOT / "results" / "strengthen"
HISTORICAL_PARAMS = STRENGTHEN_DIR / "params"


def test_wasserstein_1d_known_shifts() -> None:
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = a + 2.5
    assert math.isclose(ad.wasserstein_1d(a, a), 0.0, abs_tol=1e-12)
    assert math.isclose(ad.wasserstein_1d(a, b), 2.5, rel_tol=1e-12)


def test_ks_2samp_identical_vs_disjoint() -> None:
    a = np.linspace(0.0, 1.0, 50)
    same = ad.ks_2samp(a, a)
    assert same["statistic"] == 0.0
    assert same["p_value_asymptotic"] == 1.0

    disjoint = ad.ks_2samp(a, a + 10.0)
    assert math.isclose(disjoint["statistic"], 1.0, abs_tol=1e-12)
    assert disjoint["p_value_asymptotic"] < 1e-6


def test_iqm_and_bootstrap_ci_deterministic() -> None:
    vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    # Middle 50% of 8 items is indices [2:6] -> [3, 4, 5, 6], mean 4.5
    assert math.isclose(ad.iqm(vals), 4.5, rel_tol=1e-12)
    ci1 = ad.bootstrap_ci(vals, n_boot=500, seed=42)
    ci2 = ad.bootstrap_ci(vals, n_boot=500, seed=42)
    assert ci1 == ci2
    assert ci1[0] <= 4.5 <= ci1[1]


def test_paired_effect_sizes_exact_shift() -> None:
    left = np.array([12.0, 13.0, 14.0, 15.0, 16.0])
    right = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
    eff = ad.paired_effect_sizes(left, right, n_boot=500, seed=0)
    assert math.isclose(eff["mean_paired_diff"], 2.0, abs_tol=1e-12)
    assert eff["cliffs_delta"] > 0.0
    assert math.isclose(eff["wasserstein_1"], 2.0, abs_tol=1e-12)


def test_pillar1_trajectory_divergence_matches_committed_evidence() -> None:
    traj = ad.analyze_pillar1_trajectories(PILLAR1_DIR)
    assert traj["horizon_steps"] == 300
    assert traj["signals"]["root_pos_m"]["l2_max"] == pytest.approx(0.4065115, rel=1e-3)
    assert traj["signals"]["root_orientation"]["geodesic_deg_final"] == pytest.approx(25.22, rel=1e-2)
    assert traj["threshold_crossings_s"]["root_pos_gt_5cm"] == pytest.approx(1.72, abs=1e-6)
    assert traj["threshold_crossings_s"]["root_ori_gt_5deg"] == pytest.approx(1.86, abs=1e-6)
    assert traj["repeatability"]["physx"]["deterministic_exact"] is True
    assert traj["repeatability"]["newton"]["deterministic_exact"] is True
    assert traj["signals"]["joint_pos_rad"]["wasserstein_1"] > 0.0
    assert traj["signals"]["joint_pos_rad"]["ks_2samp"]["statistic"] > 0.0


def test_historical_training_and_probe_analysis_stamps_confounded_provenance() -> None:
    perf = ad.analyze_training_and_probes(STRENGTHEN_DIR, HISTORICAL_PARAMS, n_boot=400)
    assert perf["config_parity"]["publication_safe"] is False
    assert perf["config_parity"]["provenance_status"] == "confounded-historical"
    assert perf["training"]["publication_safe_for_backend_only_learning_claims"] is False
    assert len(perf["training"]["common_seeds"]) == 10
    assert perf["training"]["throughput_speedup_newton_over_physx"]["iqm_ratio"] == pytest.approx(
        1.64, rel=0.02
    )
    assert perf["probes"]["2048"]["speedup_ratio_mean"] == pytest.approx(1.93, rel=0.02)
