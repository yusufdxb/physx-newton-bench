from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import yaml

import config_validator as cv

REPO_ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_PARAMS = REPO_ROOT / "results" / "strengthen" / "params"
HISTORICAL_MANIFEST = REPO_ROOT / "results" / "strengthen" / "manifest10.csv"
MATCHED_NO_DR_PARAMS = REPO_ROOT / "configs" / "presets" / "matched_without_dr_params"
MATCHED_WITH_DR_PARAMS = REPO_ROOT / "configs" / "presets" / "matched_with_dr_params"


def _copy_matched_params(dst: Path) -> tuple[dict, dict, dict, dict]:
    dst.mkdir(parents=True, exist_ok=True)
    loaded = {}
    for name in ("env_physx.yaml", "env_newton.yaml", "agent_physx.yaml", "agent_newton.yaml"):
        data = cv.normalize(cv.load_yaml(MATCHED_NO_DR_PARAMS / name))
        loaded[name] = data
        (dst / name).write_text(yaml.safe_dump(data, sort_keys=True), encoding="utf-8")
    return (
        loaded["env_physx.yaml"],
        loaded["env_newton.yaml"],
        loaded["agent_physx.yaml"],
        loaded["agent_newton.yaml"],
    )


def _save(dst: Path, name: str, data: dict) -> None:
    (dst / name).write_text(yaml.safe_dump(data, sort_keys=True), encoding="utf-8")


def test_historical_stock_configs_fail_closed() -> None:
    summary = cv.validate_config_pair(HISTORICAL_PARAMS, manifest_path=HISTORICAL_MANIFEST)
    assert summary["publication_safe"] is False
    assert summary["dr_profile"] == "asymmetric_dr_confound"
    assert summary["ivf_contract"]["verdict"] == "INVALID_EXPERIMENT"
    blocking_paths = {d["path"] for d in summary["blocking_differences"]}
    assert "env.events.add_base_mass" in blocking_paths
    assert "env.events.physics_material" in blocking_paths

    # CLI must exit non-zero (code 2) without --allow-confounded-historical
    rc = cv.main(["--params-dir", str(HISTORICAL_PARAMS), "--manifest", str(HISTORICAL_MANIFEST)])
    assert rc == cv.EXIT_CONFOUNDED


def test_historical_confounded_allow_flag_stamps_provenance_without_claiming_safe(tmp_path: Path) -> None:
    out_json = tmp_path / "parity.json"
    out_md = tmp_path / "parity.md"
    rc = cv.main(
        [
            "--params-dir",
            str(HISTORICAL_PARAMS),
            "--manifest",
            str(HISTORICAL_MANIFEST),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
            "--allow-confounded-historical",
        ]
    )
    assert rc == cv.EXIT_PASS
    assert out_json.exists() and out_md.exists()
    import json

    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["publication_safe"] is False
    assert parsed["provenance_status"] == "confounded-historical"


@pytest.mark.parametrize(
    ("params_dir", "expected_profile"),
    [
        (MATCHED_NO_DR_PARAMS, "matched_without_dr"),
        (MATCHED_WITH_DR_PARAMS, "matched_with_dr"),
    ],
)
def test_matched_presets_pass_config_validator(params_dir: Path, expected_profile: str) -> None:
    summary = cv.validate_config_pair(params_dir, preset_name=expected_profile)
    assert summary["publication_safe"] is True
    assert summary["dr_profile"] == expected_profile
    assert summary["ivf_contract"]["verdict"] == "PASS"
    assert summary["blocking_differences"] == []
    assert all(c["passed"] for c in summary["parity_checks"])
    assert cv.main(["--params-dir", str(params_dir)]) == cv.EXIT_PASS


@pytest.mark.parametrize(
    ("target_file", "mutator", "expected_control"),
    [
        ("env_newton.yaml", lambda d: d["sim"].__setitem__("dt", 0.01), "physics_dt"),
        (
            "env_newton.yaml",
            lambda d: d["sim"]["physics"].__setitem__("num_substeps", 2),
            "substeps_and_control_rate",
        ),
        ("env_newton.yaml", lambda d: d.__setitem__("decimation", 2), "substeps_and_control_rate"),
        (
            "env_newton.yaml",
            lambda d: d["actions"]["joint_pos"].__setitem__("scale", 0.5),
            "action_space_and_scale",
        ),
        (
            "env_newton.yaml",
            lambda d: d["observations"]["policy"].__setitem__("enable_corruption", False),
            "observation_space",
        ),
        ("env_newton.yaml", lambda d: d.__setitem__("episode_length_s", 10.0), "episode_length_and_num_envs"),
        (
            "env_newton.yaml",
            lambda d: d["scene"].__setitem__("num_envs", 1024),
            "episode_length_and_num_envs",
        ),
        (
            "env_newton.yaml",
            lambda d: d["scene"]["robot"]["spawn"]["articulation_props"].__setitem__(
                "solver_position_iteration_count", 8
            ),
            "solver_iterations",
        ),
        (
            "env_newton.yaml",
            lambda d: d["sim"]["physics_material"].__setitem__("static_friction", 0.5),
            "friction_and_material_randomization",
        ),
        ("agent_newton.yaml", lambda d: d.__setitem__("seed", 99), "seeds_and_ppo_hyperparams"),
        (
            "agent_newton.yaml",
            lambda d: d["algorithm"].__setitem__("learning_rate", 0.0003),
            "seeds_and_ppo_hyperparams",
        ),
    ],
)
def test_single_field_confound_mutation_fails_closed(
    tmp_path: Path,
    target_file: str,
    mutator: object,
    expected_control: str,
) -> None:
    ep, en, ap, an = _copy_matched_params(tmp_path)
    mapping = {
        "env_physx.yaml": ep,
        "env_newton.yaml": en,
        "agent_physx.yaml": ap,
        "agent_newton.yaml": an,
    }
    mutated = deepcopy(mapping[target_file])
    mutator(mutated)  # type: ignore[operator]
    _save(tmp_path, target_file, mutated)

    summary = cv.validate_config_pair(tmp_path)
    assert summary["publication_safe"] is False
    assert summary["ivf_contract"]["verdict"] == "INVALID_EXPERIMENT"
    failed_controls = {c["control"] for c in summary["parity_checks"] if not c["passed"]}
    assert expected_control in failed_controls
    assert cv.main(["--params-dir", str(tmp_path)]) == cv.EXIT_CONFOUNDED
