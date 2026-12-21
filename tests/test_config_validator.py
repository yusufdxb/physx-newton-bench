"""The parity gate passes the resolved matched pair and fails every mutation of it."""

import pytest

from config_validator import BENCH_DIR, get_path, load_arm, load_yaml, main, validate


def set_path(cfg, path, value):
    *parents, leaf = path.split(".")
    for part in parents:
        cfg = cfg[part]
    cfg[leaf] = value


def test_resolved_matched_pair_passes(preset, arms):
    result = validate(*arms, preset, seed=0)
    assert result["problems"] == []
    assert result["matched"]
    assert {"backend_internal_state", "asset_binary_identity"} <= {
        c["name"].replace(" is explicitly partitioned", "").replace(" ", "_") for c in result["ivf_checks"]
    }
    assert set(result["unmatched_by_engine_design"]) == {"physx", "newton"}
    assert result["unverifiable"]


def test_historical_stock_pair_is_refused_for_the_startup_randomization(preset):
    params = BENCH_DIR / "results" / "strengthen" / "params"
    result = validate(load_arm(params, "physx"), load_arm(params, "newton"), preset, seed=0)
    text = "\n".join(result["problems"])
    assert not result["matched"]
    assert "physx env.events.add_base_mass: must be disabled" in text
    assert "physx env.events.physics_material: must be disabled" in text
    assert "IVF-CONTROL-TASK-VARIANT-MISMATCH" in result["ivf_reason_codes"]


# (config, dotted path, mutated value). Applied to one arm, then to both arms alike.
SHARED = [
    ("env", "scene.robot.actuators.base_legs.stiffness", 30.0),
    ("env", "scene.robot.actuators.base_legs.armature", 0.01),
    ("env", "scene.robot.actuators.base_legs.friction", 0.1),
    ("env", "scene.terrain.physics_material.static_friction", 0.9),
    ("env", "rewards.track_lin_vel_xy_exp.weight", 2.0),
    ("env", "observations.policy.base_lin_vel.scale", 2.0),
    ("env", "terminations.base_contact.params.threshold", 5.0),
    ("env", "scene.robot.init_state.joint_vel", {".*": 1.0}),
    ("agent", "algorithm.learning_rate", 0.01),
]
PINNED = [
    ("env", "sim.dt", 0.004),
    ("env", "decimation", 2),
    ("env", "episode_length_s", 10.0),
    ("env", "scene.num_envs", 1024),
    ("env", "actions.joint_pos.scale", 0.5),
    ("env", "seed", 1),
    ("agent", "seed", 1),
    ("agent", "max_iterations", 5),
    ("agent", "num_steps_per_env", 48),
]


@pytest.mark.parametrize(("kind", "path", "value"), SHARED + PINNED)
def test_mutating_one_arm_fails(preset, arms, kind, path, value):
    physx, newton = arms
    assert get_path(newton[kind], path) not in ("<absent>", value), "mutation must change a real key"
    set_path(newton[kind], path, value)
    assert not validate(physx, newton, preset, seed=0)["matched"]


@pytest.mark.parametrize(("kind", "path", "value"), PINNED)
def test_mutating_both_arms_alike_still_fails_declared_values(preset, arms, kind, path, value):
    for arm in arms:
        set_path(arm[kind], path, value)
    assert not validate(*arms, preset, seed=0)["matched"]


@pytest.mark.parametrize(
    ("backend", "path", "value"),
    [
        (1, "sim.physics.solver_cfg.iterations", 7),
        (1, "sim.physics.solver_cfg.njmax", 200),
        (1, "sim.physics.num_substeps", 2),
        (0, "sim.physics.max_position_iteration_count", 8),
        (0, "sim.physics.friction_offset_threshold", 0.1),
        (0, "sim.physics.a_new_setting", True),
        (1, "scene.contact_forces.filter_shape_prim_expr", ["x"]),
    ],
)
def test_backend_specific_values_are_pinned_not_wildcarded(preset, arms, backend, path, value):
    set_path(arms[backend]["env"], path, value)
    result = validate(*arms, preset, seed=0)
    assert not result["matched"]
    assert any(path in problem for problem in result["problems"])


def test_randomization_enabled_in_both_arms_fails(preset, arms):
    event = load_yaml(BENCH_DIR / "results/strengthen/params/env_physx.yaml")["events"]["add_base_mass"]
    for arm in arms:
        arm["env"]["events"]["add_base_mass"] = dict(event, params={})
    assert not validate(*arms, preset, seed=0)["matched"]


def test_key_missing_from_both_arms_is_not_a_match(preset, arms):
    for arm in arms:
        del arm["env"]["scene"]["robot"]["spawn"]
    result = validate(*arms, preset, seed=0)
    assert not result["matched"]
    assert any("required value is missing" in p for p in result["problems"])


def test_yaml_loader_does_not_construct_python_objects(tmp_path):
    path = tmp_path / "evil.yaml"
    path.write_text("a: !!python/object/apply:os.system ['true']\n", encoding="utf-8")
    with pytest.raises(Exception, match="could not determine a constructor"):
        load_yaml(path)


def test_cli_exit_codes(resolved_copy):
    assert main(["--params-dir", str(resolved_copy)]) == 0
    env = resolved_copy / "env_newton.yaml"
    env.write_text(env.read_text().replace("decimation: 4", "decimation: 2"))
    assert main(["--params-dir", str(resolved_copy)]) == 2


def test_the_format_a_training_run_dumps_passes_once_randomization_is_off(preset):
    """The July dumps, with the two startup events removed here by the test (synthetic edit)."""
    params = BENCH_DIR / "results" / "strengthen" / "params"
    physx, newton = load_arm(params, "physx"), load_arm(params, "newton")
    for name in ("add_base_mass", "physics_material"):
        physx["env"]["events"][name] = None
    for arm in (physx, newton):
        arm["agent"]["experiment_name"] = "x"
    assert validate(physx, newton, preset, seed=0)["problems"] == []
