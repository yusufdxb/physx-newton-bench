"""What record_dynamics.py changes in the task config, in one place so it can be gated."""

import copy

DISABLED_EVENTS = (
    "base_external_force_torque",
    "reset_base",
    "reset_robot_joints",
    "push_robot",
    "physics_material",
    "add_base_mass",
    "base_com",
)


def apply_rollout_overrides(env_cfg) -> None:
    """Disable randomization, observation noise and the fall reset on a task config object."""
    env_cfg.scene.num_envs = 1
    for name in DISABLED_EVENTS:
        if hasattr(env_cfg.events, name):
            setattr(env_cfg.events, name, None)
    if hasattr(env_cfg.observations.policy, "enable_corruption"):
        env_cfg.observations.policy.enable_corruption = False
    if hasattr(env_cfg.terminations, "base_contact"):
        env_cfg.terminations.base_contact = None


def rollout_reference(env: dict) -> dict:
    """The same changes applied to a resolved env config loaded from YAML."""
    out = copy.deepcopy(env)
    out["scene"]["num_envs"] = 1
    for name in DISABLED_EVENTS:
        if name in out["events"]:
            out["events"][name] = None
    out["observations"]["policy"]["enable_corruption"] = False
    out["terminations"]["base_contact"] = None
    return out
