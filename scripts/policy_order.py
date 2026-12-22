"""Joint order of each engine, and how to show a task to a policy in its training order."""

from isaaclab.managers import SceneEntityCfg

_LEGS, _PARTS = ("FL", "FR", "RL", "RR"), ("hip", "thigh", "calf")
POLICY_JOINT_ORDERS = {
    "physx": [f"{leg}_{part}_joint" for part in _PARTS for leg in _LEGS],  # joint type major
    "newton": [f"{leg}_{part}_joint" for leg in _LEGS for part in _PARTS],  # leg major
}


def set_policy_joint_order(env_cfg, order_name: str | None) -> list[str] | None:
    if order_name is None:
        return None
    joint_names = POLICY_JOINT_ORDERS[order_name]
    action_cfg = env_cfg.actions.joint_pos
    action_cfg.joint_names = joint_names
    action_cfg.preserve_order = True
    for term_name in ("joint_pos", "joint_vel"):
        term_cfg = getattr(env_cfg.observations.policy, term_name)
        asset_cfg = term_cfg.params.setdefault("asset_cfg", SceneEntityCfg("robot"))
        asset_cfg.joint_names = joint_names
        asset_cfg.preserve_order = True
    return joint_names
