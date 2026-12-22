#!/usr/bin/env python3
"""Evaluate several checkpoints in one Isaac Lab process (configs/eval_protocol.yaml).

Run by run_eval.py with the Isaac Lab interpreter. All checkpoints given here were trained
on one engine and are evaluated on one engine (presets=...). Each checkpoint gets the same
seed and exactly the first episode of every env.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
import sys
from pathlib import Path

import gymnasium as gym
import isaaclab_tasks  # noqa: F401
import torch
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import add_launcher_args, launch_simulation
from isaaclab_tasks.utils.hydra import hydra_task_config
from rsl_rl.runners import OnPolicyRunner

from policy_order import set_policy_joint_order

DISABLED_EVENTS = (
    "base_external_force_torque",
    "push_robot",
    "physics_material",
    "add_base_mass",
    "base_com",
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", required=True)
parser.add_argument("--eval-backend", required=True, choices=("physx", "newton"))
parser.add_argument("--train-backend", required=True, choices=("physx", "newton"))
parser.add_argument("--checkpoints", type=Path, required=True, help="JSON list of {seed, path}")
parser.add_argument("--out-dir", type=Path, required=True)
parser.add_argument("--num-envs", type=int, required=True)
parser.add_argument("--seed", type=int, required=True)
add_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0], *hydra_args]


def evaluate(env, runner, checkpoint: Path) -> dict:
    """First episode of every env, from the same seed."""
    runner.load(str(checkpoint))
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    env.unwrapped.reset(seed=args.seed)
    observation = env.get_observations()
    rewards = env.unwrapped.reward_manager
    n, device = env.num_envs, env.unwrapped.device
    running = torch.ones(n, dtype=torch.bool, device=device)
    returns = torch.zeros(n, device=device)
    lengths = torch.zeros(n, device=device)
    timed_out = torch.zeros(n, dtype=torch.bool, device=device)
    terms = torch.zeros(n, len(rewards.active_terms), device=device)
    for _ in range(int(env.unwrapped.max_episode_length) + 1):
        observation, reward, dones, extras = env.step(policy(observation))
        returns += reward * running
        lengths += running
        terms += rewards._step_reward * env.unwrapped.step_dt * running[:, None]
        finished = running & dones.bool()
        timed_out |= finished & extras["time_outs"].bool()
        running &= ~finished
        if not running.any():
            break
    if running.any():
        raise RuntimeError(f"{int(running.sum())} envs did not finish an episode")
    return {
        "num_episodes": n,
        "mean_return": float(returns.mean()),
        "fall_rate": float((~timed_out).float().mean()),
        "mean_length_steps": float(lengths.mean()),
        "term_returns": dict(zip(rewards.active_terms, terms.mean(0).tolist(), strict=True)),
    }


@hydra_task_config(args.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg) -> None:
    with launch_simulation(env_cfg, args):
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
        agent_cfg.seed = env_cfg.seed = args.seed
        env_cfg.scene.num_envs = args.num_envs
        env_cfg.sim.device = args.device or env_cfg.sim.device
        for name in DISABLED_EVENTS:
            if hasattr(env_cfg.events, name):
                setattr(env_cfg.events, name, None)
        env_cfg.observations.policy.enable_corruption = False
        set_policy_joint_order(env_cfg, args.train_backend)
        env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        with torch.inference_mode():
            for item in json.loads(args.checkpoints.read_text()):
                checkpoint = Path(item["path"])
                result = {
                    "train_backend": args.train_backend,
                    "eval_backend": args.eval_backend,
                    "seed": item["seed"],
                    "eval_seed": args.seed,
                    "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    **evaluate(env, runner, checkpoint),
                }
                name = f"{args.train_backend}_s{item['seed']}_on_{args.eval_backend}.json"
                partial = args.out_dir / (name + ".tmp")
                partial.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
                partial.replace(args.out_dir / name)
                print(f"[EVAL] {name} return={result['mean_return']:.2f}", file=sys.__stderr__, flush=True)
        env.close()


if __name__ == "__main__":
    main()
