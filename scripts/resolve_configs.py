#!/usr/bin/env python3
"""Resolve the env and agent configs one training run would use, without starting a simulator.

Run with the Isaac Lab interpreter. It follows the same preset and Hydra resolution as
rsl_rl/train.py and applies the same command line overrides before dumping env.yaml and
agent.yaml. Values that only exist once the simulator loads the asset are not in them.
"""

import argparse
import importlib.metadata
import os
import sys

import isaaclab_tasks  # noqa: F401
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import resolve_task_config

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--num_envs", type=int, required=True)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--max_iterations", type=int, required=True)
parser.add_argument("--experiment_name", required=True)
parser.add_argument("--run_name", required=True)
parser.add_argument("--out", required=True)
args, overrides = parser.parse_known_args()
sys.argv = [sys.argv[0], *overrides]

env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point")
agent_cfg.seed = args.seed
agent_cfg.max_iterations = args.max_iterations
agent_cfg.experiment_name = args.experiment_name
agent_cfg.run_name = args.run_name
agent_cfg.logger = "tensorboard"
agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, importlib.metadata.version("rsl-rl-lib"))
env_cfg.scene.num_envs = args.num_envs
env_cfg.seed = agent_cfg.seed
env_cfg.sim.device = "cuda:0"
dump_yaml(os.path.join(args.out, "env.yaml"), env_cfg)
dump_yaml(os.path.join(args.out, "agent.yaml"), agent_cfg)
