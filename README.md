# physx-newton-bench

**Does the choice of physics engine change what a robot learns in simulation?** Isaac Lab 3.0 can train the same robot on two engines: PhysX, NVIDIA's long-standing engine, and Newton, a newer one built on MuJoCo-Warp. This benchmark trains a simulated Unitree Go2 quadruped to follow walking commands on flat ground with each of them, under matched settings, on one consumer NVIDIA GPU.

**In this task PhysX training reached higher reward than Newton after 300 iterations. That is a result about 300 iterations of one task, not about which engine is better or closer to a real robot.**

## Method

1. Same task (`Isaac-Velocity-Flat-Unitree-Go2-v0`), same learning algorithm, 2048 robots in parallel, 300 training iterations.
2. Every setting that both engines share must be equal; a [config gate](docs/HARNESS.md#matched-config-gate) refuses to train otherwise.
3. Ten runs per engine with seeds 0 to 9, the leading engine alternating.
4. The analysis was fixed before the sweep: the reward of the last iteration, summarized by the interquartile mean (IQM, the mean of the middle half) with a 95% bootstrap interval.
5. The final policies were then evaluated without exploration noise, on both engines (exploratory).

## Matched result

In this Go2 flat-ground task with matched configurations, PhysX training reached higher
training reward than Newton at 300 iterations (IQM difference 8.5, 95% interval 3.8 to
11.2, 10 seeds), almost entirely from linear-velocity tracking.

| training reward at iteration 299 | PhysX | Newton |
|---|---|---|
| IQM over 10 seeds [95% CI] | 26.2 [24.4, 27.8] | 17.6 [15.7, 21.5] |

![Training reward of both engines over 300 iterations](results/matched_sweep/training_curves.png)

The gap also appears when the final policies are run without exploration noise, on either engine (each on its own engine: 12.1 [6.5, 14.5], exploratory). Reward terms, per-engine evaluation, fall rates and solver warnings are in [docs/RESULTS.md](docs/RESULTS.md).

## What this does not show

- **Final performance.** Rewards were still rising at 300 iterations.
- **A cause.** Solver settings and contact handling differ between the engines, and neither was tuned.
- **A clean sweep.** Two of the ten seeds (4 and 6) favour Newton. PhysX seeds 0 and 1 were already known from two stopped sweeps; without seeds 0 and 1 the difference is 8.61 [1.96, 12.29].
- **Small differences or equality.** With 10 runs per engine, differences under about 4 may be missed.
- **Other robots, tasks or hardware.** One task, one robot, one GPU, simulation only. The Newton backend in Isaac Lab 3.0 is experimental.
- **Matched speed.** The machine was busy during the sweep, so no matched throughput is reported.

## July 2026 runs: stock configs, NOT matched

Speed and memory come from older runs. **Nothing in this section is the matched result above.** Only the PhysX arm
randomized friction and mass at startup, memory reflects stock buffer sizes, and machine load was not recorded.

| July 2026, unmatched | PhysX (with startup randomization) | Newton (no startup randomization) | ratio |
|---|---|---|---|
| Pure-step throughput @2048 envs (env-steps/s) | 247,140 ± 14,538 | 477,471 ± 49,831 | **1.93x** |
| End-to-end training fps, IQM over 10 seeds | 147,155 | 241,070 | **1.64x** |
| Per-process VRAM, training peak (MiB) | 3247 | 617 | **5.3x** |

More measurements, including an open-loop dynamics probe: [docs/RESULTS.md](docs/RESULTS.md) and
[report.md](report.md).

## Reproduce

Without a GPU or Isaac Lab, recompute the published reward result and evaluation comparisons and check the config gate:

```bash
uv sync
uv run pytest
uv run python scripts/config_validator.py --params-dir configs/resolved              # matched: exit 0
uv run python scripts/config_validator.py --params-dir results/strengthen/params     # July configs: refused, exit 2
uv run python scripts/run_benchmark.py --plan                                        # print the runs
```

`tests/test_matched_results.py` starts from `training_curves.csv` and the per-seed returns in `results/matched_sweep/`.
The raw logs, event files and checkpoints are not published.

Rerun the matched sweep (Isaac Lab `a4a7602f`, with `tensorboard` in its environment), then evaluate and report:

```bash
export ISAACLAB_PATH=/path/to/IsaacLab ISAACLAB_PYTHON=/path/to/venv/bin/python
scripts/run_matched.sh results/matched_run
uv run python scripts/run_eval.py --sweep results/matched_run --out-dir results/eval_run
uv run --with tensorboard python scripts/report_matched_sweep.py \
  --sweep results/matched_run --eval results/eval_run --out-dir results/matched_sweep
```

The sweep refuses to train unless the two arms match, and it can be stopped and resumed. The gate, the analysis rules
fixed before the sweep, resuming, machine load and the live check are in [docs/HARNESS.md](docs/HARNESS.md).

Rerun the July stock configs with the same two variables set:

```bash
./scripts/run_strengthen.sh   # env capture, preflight, probe sweep, 10-seed training (~35 min)
./scripts/run_pillar1.sh      # open-loop dynamics probe (~5 min)
python3 scripts/compare_semantic_configs.py --fail-on-unsafe
python3 scripts/analyze_strengthen.py   # tables and figures from raw artifacts
```

The committed `results/strengthen/env_capture.txt` records a different, later environment and does not describe the July
runs; their versions are in [report.md](report.md).

## Layout and next steps

- `scripts/`: sweep harness, config gate, probes, analysis. `configs/`: matched preset and resolved configs.
  `results/`: committed artifacts. [`report.md`](report.md): the July writeup.
- The config gate uses the validity layer of [ivf](https://github.com/yusufdxb/ivf).
- Open: a throughput repeat on an idle machine, a longer matched run for final performance, tuned memory buffers, and
  per-backend tuning with a transfer evaluation.

## License

Apache-2.0
