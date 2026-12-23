# Harness

How a matched sweep is gated, run, stopped, resumed and checked, and what is known about machine load. The results are
in the [README](../README.md) and [RESULTS](RESULTS.md).

## Matched-config gate

The July 2026 numbers come from stock configs and are not a matched comparison.
For a rerun, `scripts/run_benchmark.py` resolves the configs each run would use from the
installed Isaac Lab, and refuses to train unless the PhysX and Newton arms match:

- each arm must equal the reference configs in `configs/resolved/` value by value, apart
  from seed, env count, iteration count (checked against the request) and output labels,
  so a setting only one engine reads cannot change unnoticed, even in both arms at once;
- the two arms must be identical outside the values that cannot match because the
  engines differ (solver blocks, contact sensor class), which
  [`configs/presets/matched_without_dr.yaml`](../configs/presets/matched_without_dr.yaml)
  lists, along with values such as articulation iteration counts that are identical on
  paper but read by PhysX only;
- all seeds of a sweep must share one config, or nothing is pooled;
- the control checks are made by the validity layer of
  [`ivf`](https://github.com/yusufdxb/ivf), pinned by commit in `pyproject.toml`;
- the configs a run dumps are checked again, and analysis re-checks them before it
  writes a summary.

A match covers configuration only. It cannot show USD-derived joint properties, how each
engine imports collision geometry and friction, or solver convergence; the preset lists
these under `unverifiable`.

Checked so far (configs resolved on CPU by Isaac Lab `a4a7602f`, no simulation):

| input | result | file |
|---|---|---|
| preset overrides, seeds 0 to 9 | 10 of 10 pairs match | `results/parity/resolve_only_all_seeds.json` |
| July stock configs, seed 0 | refused: startup mass and material randomization | `results/parity/july_stock_s0.json` |

```bash
uv sync
uv run pytest
uv run python scripts/config_validator.py --params-dir configs/resolved              # exit 0
uv run python scripts/config_validator.py --params-dir results/strengthen/params     # exit 2
uv run python scripts/run_benchmark.py --plan                                        # print commands
```

### How the matched sweep is run

It ran to completion on 2026-12-22: 20 of 20 runs, one attempt each, every seed pair
matched after the run. Two earlier sweeps on 2026-12-21 were stopped after 4 and 2 runs;
they were not summarized. On Isaac Lab `a4a7602f` (with `tensorboard` in its environment):

```bash
ISAACLAB_PATH=/path/to/IsaacLab ISAACLAB_PYTHON=/path/to/venv/bin/python \
  scripts/run_matched.sh results/matched_run [--yield-command CMD]
```

| arm | runs per backend |
|---|---|
| training, 2048 envs, 300 iterations, seeds 0 to 9, leading backend alternates | 10 |
| open-loop tape, 300 steps: 1 nominal, 8 with initial joint offsets in +-1e-4 rad | 9 |

The analysis was fixed before the sweep was first started:

- throughput is mean fps per run without the first 10 iterations, as IQM over seeds;
  reward is the last iteration, and the PhysX minus Newton reward difference is the IQM of
  the per-seed differences; all with 95% bootstrap intervals;
- added on 2026-12-21, after the two stopped sweeps and before any idle run: throughput
  is reported only if every training run stayed within the idle limits: other
  processes used at most 10% of CPU on average and 25% at the 95th percentile, and no
  other process computed on the GPU (`scripts/machine_load.py`, with reasons). Otherwise
  the summary says `not reported: machine busy` and lists each run's load. Reward and
  divergence do not depend on this;
- a cross-engine trajectory gap counts as excess only above 10 times the largest
  same-engine gap at that step, and above 1e-4 (growth rates are reported alongside);
- each rollout's dumped config must pass the rollout form of the gate;
- no sweep starts while another process is on the GPU, and nothing is summarized if any
  pair fails the gate or a run fails, times out (1800 s) or logs fewer than 300 iterations.

A reward difference from this rerun compares two matched configurations, not the two
solvers: solver settings and the `unverifiable` items still differ.

**How to read the result.** Added before the full sweep. Two pairs of runs from the
stopped sweeps had already been seen, and the estimator was left unchanged.

> Seeds label runs; in the few repeats of this configuration so far, Newton did not
> reproduce per seed (exploratory, not a property of the engine). Intervals include
> run-to-run variation. Differences under about 4 may be missed. All attempts are listed.

No result here shows equivalence. Next to each result `summary.md` prints what it shows: an
interval that includes zero (1 for the throughput ratio) reads `Not resolved by this
experiment`, and an interval that excludes zero around a reward difference below about 4
reads that the difference is below what 10 runs reliably detect, `so read it with caution`.
The rollout analysis likewise marks `within_baseline` as not equivalence. The registered design is unchanged: 10 runs per engine, same estimator.

`scripts/power_check.py` (result in `results/power/power_check.json`, a simulation with
the July between-seed spreads): with 10 runs per engine the 95% interval covers the true
difference 93% of the time, its median half width is 2.8, and it excludes zero 75% of the
time for a true difference of 4 and 91% for 5. The seed explains about a third of the
variance of Newton's final reward in the repeats seen so far (3 degrees of freedom), so
pairing by seed adds little here.

**Stopping.** With `--yield-command CMD`, `CMD` is polled every 15 s: exit 0 (or a hang of
30 s) means yield, exit 1 means go on, and any other exit code stops the sweep as an error.
A yield, or SIGINT, SIGTERM or SIGHUP to the script or a harness, stops every process of
the current run, including ones that started their own session, and then checks
`nvidia-smi`. Exit 4 means stopped with the GPU released. Exit 5, with a loud message,
means that could not be confirmed. If a harness is killed with SIGKILL, the kernel kills
the simulator process but not helpers it started.

**Resuming.** The same command continues a stopped sweep. Every launch is written to
`attempts.jsonl` before it starts. A run is finished only if it exited 0, logged every
iteration and dumped the planned config; unfinished runs are repeated, and every attempt is
listed in the summary. A finished run is never repeated: a manifest row that is missing is
restored from the attempt log, and if a row, load record or log contradicts it, or the
commit, code, preset, Isaac Lab or package versions changed, the sweep is not resumed. The log is a plain file, so this
guards against mistakes and casual re-running, not against someone who rewrites it or
starts a new directory.

A crash, power cut or full disk does not lock a sweep: state files are written to a
temporary file, flushed and renamed, and a last line of the attempt log that was cut short
is dropped. Before each run the harness requires 5 GiB free (a run writes about 7 MB of
logs; the rest is headroom on a shared disk) and otherwise exits 4.

### Controlled throughput repeat (not run)

```bash
ISAACLAB_PATH=/path/to/IsaacLab ISAACLAB_PYTHON=/path/to/venv/bin/python \
  uv run python scripts/run_benchmark.py --require-idle --out-dir results/throughput_idle
```

- Idle limits as above, checked for 30 s before each run and over the run itself. A run
  that does not meet them is not kept and the command exits 4; run it again later.
- Warm-up: the first 10 iterations of each run are excluded. Every run is a new process.
- Order and repeats: seeds 0 to 9 on both backends, leading backend alternating (the
  preset schedule), so 10 independent runs per backend.
- Time: an estimate from the July runs (116 s PhysX, 79 s Newton) is about 33 minutes of
  GPU time, plus about 10 minutes of idle checks. It is not a measurement of this plan.
- A new output directory: runs kept without `--require-idle` may have been busy.

The July throughput (see [RESULTS](RESULTS.md)) has no load record.

### Does machine load change the simulation?

From the Isaac Lab `a4a7602f` and rsl_rl 5.0.1 training path, by reading the code:

- wall-clock reads feed only logging and names: `rsl_rl/runners/on_policy_runner.py:80,100,110`
  (iteration timing), `scripts/reinforcement_learning/rsl_rl/train.py:134,179,206` (log
  directory, printed duration);
- `isaaclab_physx/physics/physx_manager.py:110-111` stops an animation recording by wall
  clock, and only when recording is enabled (line 79);
- the seed is the requested one (`train.py:108`); `isaaclab/utils/seed.py:24-25` draws a
  random seed only if none is given;
- no asynchronous stepping or timeout was found in the environment step path;
- MuJoCo-Warp assigns contact and constraint slots with `wp.atomic_add`
  (`mujoco_warp/_src/collision_driver.py:342`, `collision_core.py:210`,
  `constraint.py:178`), so their order depends on GPU thread scheduling. This is a likely
  but untested reason for Newton's differences below.

**Exploratory.** The repeatability findings below come from very few repeats of one
configuration: `Isaac-Velocity-Flat-Unitree-Go2-v0`, 2048 envs, Isaac Lab `a4a7602f`,
Isaac Lab PhysX 0.5.11, Newton 1.0.0, mujoco-warp 3.5.0.2, warp 1.12.0, torch 2.10.0, one
GPU. They do not show that PhysX is deterministic or that Newton is nondeterministic in
general.

Both sweeps ran on a loaded machine
(`results/load_check/repeats_2026-12-21.json`; the logs behind it are local):

| engine | repeats of seed 0 | result | final reward, last iteration (mean of last 10) |
|---|---|---|---|
| PhysX | 2 | every logged simulation and learning scalar identical at all 300 iterations | identical |
| Newton | 2 | 20 scalars differ, from iteration 0 | 20.2 and 20.1 (19.8 and 19.2) |

Newton seed 1 ended at 15.9 here and 22.3 in July with the same config.

So load does not appear in the code path, and in this configuration the two PhysX repeats
were identical despite different iteration timing. An idle run has not been compared yet: one idle PhysX run of seed 0 that
matches bit for bit would rule out a load effect for this configuration. Newton, which did
not repeat here, needs statistics. Including
the July runs, the run-to-run spread of the final reward (last iteration, the pre-set
metric) is about 2.8 with 3 degrees of freedom, so detecting a load difference of 2.0 takes
about 32 idle and 32 loaded repeats (35 for the mean of the last 10). The spread is so
poorly known that the 95% range of that number is about 11 to 440 (12 to 480). Treat 35
and 35, roughly 3 hours of GPU time (estimate), as a first block to re-estimate from.

```bash
# one repeat per condition and invocation; use a new directory each time
uv run python scripts/run_benchmark.py --seeds 0 --require-idle --out-dir results/idle_s0_1
uv run python scripts/run_benchmark.py --seeds 0 --out-dir results/loaded_s0_1
# compare
ISAACLAB_PATH=/path/to/IsaacLab uv run --with tensorboard python scripts/compare_repeats.py \
  --sweep idle=results/idle_s0_1 --sweep loaded=results/loaded_s0_1 --out-json repeats.json
```

### Live check before a sweep

It was run before the matched sweep. Its attempts and outcomes are in
`results/matched_sweep/live_check.json`: a yield stop, a signal stop, and both runs
finished. The check covers interrupt, yield, resume, attempt log, low-disk stop and
GPU release with the real simulator, on an otherwise idle GPU:

```bash
ISAACLAB_PATH=/path/to/IsaacLab ISAACLAB_PYTHON=/path/to/venv/bin/python \
  uv run python scripts/live_check.py
```

`--yield-command CMD` is polled during every step. On a yield, or SIGINT, SIGTERM or
SIGHUP to the check, the current step is stopped. On every way out it confirms that nothing
of its own is left on the GPU.

| step | expected harness exit |
|---|---|
| 1 low disk (minimum raised) | 4, nothing launched |
| 2 `--yield-command` during a run | 4, GPU released |
| 3 SIGINT to `run_matched.sh` | 4, GPU released |
| 4 the same command, to the end | 0, attempt log and summary list all 4 attempts |
| 5 once more | 0, nothing launched |

The script exits 0 only if every check passes (1 if one fails, 3 if it cannot start, for
example because the GPU is in use, 4 if it yielded or was signalled and the GPU is free, 5
if release could not be confirmed). It uses seed 0, 256 envs and 100 iterations, writes to
a new directory under `results/live_check/`, and logs under `livecheck_*` in Isaac Lab. The
real sweep cannot pick these up: it uses another directory, and a resume refuses another
seed list or iteration count. Roughly 10 minutes (an estimate, not measured). Its numbers
are not results.

## Method in brief

1. Same task (`Isaac-Velocity-Flat-Unitree-Go2-v0`), same learning algorithm, 2048 robots in parallel, 300 training iterations.
2. Every setting that both engines share must be equal; a [config gate](#matched-config-gate) refuses to train otherwise.
3. Ten runs per engine with seeds 0 to 9, the leading engine alternating.
4. The analysis was fixed before the sweep: the reward of the last iteration, summarized by the interquartile mean (IQM, the mean of the middle half) with a 95% bootstrap interval.
5. The final policies were then evaluated without exploration noise, on both engines (exploratory).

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
fixed before the sweep, resuming, machine load and the live check are in [docs/HARNESS.md](HARNESS.md).

Rerun the July stock configs with the same two variables set:

```bash
./scripts/run_strengthen.sh   # env capture, preflight, probe sweep, 10-seed training (~35 min)
./scripts/run_pillar1.sh      # open-loop dynamics probe (~5 min)
python3 scripts/compare_semantic_configs.py --fail-on-unsafe
python3 scripts/analyze_strengthen.py   # tables and figures from raw artifacts
```

The committed `results/strengthen/env_capture.txt` records a different, later environment and does not describe the July
runs; their versions are in [report.md](../report.md).

## Layout and next steps

- `scripts/`: sweep harness, config gate, probes, analysis. `configs/`: matched preset and resolved configs.
  `results/`: committed artifacts. [`report.md`](../report.md): the July writeup.
- The config gate uses the validity layer of [ivf](https://github.com/yusufdxb/ivf).
- Open: a throughput repeat on an idle machine, a longer matched run for final performance, tuned memory buffers, and
  per-backend tuning with a transfer evaluation.
