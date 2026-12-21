# physx-newton-bench

Comparison of the **PhysX** and **Newton (MuJoCo-Warp)** physics backends in
**Isaac Lab 3.0**, on the stock `Isaac-Velocity-Flat-Unitree-Go2-v0` RL locomotion
task, on a single consumer Blackwell-architecture NVIDIA GPU. With stock configs,
Newton steps about 2x faster than PhysX (1.93x at 2048 envs) and has 1.64x
higher end-to-end training throughput. The reward comparison covers the committed run, where the
PhysX arm includes startup material and base-mass randomization that the Newton
arm lacks (see [Limitations](#limitations)).

Three things are measured:

1. **Compute**: pure-step throughput scaling over `num_envs` (10 timed repeats per
   point), end-to-end RL training throughput, and per-process VRAM (n=10 training
   seeds per backend).
2. **Learning**: reward curves from the committed run, reported as IQM over 10
   seeds with 95% bootstrap CIs, for the two arms as configured.
3. **Dynamics equivalence**: an open-loop probe showing both backends replay
   deterministically (repeat divergence exactly 0.0), quantifying their
   cross-backend divergence on the same asset,
   and documenting two migration footguns (joint-ordering mismatch, joint-drive
   gain representation).

## Headline measurements (stock configs, committed run)

| | PhysX | Newton | ratio |
|---|---|---|---|
| Pure-step throughput @2048 envs (env-steps/s) | 247,140 ± 14,538 | 477,471 ± 49,831 | **1.93x** |
| Pure-step throughput @4096 envs (env-steps/s) | 371,229 ± 18,567 | 732,796 ± 62,073 | **1.97x** |
| End-to-end training fps, IQM over 10 seeds | 147,155 | 241,070 | **1.64x** |
| Training wall-clock, mean of 10 runs (s) | 115.7 | 79.3 | **1.46x** |
| Per-process VRAM, training peak, stock configs, reflecting stock buffer sizing (MiB) | 3247 | 617 | **5.3x** |
| Final reward @300 iters, IQM [95% CI], arms as configured (mean±std: 29.8±2.7 / 19.6±3.5) | 30.4 [28.7, 31.1] | 19.5 [16.8, 22.4] | - |

![scaling](results/strengthen/fig_scaling.png)

**Reading the numbers**

- The pure-stepping speedup (~2x) is larger than the end-to-end training speedup
  (1.64x), because learning overhead is backend-independent. Use the number that
  matches your workload.
- In the committed run, at equal wall-clock Newton is ahead, and at equal
  iterations PhysX converges higher (see both learning-curve figures in
  [report.md](report.md)). The reward gap describes the two arms as configured.
  No backend-only value has been measured.
- Newton's near-flat memory curve (304→566 MiB while quadrupling envs, vs
  2451→3553 MiB for PhysX) directly buys `num_envs` headroom on
  memory-constrained GPUs. The VRAM figures are stock-config footprints: the
  stock PhysX arm pre-allocates a large patch pool
  (`gpu_max_rigid_patch_count = 10·2¹⁵`) while stock Newton sizes tight
  per-env buffers (`njmax=65, nconmax=35`). See Limitations in
  [report.md](report.md).

## Matched-config gate

The committed numbers above come from stock configs and are not a matched comparison.
For a rerun, `scripts/run_benchmark.py` resolves the configs each run would use from the
installed Isaac Lab, and refuses to train unless the PhysX and Newton arms match:

- each arm must equal the reference configs in `configs/resolved/` value by value, apart
  from seed, env count, iteration count (checked against the request) and output labels,
  so a setting only one engine reads cannot change unnoticed, even in both arms at once;
- the two arms must be identical outside the values that cannot match because the
  engines differ (solver blocks, contact sensor class), which
  [`configs/presets/matched_without_dr.yaml`](configs/presets/matched_without_dr.yaml)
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

### Matched rerun (not run)

No number in this repository comes from it. On an otherwise idle GPU, with Isaac Lab
`a4a7602f` (and `tensorboard` in its environment):

```bash
ISAACLAB_PATH=/path/to/IsaacLab ISAACLAB_PYTHON=/path/to/venv/bin/python scripts/run_matched.sh
```

| arm | runs per backend |
|---|---|
| training, 2048 envs, 300 iterations, seeds 0 to 9, leading backend alternates | 10 |
| open-loop tape, 300 steps: 1 nominal, 8 with initial joint offsets in +-1e-4 rad | 9 |

Fixed before any run:

- throughput is mean fps per run without the first 10 iterations, as IQM over seeds;
  reward is the last iteration, and the PhysX minus Newton reward difference is the IQM of
  the per-seed differences; all with 95% bootstrap intervals;
- a cross-engine trajectory gap counts as excess only above 10 times the largest
  same-engine gap at that step, and above 1e-4 (growth rates are reported alongside);
- each rollout's dumped config must pass the rollout form of the gate;
- nothing is summarized if another process is on the GPU at start, any pair fails the
  gate, a run fails, times out (1800 s) or logs fewer than 300 iterations.

A reward difference from this rerun compares two matched configurations, not the two
solvers: solver settings and the `unverifiable` items still differ.

## Reproducing the July stock run

```bash
# prerequisites: Isaac Lab 3.0 checkout + its venv; set these two paths
export ISAACLAB_PATH=/path/to/IsaacLab
export ISAACLAB_PYTHON=/path/to/venv/bin/python

./scripts/run_strengthen.sh   # env capture + semantic preflight + probe sweep + 10-seed training (~35 min)
./scripts/run_pillar1.sh      # open-loop dynamics-equivalence probe (~5 min)
python3 scripts/compare_semantic_configs.py --fail-on-unsafe  # gate for backend-only learning claims
python3 scripts/analyze_strengthen.py   # tables + figures from raw artifacts
```

Every number traces to an on-disk artifact under `results/` (tensorboard event
extracts, JSON, CSV): never stdout, which Kit captures. Version capture
is in the environment table of [report.md](report.md). The committed
`results/strengthen/env_capture.txt` records a different, later environment and does not
describe these runs.

## Repo layout

- [`report.md`](report.md): full writeup: methodology, tables, figures, the
  dynamics-equivalence probe, and the gain-representation trace
- `scripts/`: probes, training orchestration, dynamics recorder/comparator, analysis,
  parity gate, matched harness, divergence baseline analysis
- `configs/`: matched preset and the configs Isaac Lab resolved from it
- `results/`: raw artifacts (probe JSONs, manifests, per-iteration CSVs, pillar-1 npz)

## Roadmap

- Run the matched rerun described above.
- Compare tuned-buffer memory footprints for both backends.
- Add per-backend tuning and a transfer evaluation to the reward comparison.

## Limitations

- Scope: single task (Go2 flat velocity), single robot, single GPU, Isaac Lab 3.0.
  The Newton backend in Isaac Lab 3.0 is experimental, so numbers will move as it
  matures. All results and claims are about Isaac Lab simulation.
- Config mismatch: the resolved training configs differ outside the backend
  selector. Startup material and base-mass randomization are present only in the
  PhysX arm
  ([`results/strengthen/config_semantic_comparison.md`](results/strengthen/config_semantic_comparison.md)
  has the field-by-field audit). Reward and learning results therefore describe
  the two arms as configured. Throughput and VRAM artifacts measure stock-config
  behavior directly.
- Solver settings: stock on both sides
  (`MJWarpSolverCfg(njmax=65, nconmax=35, cone="pyramidal", integrator="implicitfast")`,
  1 substep, deliberately not retuned). The throughput probe uses zero-action stepping.
- VRAM: figures are stock-config footprints, so a tuned-buffer comparison would
  narrow the gap.

## License

Apache-2.0
