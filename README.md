# physx-newton-bench

Comparison and fail-closed verification harness for the **PhysX** and **Newton
(MuJoCo-Warp)** physics backends in **Isaac Lab 3.0**, on the
`Isaac-Velocity-Flat-Unitree-Go2-v0` RL locomotion task, on a single consumer
Blackwell-architecture NVIDIA GPU.

This repository integrates [`ivf`](https://github.com/yusufdxb/ivf) as an
external pinned dependency (`pyproject.toml`, kept as a separate repository) to
enforce **matched experimental configurations**, refuse confounded comparisons
before execution, seal open-loop trajectory evidence bundles
(`trajectory_bundle/v1`), and run automated numerical divergence and performance
reporting.

## Architecture

```mermaid
flowchart LR
    P["Matched Config Presets\n(matched_without_dr / matched_with_dr)"] --> CV["config_validator.py\n(Field-by-Field Parity Gate)"]
    H["Historical Stock Params\n(results/strengthen/params)"] --> CV
    CV -->|"exit 2 (INVALID_EXPERIMENT)\non any confound"| STOP["Fail Closed\n(Refuse Launch)"]
    CV -->|"exit 0 (PASS)\nSHA-256 parity digest"| RB["run_benchmark.py\n(Reproducible Harness)"]
    RB -->|"Live GPU (Isaac Lab 3.0)\nor --dry-run Preflight"| ART["Run Artifacts\n(CSV, YAML, Trajectories)"]
    ART --> AD["analyze_divergence.py\n(L2/Linf, W1, KS, IQM, CI, d_z)"]
    AD --> IVF["External IVF (v0.1.0rc2)\ntrajectory_bundle/v1 + SEAL.json"]
    AD --> GR["generate_report.py\n(Provenance-Tagged Report)"]
    IVF --> GR
```

## Evidence Provenance & Scientific Scope

Every measurement in this repository is strictly tagged by provenance and never
blended across categories:

1. **Historical stock-config suite (`confounded-historical`)** — committed under
   `results/strengthen/` (n=10 seeds/backend, 2048 envs, 300 iterations, plus
   pure-step throughput/VRAM sweeps). **Config parity fails closed**
   (`config_validator.py` exits `2`, IVF verdict `INVALID_EXPERIMENT`): stock
   Isaac Lab 3.0 `Go2EventsCfg` enables startup `add_base_mass` and
   `physics_material` randomization only in the PhysX arm while omitting them in
   the Newton arm. Throughput and stock-buffer VRAM describe stock configs
   directly; historical reward numbers describe the two arms *as configured*.
2. **Open-loop dynamics equivalence (`results/pillar1/`)** — same asset,
   `num_envs=1`, all randomization and `base_contact` termination disabled,
   identical canonical-remapped action tape (300 steps, 6.0 s). Verified offline
   through external `ivf` (`trajectory_bundle/v1` export, 31/34 validity checks
   passed, 0 failed, 2 explicitly unverifiable, 13 sealed checksummed files).
3. **Matched configuration presets (`configs/presets/`)** — versioned
   `matched_without_dr` and `matched_with_dr` presets plus reference resolved
   config pairs verified with zero confounds (`publication_safe=True`, IVF
   verdict `PASS`).
4. **Offline/synthetic validation fixtures (`tests/`)** — deterministic unit and
   integration fixtures exercising fail-closed confound mutations, IVF
   sub-tolerance `PASS`, IVF timing-mismatch `INVALID_EXPERIMENT`, seal tamper
   detection, and exact statistical metrics.

## Headline measurements (historical stock configs, `confounded-historical`)

| Metric | PhysX (stock, with startup DR) | Newton (stock, no startup DR) | Ratio / Paired Effect |
|---|---|---|---|
| Pure-step throughput @2048 envs (env-steps/s) | 247,140 ± 14,538 | 477,471 ± 49,831 | **1.93x** |
| Pure-step throughput @4096 envs (env-steps/s) | 371,229 ± 18,567 | 732,796 ± 62,073 | **1.97x** |
| End-to-end training fps, IQM over 10 seeds | 147,155 [145,943, 148,544] | 241,070 [240,527, 242,441] | **1.64x** |
| Training wall-clock, mean of 10 runs (s) | 115.7 ± 1.8 | 79.3 ± 0.4 | **1.46x** |
| Per-process VRAM, training peak, stock buffer sizing (MiB) | 3247 | 617 | **5.3x** |
| Final reward @300 iters, IQM [95% CI] *(confounded arms)* | 30.36 [28.71, 31.09] | 19.48 [16.77, 22.36] | Δ=+10.15, d_z=2.01, Cliff's δ=+0.96 |

![scaling](results/strengthen/fig_scaling.png)

## Quickstart (CPU-only verification, no GPU required)

```bash
uv sync

# 1. Run full test suite and linter
uv run ruff check scripts/config_validator.py scripts/analyze_divergence.py scripts/run_benchmark.py scripts/generate_report.py tests/
uv run pytest -v

# 2. Verify fail-closed confound detection on historical stock configs (exits 2)
uv run python scripts/config_validator.py \
  --params-dir results/strengthen/params \
  --manifest results/strengthen/manifest10.csv

# 3. Verify matched presets pass config parity (exits 0)
uv run python scripts/config_validator.py \
  --params-dir configs/presets/matched_without_dr_params \
  --preset-name matched_without_dr
uv run python scripts/config_validator.py \
  --params-dir configs/presets/matched_with_dr_params \
  --preset-name matched_with_dr

# 4. Dry-run benchmark harness preflight (refuses historical_stock; passes matched_without_dr)
uv run python scripts/run_benchmark.py --preset matched_without_dr --seeds 0 1 2 --dry-run

# 5. Run numerical divergence + IVF sealed bundle validation + automated report
uv run python scripts/analyze_divergence.py --out-json results/strengthen/divergence_analysis.json
uv run python scripts/generate_report.py
```

## Live GPU Execution (Isaac Lab 3.0 + Newton workstation)

```bash
export ISAACLAB_PATH=/path/to/IsaacLab
export ISAACLAB_PYTHON=/path/to/isaaclab-venv/bin/python

# Executes matched_without_dr (PhysX disables startup physics_material/add_base_mass/base_com
# via Hydra overrides) only after pre-run parity passes, then re-validates post-run YAMLs.
uv run python scripts/run_benchmark.py \
  --preset matched_without_dr \
  --seeds 0 1 2 3 4 5 6 7 8 9 \
  --num-envs 2048 \
  --max-iterations 300 \
  --out-dir results/matched_without_dr \
  --hardware-label "consumer Blackwell-architecture NVIDIA GPU"
```

## Repo layout

- [`report.md`](report.md): full technical writeup, methodology, open-loop dynamics probe, gain-representation trace, and limitations
- [`configs/presets/`](configs/presets/): explicit `matched_without_dr` and `matched_with_dr` presets and reference resolved config pairs
- `scripts/config_validator.py`: fail-closed field-by-field parity & confound validator with IVF contract digests
- `scripts/run_benchmark.py`: reproducible benchmark harness with pre-run and post-run parity gating
- `scripts/analyze_divergence.py`: L2/L∞ trajectory divergence, 1-Wasserstein, two-sample KS, IQM + stratified bootstrap CIs, paired effect sizes (`d_z`, Cliff's δ), and IVF `trajectory_bundle/v1` sealed validation
- `scripts/generate_report.py`: automated provenance-tagged Markdown/JSON report generator
- `scripts/`: legacy probes, dynamics recorder/comparator, runtime contract checks, cross-eval analysis
- `results/`: committed raw artifacts (`pillar1/`, `strengthen/`, `cross_eval_*`)
- `tests/`: `pytest` verification suite covering config parity, IVF integration, divergence math, harness gating, and runtime contracts
- `.github/workflows/ci.yml`: automated CI running `ruff`, `pytest`, config-parity gates, IVF offline doctor, and report regression on Python 3.10–3.12

## Limitations

- **Scope**: single task (`Isaac-Velocity-Flat-Unitree-Go2-v0`), single robot, single GPU class, Isaac Lab 3.0 simulation only. No physical hardware claims are made.
- **Historical config mismatch**: the committed n=10 training suite (`results/strengthen/`) contains unmatched startup mass and material randomization in the PhysX arm; `config_validator.py` refuses to label it `publication_safe`.
- **Full uncontended n=10 matched rerun**: requires a quiet dedicated Isaac Lab 3.0 + Newton GPU workstation. See [`report.md`](report.md) for current live-GPU status and compute notes.
- **VRAM**: stock-config buffer footprints (`gpu_max_rigid_patch_count = 10·2¹⁵` on PhysX vs `njmax=65, nconmax=35` on Newton); tuned-buffer comparisons would narrow the memory gap.

## License

Apache-2.0
