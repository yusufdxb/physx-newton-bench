# PhysX and Newton

Does the physics engine change what a robot learns? The same simulated Unitree Go2 learns to walk on two engines, PhysX and Newton, under matched settings.

<a href="docs/RESULTS.md"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/curves-dark.svg"><img src="docs/figures/curves-light.svg" alt="Training reward over 300 iterations, ten runs per engine. The curves overlap until about iteration 100, then PhysX pulls ahead."></picture></a>
<sub>Every training run of the matched sweep. Thick lines: the interquartile mean of ten runs.</sub>

| Mean reward of ten runs | PhysX | Newton | Difference (95% interval) |
|---|---|---|---|
| In training, iteration 300 | **26.2** | 17.6 | 8.5 (3.8 to 11.2) |
| Final policy on its own engine, no exploration noise | **33.7** | 22.1 | 12.1 (6.5 to 14.5) |

Interquartile means, simulation only, one flat-ground task on one GPU. Rewards were still rising at iteration 300, so this compares learning up to that point ([what it does not show](docs/RESULTS.md#what-this-does-not-show)). The second row is exploratory.

## What I built

- **A gate for fair comparisons.** It compares every resolved setting and refuses to train unless all shared ones are equal. It rejects my own first runs from July, where only PhysX had randomized friction and mass.
- **A sweep that can be stopped and resumed,** with the leading engine alternating.
- **An analysis fixed before the runs:** last iteration, interquartile mean, bootstrap interval, all attempts listed.
- **A cross-check.** Every policy also runs on the other engine. The gap appears on both.
- **An open-loop probe** that plays one recorded action sequence on both engines and measures how far the motions part.

## How it works

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/flow-dark.svg"><img src="docs/figures/flow-light.svg" alt="One walking task passes a gate that refuses unequal settings. PhysX and Newton train ten seeds each, followed by an analysis fixed in advance."></picture>

Almost all of the difference comes from one reward term, following the commanded walking speed. The solvers' own settings stay at their defaults and still differ.

## Run it

Recompute the published numbers and try the gate, without a GPU or Isaac Lab:

```bash
git clone https://github.com/yusufdxb/physx-newton-bench.git
cd physx-newton-bench
uv sync
uv run pytest
uv run python scripts/config_validator.py --params-dir configs/resolved
```

The full test run takes several minutes. Rerunning the sweep needs Isaac Lab 3.0 and an NVIDIA GPU ([steps](docs/HARNESS.md#reproduce)).

## Evidence

[Results by reward term and engine](docs/RESULTS.md) · [Method, gate and machine load](docs/HARNESS.md) · [Speed and memory, July runs](docs/RESULTS.md#july-2026-runs-stock-configs-not-matched) · [July report](report.md)

Apache-2.0 license.
