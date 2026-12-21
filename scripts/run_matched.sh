#!/usr/bin/env bash
# Matched training sweep, then perturbed open-loop rollouts (see README). Needs an idle GPU.
set -euo pipefail
: "${ISAACLAB_PATH:?set ISAACLAB_PATH to your Isaac Lab checkout}"
: "${ISAACLAB_PYTHON:?set ISAACLAB_PYTHON to the Isaac Lab venv python}"
BENCH="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$BENCH/results/matched_run}"
export OMNI_KIT_ACCEPT_EULA=YES

# Nothing left over from an earlier attempt may be read as a result of this one.
if [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
  echo "$OUT is not empty" >&2
  exit 3
fi

# Arm 1: matched training sweep. Refuses before training if the configs are not matched.
(cd "$BENCH" && uv run python scripts/run_benchmark.py --out-dir "$OUT/training")

# Arm 2: open-loop rollouts with a same-engine perturbation baseline.
DYN="$OUT/dynamics"
mkdir -p "$DYN"
cp "$BENCH/results/pillar1/tape.npz" "$DYN/"
for backend in physx newton; do
  for k in 0 1 2 3 4 5 6 7 8; do
    rad=1e-4; [ "$k" = 0 ] && rad=0
    timeout 900 "$ISAACLAB_PYTHON" "$BENCH/scripts/record_dynamics.py" \
      --task Isaac-Velocity-Flat-Unitree-Go2-v0 --headless \
      --tag "${backend}_p$k" --outdir "$DYN" --tape "$DYN/tape.npz" --horizon 300 \
      --perturb-rad "$rad" --perturb-seed "$k" \
      presets="$backend" > "$DYN/${backend}_p$k.log" 2>&1
    test -f "$DYN/traj_${backend}_p$k.npz"
    (cd "$BENCH" && uv run python scripts/config_validator.py \
      --rollout-env "$DYN/env_${backend}_p$k.yaml" --backend "$backend")
  done
done
(cd "$BENCH" && uv run python scripts/divergence.py \
  --a "$DYN/traj_physx_p0.npz" --b "$DYN/traj_newton_p0.npz" \
  --perturbed-a "$DYN"/traj_physx_p[1-8].npz --perturbed-b "$DYN"/traj_newton_p[1-8].npz \
  --out-json "$OUT/divergence.json")
