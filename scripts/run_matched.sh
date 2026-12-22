#!/usr/bin/env bash
# Matched training sweep, then perturbed open-loop rollouts (see README).
# Usage: run_matched.sh [OUT_DIR] [--yield-command CMD]
# The same command continues a stopped sweep. Exit 4: yielded, run it again later.
set -euo pipefail
: "${ISAACLAB_PATH:?set ISAACLAB_PATH to your Isaac Lab checkout}"
: "${ISAACLAB_PYTHON:?set ISAACLAB_PYTHON to the Isaac Lab venv python}"
BENCH="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$BENCH/results/matched_run"
if [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; then
  OUT="$(realpath -m "$1")"
  shift
fi
export OMNI_KIT_ACCEPT_EULA=YES

# A non-empty directory is accepted only if it is a stopped run of this script. Whether it
# may be continued (same commit, Isaac Lab, preset) is checked by the two harnesses.
if [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
  extra="$(ls -A "$OUT" | grep -vxE 'training|dynamics|divergence\.json' || true)"
  if [ -n "$extra" ] || [ ! -f "$OUT/training/run_record.json" ]; then
    echo "$OUT is not empty and is not a stopped run" >&2
    exit 3
  fi
fi

# Arm 1: matched training sweep. Refuses before training if the configs are not matched.
(cd "$BENCH" && uv run python scripts/run_benchmark.py --out-dir "$OUT/training" "$@")

# Arm 2: open-loop rollouts with a same-engine perturbation baseline.
(cd "$BENCH" && uv run python scripts/run_rollouts.py \
  --out-dir "$OUT/dynamics" --result "$OUT/divergence.json" "$@")
