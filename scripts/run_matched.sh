#!/usr/bin/env bash
# Matched training sweep, then perturbed open-loop rollouts (see docs/HARNESS.md).
# Usage: run_matched.sh [OUT_DIR] [--yield-command CMD]
# The same command continues a stopped sweep. Exit 4: yielded or signalled, run it again
# later. Exit 5: stopped, but the GPU could not be confirmed released.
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
  started=1
  if [ ! -f "$OUT/training/run_record.json" ]; then
    # killed before the first record was complete: only its temporary file may be there
    other="$(ls -A "$OUT/training" 2>/dev/null | grep -vx 'run_record\.json\.tmp' || true)"
    if [ -n "$other" ] || [ -e "$OUT/dynamics" ] || [ -e "$OUT/divergence.json" ]; then started=""; fi
  fi
  if [ -n "$extra" ] || [ -z "$started" ]; then
    echo "$OUT is not empty and is not a stopped run" >&2
    exit 3
  fi
fi

# The harness is run directly and in the background so that a signal to this script is
# passed on to it, and the script waits for it to stop the simulator and exit.
child=""
signalled=""
forward() {
  signalled=1
  if [ -n "$child" ]; then kill -TERM "$child" 2>/dev/null || true; fi
}
trap forward INT TERM HUP QUIT

if [ -z "${PNB_PYTHON:-}" ]; then
  (cd "$BENCH" && uv sync --quiet)
  PNB_PYTHON="$BENCH/.venv/bin/python"
fi

arm() {
  if [ -n "$signalled" ]; then exit 4; fi
  "$PNB_PYTHON" "$@" &
  child=$!
  if [ -n "$signalled" ]; then forward; fi
  local status=0
  while true; do
    status=0
    wait "$child" || status=$?
    kill -0 "$child" 2>/dev/null || break
  done
  # after a trapped signal, the first status is the signal's; ask again for the child's
  if [ -n "$signalled" ]; then
    status=0
    wait "$child" || status=$?
  fi
  child=""
  if [ "$status" -ne 0 ]; then exit "$status"; fi
  if [ -n "$signalled" ]; then exit 4; fi
}

cd "$BENCH"
# Arm 1: matched training sweep. Refuses before training if the configs are not matched.
arm scripts/run_benchmark.py --out-dir "$OUT/training" "$@"

# Arm 2: open-loop rollouts with a same-engine perturbation baseline.
arm scripts/run_rollouts.py --out-dir "$OUT/dynamics" --result "$OUT/divergence.json" "$@"
