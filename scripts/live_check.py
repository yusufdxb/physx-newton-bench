#!/usr/bin/env python3
"""Check stop, resume and GPU release with the real simulator, before the real sweep.

    ISAACLAB_PATH=... ISAACLAB_PYTHON=... uv run python scripts/live_check.py

Needs an otherwise idle GPU. Short runs (seed 0, 256 envs, 100 iterations) in their own
directory under results/live_check/ and their own Isaac Lab log directory. The real sweep
cannot pick them up: it has another output directory, seeds and iteration count, and a
resume refuses any of those differences. Results of this check are not results.

Steps and expected harness exit codes:
  1 low disk (minimum raised)       4, nothing launched
  2 --yield-command during a run    4, GPU released
  3 SIGINT to run_matched.sh        4, GPU released
  4 the same command, to the end    0, attempt log and summary list all attempts
  5 once more                       0, nothing launched
Exit 0 if every check passed, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import machine_load
from config_validator import BENCH_DIR
from harness import AttemptLog

WAIT_FOR_GPU_S = 900.0
RELEASE_S = 20.0
SMALL = [
    "--seeds", "0", "--num-envs", "256", "--max-iterations", "100", "--experiment-prefix", "livecheck",
]  # fmt: skip


class Check:
    def __init__(self, out: Path):
        self.out, self.training, self.failures = out, out / "training", []
        self.baseline = set(machine_load.gpu_compute_pids() or [])

    def expect(self, what: str, ok: bool, detail: object = "") -> None:
        print(f"[LIVE] {'ok  ' if ok else 'FAIL'} {what}" + ("" if ok else f": {detail}"), flush=True)
        if not ok:
            self.failures.append(what)

    def command(self, *extra: str) -> list[str]:
        script = str(BENCH_DIR / "scripts" / "run_benchmark.py")
        return [sys.executable, script, "--out-dir", str(self.training), *SMALL, *extra]

    def new_gpu_pids(self) -> set[int]:
        return set(machine_load.gpu_compute_pids() or []) - self.baseline

    def attempts(self) -> list[dict]:
        return AttemptLog(self.training).attempts()

    def wait_for_gpu(self, process: subprocess.Popen, attempts_before: int) -> set[int]:
        """Until a new attempt is logged and its process computes on the GPU."""
        deadline = time.monotonic() + WAIT_FOR_GPU_S
        while time.monotonic() < deadline and process.poll() is None:
            if len(self.attempts()) > attempts_before and (pids := self.new_gpu_pids()):
                return pids
            time.sleep(1)
        return set()

    def released(self, pids: set[int]) -> bool:
        deadline = time.monotonic() + RELEASE_S
        while (held := pids & self.new_gpu_pids()) and time.monotonic() < deadline:
            time.sleep(0.5)
        return not held

    def stopped_run(self, name: str, command: list[str], stop, outcome: str, **popen) -> None:
        before = len(self.attempts())
        process = subprocess.Popen(command, **popen)
        pids = self.wait_for_gpu(process, before)
        self.expect(f"{name}: a run reached the GPU", bool(pids), f"harness exit {process.poll()}")
        stop(process)
        try:
            code = process.wait(timeout=180)
        except subprocess.TimeoutExpired:
            process.kill()
            code = None
        self.expect(f"{name}: exit 4", code == 4, code)
        self.expect(f"{name}: GPU released", self.released(pids), pids)
        last = self.attempts()[-1]["outcome"] if self.attempts() else None
        self.expect(f"{name}: attempt logged as {outcome!r}", last == outcome, last)


def run(out: Path) -> int:
    out.mkdir(parents=True)
    check = Check(out)

    code = subprocess.run(check.command("--min-free-gib", "1000000")).returncode
    check.expect("1 low disk: exit 4", code == 4, code)
    check.expect("1 low disk: nothing launched", not check.attempts(), check.attempts())

    flag = out.with_name(out.name + ".yield")
    check.stopped_run(
        "2 yield", check.command("--yield-command", f"test -f '{flag}'"), lambda _: flag.touch(),
        "stopped: yield",
    )  # fmt: skip

    # through the real script, so that its signal forwarding is what is tested. The wrapper
    # sits beside out, because the script accepts only its own files inside it.
    wrapper = out.with_name(out.name + ".wrapper")
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@" {" ".join(SMALL)}\n', encoding="utf-8")
    wrapper.chmod(0o755)
    flag.unlink(missing_ok=True)
    script = ["bash", str(BENCH_DIR / "scripts" / "run_matched.sh"), str(out)]
    check.stopped_run(
        "3 SIGINT", script, lambda p: p.send_signal(signal.SIGINT), "stopped: signal",
        env={**os.environ, "PNB_PYTHON": str(wrapper)},
        # bash cannot trap a signal that was ignored when it started (background shells)
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),
    )  # fmt: skip
    wrapper.unlink()

    code = subprocess.run(check.command()).returncode
    check.expect("4 resume: exit 0", code == 0, code)
    attempts = check.attempts()
    finished = sorted(a["run"] for a in attempts if a["outcome"] == "finished")
    check.expect("4 both runs finished once", finished == ["newton_s0", "physx_s0"], finished)
    summary_path = check.training / "summary.json"
    listed = (
        json.loads(summary_path.read_text(encoding="utf-8"))["attempts"] if summary_path.is_file() else []
    )
    check.expect(
        "4 summary lists every attempt", len(listed) == len(attempts) == 4, (len(listed), len(attempts))
    )

    code = subprocess.run(check.command()).returncode
    check.expect("5 rerun: exit 0", code == 0, code)
    check.expect("5 rerun: nothing launched", len(check.attempts()) == len(attempts), len(check.attempts()))

    print(f"[LIVE] {'PASSED' if not check.failures else 'FAILED: ' + '; '.join(check.failures)}  ({out})")
    return 0 if not check.failures else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    stamp = time.strftime("%Y%m%dT%H%M%S")
    parser.add_argument("--out-dir", type=Path, default=BENCH_DIR / "results" / "live_check" / stamp)
    args = parser.parse_args(argv)
    if not os.environ.get("ISAACLAB_PATH") or not os.environ.get("ISAACLAB_PYTHON"):
        print("Set ISAACLAB_PATH and ISAACLAB_PYTHON.", file=sys.stderr)
        return 3
    if args.out_dir.exists():
        print(f"{args.out_dir} exists; the check needs a new directory.", file=sys.stderr)
        return 3
    if shutil.which("nvidia-smi") is None or machine_load.gpu_compute_pids() is None:
        print("nvidia-smi is needed to check GPU release.", file=sys.stderr)
        return 3
    if busy := machine_load.gpu_compute_pids():
        print(f"The GPU has compute processes {busy}; run this when it is free.", file=sys.stderr)
        return 3
    return run(args.out_dir.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
