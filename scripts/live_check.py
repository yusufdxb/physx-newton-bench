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

--yield-command CMD (exit 0 yield, 1 go on) is polled during every step. On a yield, or
SIGINT, SIGTERM or SIGHUP to this script, the current step is stopped. On every way out
the script checks that nothing of its own is left on the GPU.

Exit 0 every check passed, 1 a check failed, 3 cannot start, 4 yielded or signalled and
the GPU released, 5 the GPU could not be confirmed released.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import harness
import machine_load
from config_validator import BENCH_DIR
from harness import AttemptLog

WAIT_FOR_GPU_S = 900.0
STEP_TIMEOUT_S = 3600.0
STOP_WAIT_S = 90.0  # a harness needs up to two grace times and the GPU release wait
LIVE_TAG = "PNB_LIVE_TAG"  # inherited by every process this check starts
SMALL = [
    "--seeds", "0", "--num-envs", "256", "--max-iterations", "100", "--experiment-prefix", "livecheck",
]  # fmt: skip


class Yielded(Exception):
    """--yield-command asked for the GPU."""


def _stop_with_parent() -> None:
    """A SIGKILL of this script still tells its child to stop (Linux PR_SET_PDEATHSIG)."""
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)
    # bash cannot trap a signal that was ignored when it started (background shells)
    signal.signal(signal.SIGINT, signal.SIG_DFL)


class Check:
    def __init__(self, out: Path, yield_command: str | None):
        self.out, self.training, self.failures = out, out / "training", []
        self.yield_command, self.next_yield = yield_command, 0.0
        self.tag = uuid.uuid4().hex
        self.seen: dict[int, int] = {}
        self.current: subprocess.Popen | None = None

    def expect(self, what: str, ok: bool, detail: object = "") -> None:
        harness.say(f"[LIVE] {'ok  ' if ok else 'FAIL'} {what}" + ("" if ok else f": {detail}"))
        if not ok:
            self.failures.append(what)

    def command(self, *extra: str) -> list[str]:
        script = str(BENCH_DIR / "scripts" / "run_benchmark.py")
        return [sys.executable, script, "--out-dir", str(self.training), *SMALL, *extra]

    def mine(self) -> set[int]:
        return machine_load.run_pids(-1, self.tag, tag_name=LIVE_TAG) - {os.getpid()}

    def attempts(self) -> list[dict]:
        return AttemptLog(self.training).attempts()

    def tick(self, seconds: float = 0.5) -> None:
        """One step of every wait: stop on request, and remember which processes are ours."""
        harness.check_stop()
        if self.yield_command and time.monotonic() >= self.next_yield:
            self.next_yield = time.monotonic() + harness.YIELD_POLL_S
            if harness.yield_requested(self.yield_command):
                raise Yielded("--yield-command exited 0")
        self.seen.update(harness.identify(self.mine()))
        time.sleep(seconds)

    def launch(self, command: list[str], env: dict | None = None) -> subprocess.Popen:
        self.next_yield = 0.0
        self.tick(0)  # do not start anything that should already yield
        env = {**(env or os.environ), LIVE_TAG: self.tag}
        self.current = subprocess.Popen(
            command, env=env, start_new_session=True, preexec_fn=_stop_with_parent
        )
        return self.current

    def finish(self, process: subprocess.Popen, timeout: float = STEP_TIMEOUT_S) -> int | None:
        deadline = time.monotonic() + timeout
        while process.poll() is None and time.monotonic() < deadline:
            self.tick()
        return process.poll()

    def call(self, command: list[str]) -> int | None:
        return self.finish(self.launch(command))

    def wait_for_gpu(self, process: subprocess.Popen, attempts_before: int) -> set[int]:
        """Until a new attempt is logged and one of our processes computes on the GPU."""
        deadline = time.monotonic() + WAIT_FOR_GPU_S
        while time.monotonic() < deadline and process.poll() is None:
            self.tick(1)
            logged = len(self.attempts()) > attempts_before
            if logged and (pids := set(machine_load.gpu_compute_pids() or []) & set(self.seen)):
                return pids
        return set()

    def released(self) -> bool:
        deadline = time.monotonic() + harness.GPU_RELEASE_S
        while (held := harness._gpu_blockers(self.seen, self.tag)) and time.monotonic() < deadline:
            self.tick()
        return not held

    def stopped_run(self, name: str, command: list[str], stop, outcome: str, env: dict | None = None) -> None:
        before = len(self.attempts())
        process = self.launch(command, env)
        pids = self.wait_for_gpu(process, before)
        self.expect(f"{name}: a run reached the GPU", bool(pids), f"harness exit {process.poll()}")
        if process.poll() is None:
            stop(process)
        code = self.finish(process, timeout=180)
        self.expect(f"{name}: exit 4", code == 4, code)
        self.expect(f"{name}: GPU released", self.released(), harness._gpu_blockers(self.seen, self.tag))
        last = self.attempts()[-1]["outcome"] if self.attempts() else None
        self.expect(f"{name}: attempt logged as {outcome!r}", last == outcome, last)

    def clean_up(self) -> list[str]:
        """Stop whatever is still running and report what is left on the GPU."""
        process = self.current
        if process is not None and process.poll() is None:
            process.send_signal(signal.SIGTERM)  # the harness stops its simulator itself
            deadline = time.monotonic() + STOP_WAIT_S
            while process.poll() is None and time.monotonic() < deadline:
                self.seen.update(harness.identify(self.mine()))
                time.sleep(0.2)
        for sig in (signal.SIGTERM, signal.SIGKILL):
            left = harness.identify(self.mine())
            if process is not None:
                process.poll()
            if not left:
                break
            self.seen.update(left)
            harness._kill(left, sig)
            deadline = time.monotonic() + harness.STOP_GRACE_S
            while time.monotonic() < deadline and self.mine():
                if process is not None:
                    process.poll()
                time.sleep(0.2)
        problems = [f"process {pid} survived SIGKILL" for pid in sorted(self.mine())]
        deadline = time.monotonic() + harness.GPU_RELEASE_S
        while (held := harness._gpu_blockers(self.seen, self.tag)) and time.monotonic() < deadline:
            time.sleep(0.5)
        return problems + held


def steps(check: Check) -> None:
    out = check.out
    code = check.call(check.command("--min-free-gib", "1000000"))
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
    check.stopped_run(
        "3 SIGINT", ["bash", str(BENCH_DIR / "scripts" / "run_matched.sh"), str(out)],
        lambda p: p.send_signal(signal.SIGINT), "stopped: signal",
        env={**os.environ, "PNB_PYTHON": str(wrapper)},
    )  # fmt: skip
    wrapper.unlink()

    code = check.call(check.command())
    check.expect("4 resume: exit 0", code == 0, code)
    attempts = check.attempts()
    finished = sorted(a["run"] for a in attempts if a["outcome"] == "finished")
    check.expect("4 both runs finished once", finished == ["newton_s0", "physx_s0"], finished)
    summary = check.training / "summary.json"
    listed = json.loads(summary.read_text(encoding="utf-8"))["attempts"] if summary.is_file() else []
    counts = (len(listed), len(attempts))
    check.expect("4 summary lists every attempt", counts == (4, 4), counts)

    code = check.call(check.command())
    check.expect("5 rerun: exit 0", code == 0, code)
    check.expect("5 rerun: nothing launched", len(check.attempts()) == len(attempts), len(check.attempts()))


def run(out: Path, yield_command: str | None) -> int:
    out.mkdir(parents=True)
    check = Check(out, yield_command)
    status = None
    try:
        steps(check)
    except (harness.Stopped, Yielded) as error:
        harness.say(f"[LIVE] stopping: {error}")
        status = harness.EXIT_YIELDED
    except harness.YieldCommandFailed as error:
        harness.say(f"[LIVE] stopping: {error}")
        status = 3
    finally:  # every way out, including a bug above
        problems = check.clean_up()
        if problems:
            harness.say("!!! THE GPU MAY STILL BE HELD BY THE LIVE CHECK !!!\n  " + "\n  ".join(problems))
    if problems:
        return harness.EXIT_GPU_HELD
    harness.say("[LIVE] nothing of this check is left on the GPU")
    if status is not None:
        return status
    verdict = "PASSED" if not check.failures else "FAILED: " + "; ".join(check.failures)
    harness.say(f"[LIVE] {verdict}  ({out})")
    return 0 if not check.failures else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    stamp = time.strftime("%Y%m%dT%H%M%S")
    parser.add_argument("--out-dir", type=Path, default=BENCH_DIR / "results" / "live_check" / stamp)
    parser.add_argument(
        "--yield-command", help="polled during every step; exit 0 means stop and free the GPU"
    )
    args = parser.parse_args(argv)
    if not os.environ.get("ISAACLAB_PATH") or not os.environ.get("ISAACLAB_PYTHON"):
        harness.say("Set ISAACLAB_PATH and ISAACLAB_PYTHON.")
        return 3
    if args.out_dir.exists():
        harness.say(f"{args.out_dir} exists; the check needs a new directory.")
        return 3
    if shutil.which("nvidia-smi") is None or machine_load.gpu_compute_pids() is None:
        harness.say("nvidia-smi is needed to check GPU release.")
        return 3
    if busy := machine_load.gpu_compute_pids():
        harness.say(f"The GPU has compute processes {busy}; run this when it is free.")
        return 3
    harness.handle_stop_signals()
    return run(args.out_dir.resolve(), args.yield_command)


if __name__ == "__main__":
    raise SystemExit(main())
