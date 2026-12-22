"""Run one simulator command in its own process group: time it out, yield, sample load.

Also the identity of a sweep, which decides whether a stopped one may be continued.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import machine_load
from config_validator import BENCH_DIR

YIELD_POLL_S = 15.0
YIELD_CMD_TIMEOUT_S = 30.0
STOP_GRACE_S = 20.0
GPU_RELEASE_S = 15.0  # how long nvidia-smi may lag behind a process exit
EXIT_YIELDED = 4  # stopped on request, GPU released, run again to resume
EXIT_GPU_HELD = 5  # stopped, but the GPU could not be confirmed released
VERSION_PROBE = (
    "import importlib.metadata as m, json; print(json.dumps({p: m.version(p) for p in "
    "('isaaclab','isaaclab_physx','isaaclab_newton','newton','warp-lang','mujoco-warp','rsl-rl-lib','torch')}))"
)


class ResumeRefused(Exception):
    """The output directory does not hold a stopped run of exactly this sweep."""


class Stopped(Exception):
    """A signal asked the harness to stop."""


class GpuStillHeld(Exception):
    """A run was stopped but its processes, or its GPU memory, could not be confirmed gone."""


class YieldCommandFailed(Exception):
    pass


_stop_signal: list[int] = []
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT)


def handle_stop_signals() -> None:
    """Record stop signals; the harness acts on them at its next check.

    Nothing is raised from inside the handler, so no signal can interrupt a launch or a
    cleanup half way. A signal already ignored (nohup) stays ignored.
    """
    _stop_signal.clear()

    def handler(signum, frame):
        _stop_signal.append(signum)

    for sig in STOP_SIGNALS:
        if sig == signal.SIGINT or signal.getsignal(sig) != signal.SIG_IGN:
            signal.signal(sig, handler)


def check_stop() -> None:
    if _stop_signal:
        raise Stopped(f"stopped by {signal.Signals(_stop_signal[0]).name}")


def say(message: str) -> None:
    with contextlib.suppress(OSError):  # terminal gone (SIGHUP); the exit code still tells
        print(message, file=sys.stderr, flush=True)


def yield_requested(command: str | None) -> bool:
    """True on exit 0, False on exit 1. Anything else raises: it must not mean "never"."""
    if not command:
        return False
    try:
        code = subprocess.run(
            command, shell=True, timeout=YIELD_CMD_TIMEOUT_S, start_new_session=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        ).returncode  # fmt: skip
    except subprocess.TimeoutExpired:
        return True
    if code not in (0, 1):
        raise YieldCommandFailed(f"--yield-command exited {code}, expected 0 (yield) or 1: {command}")
    return code == 0


def _kill(pids: set[int], sig: int) -> None:
    for pid in pids:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, sig)


def _gpu_blockers(seen: set[int], tag: str) -> list[str]:
    pids = machine_load.gpu_compute_pids()
    if pids is None:
        return ["nvidia-smi cannot be queried"]
    ours = seen | machine_load.run_pids(-1, tag)
    held = [f"GPU process {pid} is from this run" for pid in pids if pid in ours]
    # a pid we cannot see at all might be ours under another number
    unknown = [pid for pid in pids if pid not in ours and not Path(f"/proc/{pid}").exists()]
    return held + [f"GPU process {pid} cannot be identified" for pid in unknown]


def stop_run(process: subprocess.Popen, tag: str, seen: set[int]) -> list[str]:
    """SIGTERM then SIGKILL every process of the run, then check the GPU. Returns problems."""
    alive: set[int] = set()
    for sig in (signal.SIGTERM, signal.SIGKILL):
        deadline = time.monotonic() + STOP_GRACE_S
        signalled: set[int] = set()
        while True:
            process.poll()  # reap the leader
            alive = machine_load.run_pids(process.pid, tag)
            alive |= {p for p in seen if Path(f"/proc/{p}").exists() and _running(p)}
            seen |= alive
            if not alive or time.monotonic() > deadline:
                break
            _kill(alive - signalled, sig)
            signalled |= alive
            time.sleep(0.1)
        if not alive:
            break
    problems = [f"process {pid} survived SIGKILL" for pid in sorted(alive)]
    deadline = time.monotonic() + GPU_RELEASE_S
    while (blockers := _gpu_blockers(seen, tag)) and time.monotonic() < deadline:
        time.sleep(0.5)
    return problems + blockers


def _running(pid: int) -> bool:
    fields = machine_load._stat_fields(pid)
    return bool(fields) and fields[0] not in ("Z", "X")


def _die_with_parent() -> None:
    """If the harness is SIGKILLed, the kernel kills the simulator process too (Linux)."""
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG


def run_group(
    command: list[str],
    *,
    log: Path,
    cwd: Path | None = None,
    env: dict | None = None,
    timeout: float,
    yield_command: str | None = None,
) -> tuple[int, str, dict]:
    """(exit code, "exited" | "timeout" | "yield" | "signal", load summary)."""
    check_stop()
    tag = uuid.uuid4().hex
    env = {**(os.environ if env is None else env), machine_load.RUN_TAG: tag}
    with log.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(
            command, cwd=cwd, env=env, stdout=handle, stderr=subprocess.STDOUT,
            start_new_session=True, preexec_fn=_die_with_parent,
        )  # fmt: skip
        reason, seen, samples = "exited", {process.pid}, []
        try:
            sampler = machine_load.Sampler(process.pid, tag)
            samples = sampler.samples
            started = time.monotonic()
            next_sample, next_yield = started + machine_load.SAMPLE_S, started + YIELD_POLL_S
            while process.poll() is None:
                now = time.monotonic()
                if _stop_signal:
                    reason = "signal"
                    break
                if now - started > timeout:
                    reason = "timeout"
                    break
                if now >= next_yield:
                    next_yield = now + YIELD_POLL_S
                    if yield_requested(yield_command):
                        reason = "yield"
                        break
                if now >= next_sample:
                    next_sample = now + machine_load.SAMPLE_S
                    seen |= machine_load.run_pids(process.pid, tag)
                    sampler.sample()
                time.sleep(0.1)
        finally:
            if problems := stop_run(process, tag, seen):
                say("!!! THE GPU MAY STILL BE HELD BY THIS RUN !!!\n  " + "\n  ".join(problems))
                raise GpuStillHeld("; ".join(problems))
        code = process.wait()
    return (code if reason == "exited" else -1), reason, machine_load.summarize(samples)


def git_output(repo: Path, *args: str) -> str:
    out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else "unknown"


def file_digest(*paths: Path) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def fingerprint(python: str, isaaclab: Path, preset_path: Path, **extra: object) -> dict:
    """Everything that must be unchanged for a stopped sweep to be continued."""
    code = sorted(p for d in ("scripts", "configs") for p in (BENCH_DIR / d).rglob("*") if p.is_file())
    code = [p for p in code if "__pycache__" not in p.parts]
    versions = subprocess.run([python, "-c", VERSION_PROBE], capture_output=True, text=True, timeout=120)
    diff = git_output(isaaclab, "diff", "HEAD", "--", "source", "scripts")
    return {
        "bench_commit": git_output(BENCH_DIR, "rev-parse", "HEAD"),
        "code_sha256": file_digest(*code),
        "preset_sha256": file_digest(preset_path),
        "isaaclab_commit": git_output(isaaclab, "rev-parse", "HEAD"),
        "isaaclab_diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
        "versions": json.loads(versions.stdout) if versions.returncode == 0 else "unavailable",
        **extra,
    }


def open_record(out: Path, identity: dict, **new: object) -> tuple[dict, bool]:
    """Start a run record in an empty directory, or accept the matching one. (record, resumed)."""
    path = out / "run_record.json"
    if out.exists() and any(out.iterdir()):
        if not path.is_file():
            raise ResumeRefused(f"{out} is not empty and is not a stopped run")
        record = json.loads(path.read_text(encoding="utf-8"))
        changed = sorted(k for k, v in identity.items() if record.get(k) != v)
        if changed:
            raise ResumeRefused(f"{out} was started differently, cannot resume: {', '.join(changed)} changed")
        return record, True
    out.mkdir(parents=True, exist_ok=True)
    record = {**identity, **new}
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record, False


class AttemptLog:
    """attempts.jsonl: one line before every launch and one after it. Only ever appended.

    It is the authority on what was run. A manifest or result file that disagrees with
    it was changed by something other than the harness, and nothing is resumed.
    """

    def __init__(self, directory: Path):
        self.path = directory / "attempts.jsonl"

    def events(self) -> list[dict]:
        if not self.path.is_file():
            return []
        try:
            return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]
        except json.JSONDecodeError as error:
            raise ResumeRefused(f"{self.path} is damaged: {error}") from error

    def attempts(self) -> list[dict]:
        """One record per launch, in order, with the outcome merged in."""
        out: dict[int, dict] = {}
        for event in self.events():
            out.setdefault(event["attempt"], {"outcome": "no end recorded"}).update(event)
        return [out[number] for number in sorted(out)]

    def _append(self, event: dict) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def start(self, run: str, **fields: object) -> int:
        number = len(self.attempts()) + 1
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self._append({"attempt": number, "run": run, "started_utc": stamp, **fields})
        return number

    def end(self, number: int, outcome: str, **fields: object) -> None:
        self._append({"attempt": number, "outcome": outcome, **fields})

    def finished(self) -> dict[str, dict]:
        """The finished attempt of each run; a run can finish only once."""
        out: dict[str, dict] = {}
        for attempt in self.attempts():
            if attempt["outcome"] == "finished":
                if attempt["run"] in out:
                    raise ResumeRefused(f"{self.path}: {attempt['run']} finished twice")
                out[attempt["run"]] = attempt
        return out
