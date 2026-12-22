"""Run one simulator command in its own process group: time it out, yield, sample load.

Also the identity of a sweep, which decides whether a stopped one may be continued.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import machine_load
from config_validator import BENCH_DIR

YIELD_POLL_S = 15.0
YIELD_CMD_TIMEOUT_S = 30.0
STOP_GRACE_S = 20.0
EXIT_YIELDED = 4
VERSION_PROBE = (
    "import importlib.metadata as m, json; print(json.dumps({p: m.version(p) for p in "
    "('isaaclab','isaaclab_physx','isaaclab_newton','newton','warp-lang','mujoco-warp','rsl-rl-lib','torch')}))"
)


class ResumeRefused(Exception):
    """The output directory does not hold a stopped run of exactly this sweep."""


def yield_requested(command: str | None) -> bool:
    """True when the command exits 0. A command that hangs counts as a request to yield."""
    if not command:
        return False
    try:
        code = subprocess.run(
            command, shell=True, timeout=YIELD_CMD_TIMEOUT_S, start_new_session=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        ).returncode  # fmt: skip
    except subprocess.TimeoutExpired:
        return True
    if code in (126, 127):  # it would never ask us to yield, so do not start
        raise RuntimeError(f"--yield-command cannot be executed (exit {code}): {command}")
    return code == 0


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


def stop_group(process: subprocess.Popen) -> None:
    """SIGTERM the whole process group, then SIGKILL whatever is left after the grace time."""
    for sig, wait in ((signal.SIGTERM, STOP_GRACE_S), (signal.SIGKILL, STOP_GRACE_S)):
        process.poll()  # reap the leader, or it keeps the group alive
        if not _group_alive(process.pid):
            return
        os.killpg(process.pid, sig)
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            process.poll()
            if not _group_alive(process.pid):
                return
            time.sleep(0.1)


def run_group(
    command: list[str],
    *,
    log: Path,
    cwd: Path | None = None,
    env: dict | None = None,
    timeout: float,
    yield_command: str | None = None,
) -> tuple[int, str, dict]:
    """(exit code, "exited" | "timeout" | "yield", load summary)."""
    with log.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(
            command, cwd=cwd, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True
        )
        reason = "exited"
        try:  # from here on, also on Ctrl-C or SIGTERM: never leave a simulator behind
            sampler = machine_load.Sampler(process.pid)
            started = time.monotonic()
            next_sample, next_yield = started + machine_load.SAMPLE_S, started + YIELD_POLL_S
            while process.poll() is None:
                now = time.monotonic()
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
                    sampler.sample()
                time.sleep(0.1)
        finally:
            # a second signal must not interrupt the cleanup itself
            restore = {s: signal.signal(s, signal.SIG_IGN) for s in (signal.SIGINT, signal.SIGTERM)}
            try:
                stop_group(process)
            finally:
                for sig, handler in restore.items():
                    signal.signal(sig, handler)
        code = process.wait()
    return (code if reason == "exited" else -1), reason, machine_load.summarize(sampler.samples)


def interrupt_on_sigterm() -> None:
    def handler(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, handler)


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
