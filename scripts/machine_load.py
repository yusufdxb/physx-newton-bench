"""Was the machine idle enough for a run's throughput to mean anything?

Sampled while a run executes. "Other CPU" is the busy time of all processes outside the
run's process group, from /proc, so the training's own load does not count against it
(the 1-minute load average cannot separate the two; it is recorded but not judged).

The limits were fixed before any run on an idle machine. Reasons: on 2026-12-21, with
1-minute loads of 25 to 56 on 24 cores, one PhysX training run took 2 to 3 times as long
as in July, and the engines slowed unequally. A 10% mean share leaves at least 9 of 10
cores free for the run and admits ordinary desktop background; the 95th percentile limit
rejects a long burst that a mean would hide; any other GPU compute process competes for
the device being timed.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

SAMPLE_S = 5.0
MAX_OTHER_CPU_MEAN = 0.10  # share of all CPUs, mean over the run
MAX_OTHER_CPU_P95 = 0.25  # share of all CPUs, 95th percentile of samples
MAX_OTHER_GPU_PROCESSES = 0  # in every sample
MIN_SAMPLES = 5
LIMITS = {
    "other_cpu_share_mean": MAX_OTHER_CPU_MEAN,
    "other_cpu_share_p95": MAX_OTHER_CPU_P95,
    "other_gpu_processes": MAX_OTHER_GPU_PROCESSES,
    "min_samples": MIN_SAMPLES,
}


def busy_ticks() -> int:
    """Non-idle CPU time of the whole machine, in clock ticks."""
    values = [int(v) for v in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:9]]
    user, nice, system, _idle, _iowait, irq, softirq, steal = values
    return user + nice + system + irq + softirq + steal


def group_ticks(pgid: int) -> int:
    """CPU time of the processes in one process group, including their reaped children."""
    total = 0
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
        except OSError:  # the process ended while we were reading
            continue
        if int(fields[2]) == pgid:
            total += sum(int(v) for v in fields[11:15])
    return total


def _smi(query: str) -> list[list[str]] | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", query, "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20,
        )  # fmt: skip
    except subprocess.TimeoutExpired:
        return None
    if out.returncode != 0:
        return None
    return [[v.strip() for v in line.split(",")] for line in out.stdout.splitlines() if line.strip()]


def gpu_sample(pgid: int) -> dict:
    """GPU utilization and clocks, and compute processes that are not part of the run."""
    device = _smi("--query-gpu=utilization.gpu,clocks.sm,clocks.mem,memory.used")
    apps = _smi("--query-compute-apps=pid,used_memory")
    if not device or apps is None:
        return {"other_gpu_processes": None}
    others = []
    for pid, memory in apps:
        try:
            if os.getpgid(int(pid)) == pgid:
                continue
        except (OSError, ValueError):
            pass  # not visible to us: it is not ours
        others.append(int(memory) if memory.isdigit() else 0)
    util, sm, mem, used = (float(v) for v in device[0])
    return {
        "gpu_util": util,
        "sm_clock_mhz": sm,
        "mem_clock_mhz": mem,
        "gpu_mem_mib": used,
        "other_gpu_processes": len(others),
        "other_gpu_mem_mib": sum(others),
    }


class Sampler:
    """Collects samples for one process group. Call sample() every SAMPLE_S seconds."""

    def __init__(self, pgid: int):
        self.pgid = pgid
        self.samples: list[dict] = []
        self._busy, self._own, self._time = busy_ticks(), group_ticks(pgid), os.times().elapsed

    def sample(self) -> None:
        busy, own, now = busy_ticks(), group_ticks(self.pgid), os.times().elapsed
        available = (now - self._time) * os.sysconf("SC_CLK_TCK") * os.cpu_count()
        if available <= 0:
            return
        other = max(0.0, (busy - self._busy) - max(0, own - self._own)) / available
        self._busy, self._own, self._time = busy, own, now
        self.samples.append(
            {"other_cpu_share": min(1.0, other), "load1": os.getloadavg()[0], **gpu_sample(self.pgid)}
        )


def summarize(samples: list[dict]) -> dict:
    """The small form stored with each run."""

    def spread(key: str) -> dict | None:
        values = [s[key] for s in samples if s.get(key) is not None]
        if not values:
            return None
        return {
            "min": round(float(np.min(values)), 4),
            "mean": round(float(np.mean(values)), 4),
            "p95": round(float(np.percentile(values, 95)), 4),
            "max": round(float(np.max(values)), 4),
        }

    keys = ("other_cpu_share", "load1", "gpu_util", "sm_clock_mhz", "mem_clock_mhz", "gpu_mem_mib",
            "other_gpu_processes", "other_gpu_mem_mib")  # fmt: skip
    return {
        "n_samples": len(samples),
        "n_gpu_unknown": sum(s.get("other_gpu_processes") is None for s in samples),
        "cpu_count": os.cpu_count(),
        **{key: spread(key) for key in keys},
    }


def violations(load: dict | None) -> list[str]:
    """Why a run does not count for throughput; empty if it does."""
    if not load:
        return ["no load record"]
    found = []
    if load["n_samples"] < MIN_SAMPLES:
        found.append(f"only {load['n_samples']} load samples (need {MIN_SAMPLES})")
    cpu = load.get("other_cpu_share")
    if cpu is None:
        found.append("CPU load unknown")
    else:
        if cpu["mean"] > MAX_OTHER_CPU_MEAN:
            found.append(f"other processes used {cpu['mean']:.0%} of CPU on average")
        if cpu["p95"] > MAX_OTHER_CPU_P95:
            found.append(f"other processes used {cpu['p95']:.0%} of CPU at the 95th percentile")
    gpu = load.get("other_gpu_processes")
    if load.get("n_gpu_unknown") or gpu is None:
        found.append("GPU state unknown")
    elif gpu["max"] > MAX_OTHER_GPU_PROCESSES:
        found.append(f"{int(gpu['max'])} other GPU compute process(es)")
    return found
