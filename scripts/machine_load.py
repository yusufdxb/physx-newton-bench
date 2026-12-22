"""Was the machine idle enough for a run's throughput to mean anything?

Sampled while a run executes. "Other CPU" is the busy time of all processes outside the
run's process group, from /proc, so the training's own load does not count against it
(the 1-minute load average cannot separate the two; it is recorded but not judged).

The limits were fixed before any idle run (and after two stopped sweeps on a loaded
machine). Reasons: on 2026-12-21, with 1-minute loads of 25 to 56 on 24 logical CPUs
(12 cores, 24 threads), one PhysX training run took 2 to 3 times as long as in July, and
the engines slowed unequally. A 10% mean share leaves at least 9 of 10 logical CPUs free
for the run and admits ordinary desktop background; the 95th percentile limit rejects a
burst that a mean would hide (nearest rank from above, so one sample in 16 counts); any
other GPU compute process competes for the device being timed.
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


RUN_TAG = "PNB_RUN_TAG"  # environment variable that every process of one run inherits


def _stat_fields(pid: int) -> list[str] | None:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except OSError:  # the process ended while we were reading
        return None


def start_time(pid: int) -> int | None:
    """Kernel start time of a process; with the pid it identifies one process."""
    fields = _stat_fields(pid)
    return int(fields[19]) if fields else None


def run_pids(
    pgid: int, tag: str | None = None, leader_start: int | None = None, *, tag_name: str = RUN_TAG
) -> set[int]:
    """Live processes of one run: its process group, its tag, and their descendants.

    The tag and the parent links find children that started a session of their own.
    """
    table = {}
    for entry in Path("/proc").glob("[0-9]*"):
        fields = _stat_fields(int(entry.name))
        if fields and fields[0] not in ("Z", "X"):
            table[int(entry.name)] = (int(fields[1]), int(fields[2]))  # parent, group
    # a different process under the leader's pid means the group number was reused
    reused = leader_start is not None and start_time(pgid) not in (None, leader_start)
    found = set() if reused else {pid for pid, (_, group) in table.items() if group == pgid}
    if tag:
        marker = f"{tag_name}={tag}".encode()
        for pid in table.keys() - found:
            try:
                if marker in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0"):
                    found.add(pid)
            except OSError:
                continue
    while more := {pid for pid, (parent, _) in table.items() if parent in found} - found:
        found |= more
    return found


def group_ticks(pgid: int, tag: str | None = None) -> int:
    """CPU time of the processes of one run, including their reaped children."""
    fields = (_stat_fields(pid) for pid in run_pids(pgid, tag))
    return sum(sum(int(v) for v in f[11:15]) for f in fields if f)


def gpu_compute_pids() -> list[int] | None:
    """Processes computing on the GPU; empty without nvidia-smi, None if it cannot say."""
    if shutil.which("nvidia-smi") is None:
        return []
    apps = _smi("--query-compute-apps=pid")
    return None if apps is None else [int(row[0]) for row in apps if row[0].isdigit()]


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


def gpu_sample(pgid: int, tag: str | None = None) -> dict:
    """GPU utilization and clocks, and compute processes that are not part of the run."""
    device = _smi("--query-gpu=utilization.gpu,clocks.sm,clocks.mem,memory.used")
    apps = _smi("--query-compute-apps=pid,used_memory")
    if not device or apps is None:
        return {"other_gpu_processes": None}
    others = []
    ours = run_pids(pgid, tag)
    for pid, memory in apps:
        if pid.isdigit() and int(pid) in ours:
            continue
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

    def __init__(self, pgid: int, tag: str | None = None):
        self.pgid, self.tag = pgid, tag
        self.samples: list[dict] = []
        self._busy, self._own, self._time = busy_ticks(), group_ticks(pgid, tag), os.times().elapsed

    def sample(self) -> None:
        busy, own, now = busy_ticks(), group_ticks(self.pgid, self.tag), os.times().elapsed
        available = (now - self._time) * os.sysconf("SC_CLK_TCK") * os.cpu_count()
        if available <= 0:
            return
        other = max(0.0, (busy - self._busy) - max(0, own - self._own)) / available
        self._busy, self._own, self._time = busy, own, now
        self.samples.append(
            {
                "other_cpu_share": min(1.0, other),
                "load1": os.getloadavg()[0],
                **gpu_sample(self.pgid, self.tag),
            }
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
            # nearest rank from above: a burst is not interpolated away in a short run
            "p95": round(float(np.percentile(values, 95, method="higher")), 4),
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
