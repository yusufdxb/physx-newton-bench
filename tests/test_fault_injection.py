"""Kill the harness at every point where it writes sweep state, then resume.

The kill is a BaseException raised from harness.checkpoint, which leaves the files as a
SIGKILL or power cut would at that point. Simulators are stubs.
"""

import collections
import json
import shutil
import sys

import pytest
import run_rollouts
from conftest import RESOLVED
from test_run_benchmark import FakeSampler, events, rows, stub  # noqa: F401  (stub is a fixture)
from test_run_matched import RECORDER, executable

import harness
import machine_load


class Killed(BaseException):
    pass


def killer(monkeypatch, at: int | None):
    """Count checkpoints; raise at number `at`. Returns the list of points passed."""
    passed: list[tuple[str, str]] = []

    def checkpoint(stage, path):
        passed.append((stage, path.name))
        if len(passed) - 1 == at:
            raise Killed

    monkeypatch.setattr(harness, "checkpoint", checkpoint)
    return passed


def assert_attempts_are_complete(out, launched):
    log = harness.AttemptLog(out).attempts()
    listed = collections.Counter(a["run"] for a in log)
    ran = collections.Counter(launched)
    for name, count in ran.items():
        assert listed[name] >= count, f"a launch of {name} is missing from the attempt log"
    # at most one logged attempt never launched: killed between the log line and the launch
    assert sum(listed.values()) - sum(ran.values()) <= 1
    for name in listed:
        outcomes = [a["outcome"] for a in log if a["run"] == name]
        assert outcomes.count("finished") == 1 and outcomes[-1] == "finished", (name, outcomes)


def test_a_sweep_survives_a_kill_at_every_write(stub, tmp_path, monkeypatch):  # noqa: F811
    one_seed = ["--seeds", "0"]
    passed = killer(monkeypatch, None)
    assert stub(extra=one_seed)[0] == 0
    points = list(passed)
    print(f"{len(points)} kill points in a sweep")
    written = {name for _, name in points}
    assert {"run_record.json", "parity_before_launch.json", "attempts.jsonl", "manifest.csv",
            "physx_s0.json", "env_physx.yaml", "parity.json", "summary.json"} <= written  # fmt: skip
    for at, point in enumerate(points):
        shutil.rmtree(tmp_path / "out")
        shutil.rmtree(tmp_path / "isaaclab" / "logs", ignore_errors=True)
        (tmp_path / "trained").unlink(missing_ok=True)
        killer(monkeypatch, at)
        with pytest.raises(Killed):
            stub(extra=one_seed)
        killer(monkeypatch, None)
        code, launched, out = stub(extra=one_seed)
        assert code == 0, (at, point)
        assert_attempts_are_complete(out, launched)
        assert len(rows(out)) == 3, (at, point)  # header and two runs
        summary = json.loads((out / "summary.json").read_text())
        assert len(summary["attempts"]) == len(harness.AttemptLog(out).attempts())


def test_rollouts_survive_a_kill_at_every_write(tmp_path, monkeypatch):
    recorder = executable(
        tmp_path / "python",
        RECORDER.format(
            python=sys.executable, scripts=str(harness.BENCH_DIR / "scripts"), resolved=str(RESOLVED)
        ),
    )
    monkeypatch.setenv("ISAACLAB_PATH", str(tmp_path))
    monkeypatch.setenv("ISAACLAB_PYTHON", recorder)
    monkeypatch.setenv("STUB_MODE", "ok")
    monkeypatch.setattr(run_rollouts, "PERTURBED", 1)
    monkeypatch.setattr(machine_load, "Sampler", FakeSampler)
    monkeypatch.setattr(machine_load, "gpu_compute_pids", lambda: [])
    out = tmp_path / "out" / "dynamics"
    args = ["--out-dir", str(out), "--result", str(tmp_path / "out" / "divergence.json")]
    record = tmp_path / "recorded"

    passed = killer(monkeypatch, None)
    assert run_rollouts.main(args) == 0
    points = list(passed)
    print(f"{len(points)} kill points in the rollouts")
    assert {"run_record.json", "tape.npz", "attempts.jsonl", "physx_p0.json"} <= {n for _, n in points}
    for at, point in enumerate(points):
        shutil.rmtree(tmp_path / "out")
        record.unlink(missing_ok=True)
        killer(monkeypatch, at)
        with pytest.raises(Killed):
            run_rollouts.main(args)
        killer(monkeypatch, None)
        assert run_rollouts.main(args) == 0, (at, point)
        assert_attempts_are_complete(out, record.read_text().split())


def test_a_torn_last_line_is_dropped_and_a_damaged_earlier_one_refused(tmp_path):
    log = harness.AttemptLog(tmp_path)
    log.start("physx_s0")
    with log.path.open("ab") as handle:
        handle.write(b'{"attempt": 1, "outco')
    assert [a["outcome"] for a in log.attempts()] == ["no end recorded"]
    log.start("newton_s0")
    assert [a["run"] for a in log.attempts()] == ["physx_s0", "newton_s0"]
    assert log.path.read_bytes().endswith(b"\n") and b"outco\n" not in log.path.read_bytes()
    log.path.write_bytes(b'{"attempt": 1, "outco\n' + log.path.read_bytes())
    with pytest.raises(harness.ResumeRefused):
        log.attempts()


def test_low_disk_stops_before_the_run_and_resumes(stub, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setattr(harness, "MIN_FREE_GIB", 10**9)
    code, launched, out = stub()
    assert code == 4 and launched == []
    assert "GiB free" in capsys.readouterr().err
    assert not (out / "attempts.jsonl").exists()
    monkeypatch.setattr(harness, "MIN_FREE_GIB", 0)
    assert stub()[0] == 0


def test_a_full_disk_during_a_write_is_resumable(stub, monkeypatch):  # noqa: F811
    def checkpoint(stage, path):
        if stage == "half appended":
            raise OSError(28, "No space left on device")

    monkeypatch.setattr(harness, "checkpoint", checkpoint)
    assert stub()[0] == 4
    monkeypatch.setattr(harness, "checkpoint", lambda stage, path: None)
    assert stub()[0] == 0


def test_a_recycled_pid_is_never_signalled(monkeypatch):
    signalled = []
    monkeypatch.setattr(harness.os, "kill", lambda pid, sig: signalled.append(pid))
    mine = harness.identify({harness.os.getpid()})
    stale = {pid: start - 1 for pid, start in mine.items()}  # same pid, another process
    harness._kill(stale, 15)
    assert signalled == []
    harness._kill(mine, 15)
    assert signalled == list(mine)
    monkeypatch.setattr(machine_load, "gpu_compute_pids", lambda: list(mine))
    assert harness._gpu_blockers(stale, "no-such-tag") == []
    assert harness._gpu_blockers(mine, "no-such-tag")


def test_a_reused_group_number_is_not_the_run():
    pgid = harness.os.getpgrp()
    start = machine_load.start_time(pgid)
    if start is None:
        pytest.fail("the test process group has no leader")
    assert harness.os.getpid() in machine_load.run_pids(pgid, None, start)
    assert machine_load.run_pids(pgid, None, start - 1) == set()
