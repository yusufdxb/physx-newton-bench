"""The harness refuses before training, stops on drift, and summarizes only matched runs.

Isaac Lab is replaced by a stub interpreter that serves the committed resolved configs.
All numbers it produces are synthetic.
"""

import json
import os
import shutil
import stat
import sys
from pathlib import Path

import pytest
from conftest import RESOLVED

import analyze_matched
import harness
import machine_load
import run_benchmark

STUB = r"""#!{python}
import csv, json, os, sys
from pathlib import Path

import subprocess, time

script, args = sys.argv[1], sys.argv[2:]
if script == "-c":
    print(json.dumps({{"isaaclab": "stub"}}))
    sys.exit(0)


def option(name):
    return args[args.index(name) + 1]


def write_params(out, mutate):
    backend, seed = option("--run_name").split("_s")
    out.mkdir(parents=True)
    for kind in ("env", "agent"):
        text = Path({resolved!r}, f"{{kind}}_{{backend}}.yaml").read_text()
        text = text.replace("seed: 0", f"seed: {{seed}}")
        text = text.replace("max_iterations: 300", "max_iterations: " + option("--max_iterations"))
        text = text.replace("num_envs: 2048", "num_envs: " + option("--num_envs"))
        if backend == "newton" and mutate and kind == "env":
            text = text.replace("decimation: 4", "decimation: 2")
        if mode == "seed_drift" and seed != "0" and kind == "env":
            text = text.replace("stiffness: 25.0", "stiffness: 40.0")
        (out / f"{{kind}}.yaml").write_text(text)


mode = os.environ.get("STUB_MODE", "")
if script.endswith("resolve_configs.py"):
    write_params(Path(option("--out")), mode == "bad_resolve")
elif script.endswith("train.py"):
    Path(os.environ["STUB_TRAINED"]).open("a").write(option("--run_name") + "\n")
    root = Path("logs/rsl_rl", option("--experiment_name"))
    # like train.py, every attempt gets its own directory
    attempt = len(list(root.glob("*"))) if root.exists() else 0
    run = (root / f"t{{attempt:03d}}_{{option('--run_name')}}").resolve()
    write_params(run / "params", mode == "drift")
    (run / "iterations").write_text(option("--max_iterations"))
    if pause := os.environ.get("STUB_SLEEP"):  # long enough to be stopped, with a GPU process
        Path(os.environ["STUB_GPU"]).write_text(str(os.getpid()))
        time.sleep(float(pause))
    target = os.environ.get("STUB_TARGET") == option("--run_name")
    if target and mode == "short":
        (run / "iterations").write_text("7")
    if target and mode == "hang":
        # a simulator with a worker process of its own
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
        Path(os.environ["STUB_TRAINED"] + ".pids").write_text(f"{{os.getpid()}} {{child.pid}}")
        time.sleep(600)
    sys.exit(1 if target and mode == "crash" else 0)
else:  # parse_events.py
    with open(args[0]) as manifest, open(args[1], "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["backend", "seed", "run_name", "iteration", "mean_reward", "train_wall_s", "total_fps"])
        for row in csv.DictReader(manifest):
            log = Path(os.path.expandvars(row["log_dir"]))
            short = log / "iterations"
            for i in range(int(short.read_text()) if short.exists() else 20):
                # warmup iterations are absurdly slow: they must not reach the summary
                fps = 1 if i < 10 else (100 if row["backend"] == "physx" else 200) + int(row["seed"])
                writer.writerow([row["backend"], row["seed"], row["run_name"], i, i, i, fps])
"""


class FakeSampler:
    """Synthetic load samples; MACHINE['state'] picks what the next run sees."""

    def __init__(self, pgid, tag=None):
        busy = MACHINE["state"] == "busy"
        sample = {"other_cpu_share": 0.6 if busy else 0.02, "load1": 30.0 if busy else 2.0,
                  "other_gpu_processes": 0}  # fmt: skip
        self.samples = [sample] * 8

    def sample(self):
        pass


MACHINE = {"state": "idle"}


@pytest.fixture
def stub(tmp_path, monkeypatch):
    python = tmp_path / "python"
    python.write_text(STUB.format(python=sys.executable, resolved=str(RESOLVED)))
    python.chmod(python.stat().st_mode | stat.S_IXUSR)
    (tmp_path / "isaaclab").mkdir()
    monkeypatch.setenv("ISAACLAB_PATH", str(tmp_path / "isaaclab"))
    monkeypatch.setenv("ISAACLAB_PYTHON", str(python))
    monkeypatch.setenv("STUB_TRAINED", str(tmp_path / "trained"))
    monkeypatch.setattr(run_benchmark, "other_gpu_processes", list)
    monkeypatch.setattr(machine_load, "gpu_compute_pids", lambda: [])
    monkeypatch.setattr(machine_load, "Sampler", FakeSampler)
    monkeypatch.setattr(machine_load, "SAMPLE_S", 0.01)
    monkeypatch.setattr(harness, "YIELD_POLL_S", 0.05)
    monkeypatch.setattr(harness, "STOP_GRACE_S", 5.0)
    MACHINE["state"] = "idle"

    def run(mode="", extra=(), target="newton_s1"):
        monkeypatch.setenv("STUB_MODE", mode)
        monkeypatch.setenv("STUB_TARGET", target)
        args = ["--out-dir", str(tmp_path / "out"), "--seeds", "0", "1", "2", "--max-iterations", "20"]
        code = run_benchmark.main([*args, *extra])
        trained = tmp_path / "trained"
        return code, trained.read_text().split() if trained.exists() else [], tmp_path / "out"

    return run


SCHEDULE = ["physx_s0", "newton_s0", "newton_s1", "physx_s1", "physx_s2", "newton_s2"]


def test_unmatched_configs_are_refused_before_any_training(stub):
    code, trained, out = stub("bad_resolve")
    assert code == 2
    assert trained == []
    assert not (out / "summary.json").exists()
    assert not json.loads((out / "parity_before_launch.json").read_text())[0]["matched"]


def test_resolve_only_trains_nothing(stub):
    code, trained, _ = stub(extra=["--resolve-only"])
    assert code == 0
    assert trained == []


def test_drift_in_a_dumped_config_stops_the_sweep(stub):
    code, trained, out = stub("drift", target="none")
    assert code == 2
    assert trained == ["physx_s0", "newton_s0"]
    assert not (out / "summary.json").exists()


def test_failed_run_stops_the_sweep(stub):
    code, trained, _ = stub("crash", target="physx_s0")
    assert code == 1
    assert trained == ["physx_s0"]


def test_matched_sweep_alternates_arms_and_excludes_warmup(stub, preset):
    code, trained, out = stub()
    assert code == 0
    assert trained == ["physx_s0", "newton_s0", "newton_s1", "physx_s1", "physx_s2", "newton_s2"]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["arms"]["physx"]["training_fps"]["per_seed"] == [100, 101, 102]
    assert summary["newton_over_physx_training_fps"]["value"] == pytest.approx(201 / 101)
    assert set(summary["physx_minus_newton_final_reward"]) == {"iqm", "ci95", "reading"}
    low, high = summary["newton_over_physx_training_fps"]["ci95"]
    assert low <= 201 / 101 <= high
    assert str(out.parent) not in (out / "params" / "s0" / "env_physx.yaml").read_text()

    # analysis re-runs the gate: tampering with a dumped config is refused
    env = out / "params" / "s1" / "env_newton.yaml"
    env.write_text(env.read_text().replace("decimation: 4", "decimation: 2"))
    (out / "summary.json").unlink()
    assert analyze_matched.main(["--run-dir", str(out)]) == 2
    assert not (out / "summary.json").exists()


def test_non_empty_directory_without_a_record_is_refused(stub, tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "summary.json").write_text("{}")
    code, trained, _ = stub()
    assert code == 3 and trained == []


def test_resume_after_a_failed_run_repeats_only_the_unfinished_ones(stub):
    code, first, _ = stub("crash")
    assert code == 1 and first == SCHEDULE[:3]
    code, trained, out = stub()
    assert code == 0
    assert trained[len(first) :] == SCHEDULE[2:]  # same schedule, finished runs skipped
    assert json.loads((out / "summary.json").read_text())["n_seeds"] == 3


def events(out):
    return [json.loads(line) for line in (out / "attempts.jsonl").read_text().splitlines()]


def rows(out):
    return (out / "manifest.csv").read_text().splitlines()


def test_every_attempt_is_logged_before_launch_and_listed_in_the_summary(stub):
    stub("crash")
    code, _, out = stub()
    assert code == 0
    summary = json.loads((out / "summary.json").read_text())
    attempts = summary["attempts"]
    assert [a["run"] for a in attempts] == [*SCHEDULE[:3], *SCHEDULE[2:]]
    assert attempts[2]["outcome"].startswith("failed") and attempts[3]["outcome"] == "finished"
    assert "| 3 | newton_s1 | failed: exited |" in (out / "summary.md").read_text()
    starts = [e for e in events(out) if "started_utc" in e]
    assert len(starts) == 7 and all(e["experiment"] for e in starts)


def test_an_attempt_with_no_end_is_repeated_and_stays_listed(stub):
    stub("crash")
    out = stub("crash")[2]
    log = out / "attempts.jsonl"
    log.write_text("".join(line + "\n" for line in log.read_text().splitlines()[:-1]))  # power cut
    code, _, out = stub()
    assert code == 0
    outcomes = [a["outcome"] for a in json.loads((out / "summary.json").read_text())["attempts"]]
    assert "no end recorded" in outcomes


DAMAGE = ["row truncated", "load deleted", "load changed", "config", "log gone",
          "other experiment", "log deleted"]  # fmt: skip


@pytest.mark.parametrize("damage", DAMAGE)
def test_a_finished_run_that_was_touched_is_not_repeated(stub, damage, capsys):
    _, first, out = stub("crash")
    row = next(r for r in rows(out) if r.startswith("newton,0,"))
    log = Path(row.rsplit(",", 1)[1].replace("$ISAACLAB_PATH", str(out.parent / "isaaclab")))
    manifest, load = out / "manifest.csv", out / "load" / "newton_s0.json"
    if damage == "row truncated":
        manifest.write_text(manifest.read_text().replace(row, row[:20]))
    elif damage == "load deleted":
        load.unlink()
    elif damage == "load changed":
        load.write_text(load.read_text().replace("0.02", "0.01"))
    elif damage == "config":
        env = log / "params" / "env.yaml"
        env.write_text(env.read_text().replace("stiffness: 25.0", "stiffness: 40.0"))
    elif damage == "log gone":
        shutil.rmtree(log)
    elif damage == "other experiment":
        elsewhere = out.parent / "isaaclab/logs/rsl_rl/another_sweep" / log.name
        shutil.copytree(log, elsewhere)
        moved = row.replace(row.split("/logs/rsl_rl/")[1].split("/")[0], "another_sweep")
        manifest.write_text(manifest.read_text().replace(row, moved))
        attempts = out / "attempts.jsonl"  # even with the log edited to match
        attempts.write_text(
            attempts.read_text().replace(f"/{log.parent.name}/{log.name}", f"/another_sweep/{log.name}")
        )
    else:
        (out / "attempts.jsonl").unlink()
    capsys.readouterr()
    code, trained, _ = stub()
    assert code == 3 and trained == first  # nothing was run
    assert "BENCHMARK" in capsys.readouterr().err


@pytest.mark.parametrize("lost", ["one row", "the whole manifest"])
def test_missing_manifest_rows_come_back_from_the_log_without_a_new_run(stub, lost):
    _, first, out = stub("crash")
    manifest = out / "manifest.csv"
    before = manifest.read_text()
    if lost == "one row":
        manifest.write_text("".join(x for x in before.splitlines(True) if not x.startswith("newton,0,")))
    else:
        manifest.unlink()
    code, trained, _ = stub()
    assert code == 0 and trained[len(first) :] == SCHEDULE[2:]  # the finished two did not rerun
    assert manifest.read_text().splitlines()[:3] == before.splitlines()[:3]


def test_an_incomplete_run_is_logged_and_repeated(stub):
    code, first, out = stub("short", target="newton_s0")
    assert code == 1 and first == SCHEDULE[:2]
    assert events(out)[-1]["outcome"] == "incomplete log"
    assert not any(r.startswith("newton,0,") for r in rows(out))
    code, trained, _ = stub()
    assert code == 0 and trained[2:] == SCHEDULE[1:]


@pytest.mark.parametrize(
    ("key", "value"),
    [("bench_commit", "other"), ("isaaclab_commit", "other"), ("preset_sha256", "other"), ("seeds", [0])],
)
def test_resume_refuses_a_different_sweep(stub, key, value, capsys):
    stub("crash")
    code, first, out = stub("crash")
    record = json.loads((out / "run_record.json").read_text())
    (out / "run_record.json").write_text(json.dumps({**record, key: value}))
    code, trained, _ = stub()
    assert code == 3 and trained == first
    assert key in capsys.readouterr().err


def test_yield_stops_the_whole_process_group_and_resumes(stub, tmp_path):
    flag = tmp_path / "trained.pids"
    code, first, out = stub("hang", extra=["--yield-command", f"test -f {flag}"])
    assert code == 4 and first == SCHEDULE[:3]
    for pid in map(int, flag.read_text().split()):
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    assert "newton_s1" not in (out / "manifest.csv").read_text()
    assert events(out)[-1]["outcome"] == "stopped: yield"
    code, trained, _ = stub(extra=["--yield-command", "false"])
    assert code == 0 and trained[3:] == SCHEDULE[2:]


def test_yield_before_a_run_starts_nothing(stub):
    code, trained, _ = stub(extra=["--yield-command", "true"])
    assert code == 4 and trained == []


def test_a_yield_command_that_cannot_run_is_refused(stub):
    code, trained, _ = stub(extra=["--yield-command", "/no/such/command"])
    assert code == 3 and trained == []


def test_busy_machine_withholds_throughput_but_keeps_reward(stub):
    MACHINE["state"] = "busy"
    code, _, out = stub()
    assert code == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["throughput"] == "not reported: machine busy"
    assert summary["newton_over_physx_training_fps"] is None
    assert all("training_fps" not in summary["arms"][b] for b in ("physx", "newton"))
    assert "final_reward" in summary["arms"]["physx"]
    text = (out / "summary.md").read_text()
    assert "not reported: machine busy" in text and "60%" in text
    assert "training fps:" not in text


def test_one_busy_run_is_enough_to_withhold_throughput(stub):
    code, _, out = stub()
    path = out / "load" / "physx_s2.json"
    load = json.loads(path.read_text())
    load["other_gpu_processes"]["max"] = 1
    path.write_text(json.dumps(load))
    assert analyze_matched.main(["--run-dir", str(out)]) == 0
    assert json.loads((out / "summary.json").read_text())["newton_over_physx_training_fps"] is None


def test_require_idle_waits_instead_of_wasting_runs(stub, monkeypatch):
    monkeypatch.setattr(run_benchmark, "IDLE_PRECHECK_SAMPLES", 1)
    MACHINE["state"] = "busy"
    code, trained, _ = stub(extra=["--require-idle"])
    assert code == 4 and trained == []
    MACHINE["state"] = "idle"
    code, trained, _ = stub(extra=["--require-idle"])
    assert code == 0 and trained == SCHEDULE


def test_busy_gpu_is_refused(stub, monkeypatch):
    monkeypatch.setattr(run_benchmark, "other_gpu_processes", lambda: ["123, 4000 MiB"])
    code, trained, _ = stub()
    assert code == 3
    assert trained == []


def test_no_interval_below_three_seeds():
    assert analyze_matched.bootstrap(2, lambda i: 0.0) is None


def test_plan_prints_exact_overrides(capsys):
    assert run_benchmark.main(["--plan", "--seeds", "0"]) == 0
    physx, newton = capsys.readouterr().out.strip().splitlines()
    assert "env.events.add_base_mass=null" in physx and "presets=newton" in newton


def test_seeds_with_different_configs_are_never_pooled(stub):
    code, trained, out = stub("seed_drift")
    assert code == 2
    assert trained == []
    assert not (out / "summary.json").exists()


def test_pooling_check_compares_seed_normalized_hashes():
    same, other = {"physx": "a", "newton": "b"}, {"physx": "c", "newton": "b"}
    analyze_matched.require_one_config({0: same, 1: same}, {0: same, 1: same})
    for planned, dumped in [
        ({0: same, 1: other}, {0: same, 1: other}),  # seeds differ from each other
        ({0: same, 1: same}, {0: other, 1: other}),  # all differ from the pre-launch configs
        ({0: same}, {0: same, 1: same}),  # a seed with no pre-launch record
    ]:
        with pytest.raises(analyze_matched.UnmatchedError):
            analyze_matched.require_one_config(planned, dumped)


@pytest.mark.parametrize(
    ("value", "ci", "words"),
    [
        (0.5, [-2.3, 3.1], "Not resolved by this experiment"),
        (0.0, [0.0, 0.0], "Not resolved by this experiment"),
        (6.0, None, "Not resolved by this experiment"),
        (2.0, [0.5, 3.5], "read it with caution"),
        (6.0, [3.0, 9.0], "excludes 0"),
    ],
)
def test_a_null_or_small_result_is_never_read_as_equivalence(value, ci, words):
    text = analyze_matched.resolution(value, ci, null=0.0, detectable=4.0)
    assert words in text and "equal" not in text.replace(
        "does not show that the two engines are equivalent", ""
    )


def test_the_reading_sits_next_to_the_result_in_the_summary(stub):
    out = stub()[2]
    summary = json.loads((out / "summary.json").read_text())
    reading = summary["physx_minus_newton_final_reward"]["reading"]
    lines = (out / "summary.md").read_text().splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith("PhysX - Newton final reward"))
    assert lines[at + 1] == reading


# Known answer for the registered reward result, computed independently of analyze_matched.
# Final rewards per seed; the outliers make mean, IQM and difference of IQMs all differ.
PHYSX_FINAL = [31, 18, 22, 25, 19, 27, 21, 24, 90, 23]
NEWTON_FINAL = [20, 21, 15, 16, 22, 14, 19, 17, 18, -40]
# differences: 11 -3 7 9 -3 13 2 7 72 63; the middle six sorted are 2 7 7 9 11 13
IQM_OF_DIFFERENCES = 49 / 6  # mean would be 17.8, IQM(PhysX) - IQM(Newton) 37/6
INTERVAL = [2.0, 107 / 3]  # 95% percentile bootstrap over seeds, 10000 resamples, rng seed 0


def set_rewards(results_csv, finals):
    lines = results_csv.read_text().splitlines()
    out = [lines[0]]
    for line in lines[1:]:
        backend, seed, name, iteration, _, wall, fps = line.split(",")
        # earlier iterations hold nonsense, so that only the last one can give the answer
        reward = finals[backend][int(seed)] if iteration == "19" else 1000 + int(iteration)
        out.append(",".join([backend, seed, name, iteration, str(reward), wall, fps]))
    results_csv.write_text("\n".join(out) + "\n")


def test_the_registered_reward_result_has_a_known_answer(stub):
    out = stub(extra=["--seeds", *map(str, range(10))])[2]
    set_rewards(out / "results.csv", {"physx": PHYSX_FINAL, "newton": NEWTON_FINAL})
    assert analyze_matched.main(["--run-dir", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["arms"]["physx"]["final_reward"]["per_seed"] == PHYSX_FINAL
    assert summary["arms"]["newton"]["final_reward"]["per_seed"] == NEWTON_FINAL
    result = summary["physx_minus_newton_final_reward"]
    assert result["iqm"] == pytest.approx(IQM_OF_DIFFERENCES)
    assert result["ci95"] == pytest.approx(INTERVAL)
    text = (out / "summary.md").read_text()
    assert "PhysX - Newton final reward (IQM of paired seeds): 8.17 [2.00, 35.67]" in text


def test_analysis_refuses_to_pool_seeds_that_differ_from_the_planned_config(stub):
    out = stub()[2]
    (out / "summary.json").unlink()
    path = out / "parity_before_launch.json"
    before = json.loads(path.read_text())
    before[1]["seed_normalized_sha256"]["physx"] = "0" * 64  # the dumped configs still pass the gate
    path.write_text(json.dumps(before))
    assert analyze_matched.main(["--run-dir", str(out)]) == 2
    assert not (out / "summary.json").exists()


def test_harness_doc_describes_what_the_summary_prints():
    harness = " ".join((analyze_matched.Path(__file__).parents[1] / "docs" / "HARNESS.md").read_text().split())
    null = analyze_matched.resolution(0.5, [-1.0, 2.0], null=0.0, detectable=4.0)
    small = analyze_matched.resolution(2.0, [0.5, 3.5], null=0.0, detectable=4.0)
    assert "Not resolved" in null and "Not resolved" not in small
    for phrase in ("Not resolved by this experiment", "so read it with caution"):
        assert phrase in harness and (phrase in null or phrase in small)
    assert "a difference below what 10 runs per engine can detect, does not show" not in harness
