#!/usr/bin/env python3
"""Do repeated runs of one seed give the same numbers, and does machine load change them?

    uv run --with tensorboard python scripts/compare_repeats.py \
        --sweep loaded=A --sweep loaded=B --sweep idle=C

Each --sweep is a run_benchmark.py output directory with its load condition. Runs are
grouped by backend, seed and config hash, and every logged simulation and learning
scalar (not Perf/* or wall-clock indexed ones) is compared value by value. Set
ISAACLAB_PATH, which the manifests refer to.

If all repeats of an engine are bit-identical, a load effect is ruled out for the runs
compared once they span both conditions. If they are not, the final reward is compared
(the last iteration, which is the pre-set metric; the mean of the last 10 is reported
too): repeats within one condition give the run-to-run spread, and a permutation test on
labels within each seed asks whether the conditions differ by more than that. The number
of repeats needed to see a difference of --delta follows from the larger of the
within-condition and all-repeat spreads (two-sided 5%, 80% power, normal approximation),
with the range that the 95% interval of the spread allows.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import statistics
from pathlib import Path

from config_validator import canonical, digest, load_yaml, normalize

METRICS = {"last_iteration": 1, "last10_mean": 10}
REWARD = "Train/mean_reward"
MAX_EXACT = 200_000


def final_reward(scalars: dict, tail: int) -> float:
    steps = sorted(scalars[REWARD], key=int)[-tail:]
    return statistics.fmean(scalars[REWARD][s] for s in steps)


def chi2_quantile(p: float, dof: int) -> float:
    """By bisection on the regularized lower incomplete gamma function."""

    def cdf(x: float) -> float:
        a, half = dof / 2, x / 2
        term = total = 1 / a
        for n in range(1, 2000):
            term *= half / (a + n)
            total += term
        return total * math.exp(a * math.log(half) - half - math.lgamma(a))

    low, high = 1e-9, dof + 50 + 10 * math.sqrt(dof)
    for _ in range(100):
        middle = (low + high) / 2
        low, high = (middle, high) if cdf(middle) < p else (low, middle)
    return (low + high) / 2


def repeats_range(sd: float, dof: int, delta: float) -> list[int]:
    """Repeats needed at the ends of the 95% interval of the spread (normal data)."""
    return [repeats_needed(sd * math.sqrt(dof / chi2_quantile(q, dof)), delta) for q in (0.975, 0.025)]


def differences(a: dict, b: dict) -> dict:
    """{tag: first differing iteration} over the tags of two runs."""
    out = {}
    for tag in sorted(set(a) | set(b)):
        x, y = a.get(tag, {}), b.get(tag, {})
        for step in sorted(set(x) | set(y), key=int):
            if x.get(step) != y.get(step):
                out[tag] = int(step)
                break
    return out


def pooled_sd(groups: list[list[float]]) -> tuple[float | None, int]:
    """Within-group standard deviation and its degrees of freedom."""
    dof = sum(len(g) - 1 for g in groups if len(g) > 1)
    if not dof:
        return None, 0
    total = sum(sum((v - statistics.fmean(g)) ** 2 for v in g) for g in groups if len(g) > 1)
    return math.sqrt(total / dof), dof


def repeats_needed(sd: float, delta: float) -> int:
    z = statistics.NormalDist().inv_cdf
    return max(2, math.ceil(2 * ((z(0.975) + z(0.8)) * sd / delta) ** 2))


def permutation_p(strata: list[dict[str, list[float]]]) -> dict | None:
    """Two-sided p for the mean difference of two conditions, permuting within each seed."""
    names = sorted({c for stratum in strata for c in stratum})
    if len(names) != 2:
        return None
    a, b = names
    both = [s for s in strata if s.get(a) and s.get(b)]
    if not both:
        return None
    count = math.prod(math.comb(len(s[a]) + len(s[b]), len(s[a])) for s in both)
    if count < 20 or count > MAX_EXACT:  # below 20 labelings p < 0.05 cannot occur
        return {"conditions": [a, b], "labelings": count, "p": None}

    def labelings(stratum: dict) -> list[float]:
        values = stratum[a] + stratum[b]
        weight = len(values) / len(both)
        out = []
        for chosen in itertools.combinations(range(len(values)), len(stratum[a])):
            first = [values[i] for i in chosen]
            rest = [v for i, v in enumerate(values) if i not in chosen]
            out.append((statistics.fmean(first) - statistics.fmean(rest)) * weight)
        return out

    total = sum(len(s[a]) + len(s[b]) for s in both)
    observed = sum((statistics.fmean(s[a]) - statistics.fmean(s[b])) * (len(s[a]) + len(s[b])) for s in both)
    stats = [sum(combo) * len(both) / total for combo in itertools.product(*map(labelings, both))]
    observed /= total
    extreme = sum(abs(v) >= abs(observed) - 1e-12 for v in stats)
    return {"conditions": [a, b], "labelings": count, "difference": observed, "p": extreme / len(stats)}


def compare(runs: list[dict], delta: float) -> dict:
    """runs: {backend, seed, config, condition, source, scalars, exact}."""
    report = {}
    for backend in sorted({r["backend"] for r in runs}):
        mine = [r for r in runs if r["backend"] == backend]
        configs = sorted({r["config"] for r in mine})
        if len(configs) > 1:
            report[backend] = {"verdict": "not compared: runs have different configs", "configs": configs}
            continue
        seeds, identical, spanned = {}, [], set()
        for seed in sorted({r["seed"] for r in mine}):
            group = [r for r in mine if r["seed"] == seed]
            exact = [r for r in group if r["exact"]]
            entry = {
                "runs": [
                    {
                        "source": r["source"],
                        "condition": r["condition"],
                        **{name: final_reward(r["scalars"], tail) for name, tail in METRICS.items()},
                    }
                    for r in group
                ]
            }
            if len(exact) > 1:
                diff = {}
                for other in exact[1:]:
                    for tag, step in differences(exact[0]["scalars"], other["scalars"]).items():
                        diff[tag] = min(step, diff.get(tag, step))
                entry["bit_identical"] = not diff
                entry["differing_tags"] = len(diff)
                entry["first_differing_iteration"] = min(diff.values()) if diff else None
                identical.append(not diff)
                if not diff:
                    spanned |= {r["condition"] for r in exact}
            seeds[seed] = entry

        conditions = {r["condition"] for r in mine}
        result = {"seeds": seeds}
        by_metric = {name: _spread_and_test(seeds, name, conditions, delta) for name in METRICS}
        if not identical:
            result["verdict"] = "no seed was run twice"
        elif all(identical):
            if {"idle", "loaded"} <= spanned:
                result["verdict"] = "bit-identical across idle and loaded runs: load did not change results"
            else:
                result["verdict"] = f"bit-identical repeats, only under: {', '.join(sorted(spanned))}"
        else:
            result["delta"] = delta
            result["by_metric"] = by_metric
            primary = by_metric["last_iteration"]
            tested = primary["test"]
            if not tested or tested.get("p") is None:
                result["verdict"] = "not bit-reproducible; load effect not testable with these runs"
            elif tested["p"] < 0.05:
                result["verdict"] = "not bit-reproducible; idle and loaded differ more than repeats do"
            else:
                short = primary["repeats_needed_per_condition"]
                result["verdict"] = (
                    "not bit-reproducible; no load effect detected "
                    f"(this does not exclude one; {short} repeats per condition needed for delta {delta})"
                )
        envs = sorted({r["num_envs"] for r in mine if r.get("num_envs")})
        software = [r["software"] for r in mine if r.get("software")]
        result["scope"] = {
            "exploratory": True,
            "note": "Few repeats of one configuration on one GPU. Not a property of the engine in general.",
            "num_envs": envs,
            "software": software[0] if software else None,
            "repeats": sum(len(s["runs"]) for s in seeds.values()),
        }
        report[backend] = result
    return report


def _spread_and_test(seeds: dict, metric: str, conditions: set, delta: float) -> dict:
    within, every, strata = [], [], []
    for entry in seeds.values():
        by_condition: dict[str, list[float]] = {}
        for r in entry["runs"]:
            by_condition.setdefault(r["condition"], []).append(r[metric])
        within += list(by_condition.values())
        every.append([r[metric] for r in entry["runs"]])
        strata.append(by_condition)
    # Repeats within one condition isolate run-to-run spread. All repeats of a seed also
    # include session and load effects, so the plan uses whichever is larger.
    spreads = {"within_condition": pooled_sd(within), "all_repeats": pooled_sd(every)}
    sd, dof = max((s for s in spreads.values() if s[0]), default=(None, 0))
    test = None
    if conditions >= {"idle", "loaded"}:  # other labels only inform the spread
        test = permutation_p([{k: s[k] for k in ("idle", "loaded") if k in s} for s in strata])
    return {
        "run_to_run_sd": {k: {"sd": s, "dof": d} for k, (s, d) in spreads.items()},
        "repeats_needed_per_condition": repeats_needed(sd, delta) if sd else None,
        "repeats_needed_95_range": repeats_range(sd, dof, delta) if sd else None,
        "test": test,
    }


def _identity(env: dict, agent: dict) -> tuple[str, int, str]:
    manager = env["sim"]["physics"]["class_type"]
    backend = "newton" if "newton" in manager.lower() else "physx"
    return backend, env["seed"], digest(canonical({"env": env, "agent": agent}))


def read_run(log_dir: Path, condition: str, source: str) -> dict:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    params = {k: normalize(load_yaml(log_dir / "params" / f"{k}.yaml")) for k in ("env", "agent")}
    backend, seed, config = _identity(params["env"], params["agent"])
    events = sorted(log_dir.glob("events.out.tfevents.*"), key=os.path.getmtime)
    accumulator = EventAccumulator(str(events[-1]), size_guidance={"scalars": 0})
    accumulator.Reload()
    scalars = {
        tag: {e.step: e.value for e in accumulator.Scalars(tag)}
        for tag in accumulator.Tags()["scalars"]
        if not tag.startswith("Perf/") and not tag.endswith("/time")
    }
    return {
        "backend": backend, "seed": seed, "config": config, "condition": condition,
        "source": source, "scalars": scalars, "exact": True, "software": None,
        "num_envs": params["env"]["scene"]["num_envs"],
    }  # fmt: skip


def read_sweep(path: Path, condition: str, isaaclab: str) -> list[dict]:
    manifest = path / "manifest.csv"
    if not manifest.is_file():
        manifest = path / "training" / "manifest.csv"
    with manifest.open(encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["exit_code"] == "0"]
    # <checkout>/results/<sweep>/training: name the checkout, or two sweeps look alike
    name = path.resolve().parents[2].name if path.name == "training" else path.name
    record_path = manifest.with_name("run_record.json")
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else {}
    software = {k: record[k] for k in ("preset", "isaaclab_commit", "versions") if k in record}
    runs = [
        read_run(Path(r["log_dir"].replace("$ISAACLAB_PATH", isaaclab)), condition, f"{name}/{r['run_name']}")
        for r in rows
    ]
    for run in runs:
        run["software"] = software or None
    return runs


def read_reward_csv(path: Path, params: Path, condition: str) -> list[dict]:
    """Reward curves of an older sweep (results10.csv format), with its config for seed 0."""
    configs = {}
    for backend in ("physx", "newton"):
        arm = {k: normalize(load_yaml(params / f"{k}_{backend}.yaml")) for k in ("env", "agent")}
        configs[backend] = _identity(arm["env"], arm["agent"])[2]
    curves: dict[tuple[str, int], dict] = {}
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            curve = curves.setdefault((row["backend"], int(row["seed"])), {})
            curve[int(row["iteration"])] = float(row["mean_reward"])
    return [
        {"backend": b, "seed": s, "config": configs[b], "condition": condition,
         "source": f"{path.name}/{b}_s{s}", "scalars": {REWARD: curve}, "exact": False}
        for (b, s), curve in sorted(curves.items())
    ]  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sweep", action="append", default=[], metavar="CONDITION=DIR", required=True)
    parser.add_argument(
        "--reward-csv", nargs=3, metavar=("CONDITION", "CSV", "PARAMS_DIR"),
        help="add rewards of an older sweep; only engines whose config matches are used",
    )  # fmt: skip
    parser.add_argument("--delta", type=float, default=2.0, help="final reward difference worth detecting")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)

    runs = []
    for item in args.sweep:
        condition, _, path = item.partition("=")
        runs += read_sweep(Path(path), condition, os.environ.get("ISAACLAB_PATH", ""))
    if args.reward_csv:
        condition, path, params = args.reward_csv
        wanted = {(r["backend"], r["seed"]): r["config"] for r in runs}
        older = read_reward_csv(Path(path), Path(params), condition)
        runs += [r for r in older if wanted.get((r["backend"], r["seed"])) == r["config"]]
    report = compare(runs, args.delta)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    for backend, result in report.items():
        print(f"[REPEATS] {backend} (exploratory, this configuration only): {result['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
