"""Replay the published VF-057 decisions and their paired timing comparisons on a CPU."""

import argparse
import collections
import csv
import gzip
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(ROOT.parent))
    from vf_joint_057 import calibrate, select57
else:
    from . import calibrate, select57

DATA = ROOT / "data"
PAIRS = [("P", "W"), ("P", "C"), ("P", "Cr"), ("W", "C"), ("W", "Cr"), ("C", "Cr")]


def read_csv(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def identity(event):
    key = [event["binary"], *event["grid"]]
    return hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()


def inspect(menu):
    """No labels, reference decisions or run times are passed to select()."""
    pool, ballot = select57.reconstruct(menu["record"])
    events, detail = select57.select(pool, ballot, menu["rows"])
    idx = {k: i for i, k in enumerate(detail["choices"])}
    result = {}
    for role, event in events.items():
        result[role] = dict(
            schedule=idx[event["key"]],
            plan=event["plan"],
            grid=event["grid"],
            image=identity(event),
        )
    return dict(
        kind=pool["kind"],
        mode=detail["reason"],
        schedules=detail["geometries"],
        objects=detail["plans"],
        affine_gap=detail["affine_gap"],
        route=detail["route"],
        selected=result,
    )


def validate(decisions):
    reference = read_csv("expected.csv")
    seen = {}
    for pred, record in zip(decisions, reference, strict=True):
        key = (record["scope"], int(record["index"]))
        assert key not in seen and pred["mode"] == record["mode"]
        assert pred["objects"] == int(record["objects"]) and pred["route"] == record["route"], key
        assert math.isclose(
            pred["affine_gap"], float(record["affine_gap"]), abs_tol=1e-11, rel_tol=1e-11
        )
        for tag, binding in pred["selected"].items():
            assert binding["image"] == record[tag], (key, tag, "binary or grid")
            assert binding["schedule"] == int(record[tag + "_schedule"]), (key, tag, "schedule")
            assert binding["plan"] == record[tag + "_plan"], (key, tag, "partition")
        seen[key] = pred
    expected = {(scope, j) for scope, n in [("operators", 84), ("layers", 303)] for j in range(n)}
    assert set(seen) == expected
    return seen


def paired(runs, reduce_rounds):
    """Per-case paired ratios, then a geometric mean giving each case equal weight."""
    assert all(set(g) == set(range(10)) for g in runs.values())
    summary = {}
    for a, b in PAIRS:
        values = [reduce_rounds([g[j][a] / g[j][b] for j in range(10)]) for g in runs.values()]
        summary[f"{a}/{b}"] = statistics.geometric_mean(values)
    return summary


def operators(seen):
    runs = collections.defaultdict(dict)
    rows = read_csv("operators.csv")
    assert len(rows) == 840 and len({x["label"] for x in rows}) == 28
    for r in rows:
        i, j = int(r["index"]), int(r["round"])
        t = {s: float(r[s + "_us"]) for s in "PWC"}
        assert j not in runs[i] and all(math.isfinite(v) and v > 0 for v in t.values())
        # Cr chooses an already measured binary and grid from this operator's round.
        t["Cr"] = t[seen["operators", i]["route"]]
        runs[i][j] = t
    assert set(runs) == set(range(84))
    return paired(runs, statistics.geometric_mean)


def requests(seen):
    phases = ("prefill", "decode", "total")
    runs = {phase: collections.defaultdict(dict) for phase in phases}
    times = read_csv("requests.csv")
    assert len(times) == 720 and len({r["model"] for r in times}) == 6
    for r in times:
        name, j, arm = r["request"], int(r["round"]), r["role"]
        assert int(r["first_token_ns"]) + int(r["decode_ns"]) == int(r["total_ns"])
        for phase in phases:
            row = runs[phase][name].setdefault(j, {})
            assert arm not in row and arm in ("P", "W", "C", "Cr")
            row[arm] = int(r[phase + "_ns"])
            assert row[arm] > 0
    assert len(runs["total"]) == 18
    changed = collections.Counter()
    programs = set()
    for r in read_csv("calls.csv"):
        i = int(r["program"])
        programs.add(i)
        assert r["request"] in runs["total"]
        assert r["phase"] in ("prefill", "decode")
        chosen = seen["layers", i]["selected"]
        if chosen["C"]["image"] != chosen["Cr"]["image"]:
            changed[r["phase"]] += int(r["calls"])
    assert programs == set(range(303)) and changed == {"prefill": 9, "decode": 91125}
    print("C vs Cr changed calls", dict(changed))
    return {phase: paired(rows, statistics.median) for phase, rows in runs.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    case = parser.add_mutually_exclusive_group()
    case.add_argument("--operator", type=int, choices=range(84), metavar="0..83")
    case.add_argument("--program", type=int, choices=range(303), metavar="0..302")
    args = parser.parse_args()
    with gzip.open(DATA / "menus.json.gz", "rb") as stream:
        menus = json.load(stream)
    if args.operator is not None or args.program is not None:
        i = args.operator if args.operator is not None else 84 + args.program
        print(json.dumps(inspect(menus[i]), indent=2))
        return
    total, n, adjustment = calibrate.estimate(DATA / "development.csv")
    assert (total, n) == (36, 27) and math.isclose(
        adjustment, select57.ALLOWANCE, abs_tol=1e-14, rel_tol=0
    )
    decisions = [inspect(x) for x in menus]
    seen = validate(decisions)
    schedules = sum(x["schedules"] for x in decisions)
    objects = sum(x["objects"] for x in decisions)
    assert (schedules, objects) == (2598, 4795)
    revised = collections.Counter(tag for (tag, _), x in seen.items() if x["route"] == "W")
    assert revised == {"operators": 3, "layers": 18}
    print(f"Verified {len(seen)} programs, {schedules} schedules, {objects} candidate entries")
    print("C to W after calibration", dict(revised))
    results = {"operators": operators(seen), **requests(seen)}
    for name, values in results.items():
        print(f"{name:>10}", "  ".join(f"{k} {v:.6f}" for k, v in values.items()))
    for name, pw, pc, pcr, wcr in [
        ("operators", 2.909750, 3.495654, 3.473705, 1.193816),
        ("total", 2.418511, 2.419229, 2.446403, 1.011530),
    ]:
        for pair, expected in zip(("P/W", "P/C", "P/Cr", "W/Cr"), (pw, pc, pcr, wcr), strict=True):
            assert abs(results[name][pair] - expected) < 0.00000051, (name, pair)
    print("PASS")


if __name__ == "__main__":
    main()
