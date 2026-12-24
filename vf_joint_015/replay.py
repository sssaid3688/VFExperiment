"""CPU-only replay of the published VF-015 decisions and timing tables.

Run with Python 3.10+ and the standard library. No compiler, accelerator,
checkpoints or network access are needed. This checks table consistency and
selection logic. Re-executing kernels or checking generated logits requires
the original hardware and inputs.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import statistics as stats
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FEATURES = (
    "cast_count compute_ops core_loop_iterations critical_path_alu critical_path_sfu "
    "loop_iterations peak_live_vector_bytes peak_ub_bytes program_count reduce_count "
    "sync_count tail_fraction ub_read_bytes ub_write_bytes v2s_count vf_calls"
).split()
LAYOUT = "tasks workers rows cols ntiles".split()
METRICS = ("total", "prefill", "ttft", "decode")
GROUPS = ("ab", "rb", "rc", "dc")
ROUNDS = set(range(1, 11))


def require(condition, label):
    if not condition:
        raise ValueError(f"Check failed for {label}")


def compare(actual, expected, label):
    expected = float(expected)
    if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError(f"{label} computed {actual!r}, recorded {expected!r}")


def module(path):
    """Load only the named implementation shipped alongside this file."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def rows(folder, table):
    with (folder / (table + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def index(records, field):
    out = {}
    for row in records:
        key = row[field]
        require(key and key not in out, f"unique {field} {key!r}")
        out[key] = row
    return out


def group(folder, table, field):
    out = defaultdict(list)
    for row in rows(folder, table):
        out[row[field]].append(row)
    return out


def candidates(case, arms, space):
    """Recover the candidate geometry without using latency or saved scores."""
    op = case["op"]
    m, n = map(int, case["shape"].split("x"))
    key = case["case"]
    require(key == f"{op}_{m}_{n}", key)
    fixed = arms["fixed"]
    # The emitted grids are padded to rank three. Recover the source rank
    # before space.variants checks whether a proposed grid is redundant.
    rank_one = {"gelu_tanh", "swiglu", "layernorm", "residual_layernorm", "rmsnorm_affine"}
    rank = 1 if op in rank_one else 2 if op == "log_softmax" else 3
    grid = json.loads(fixed["actual_grid"])[:rank]
    specs = space.variants(op, m, n, {"options": json.loads(fixed["constants"]), "grid": grid})
    require(set(specs) == set(arms) - {"matched"}, key + " candidates")
    records = {}
    for name, spec in specs.items():
        a = arms[name]
        layout = {k: int(a[k]) for k in LAYOUT}
        override = json.loads(a["override"])
        launch = override.get("grid", grid)
        require((a["plan"], override, layout) == (spec["plan"], spec["override"], spec["layout"]),
                f"{key} {name} geometry")
        require(launch + [1] * (3 - len(launch)) == json.loads(a["actual_grid"]), key + " grid")
        eligible = a["plan"] != "p0" and a["verified"] == "True" and a["rejected"] == "False"
        require(str(eligible) == a["eligible"], key + " eligibility")
        features = {k: float(a[k]) for k in FEATURES}
        require(all(math.isfinite(v) and v >= 0 for v in features.values()), key + " features")
        require(features["program_count"] == int(a["physical_programs"]), key + " programs")
        records[name] = dict(eligible=eligible, features=features, layout=layout)
    return records


def kernel_times(key, arms, rounds):
    """Recreate per-invocation times from elapsed device milliseconds."""
    times = {k: {} for k in arms}
    order = defaultdict(set)
    for r in rounds:
        arm, pair, pos = r["arm"], int(r["pair"]), int(r["position"])
        require(arm in arms and pair not in times[arm], key + " unique round")
        ms, count = float(r["device_ms"]), int(r["iterations"])
        require(math.isfinite(ms) and ms >= 100 and count > 0, key + " elapsed time")
        us = 1000 * ms / count
        compare(us, r["latency_us"], key + " latency")
        times[arm][pair] = us
        order[pair].add(pos)
    require(set(order) == ROUNDS and all(v == set(range(1, len(arms) + 1)) for v in order.values()),
            key + " positions")
    for name, pairs in times.items():
        require(set(pairs) == ROUNDS, key + " rounds")
        compare(stats.median(pairs.values()), arms[name]["median_us"], key + " median")
        compare(stats.geometric_mean(pairs.values()), arms[name]["gm_us"], key + " geometric mean")
    return times


def operators(folder, cost, space):
    cases = index(rows(folder, "cases"), "case")
    arms = group(folder, "arms", "case")
    rounds = group(folder, "rounds", "case")
    require(len(cases) == 84 and cases.keys() == arms.keys() == rounds.keys(), "operator coverage")
    values = defaultdict(list)
    inputs = ("source_sha256", "input_sha256", "common_ir", "kernel", "constants", "actual_grid")
    for key, case in cases.items():
        options = index(arms[key], "arm")
        records = candidates(case, options, space)
        result = cost.select(records)
        chosen = result["model"]
        require((chosen, result["traffic"]) == (case["model"], case["traffic"]), key + " selection")
        require(len(result["costs"]) == int(case["n_ranked"]), key + " ranked count")
        for name, item in result["costs"].items():
            compare(item["cost"], options[name]["cost"], f"{key} {name} score")

        times = kernel_times(key, options, rounds[key])
        # Count identical launches once. Prefer fixed and use a matched
        # no-VF control last. An equal object digest alone is insufficient.
        seen, canonical = {}, {}
        for name in sorted(options, key=lambda k: (k != "fixed", k == "matched", k)):
            a = options[name]
            signature = (a["object_sha256"], *(a[k] for k in inputs))
            canonical[name] = seen.setdefault(signature, name)
            require(canonical[name] == a["canonical"], key + " equivalent launch")

        def ratio(left, right, raw=False):
            if not raw:
                left, right = canonical[left], canonical[right]
            return stats.geometric_mean(times[left][j] / times[right][j] for j in sorted(ROUNDS))

        matched = "matched" if "matched" in options else "p0"
        require(matched == case["matched"], key + " matched control")
        for x, y in (("p0", "fixed"), (matched, chosen)):
            require(all(options[x][k] == options[y][k] for k in inputs), key + " matched inputs")
        for metric, left, right in (
            ("fixed_vs_p0", "p0", "fixed"),
            ("model_vs_fixed", "fixed", chosen),
            ("model_vs_p0", "p0", chosen),
            ("model_vs_matched", matched, chosen),
            ("geometry_p0_x", "p0", matched),
        ):
            raw, normalized = ratio(left, right, True), ratio(left, right)
            compare(normalized, case[metric], key + " " + metric)
            if metric + "_raw" in case:
                compare(raw, case[metric + "_raw"], key + " raw " + metric)
            values[metric].append((raw, normalized))
    return {k: tuple(stats.geometric_mean(col) for col in zip(*v)) for k, v in values.items()}


def widths(cases, policy):
    counts = Counter()
    for key, r in cases.items():
        b, s, g, hq, hk, d = (int(r[k]) for k in ("B", "S", "G", "query_heads", "kv_heads", "head_dim"))
        prediction = policy.choose(b, s, hq, hk, d, s + g)
        bm = prediction["bm"]
        require(bm == int(r["bm"]) and prediction["bn"] == 64, key + " width")
        menu = {item["bm"]: item for item in prediction["menu"]}
        require(menu[bm]["tasks"] == int(r["predicted_tasks"]), key + " tasks")
        compare(menu[16]["cost"] / menu[bm]["cost"], r["static_prefill_attention_cost_ratio"],
                key + " attention cost")
        counts[bm] += 1
    return counts


def request_times(pair, arm, previous):
    ms = {k: float(pair[arm + "_" + k + "_ms"]) for k in METRICS}
    label = pair["id"] + " " + arm
    require(all(math.isfinite(t) and t > 0 for t in ms.values()), label + " durations")
    require(ms["ttft"] >= ms["prefill"], label + " first token")
    compare(ms["ttft"] + ms["decode"], ms["total"], label + " elapsed")
    # Only the R/C and D/C exports include the individual timestamps.
    if arm + "_start_ns" in pair:
        start, pre, first, end = (int(pair[f"{arm}_{k}_ns"]) for k in ("start", "pre", "first", "end"))
        require(previous < start < pre <= first < end, label + " clock order")
        for k, ns in zip(METRICS, (end - start, pre - start, first - start, end - first)):
            compare(ns / 1e6, ms[k], label + " " + k)
        previous = end
    return ms, previous


def generation(label, cases, pairs, orders, tokens):
    left, right = label.upper()
    require(cases.keys() == pairs.keys(), label + " case coverage")
    values = []
    for key, case in cases.items():
        records = sorted(pairs[key], key=lambda x: int(x["index"]))
        require([int(r["index"]) for r in records] == list(range(1, 11)), key + " pair IDs")
        schedule = [r["order"] for r in records]
        require(Counter(schedule) == {left + right: 5, right + left: 5}, key + " order balance")
        canonical_order = "".join(schedule).translate(str.maketrans(left + right, "AB"))
        require(orders.setdefault(key, canonical_order) == canonical_order, key + " shared schedule")
        require(int(case["equal_pairs"]) == 10, key + " reported token agreement")
        samples = defaultdict(list)
        previous = 0
        for r in records:
            if "equal" in r:
                require(r["equal"] == "True", key + " reported pair agreement")
            if "ids_sha256" in r:
                h = r["ids_sha256"]
                require(len(h) == 64 and tokens.setdefault(key, h) == h, key + " recorded token digest")
            times = {}
            for arm in r["order"]:
                times[arm], previous = request_times(r, arm, previous)
            for k in METRICS:
                x = times[left][k] / times[right][k]
                samples[k].append(x)
                if k + "_x" in r:
                    compare(x, r[k + "_x"], key + " pair " + k)
        for seq in (left + right, right + left):
            by_order = stats.median(t for t, o in zip(samples["total"], schedule) if o == seq)
            compare(by_order, case[seq + "_x"], key + " " + seq)
        medians = []
        for k in METRICS:
            x = stats.median(samples[k])
            field = "raw_x" if k == "total" else k + ("_x" if label == "ab" else "_raw_x")
            compare(x, case[field], key + " " + field)
            medians.append(x)
        values.append(medians)
    return tuple(stats.geometric_mean(col) for col in zip(*values))


def replay(root, folders):
    kernel = operators(root / "calibrated/results/calibrated84",
                       module(root / "calibrated/cost.py"), module(root / "calibrated/space.py"))
    cases = {k: index(rows(folders[k], "cases"), "id") for k in GROUPS}
    ab, rb, rc, dc = (cases[k] for k in GROUPS)
    require(len(ab) == 18 and ab.keys() == rb.keys() == rc.keys(), "full generation coverage")
    counts = widths(rc, module(root / "width_test/width_policy.py"))
    require(len(dc) == 5 and set(dc) == {k for k, v in rc.items() if v["bm"] == "32"},
            "fixed-64 contrast coverage")
    for key, row in ab.items():
        require(row["measured_sha"] == rb[key]["main_sha"] == rc[key]["main_sha"], key + " original run")
        for scope in (rb, rc, dc):
            if key in scope:
                require(all(row[k] == scope[key][k] for k in ("model", "B", "S", "G")), key + " request")
    for key, row in dc.items():
        require(row["D_bm"] == "64" and row["C_bm"] == "32" and
                row["prior_width_sha"] == rc[key]["width_sha"] and
                row["C_text_sha256"] == rc[key]["text_sha256"] and
                row["prior_C_same_schedule"] == "True", key + " width contrast")
    orders, tokens, results = {}, {}, {}
    for k in GROUPS:
        results[k] = generation(k, cases[k], group(folders[k], "pairs", "id"), orders, tokens)

    print("CPU replay of published tables only. No device measurements.")
    print("\nOperator selection verified on 84/84 cases. Ratios are geometric means.")
    print(f"{'Time ratio':<24} {'Raw':>10} {'Canonical':>12}")
    for text, name in [("P0 / fixed", "fixed_vs_p0"), ("fixed / model", "model_vs_fixed"),
                       ("P0 / model", "model_vs_p0"), ("P0 / matched P0", "geometry_p0_x"),
                       ("matched P0 / model", "model_vs_matched")]:
        raw, canonical = kernel[name]
        print(f"{text:<24} {raw:10.6f} {canonical:12.6f}")
    print("Canonical ratios reuse the same timing for equivalent launches.")
    print("\nPrefill width verified on 18/18 requests. " +
          ", ".join(f"BM{m} = {n}" for m, n in sorted(counts.items())))
    print("Generation time ratios use the geometric mean of ten-pair medians.")
    print("Above 1 favors the denominator. D/C covers only the five measured contrasts.")
    print(f"{'Ratio':<7}{'Cases':>6}{'Pairs':>7}{'Total':>12}{'Prefill':>12}{'TTFT':>12}{'Decode':>12}")
    for k in GROUPS:
        n = len(cases[k])
        ratio = "/".join(k.upper())
        print(f"{ratio:<7}{n:6d}{n * 10:7d}" + "".join(f"{v:12.6f}" for v in results[k]))


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    try:
        replay(ROOT, {k: ROOT / "results" / k for k in GROUPS})
    except (KeyError, OSError, ValueError, ZeroDivisionError) as exc:
        raise SystemExit(f"Replay failed. {exc}") from exc
