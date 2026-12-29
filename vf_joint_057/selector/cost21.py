"""Pure scheduling policy. No tensors, measurement records, specialization ids, labels, or model keys.
Only structural program facts and counters from verified native objects enter the score.
"""

from math import log, log1p, ceil, prod, fsum, isfinite
from . import cost19, frontier20 as policy, resolve20

assert __debug__


def envelope(pool, item, obj):
    f = obj["features"]
    n = prod(item["grid"])
    c = pool["cores"]
    waves = ceil(n / c)
    pack = item.get("f", 1)
    # Nominal extent of the vector tile. The last program may cover fewer elements.
    spans = pool["info"].get("sizes") or [pool["info"].get("width", 0)]
    length = item.get("width", 0) or pack * max(spans)
    parallel = min(n, c)
    ub = (f["ub_read_bytes"] + f["ub_write_bytes"]) / 128
    vf = f["vf_calls"]
    ops = f["compute_ops"] + f["cast_count"] + 2 * f["reduce_count"]
    scalar = float(pool["info"].get("scalar", False))
    single = float(item["single"])
    phase = float(waves > 1)
    peak = f["peak_ub_bytes"] / 1024
    live = f["peak_live_vector_bytes"] / 1024
    path = f["critical_path_alu"] + 4 * f["critical_path_sfu"]
    scale = waves / n
    # Last-wave slack grows the number of elements on the busiest core.
    critical = length * waves
    pressure = peak / 248
    tail = (waves * c - n) / (waves * c)
    occupied = parallel / c
    narrow = max(0.0, log(1024 / max(1, length)))
    wide = max(0.0, log(max(1, length) / 2048))
    excess = log(max(1.0, pack / 2))
    spread = log(waves * c / n) if phase else 0.0
    # A narrow output write is shared between programs in the same cache line.
    collision = scalar * log1p(parallel / pack)
    # Record both latency and throughput regimes. Integer cutoffs follow
    # load width, number of programs, and capacity rather than any workload name.
    m = {
        "ew_underfill": 1 - occupied,
        "ew_slack": spread,
        "ew_busy": phase,
        "ew_tail_critical": tail * log1p(critical / 1024),
        "ew_tail_pressure": tail * pressure,
        "ew_tiny": narrow,
        "ew_large": wide,
        "ew_large_multi": phase * wide,
        "ew_large_narrow_store": wide * scalar,
        "ew_group_extra": excess,
        "ew_group_cost": excess * wide,
        "ew_group_overflow": excess * phase,
        "ew_packed": float(pack > 1),
        "ew_packed_scalar": float(pack > 1) * scalar,
        "ew_write": collision,
        "ew_write_multi": phase * collision,
        "ew_critical_block": log1p(critical / 512),
        "ew_block": log1p(length / 512),
        "ew_block_x_occupancy": log1p(length / 512) * occupied,
        "ew_vf": log1p(vf / n),
        "ew_ub_per_issue": log1p(ub / max(ops, 1)),
        "ew_overlap": phase * single,
        "ew_local_pressure": pressure * log1p(live),
        "ew_ub_live": log1p(scale * ub * live / 8),
        "ew_ub_issue": log1p(scale * max(ub, ops + vf * 16)),
        "ew_path": log1p(path * max(1.0, critical / 64)),
    }
    assert all(isfinite(x) for x in m.values())
    return m


def descriptors(pool, item, obj):
    if not obj["legal"] or not obj["weighted"]:
        raise ValueError("incomplete counter evidence")
    f = obj["features"]
    n = prod(item["grid"])
    cores = pool["cores"]
    width = min(cores, n)
    waves = ceil(n / cores)
    assert width > 0 and waves >= 1 and f["program_count"] > 0
    units = {
        "ub": (f["ub_read_bytes"] + f["ub_write_bytes"]) / 128.0,
        "read": f["ub_read_bytes"] / 128.0,
        "write": f["ub_write_bytes"] / 128.0,
        "compute": f["compute_ops"],
        "casts": f["cast_count"],
        "vf": f["vf_calls"],
        "sync": f["sync_count"],
        "loops": f["loop_iterations"],
        "reduce": f["reduce_count"],
        "scalar_transfer": f["v2s_count"],
    }
    # Critical work reflects the last completing active core. Aggregate work proxies
    # contention on shared paths. Both estimates retain the discrete final wave.
    critical = {k: x * waves / n for k, x in units.items()}
    z = {
        "waves": log(waves),
        "programs": log(n),
        "occupancy": width / cores,
        "tail_slots": (waves * cores - n) / cores,
        "width_log": log(width),
        "core_loops": log1p(f["core_loop_iterations"]),
        "peak_kib": f["peak_ub_bytes"] / 1024.0,
        "ub_fraction_squared": (f["peak_ub_bytes"] / cost19.LIMIT) ** 2,
        "live_kib": f["peak_live_vector_bytes"] / 1024.0,
        "live_log": log1p(f["peak_live_vector_bytes"] / 1024.0),
        "alu_path": log1p(f["critical_path_alu"]),
        "sfu_path": log1p(f["critical_path_sfu"]),
        "single": float(item["single"]),
        "single_overlap": log(waves) * item["single"],
        "short_output": float(pool["info"].get("scalar", False)) * width / cores,
        "short_contention": float(pool["info"].get("scalar", False)) * log1p(n),
        "mask": float(item.get("mask", False)),
        "packing": log(item.get("f", 1)),
        "packing_waves": log(item.get("f", 1)) * log(waves),
        "loop_lower": log1p(critical["loops"] / max(critical["vf"], 1.0)),
    }
    for k, v in units.items():
        z["critical_" + k] = log1p(critical[k])
        z["total_" + k] = log1p(v / cores)
    z["path_x_waves"] = log1p((f["critical_path_sfu"] * 4 + f["critical_path_alu"]) * waves)
    z["vector_bound"] = log1p(
        max(critical["ub"], critical["compute"] + critical["casts"] + critical["reduce"] * 2)
    )
    z["service"] = log(
        64 * waves
        + critical["sync"] * 3
        + critical["vf"] * 6
        + critical["loops"]
        + max(critical["ub"], critical["compute"] + critical["casts"] + critical["reduce"] * 2)
    )
    z["shared_store"] = log1p(units["write"] / cores + critical["write"] / 4)
    z["small_block"] = max(0.0, log(64 / max(1.0, units["ub"] / n)))
    z.update(envelope(pool, item, obj))
    from . import service24

    z.update(service24.features(pool, item, f))
    from . import throughput27

    z.update(throughput27.features(pool, item, f))
    assert all(isfinite(x) for x in z.values())
    return z


def ids(d, k):
    a = d["objects"][k]
    return a["sha"], *d["grid"]


def menu(pool, ballot, rows):
    assert set(ballot["log_cost"]) == set(rows)
    choices = {}
    candidates = []
    for item in pool["items"]:
        key = item["key"]
        if key not in rows:
            continue
        d = rows[key]
        greedy = cost19.greedy(d)
        assert d["grid"] == list(item["grid"])
        order = list(dict.fromkeys([greedy, *cost19.ORDER]))
        unique = {}
        for p in order:
            v = d["objects"].get(p)
            if not v or p != "p0" and not v["legal"]:
                continue
            if p == "p0" and greedy != "p0":
                continue
            unique.setdefault(ids(d, p), p)
        assert greedy in unique.values()
        choices[key] = list(unique.values())
        for p in choices[key]:
            obj = d["objects"][p]
            feat = descriptors(pool, item, obj) if obj["legal"] and obj["weighted"] else None
            candidates.append(dict(key=key, plan=p, identity=ids(d, p), features=feat))
    return choices, candidates


def predict(f, model):
    assert sorted(f) == model["features"]
    s = fsum(f[k] * c for k, c in zip(model["features"], model["coef"], strict=True))
    assert isfinite(s)
    return s


def scores(candidates, model):
    """The geometry predictor and native-plan residual have separate coefficients when fitted."""
    if "relative28" in model:
        from . import context28

        return context28.score(candidates, model)
    if "conditioned" in model:
        from . import throughput27

        return throughput27.score(candidates, model)
    grouped = {}
    for t in candidates:
        x = t["features"]
        assert x is not None and sorted(x) == model["features"]
        grouped.setdefault(t["key"], {})[t["plan"]] = x
    if "local" not in model:
        return {k: {p: predict(x, model) for p, x in opts.items()} for k, opts in grouped.items()}
    local = dict(features=model["features"], coef=model["local"])
    agg = model["aggregation"]
    result = {}
    for key, opts in grouped.items():

        def combine(values):
            if agg == "min":
                return min(values)
            if agg == "mean":
                return fsum(values) / len(values)
            if agg == "first":
                return values[0]
            if agg == "mean_min":
                return 0.5 * (min(values) + fsum(values) / len(values))
            raise ValueError(agg)

        summary = {k: combine([x[k] for x in opts.values()]) for k in model["features"]}
        estimate = predict(summary, model)
        fitted = {p: predict(x, local) for p, x in opts.items()}
        floor = min(fitted.values())
        result[key] = {p: estimate + (value - floor) for p, value in fitted.items()}
    return result


def decide(pool, ballot, rows, model):
    """Joint ranking over a common feasible set. No dynamic measurements at inference."""
    assert set(rows) == set(ballot["log_cost"])
    assignments = resolve20.assignments(ballot)
    baseline = {}
    for role, v in assignments.items():
        key = v["key"]
        baseline[role] = (key, policy.bind_partition(role, rows[key]))
    initial = pool["items"][0]["key"]
    wkey = baseline["W"][0]
    baseline["S"] = (initial, rows[initial]["decision"]["roles"]["S"])
    baseline["T"] = baseline["C"]
    choices, candidates = menu(pool, ballot, rows)
    records = {}
    reason = "joint"
    fallback = pool["kind"] == "contraction" or any(x["features"] is None for x in candidates)
    if fallback:
        # The frozen matrix score compares K and column windows. For opaque programs
        # retain the reviewed prior instead of assigning zero to unknown work.
        reason = "affine_contraction" if pool["kind"] == "contraction" else "incomplete_counters"
        if pool["kind"] == "contraction" and "affine_guard" in pool["common"] and "affine" in model:
            from . import affine_cost24

            key, values = affine_cost24.choose(pool, ballot, model["affine"])
            records = {k: {cost19.greedy(rows[k]): x} for k, x in values.items()}
            baseline["C"] = (key, cost19.greedy(rows[key]))
    else:
        records = scores(candidates, model)

        def score(t):
            return records[t[0]][t[1]]

        def select(guard, subset):
            best = min(subset, key=score)
            return best if score(guard) - score(best) > model["margin"] else guard

        for role, guard in [("R", "W"), ("M", "F")]:
            k = baseline[guard][0]
            baseline[role] = select(baseline[guard], [(k, p) for p in choices[k]])
        baseline["C"] = select(baseline["W"], [(k, p) for k in choices for p in choices[k]])
    k = baseline["C"][0]
    baseline["G"] = (k, cost19.greedy(rows[k]))
    # V: remove matrix-window changes. D: add nothing but matrix-window changes to W.
    baseline["V"] = baseline["W"] if pool["kind"] == "contraction" else baseline["C"]
    baseline["D"] = baseline["C"] if pool["kind"] == "contraction" else baseline["W"]
    # Keep the submitted contraction geometry on both sides of the vector-only comparison.
    # No new candidate, timing input, or source identifier is introduced by these controls.
    baseline["B"] = baseline["F"] if pool["kind"] == "contraction" else baseline["W"]
    baseline["H"] = baseline["F"] if pool["kind"] == "contraction" else baseline["C"]
    assert baseline["W"] == (wkey, cost19.greedy(rows[wkey]))
    from . import policy23

    baseline.update(policy23.previous_controls(pool, rows, cost19.ORDER, wkey))
    if "prior27" in model:
        if fallback:
            baseline["E"] = baseline["C"]
        else:
            raw27 = scores(candidates, model["prior27"])
            estimate27 = lambda t: raw27[t[0]][t[1]]
            key27 = min(((k, p) for k in choices for p in choices[k]), key=estimate27)
            ref27 = baseline["W"]
            baseline["E"] = (
                key27
                if estimate27(ref27) - estimate27(key27) > model["prior27"]["margin"]
                else ref27
            )
    if "once" in model:
        # Counterfactual on exactly the same menu with the one-head ridge coefficients.
        if fallback:
            baseline["O"] = baseline["C"]
        else:
            fitted = scores(candidates, model["once"])
            estimate = lambda t: fitted[t[0]][t[1]]
            best = min(((k, p) for k in choices for p in choices[k]), key=estimate)
            guard = baseline["W"]
            baseline["O"] = (
                best if estimate(guard) - estimate(best) > model["once"]["margin"] else guard
            )
    return baseline, dict(
        reason=reason,
        log_scores=records,
        geometries=len(rows),
        plans=len(candidates),
        unique=len({c["identity"] for c in candidates}),
        choices=choices,
    )
