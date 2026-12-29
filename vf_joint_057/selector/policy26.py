"""Extend existing vector menus with native fused capacity certificates.
No time, source labels, or measurement outcomes enter this routine.
"""

from math import ceil, prod, log, log2
from .frontier26 import digest, propose, extend


def legacy_cost(pool, item):
    """Independently reproduce the earlier analytic schedule for the new geometries."""
    q = pool["info"]
    cores = pool["cores"]
    tasks = prod(item["grid"])
    waves = ceil(tasks / cores)
    if pool["kind"] == "independent":
        w = item["width"]
        work = max(q["streams"] * w / 128, (q["work"] + 3 * q["heavy"]) * w / 64)
        return log(waves * (80 + work) * 1.25)
    f = item["f"]
    parts = [ceil(v / 64) for v in q["sizes"]]
    penalty = (2 if item["mask"] else 11) * sum(
        x for x, k in zip(parts, q["excludable"], strict=True) if k
    )
    if pool["kind"] == "shared":
        length = parts[0]
        n = len(parts)
        cost = (
            156
            + 68 * n
            + q["shared"] * length
            + f * (length * (q["points"] + 2 * n + 2 * q["inputs"] + 2) + penalty)
        )
        return log(waves * cost)
    assert pool["kind"] == "reduction" and q["independent"]
    cost = 110 + (196 if q["scalar"] else 96 * len(parts)) + f * (4 * sum(parts) + penalty)
    load = min(cores, tasks) * 32 / f if q["scalar"] else 0
    return log(waves * cost + load)


def effective(pool, ballot, pairs, proof):
    proposed = propose(pool, pairs)
    if not proposed:
        assert proof is None
        return pool, ballot
    assert [x["proposal"] for x in proof["entries"]] == proposed
    expanded = extend(pool, proposed)
    assert proof["space"] == expanded["space"]
    rejected = list(ballot["rejected"])
    vals = dict(ballot["log_cost"])
    assert "previous_wave" not in pool["common"]
    expanded["common"] = dict(pool["common"], previous_wave=ballot["choices"]["W"]["key"])
    expanded["space"] = digest({k: v for k, v in expanded.items() if k != "space"})
    for entry in proof["entries"]:
        item = entry["proposal"]["item"]
        k = item["key"]
        assert k not in vals and k not in rejected
        if "rejection" in entry:
            j = entry["rejection"]
            assert j["key"] == k and j["space"] == proof["space"]
            assert j["reason"] == "capacity" and j["required_bits"] > j["available_bits"] > 0
            rejected.append(k)
        else:
            assert len(entry["sha"]) == 64
            vals[k] = legacy_cost(expanded, item)
    active = [x for x in expanded["items"] if x["key"] not in rejected]
    assert {x["key"] for x in active} == set(vals)
    first = active[0]
    size = lambda x: x["width"] if "width" in x else x["f"]

    def wave(x):
        steps = ceil(prod(x["grid"]) / pool["cores"])
        delta = abs(log2(size(x) / size(first))) if pool["kind"] == "independent" else size(x)
        return steps, delta, -int(x.get("mask", False))

    chosen = min(active, key=wave)
    largest = max(active, key=lambda x: (size(x), int(x.get("mask", False))))
    best = min(active, key=lambda x: vals[x["key"]])
    gain = vals[first["key"]] - vals[best["key"]]
    choices = dict(F=first, W=chosen, A=largest, C=best if gain > log(1.05) else first)
    updated = dict(
        space=expanded["space"],
        shared_pool=digest(sorted(vals)),
        rejected=sorted(rejected),
        choices=choices,
        log_cost=vals,
        estimated_gain_log=gain,
    )
    return expanded, updated
