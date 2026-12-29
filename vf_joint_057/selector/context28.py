"""Compute relative work for the code versions at a single launch geometry.
No operator labels, schedule names or tuned shape thresholds enter the scorer.
"""

from math import fsum, isfinite

KEYS = "total_ub total_vf total_sync total_loops total_compute total_casts total_scalar_transfer live_log alu_path sfu_path".split()


def relative(group):
    # A geometry shares the grid, ownership and buffering. Its legal implementations
    # differ in traffic, evaluation work and barriers. Use the group as a reference
    # so that the scorer can detect duplicated arithmetic at small UB footprints.
    fields = {}
    for k in KEYS:
        col = [x[k] for x in group]
        fields[k] = (min(col), max(col), col[0])
    g = group[0]
    workload = {
        "constant": 1.0,
        "tile": g["op27_width"],
        "turns": g["op27_ramp"],
        "fill": g["op27_active"],
        "rows": g["op27_pack"],
        "width": g["op27_critical"],
        "narrow": g["short_output"],
        "reduction": g["total_reduce"],
        "single": g["single"],
    }
    out = []
    for j, x in enumerate(group):
        d = {}
        for order, k in enumerate(KEYS):
            lo, hi, base = fields[k]
            val = x[k]
            domin = val - lo
            step = val - base
            d[k + "_up"] = max(step, 0.0)
            d[k + "_down"] = min(step, 0.0)
            d[k + "_upper"] = (hi - lo) * domin
            d[k + "_loss"] = domin / (0.125 + hi - lo)
            for label, y in workload.items():
                d[k + "_" + label] = domin * y
            for other in KEYS[:order]:
                # Product of relative service demands lets the ranker distinguish
                # congestion on one resource from simultaneous pressure on two.
                d[k + "_" + other] = domin * (x[other] - fields[other][0])
        for label, y in workload.items():
            d["alternative_" + label] = float(j != 0) * y
        assert all(map(isfinite, d.values()))
        out.append({"rel28_" + k: v for k, v in d.items()})
    return out


def enrich(candidates):
    index = {}
    for j, x in enumerate(candidates):
        index.setdefault(x["key"], []).append(j)
    added = [None] * len(candidates)
    for g, ids in index.items():
        for j, q in zip(ids, relative([candidates[t]["features"] for t in ids]), strict=True):
            added[j] = q
    return added


def score(candidates, model):
    from . import throughput27

    original = throughput27.score(candidates, model)
    if not model.get("relative28"):
        return original
    extra = enrich(candidates)
    local = model["relative28"]
    groups = {}
    for item, add in zip(candidates, extra, strict=True):
        x = item["features"] | add
        s = fsum(x[n] * w for n, w in zip(local["features"], local["coef"], strict=True))
        groups.setdefault(item["key"], {})[item["plan"]] = s
    result = {}
    for k, r in groups.items():
        base = min(original[k].values())
        floor = min(r.values())
        result[k] = {p: base + (v - floor) for p, v in r.items()}
    return result
