"""Policy over iteration spaces. The measurement harness supplies no labels or times.

A greedy original-geometry partition is the no-model ablation. The joint
controller can move a mask to a producer, fuse adjacent rows or neighbouring
contraction fragments, or retain the original domains. H is a second,
aggressive, fixed-width control to separate legality from ranking.
"""

import math
from .axis19 import reductions
from . import row19, dot19, cube_cost
from math import ceil, prod

LIMIT = 248 * 1024
ORDER = (
    "staged",
    "chain",
    "reduce-pre",
    "reduce-post",
    "pressure-split",
    "sink",
    "offset",
    "replay",
    "bundle",
)


def greedy(decision):
    objs = decision["objects"]
    valid = [k for k in ORDER if objs.get(k, {}).get("legal")]
    return max(valid, key=lambda k: objs[k]["transforms"] or 0, default="p0")


def row_descriptor(grid, red, shape, original, tensors, masked=False):
    if shape is None:
        return [1]
    # Programs cannot cross a partially covered row. Check every recorded call
    # and actual pointer alias classes, not just static pointer types.
    count = grid[0]
    n = shape["width"]
    mapping = {int(k[4:]): n * count for k in shape["matrix"]}
    mapping[int(shape["ptr"][4:])] = count * (n if shape.get("output") == "matrix" else 1)
    if not storage_ok(tensors, mapping, int(shape["ptr"][4:])):
        return [1]
    peaks = [v["features"].get("peak_ub_bytes") for v in original["objects"].values()]
    if not peaks or any(type(x) is not int or x <= 0 for x in peaks):
        return [1]
    ub = max(peaks)
    # Screening estimate only. Factoring the unordered-lane predicate avoids
    # two i32 work arrays in the original lowering. Admit at most 25% credit.
    # All admitted programs still go through the native allocator and verifier.
    if masked and any(a["op"] in ("maxnumf", "minnumf") for a in red):
        ub -= min(8 * n, ub // 4)
    return [1] + [b for b in (2, 4, 8, 16) if count % b == 0 and b * n <= 4096 and b * ub < LIMIT]


def storage_ok(tensors, require, out):
    if not tensors:
        return False
    for call in tensors:
        if any(
            k >= len(call) or not call[k] or call[k][0] != n or not call[k][1]
            for k, n in require.items()
        ):
            return False
        if any(call[k][2] == call[out][2] for k in require if k != out):
            return False
    return True


def matrix_allowed(d, tensors):
    m, n, k = d["m"], d["n"], d["k"]
    require = {d["lhs"]: m * k, d["rhs"]: k * n, d["out"]: m * n}
    require.update({i: n if kind == "column" else m * n for i, kind in d["extras"]})
    return storage_ok(tensors, require, d["out"])


def rank_reductions(text, grid, original, tensors, cores):
    red = reductions(text)
    if not red:
        return
    shape = row19.describe(text, grid)
    unmasked = row_descriptor(grid, red, shape, original, tensors)
    factors = row_descriptor(grid, red, shape, original, tensors, True)
    scalar = bool(shape and shape.get("output") != "matrix")
    liftable = [r for r in red if r["op"] in ("maxnumf", "minnumf")]
    elems = sum(prod(r["shape"]) for r in red)
    chunks = sum(ceil(prod(r["shape"]) / 64) for r in red)
    lifted_chunks = sum(ceil(prod(r["shape"]) / 64) for r in liftable)
    if not lifted_chunks and len(factors) == 1:
        return
    items = []
    for f in factors:
        for mask in [False, True] if lifted_chunks else [False]:
            if not mask and f not in unmasked:
                continue
            groups = prod(grid) // f
            # The direct maxnum/minnum lowering issues extra integer-vector
            # detection and UB materializations. A factored mask has a compare
            # and select. Independent rows share scalar tail work.
            passes = 11 if not mask else 2
            dispatch = 110 + int(scalar) * 196 + int(bool(shape) and not scalar) * 96 * len(red)
            work = (4 * chunks + lifted_chunks * passes) * f
            waves = ceil(groups / cores)
            occupancy = groups / (cores * waves)
            # Small scalar outputs contend for the same aligned output line.
            stores = min(cores, groups) * 32 / f if scalar else 0.0
            service = waves * (dispatch + work) + stores
            items.append(
                dict(
                    pack=f,
                    mask=mask,
                    programs=groups,
                    waves=waves,
                    issue=dispatch,
                    vector=work,
                    store=stores,
                    occupancy=occupancy,
                    cost=service,
                )
            )
    # Pure plans are retained for the reference even when expansion wins.
    best = min(items, key=lambda p: p["cost"])
    static = next(
        item
        for item in items
        if item["pack"] == max(factors) and item["mask"] == bool(lifted_chunks)
    )
    selected = best if best["cost"] < items[0]["cost"] * 0.95 else items[0]
    return dict(
        kind="reduction",
        terms=red,
        options=items,
        chosen=selected,
        fixed=static,
        elements=elems,
        shape=shape,
    )


def decide(text, grid, original, previous, hardware, tensors, knobs):
    """Only the initial TTIR, geometry, hardware and compiler evidence are used."""
    assert original["cores"] == hardware["vector_core_count"]
    if original["guarded"]:
        return dict(kind="anchor", reason="frontend guard")
    m = dot19.single_dot(text, grid)
    if m and knobs and matrix_allowed(m, tensors):
        r = cube_cost.predict(m, hardware["cube_core_count"])
        fixed = next(
            (q for q in r["choices"] if q["bn"] == m["bn"] and q["bk"] == 256), r["choices"][0]
        )
        return dict(
            kind="contraction",
            structure=m,
            knobs=knobs,
            options=r["choices"],
            chosen=r["proposed"],
            fixed=fixed,
            score_ratio=r["predicted_gain"],
        )
    red = rank_reductions(text, grid, original, tensors, hardware["vector_core_count"])
    if red:
        return red
    if previous["selected"] == "alternative":
        old = previous["geometry"]["original"]
        new = previous["geometry"]["proposed"]
        # A wave reduction must also pay for extra scheduling and lost buffering.
        # Do not split a single-wave map into underoccupied smaller programs.
        penalty = 1.25 if previous["single_buffer"] else 1.05
        accept = old["waves"] > new["waves"] and previous["predicted_ratio"] > penalty
        return dict(
            kind="program",
            before=old,
            after=new,
            ratio=previous["predicted_ratio"],
            buffer_penalty=penalty,
            chosen="J" if accept else "M",
        )
    return dict(kind="anchor", reason="native or insufficient independent-axis evidence")


def requests(plan, grid):
    """Distinct compile requests. Never suppress a selected fallback silently."""
    keys = {}
    for name in ["chosen", "fixed"]:
        if plan["kind"] == "reduction":
            x = plan[name]
            if x["mask"] or x["pack"] != 1:
                keys[name] = dict(
                    pack=x["pack"],
                    mask=x["mask"],
                    grid=[grid[0] // x["pack"], *grid[1:]],
                    kind="reduction",
                )
        if plan["kind"] == "contraction":
            d = plan["structure"]
            x = plan[name]
            if (x["bn"], x["bk"]) != (d["bn"], d["bk"]):
                keys[name] = dict(
                    bn=x["bn"],
                    bk=x["bk"],
                    grid=[grid[0], ceil(d["n"] / x["bn"]), 1],
                    kind="contraction",
                )
    return keys
