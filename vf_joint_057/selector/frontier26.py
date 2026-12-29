"""Try exactly one more regular doubling when finalized fused UB occupancy permits.
The estimate only proposes a compilation. Existing ABI, capacity and numerical checks still apply.
"""

import hashlib, json, math


def digest(v):
    return hashlib.sha256(
        json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def propose(pool, pairs):
    kind = pool["kind"]
    info = pool["info"]
    if kind not in ("independent", "reduction", "shared") or (
        kind != "independent" and not info["independent"]
    ):
        return []
    axis = info.get("axis", 0)
    existing = {(tuple(r["grid"]), r.get("mask", False)) for r in pool["items"]}
    candidates = {}
    for t in pool["items"]:
        k = t["key"]
        if k not in pairs or (not t["single"] and math.prod(t["grid"]) > pool["cores"]):
            continue
        grid = list(t["grid"])
        if grid[axis] % 2:
            continue
        grid[axis] //= 2
        mask = t.get("mask", False)
        address = (tuple(grid), mask)
        if address in existing:
            continue
        metric = pairs[k]["8"]
        ub = metric["features"]["peak_ub_bytes"] or 0
        if not metric["legal"] or not metric["weighted"] or not 0 < ub * 2 <= 248 * 1024:
            continue
        if kind == "independent":
            w = t["width"] * 2
            if (
                w > 32768
                or axis
                and grid[axis] == 1
                or math.prod(grid) * w != math.prod(pool["items"][0]["grid"]) * info["width"]
            ):
                continue
            shape = dict(width=w)
        else:
            if t["f"] >= 16 or max(info["sizes"]) * t["f"] * 2 > 32768:
                continue
            shape = dict(f=2 * t["f"], mask=mask)
        # Two buffer variants can share the same new single-buffer proposal.
        item = dict(grid=grid, single=True, **shape)
        entry = dict(item=dict(key=digest(item), **item), parent=k, bytes=ub, ir=metric["ir"])
        if address not in candidates or (ub, k) < (
            candidates[address]["bytes"],
            candidates[address]["parent"],
        ):
            candidates[address] = entry
    return [candidates[a] for a in sorted(candidates)]


def extend(pool, extra):
    if not extra:
        return pool
    r = {k: v for k, v in pool.items() if k != "space"}
    r["items"] = r["items"] + [meta["item"] for meta in extra]
    assert len(set(x["key"] for x in r["items"])) == len(r["items"])
    return dict(space=digest(r), **r)
