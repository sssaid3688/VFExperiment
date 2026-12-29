"""Offer auto-buffering to a multiwave, previously single-buffered tile.
Keep the legal domain, arithmetic, masking and launch grid unchanged.
"""

import hashlib, json, math


def digest(v):
    return hashlib.sha256(
        json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def propose(record):
    pool = record["pool"]
    if pool["kind"] not in ("independent", "reduction", "shared"):
        return []
    items = list(pool["items"])
    blocked = set(record["ballot"]["rejected"])
    extra = record.get("extra26")
    if extra:
        for entry in extra["entries"]:
            item = entry["proposal"]["item"]
            items.append(item)
            if "rejection" in entry:
                blocked.add(item["key"])

    def shape(v):
        return tuple(v["grid"]), v.get("mask", False)

    exists = {shape(v) for v in items if not v["single"]}
    result = []
    for t in items:
        if not t["single"] or t["key"] in blocked or math.prod(t["grid"]) <= pool["cores"]:
            continue
        address = shape(t)
        if address in exists:
            continue
        exists.add(address)
        u = {k: v for k, v in t.items() if k not in ("key", "alternate_for", "single")}
        assert set(u) in ({"grid", "width"}, {"grid", "mask", "f"})
        u["single"] = False
        result.append(dict(item=dict(key=digest(u), **u), parent=t["key"]))
    return result


def extend(pool, proposals):
    if not proposals:
        return pool
    obj = {k: v for k, v in pool.items() if k != "space"}
    obj["items"] = obj["items"] + [t["item"] for t in proposals]
    assert len({t["key"] for t in obj["items"]}) == len(obj["items"])
    return dict(space=digest(obj), **obj)
