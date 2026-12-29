"""Uniform structural selection rules added to the repriced VF candidate menu.

No timing records, labels, model names, event order or benchmark identifiers.
The vector ranker is common to all candidates with complete VF counters.
A plain contraction uses its own affine resource proof and feature vector.
"""

import math, hashlib, json
from . import affine23, matrixscore23


def digest(r):
    return hashlib.sha256(
        json.dumps(r, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def offset_keys(pool, sinks):
    return [
        q["key"]
        for q in pool["items"]
        if q["key"] in sinks and (q.get("single", False) or math.prod(q["grid"]) <= pool["cores"])
    ]


def make_tag(meta, proved):
    if proved:
        meta = dict(meta, proved=True)
    return dict(meta, key=digest(meta))


def extended(pool, old, proofs, model):
    assert affine23.applies(pool) and not old["rejected"]
    desc = pool["info"]
    options = affine23.candidates(pool)
    original = {(q["bn"], q["bk"]): q for q in pool["items"]}
    assert len(options) == len(proofs)
    entries = []
    for item, certificate in zip(options, proofs, strict=True):
        parent = original.get((item["bn"], item["bk"]))
        raw = make_tag(item, False)
        if parent is not None:
            assert digest(parent) == digest(raw)
        assert certificate["item"] == item
        assert certificate["previous"] == (parent["key"] if parent is not None else None)
        assert ("proved" in certificate) == bool(certificate["proof"]["actions"])
        entries.append(raw)
        if "proved" in certificate:
            entries.append(make_tag(item, True))
    tags = {q["key"]: q for q in entries}
    assert len(tags) == len(entries) and digest(entries[0]) == digest(pool["items"][0])

    def waves(t):
        return math.ceil(math.prod(t["grid"]) / pool["cores"])

    # Hold the unlearned wave policy constant while growing the set. Prefer a
    # certificate if the grid is identical, without consulting latency.
    def suffix(t):
        return abs(t["bk"] - 256), not t.get("proved", False)

    wave = min(entries, key=lambda t: (waves(t), t["bn"], *suffix(t)))
    largest = min(entries, key=lambda t: (-t["bn"], *suffix(t)))
    reference = [t for t in entries if (t["bn"], t["bk"]) == (128, 256)]
    guard = min(reference, key=suffix) if reference else wave
    values = {
        t["key"]: matrixscore23.predict(
            dict(desc, bn=t["bn"], bk=t["bk"]), t.get("proved", False), pool["cores"], model
        )
        for t in entries
    }
    assert all(math.isfinite(a) for a in values.values())
    best = min(entries, key=lambda t: values[t["key"]])
    gain = values[guard["key"]] - values[best["key"]]
    chosen = best if gain > model["margin"] else guard
    shared = dict(
        pool["common"], previous_wave=old["choices"]["W"]["key"], affine_guard=guard["key"]
    )
    raw = dict(kind=pool["kind"], cores=pool["cores"], items=entries, info=desc, common=shared)
    body = dict(raw, space=digest(raw))
    vote = dict(
        space=body["space"],
        shared_pool=digest(sorted(tags)),
        rejected=[],
        choices=dict(F=entries[0], A=largest, W=wave, C=chosen),
        log_cost=values,
        estimated_gain_log=gain,
    )
    return body, vote


def previous_controls(pool, rows, order, wkey):
    first = pool["items"][0]["key"]
    previous = pool["common"].get("previous_wave", wkey)
    previous24 = previous if pool["kind"] == "contraction" and pool["common"]["mixed"] else wkey
    original_wave = wkey if pool["kind"] == "contraction" else previous
    if pool["kind"] != "contraction":
        previous24 = original_wave
    controls = {}
    for role, key, blocked in (
        ("N", previous, ("sink", "offset")),
        ("J", first, ("sink", "offset")),
        ("Q", previous, ("offset",)),
        ("Y", first, ("offset",)),
        ("I", first, ()),
        ("K", previous24, ()),
        ("L", first, ()),
        ("U", previous24, ()),
    ):
        blocked = (*blocked, "bundle") if role in ("L", "U") else (*blocked, "replay", "bundle")
        d = rows[key]["objects"]
        choices = [p for p in order if p not in blocked and d.get(p, {}).get("legal")]
        controls[role] = (key, max(choices, key=lambda p: d[p]["transforms"] or 0, default="p0"))
    candidates = rows[original_wave]["objects"]
    choices = [p for p in order if candidates.get(p, {}).get("legal")]
    controls["Z"] = (
        original_wave,
        max(choices, key=lambda p: candidates[p]["transforms"] or 0, default="p0"),
    )
    return controls
