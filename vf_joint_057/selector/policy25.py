"""Expand the same joint window space on legal CUBE-to-VECTOR epilogues."""

import math
from . import epilogue25, matrixscore23
from .policy23 import digest, make_tag


def extended(pool, old, ticket, model):
    assert epilogue25.applies(pool) and not old["rejected"]
    desc = pool["info"]
    all_options = epilogue25.candidates(pool)
    rejected = []
    for refusal in ticket["veto"]:
        t = refusal["item"]
        assert t in all_options and t not in rejected
        assert not any((t["bn"], t["bk"]) == (o["bn"], o["bk"]) for o in pool["items"])
        assert refusal["evidence"]
        for evidence in refusal["evidence"]:
            assert evidence["reason"] == "unsupported_host_lowering"
            attempts = evidence["attempts"]
            assert len(attempts) >= 2 and len({tuple(v[0]) for v in attempts}) == 1
        rejected.append(t)
    options = [t for t in all_options if t not in rejected]
    proofs = ticket["case"]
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
