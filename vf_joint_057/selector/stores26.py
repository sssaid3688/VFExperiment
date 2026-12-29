"""For a mixed matrix kernel require a proof of the output domain for every additional window.
Every legacy object stays. Certification uses the TTIR store and the launch domain only.
"""

from math import ceil, prod
from .frontier26 import digest


def accept(proof, original, expanded, ballot, margin):
    keys = {t["key"] for t in original["items"]}
    assert expanded["kind"] == "contraction" and expanded["common"]["mixed"]
    # The matrix verifier has already reconstructed the affine proof from source.
    # A load-only simplification cannot justify an enlarged output store.
    admitted = set()
    for t in proof["case"]:
        if "proved" in t and any(
            a["kind"] == "store" and a["new"].startswith("tt.store ") and a["premises"]
            for a in t["proof"]["actions"]
        ):
            admitted.add((t["item"]["bn"], t["item"]["bk"]))
    entries = [
        t
        for t in expanded["items"]
        if t["key"] in keys or (t.get("proved") and (t["bn"], t["bk"]) in admitted)
    ]
    ids = {t["key"] for t in entries}
    assert (
        keys <= ids and entries[0]["key"] == original["items"][0]["key"] and not ballot["rejected"]
    )
    score = {t["key"]: ballot["log_cost"][t["key"]] for t in entries}
    suffix = lambda t: (abs(t["bk"] - 256), not t.get("proved", False))
    W = min(entries, key=lambda t: (ceil(prod(t["grid"]) / expanded["cores"]), t["bn"], *suffix(t)))
    A = min(entries, key=lambda t: (-t["bn"], *suffix(t)))
    cand = [t for t in entries if t["bn"] == 128 and t["bk"] == 256]
    ref = min(cand, key=suffix) if cand else W
    best = min(entries, key=lambda t: score[t["key"]])
    gain = score[ref["key"]] - score[best["key"]]
    C = best if gain > margin else ref
    common = dict(expanded["common"], affine_guard=ref["key"])
    assert common["previous_wave"] in keys
    raw = {k: v for k, v in expanded.items() if k != "space"}
    raw.update(common=common, items=entries)
    pool = dict(raw, space=digest(raw))
    active = dict(
        space=pool["space"],
        shared_pool=digest(sorted(ids)),
        rejected=[],
        choices=dict(F=entries[0], W=W, A=A, C=C),
        log_cost=score,
        estimated_gain_log=gain,
    )
    return pool, active, sorted(set(ballot["log_cost"]) - ids)
