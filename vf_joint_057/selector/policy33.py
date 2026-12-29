"""Reconstruct the unordered input features and the unchanged static control for fully covered maps."""

from math import ceil, prod, log, log2
from . import domain31, policy30
from .buffer30 import extend, digest


def effective_pool(pool, ballot, proof):
    if proof is None:
        return pool, ballot
    assert pool["kind"] == "independent" and proof["entries"]
    proposed = [e["proposal"] for e in proof["entries"]]
    assert proof["space"] == extend(pool, proposed)["space"]
    retained = []
    vals = dict(ballot["log_cost"])
    rejected = list(ballot["rejected"])
    for e in proof["entries"]:
        item = e["proposal"]["item"]
        key = item["key"]
        assert digest({k: v for k, v in item.items() if k != "key"}) == key
        assert item["mask_free"] and not item["single"] and key not in vals and key not in rejected
        if "rejection" in e:
            q = e["rejection"]
            assert q["space"] == proof["space"] and q["key"] == key and q["reason"] == "capacity"
            assert q["required_bits"] > q["available_bits"] > 0
            rejected.append(key)
        elif not e["admitted"]:
            assert len(e["sha"]) == 64
            continue
        else:
            assert len(e["sha"]) == 64
            vals[key] = policy30.legacy_cost(pool, item)
        retained.append(e["proposal"])
    result = extend(pool, retained)
    menu = [t for t in result["items"] if t["key"] not in rejected]
    assert {t["key"] for t in menu} == set(vals)
    first = menu[0]

    # Ordered ties favour the original, non-rewritten schedule, as in VF-031.
    def waves(t):
        return ceil(prod(t["grid"]) / pool["cores"]), abs(log2(t["width"] / first["width"]))

    wave = min(menu, key=waves)
    largest = max(menu, key=lambda t: t["width"])
    best = min(menu, key=lambda t: vals[t["key"]])
    gain = vals[first["key"]] - vals[best["key"]]
    choices = dict(F=first, W=wave, A=largest, C=best if gain > log(1.05) else first)
    assert wave == ballot["choices"]["W"] and first == ballot["choices"]["F"]
    updated = dict(
        space=result["space"],
        shared_pool=digest(sorted(vals)),
        rejected=sorted(rejected),
        choices=choices,
        log_cost=vals,
        estimated_gain_log=gain,
    )
    return result, updated


def effective(record, model):
    earlier = domain31.effective({k: v for k, v in record.items() if k != "extra33"}, model)
    proof = record["extra33"]
    if proof is None:
        return earlier
    pool, ballot = effective_pool(earlier["pool"], earlier["ballot"], proof)
    refs = dict(earlier["items"])
    for e in proof["entries"]:
        if e.get("admitted", False):
            key = e["proposal"]["item"]["key"]
            assert key not in refs
            refs[key] = dict(sha=e["sha"], branch=e["branch"])
    assert set(refs) == set(ballot["log_cost"])
    return dict(earlier, pool=pool, ballot=ballot, items=refs, extra33=proof)
