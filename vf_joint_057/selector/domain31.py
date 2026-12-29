"""Two independent pre-ranking legality checks, shared by every workload.
No identities, observations of runtime latency, model weights or user prompts enter these predicates.
"""

import re, hashlib, json
from math import prod, log


def digest(d):
    return hashlib.sha256(
        json.dumps(
            d, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


SSA = r"%[\w.$-]+(?:#[0-9]+)?"
NODE = re.compile(r"^\s*(" + SSA + r')(?::[0-9]+)?\s*=\s*"?([\w.]+)"?\s*(.*)$')


def sensitive(text):
    """A reduction is narrowed, and the rounded result then participates in arithmetic.
    Track individual SSA edges. A cast just before a store does not meet this criterion.
    """
    tags = {}
    stores = []
    inside = None
    for raw in text.splitlines():
        line = raw.split(" loc(")[0].strip()
        if inside is not None:
            if line.startswith("})"):
                if re.search(r"(?:bf|f)(?:16|32|64)\b", line):
                    tags[inside] = 1
                inside = None
            continue
        m = NODE.match(line)
        if not m:
            if line.startswith("tt.store "):
                ids = re.findall(SSA, line)
                if len(ids) > 1:
                    stores.append(tags.get(ids[1], 0))
            continue
        name, op, args = m.groups()
        if op == "tt.reduce":
            inside = name
            continue
        bits = 0
        for x in re.findall(SSA, args.split(" : ")[0]):
            bits |= tags.get(x, 0)
        if op == "arith.truncf" and bits & 1:
            bits |= 2
        if bits & 2 and (
            op.startswith("math.")
            or op
            in {
                "arith.addf",
                "arith.subf",
                "arith.mulf",
                "arith.divf",
                "arith.remf",
                "arith.maximumf",
                "arith.minimumf",
                "arith.maxnumf",
                "arith.minnumf",
            }
        ):
            bits |= 4
        tags[name] = bits
    if inside is not None:
        raise ValueError("unclosed reduction in the launch certificate")
    return any(v & 4 for v in stores)


def guard(text, auto):
    rejected = {}
    for k, row in auto.items():
        q = row["objects"]["offset"]["features"]
        n = prod(row["grid"])
        # Only the new automatic-buffer experiment changes this allocation regime.
        # Keep one vector region per logical program until overlap can be proved safe.
        if q["vf_calls"] != n:
            rejected[k] = [q["vf_calls"], n]
    return dict(preserve_iteration=sensitive(text), auto_veto=rejected)


def project(pool, ballot, cert):
    origin = pool["items"][0]
    skip = set(cert["auto_veto"])
    if cert["preserve_iteration"]:
        for t in pool["items"]:
            if (
                t["grid"] != origin["grid"]
                or t.get("f", 1) != origin.get("f", 1)
                or t.get("mask", False) != origin.get("mask", False)
            ):
                skip.add(t["key"])
    costs = ballot["log_cost"]
    drop = skip.intersection(costs)
    if not drop:
        return pool, ballot
    assert origin["key"] not in drop and pool["kind"] != "contraction"
    available = [t for t in pool["items"] if t["key"] not in drop]
    clean = {k: v for k, v in pool.items() if k != "space"}
    clean["items"] = available
    if clean["common"].get("previous_wave") in drop:
        assert cert["preserve_iteration"]
        clean["common"] = dict(clean["common"], previous_wave=origin["key"])
    sub = dict(space=digest(clean), **clean)
    vals = {k: v for k, v in costs.items() if k not in drop}
    active = [x for x in available if x["key"] in vals]
    assert len(active) == len(vals)
    old = ballot["choices"]
    assert old["F"] == origin
    wave = old["W"]
    if wave["key"] in drop:
        assert cert["preserve_iteration"] and all(x["grid"] == origin["grid"] for x in active)
        wave = origin
    largest = max(active, key=lambda x: (x.get("f", x.get("width", 0)), int(x.get("mask", False))))
    best = min(active, key=lambda x: vals[x["key"]])
    gain = vals[origin["key"]] - vals[best["key"]]
    choices = dict(F=origin, W=wave, A=largest, C=best if gain > log(1.05) else origin)
    assert set(choices) == set(old)
    b = dict(
        ballot,
        space=sub["space"],
        shared_pool=digest(sorted(vals)),
        log_cost=vals,
        choices=choices,
        estimated_gain_log=gain,
    )
    return sub, b


def admit(bank, text, asserted):
    records = {k: bank.rows[k] for k in bank.identity.get("automatic30", {})}
    proof = guard(text, records)
    assert proof == asserted
    pool, ballot = project(bank.pool, bank.ballot, proof)
    bank.rows = {k: v for k, v in bank.rows.items() if k in ballot["log_cost"]}
    bank.pool, bank.ballot = pool, ballot
    bank.identity.update(pool=pool["space"], survivors=ballot["shared_pool"], domain31=proof)
    assert set(bank.rows) == set(ballot["log_cost"])


def effective(record, model):
    from . import ledger30

    prev = ledger30.effective({k: v for k, v in record.items() if k != "extra31"}, model)
    pool, ballot = project(prev["pool"], prev["ballot"], record["extra31"])
    refs = {k: v for k, v in prev["items"].items() if k in ballot["log_cost"]}
    assert set(refs) == set(ballot["log_cost"])
    return dict(prev, pool=pool, ballot=ballot, items=refs, extra31=record["extra31"])
