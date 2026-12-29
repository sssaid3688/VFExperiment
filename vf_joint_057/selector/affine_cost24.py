"""One static affine window cost for every certified contraction, independently of its caller."""

from math import ceil, log1p, log, fsum, isfinite
from . import matrixscore23


def features(d, proved, cores):
    classic = matrixscore23.features(d, proved, cores)
    m, n, k, h, w, r = (d[t] for t in ("m", "n", "k", "bm", "bn", "bk"))
    tiles = ceil(m / h) * ceil(n / w)
    waves = ceil(tiles / cores)
    turns = ceil(k / r)
    pressure = (h + w) * r * 2 / 65536.0
    coverage = tiles / (waves * cores)
    # Bytes touched once vs. per tile. All operands and results use the same FP16 ABI.
    unshared = 2 * (m * k + k * n + m * n)
    tiled = 2 * tiles * ((h + w) * turns * r + h * w)
    transfer = log1p(unshared / 2**24)
    payload = log1p(tiled / 2**24)
    stream = log1p(waves * turns * (w + h) * r / 32768)
    serial = log1p(waves * turns)
    critical = log1p(waves * h * w * turns * r / 2**20)
    waste = log(waves * cores / tiles)
    partial = 1 - m / (ceil(m / h) * h)
    tower = log1p(h / 16)
    reads = log1p(n * k / 2**24)
    depth = log1p(r / 64)
    width = log1p(w / 64)
    aligned = float(k % r == 0 and n % w == 0)
    proof = float(proved)
    features = dict(
        work=stream,
        compute=critical,
        bytes=payload,
        issue=serial,
        traffic=reads,
        shared=tiled / unshared,
        pruned=proof * aligned,
        capacity=pressure,
        height=tower,
        overrun=1.0 - coverage,
        busy=float(waves > 1),
        tail=waste,
        register=log1p(h * w / 4096.0),
        region=log1p(tiles),
        partial=partial,
        steps=log1p(turns),
        address=(1.0 - proof * aligned) * serial,
        mem=max(stream, critical),
        remainder=(1.0 - coverage) * critical,
    )
    for dim, x in dict(
        large=transfer,
        payload=payload,
        repeated=log1p(tiled / unshared),
        unaligned=1 - aligned,
        ramp=partial,
        latency=serial,
        spare=1.0 - coverage,
        rows=tower,
        sharing=log1p(ceil(m / h)),
    ).items():
        for term, val in dict(
            width=width,
            depth=depth,
            overhead=pressure,
            launch=log1p(waves),
            tail=waste,
            issue=serial,
            cert=proof,
            service=stream,
            loss=float(waves > 1),
        ).items():
            features[dim + "_" + term] = x * val
    assert all(isfinite(v) for v in features.values())
    return classic | {"af_" + k: x for k, x in features.items()}


def score(d, proved, cores, model):
    x = features(d, proved, cores)
    value = fsum(x[k] * c for k, c in zip(model["features"], model["coef"], strict=True))
    assert isfinite(value)
    return value


def choose(pool, ballot, model):
    assert pool["kind"] == "contraction" and "affine_guard" in pool["common"]
    start = ballot["choices"]["W"]["key"]
    cost = {
        q["key"]: score(
            dict(pool["info"], bn=q["bn"], bk=q["bk"]), q.get("proved", False), pool["cores"], model
        )
        for q in pool["items"]
    }
    assert set(cost) == set(ballot["log_cost"])
    best = min(cost, key=cost.get)
    saved = cost[start] - cost[best]
    return (best if saved > model["margin"] else start), cost
