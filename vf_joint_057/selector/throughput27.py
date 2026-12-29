"""A static latency representation. No operator, entrypoint, plan or shape identifier."""

from math import ceil, prod, log1p, log, isfinite, fsum


def features(pool, v, d):
    n = prod(v["grid"])
    cores = pool["cores"]
    q = ceil(n / cores)
    last = n - (q - 1) * cores
    population = min(cores, n)
    pack = v.get("f", 1)
    extent = max(pool["info"].get("sizes") or [pool["info"].get("width", 1)])
    block = max(1, v.get("width", extent * pack))
    critical = block * q
    active = n / (q * cores)
    single = float(q > 1 and v["single"])
    pipe = float(q > 1 and not v["single"])
    multi = float(q > 1)
    reduced = float(bool(d["reduce_count"]))
    narrow = float(pool["info"].get("scalar", False))
    vf = d["vf_calls"] / n
    reduction = d["reduce_count"] / n
    ub = (d["ub_read_bytes"] + d["ub_write_bytes"]) / (n * 128)
    live = d["peak_live_vector_bytes"] / (16 * 1024)
    peak = d["peak_ub_bytes"] / (248 * 1024)
    issue = (d["compute_ops"] + d["cast_count"]) / n
    path = d["critical_path_alu"] + 4 * d["critical_path_sfu"]
    sync = d["sync_count"] / n
    loops = d["loop_iterations"] / n
    fold = float(pack > 1)
    fusion = float(vf > 0 and vf <= 1)
    cross = float(vf > 1)
    # One critical path crosses each wave. Address setup and a new VF
    # dominate at short extents, sustained transfer limits the long ones.
    spans = ceil(block / 64)
    tile = log(block / 512)
    rows = log(pack)
    waves = log(q)
    ramp = 1 - 1 / q
    points = log1p(critical / 1024)
    reissue = log1p(max(0, vf - 1))
    traffic = log1p(ub / spans)
    alu = log1p(issue / spans)
    spill = log1p(max(0, live - 1))
    memory = log1p(q * ub / 128)
    utilization = log(active)
    panel = dict(
        waves=waves,
        ramp=ramp,
        active=utilization,
        stragglers=(1 - last / cores) / q,
        pack=rows,
        width=tile,
        critical=points,
        underfill=1 - population / cores,
        active_rows=log(population),
        memory=memory,
        ub_flow=traffic,
        op_density=alu,
        serial=log1p(path),
        cycle=log1p(q * issue / 64),
        loops=log1p(loops),
        barriers=log1p(sync),
        vf=log1p(vf),
        boundaries=reissue,
        transfer=log1p(q * vf),
        reduction=log1p(reduction),
        fold=fold,
        local_memory=log1p(peak),
        pressure=log1p(live),
        spill=spill,
        full=fusion,
        multi=multi,
        manual=single,
        buffered=pipe,
    )
    # Knots are powers of two in byte or vector units. Regimes are consequences
    # of the physical launch, not lookups keyed by an application dimension.
    for j in (-1, 0, 1, 2, 3):
        panel["tile_" + str(j)] = max(0, tile - j * log(2))
    for name, a in dict(
        buffered=pipe,
        manual=single,
        concurrent=ramp,
        scalar=narrow,
        reduced=reduced,
        packed=fold,
        full=fusion,
        partial=cross,
    ).items():
        for k, m in dict(
            tile=tile,
            width=log1p(block / 2048),
            rows=rows,
            flow=traffic,
            ops=alu,
            turns=waves,
            parallel=utilization,
            pressure=peak,
            live=spill,
            short=1 / (1 + critical / 1024),
            overhead=log1p(q * sync),
            boundary=reissue,
        ).items():
            panel[name + "_" + k] = a * m
    for tag, a in dict(narrow=narrow, fold=fold, ramp=ramp, tile=tile, packed=rows).items():
        for k, m in dict(
            rate=log1p(vf),
            ub=memory,
            count=log1p(loops),
            issue=log1p(issue),
            alu=log1p(path),
            fold=rows,
            press=live,
            charge=log1p(sync),
        ).items():
            panel["in_" + tag + "_" + k] = a * m
    assert all(isfinite(x) for x in panel.values())
    return {"op27_" + n: x for n, x in panel.items()}


def score(candidates, model):
    """One geometry head and a second head conditioned on a common launch."""
    wanted = model["features"]
    grouped = {}
    for item in candidates:
        vec = item["features"]
        assert sorted(vec) == wanted
        grouped.setdefault(item["key"], {})[item["plan"]] = [vec[k] for k in wanted]
    out = {}
    for k, g in grouped.items():
        primary = {
            t: fsum(x * c for x, c in zip(v, model["coef"], strict=True)) for t, v in g.items()
        }
        local = {
            t: fsum(x * c for x, c in zip(v, model["conditioned"], strict=True))
            for t, v in g.items()
        }
        a, b = min(primary.values()), min(local.values())
        out[k] = {t: a + (v - b) for t, v in local.items()}
    return out
