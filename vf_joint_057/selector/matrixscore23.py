"""Dimension- and resource-based paired scoring of affine tiles and predicate certificates."""

from math import ceil, log, log2, log1p, fsum, isfinite


def features(d, proved, cores):
    m, n, k, h, w, r = (d[z] for z in ("m", "n", "k", "bm", "bn", "bk"))
    assert min(m, n, k, h, w, r, cores) > 0
    rows, cols, steps = ceil(m / h), ceil(n / w), ceil(k / r)
    tasks = rows * cols
    turns = ceil(tasks / cores)
    active = min(tasks, cores)
    tail_fraction = 1.0 - tasks / (turns * cores)
    partial = (rows * h - m) / m
    wasted = (cols * w - n) / n
    padding = (steps * r - k) / k
    loads = (h + w) * r * 2
    out = h * w * 2
    step_pressure = turns * steps
    load_pressure = step_pressure * loads
    matmul = step_pressure * h * w * r
    hbm = (k * n + k * m + m * n) * 2
    execution_slots = turns * active
    share = min(1.0, hbm / (96 * 2**20))
    mask = float(proved)
    full_m = float(m % h == 0)
    full_n = float(n % w == 0)
    full_k = float(k % r == 0)
    # Eliminating one half of a conjunction retains the exact partial bound.
    # Constant folding does not remove a remaining M, N or K tail.
    no_m = mask * full_m
    no_n = mask * full_n
    no_k = mask * full_k
    tall = log2(h / 16)
    wide = log2(w / 64)
    deep = log2(r / 128)
    occupied = m / (rows * h)
    cost = dict(
        waves=log(turns),
        partial_wave=tail_fraction,
        underused=1 - active / cores,
        busy=log1p(tasks / cores),
        trip=log(steps),
        loops=log1p(step_pressure),
        tile_bytes=log1p(loads / 32768),
        payload=log1p(load_pressure / 2**18),
        macs=log1p(matmul / 2**22),
        output=log1p(turns * out / 4096),
        a_traffic=log1p(turns * h * steps * r / 32768),
        b_traffic=log1p(turns * w * steps * r / 32768),
        width=wide,
        depth=deep,
        width2=wide * wide,
        depth2=deep * deep,
        aspect=wide * deep,
        col_padding=wasted,
        k_padding=padding,
        wasted_product=(1 + wasted) * (1 + padding) - 1,
        col_tail=1 - full_n,
        k_tail=1 - full_k,
        programs_per_wave=log(execution_slots / tasks),
        large_tile=float(w * r * 2 >= 65536),
        issue_fraction=1 / steps,
        mask_m=no_m,
        mask_n=no_n,
        mask_k=no_k,
        elide_load_a=no_m * no_k,
        elide_load_b=no_n * no_k,
        elide_store=no_m * no_n,
        mask_domain=mask,
        mask_trip=mask * log(steps),
        mask_col=mask * wide,
        mask_dep=mask * deep,
        mask_under=mask * tail_fraction,
        mask_bytes=mask * log1p(loads / 32768),
        mask_pressure=(no_k * no_n) * log1p(step_pressure),
        mask_column_tail=mask * wasted,
    )
    for name, val in [
        ("share", share),
        ("k", log1p(k / 4096)),
        ("n", log1p(n / 4096)),
        ("tall", tall),
        ("density", occupied),
        ("row_tail", log1p(partial)),
        ("count", log1p(rows)),
    ]:
        for dimension, q in [
            ("width", wide),
            ("depth", deep),
            ("lost", tail_fraction),
            ("valid", mask),
            ("amortized", 1 / steps),
            ("loads", log1p(loads / 32768)),
        ]:
            cost[name + "_" + dimension] = val * q
    assert all(isfinite(x) for x in cost.values())
    return cost


def predict(d, proved, cores, model):
    x = features(d, proved, cores)
    assert sorted(x) == model["features"]
    score = fsum(x[k] * c for k, c in zip(model["features"], model["coef"], strict=True))
    assert isfinite(score)
    return score
