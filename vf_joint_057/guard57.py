"""Post-hoc score calibration. Runtime inputs are limited to IR, grids, and scores."""

from math import fsum, isfinite, sqrt

assert __debug__


def allowance(rows):
    errors = [max(0.0, r["optimism"]) for r in rows if r["m"] < r["bm"] and r["ccol"] > r["wcol"]]
    assert errors and all(isfinite(e) for e in errors)
    return sqrt(fsum(e * e for e in errors) / len(errors))


def choose(affine, m, n, bm, wcol, ccol, gap, E):
    assert type(affine) is bool and isfinite(E) and E >= 0 and isfinite(gap) and gap >= 0
    if not affine:
        return "C", "C"
    assert all(type(v) is int and v > 0 for v in (m, n, bm, wcol, ccol))
    assert max(wcol, ccol) <= n
    guarded = m < bm and ccol > wcol
    return ("W" if guarded else "C", "W" if guarded and gap - E <= 0.025 else "C")


def control(pool, wgrid, cgrid, gap, E):
    if pool["kind"] != "contraction" or "affine_guard" not in pool["common"]:
        return choose(False, None, None, None, None, None, gap, E)
    d = pool["info"]
    m, n, bm = (d[k] for k in ("m", "n", "bm"))
    assert wgrid[0] == cgrid[0] == (m + bm - 1) // bm and wgrid[2] == cgrid[2] == 1
    return choose(True, m, n, bm, wgrid[1], cgrid[1], gap, E)


def evaluate(pool, events, detail, E):
    affine = pool["kind"] == "contraction" and "affine_guard" in pool["common"]
    gap = 0.0
    if affine:

        def score(role):
            row = events[role]
            return detail["log_scores"][row["key"]][row["plan"]]

        gap = score("W") - score("C")
    x, z = control(pool, events["W"]["grid"], events["C"]["grid"], gap, E)
    return x, z, gap
