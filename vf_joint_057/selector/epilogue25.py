"""Extend affine certification to the elementwise epilogue family in the IR.
Use the existing, pool-wide CUBE/VECTOR synchronization discipline.
"""

from math import ceil, prod
from . import domain23
from .affine23 import arguments


def applies(pool):
    if pool["kind"] != "contraction":
        return False
    d = pool["info"]
    mixed = bool(d["extras"] or d["post"] != "arith.truncf(dot):f16")
    assert pool["common"]["mixed"] == mixed
    return mixed


def candidates(pool):
    if not applies(pool):
        return []
    d = pool["info"]
    prior = [(q["bn"], q["bk"]) for q in pool["items"]]
    assert len(prior) == len(set(prior))
    out = []
    for w, k in dict.fromkeys([*prior, *domain23.certified_windows(d)]):
        grid = [ceil(d["m"] / d["bm"]), ceil(d["n"] / w), 1]
        # A pool without a cross-wave barrier may never be expanded across that boundary.
        if not pool["common"]["verify_cross_wave"] and prod(grid) > pool["cores"]:
            continue
        out.append(dict(bn=w, bk=k, grid=grid, single=False))
    assert {(q["bn"], q["bk"]) for q in out} >= set(prior)
    return out
