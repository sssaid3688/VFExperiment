"""Structural envelope for affine contractions with a plain round-to-half store.

The common pool contains every submitted geometry. An unmodified launch and
each proved tail-predicate simplification are separate choices at the same
geometry. Mixed epilogues preserve the prior whole-pool CV execution guard.
"""

from math import ceil
from . import domain23


def applies(pool):
    if pool["kind"] != "contraction":
        return False
    d = pool["info"]
    plain = not d["extras"] and d["post"] == "arith.truncf(dot):f16"
    assert plain == (not pool["common"]["mixed"])
    return plain


def candidates(pool):
    if not applies(pool):
        return []
    d = pool["info"]
    assert not pool["common"]["verify_cross_wave"]
    old = [(q["bn"], q["bk"]) for q in pool["items"]]
    assert len(old) == len(set(old))
    pairs = list(dict.fromkeys([*old, *domain23.certified_windows(d)]))
    return [
        dict(bn=w, bk=k, grid=[ceil(d["m"] / d["bm"]), ceil(d["n"] / w), 1], single=False)
        for w, k in pairs
    ]


def arguments(pool, item, fn, args):
    vals = list(args)
    knobs = pool["common"]["knobs"]
    assert set(knobs) == {"bn", "bk"} and len(set(knobs.values())) == 2
    for name, index in knobs.items():
        assert (
            index in fn.constexprs
            and type(vals[index]) is int
            and vals[index] == pool["info"][name]
        )
        vals[index] = item[name]
    return tuple(vals)
