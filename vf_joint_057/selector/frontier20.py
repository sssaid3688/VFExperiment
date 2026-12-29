"""One unlabelled space for greedy, wave-based and cost-based fusion.

This is a proposal and preflight module. It consumes TTIR and launch constraints
only. The frozen VF-019 series never imports it. Do not use a proposed launch
without compiling, validating its proof and comparing its result to a reference.
"""

import math, hashlib, json, re
from math import prod, ceil
from . import geometry, cost19, dot19, axis19, cube_cost, sharedrow19, stripes19, row19

assert __debug__


def digest(o):
    return hashlib.sha256(
        json.dumps(o, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def option(**meta):
    return dict(key=digest(meta), **meta)


def valid_layout(grid, hw):
    return (
        len(grid) == 3
        and all(type(x) is int and x > 0 for x in grid)
        and prod(grid) < 2**31
        and all(type(hw[k]) is int and hw[k] > 0 for k in ("cube_core_count", "vector_core_count"))
    )


def expand(text, grid, layout, hw, peak, *, guarded=False, knobs=None, independent=None):
    """Generate candidates WITHOUT reading model weights, measured times, names or winner hints.

    knobs is a checked mapping of matrix knobs to constexpr argument positions.
    independent is a checked constexpr index for the affine map, if available.
    """
    grid = tuple(grid)
    if not valid_layout(grid, hw):
        raise ValueError("invalid grid or hardware")
    C = hw["vector_core_count"]
    A = hw["cube_core_count"]

    def seal(kind, info, items, resources=C, common=None):
        assert items and tuple(items[0]["grid"]) == grid
        assert all(v["key"] == digest({k: z for k, z in v.items() if k != "key"}) for v in items)
        assert len(set(r["key"] for r in items)) == len(items)
        raw = dict(kind=kind, info=info, items=items, cores=resources, common=common or {})
        return dict(**raw, space=digest(raw))

    anchor = option(grid=grid, f=1, mask=False, single=False)
    keep = lambda: seal("anchor", {}, [anchor])
    if guarded or not layout:
        return keep()
    dot = dot19.single_dot(text, grid)
    if dot is not None:
        if not (
            knobs
            and set(knobs) == {"bk", "bn"}
            and len(set(knobs.values())) == 2
            and all(type(t) is int and t >= 0 for t in knobs.values())
            and cost19.matrix_allowed(dot, layout)
        ):
            return keep()
        items = [
            option(grid=(grid[0], ceil(dot["n"] / n), 1), bn=n, bk=k, single=False)
            for n, k in cube_cost.menu(dot)
        ]
        # Treat a mixed epilogue crossing several CUBE waves as a common
        # correctness condition for all arms, including the original baseline.
        # It cannot be scored as an advantage of the learned policy.
        mixed = bool(dot["extras"] or dot["post"] != "arith.truncf(dot):f16")
        check = mixed and any(prod(v["grid"]) > A for v in items)
        return seal(
            "contraction", dot, items, A, dict(mixed=mixed, verify_cross_wave=check, knobs=knobs)
        )
    terms = axis19.reductions(text)
    if terms:
        spans = [prod(t["shape"]) for t in terms]
        flag = [t["op"] in ("maxnumf", "minnumf") for t in terms]
        shared = sharedrow19.signature(text, grid, layout)
        ordinary = None if shared else row19.describe(text, grid)
        shape = shared or ordinary
        legal = True if shared else False
        if ordinary:
            w = ordinary["width"]
            total = w * grid[0]
            out = int(ordinary["ptr"][4:])
            sizes = {int(k[4:]): total for k in ordinary["matrix"]}
            sizes[out] = total if ordinary.get("output") == "matrix" else grid[0]
            legal = cost19.storage_ok(layout, sizes, out)
        items = []
        for f in (1, 2, 4, 8, 16):
            if f > 1:
                if not legal or grid[0] % f or not (type(peak) is int and 0 < peak <= cost19.LIMIT):
                    continue
                # Screen, not a capacity proof. Grouped programs use one buffer.
                if f * shape["width"] > (10240 if shared else 8192) or f * peak > 2 * cost19.LIMIT:
                    continue
            for mask in (False, True) if any(flag) else (False,):
                items.append(option(grid=(grid[0] // f, *grid[1:]), f=f, mask=mask, single=f > 1))
        if len(items) == 1:
            return keep()
        info = dict(
            sizes=spans,
            excludable=flag,
            independent=bool(legal),
            scalar=bool(ordinary and ordinary.get("output") != "matrix"),
        )
        if shared:
            info.update(
                shared=len(shared["shared"]),
                inputs=len(shared["matrix"]),
                points=len(shared["ops"]),
            )
        return seal("shared" if shared else "reduction", info, items)
    if type(peak) is not int or peak <= 0 or peak > cost19.LIMIT:
        return keep()
    fragments = [anchor]
    traits = None
    if grid[1:] == (1, 1):
        for f in range(2, min(64, grid[0]) + 1):
            if grid[0] % f or f * peak > cost19.LIMIT:
                continue
            d = stripes19.signature(text, grid, f, layout)
            if not d:
                continue
            props = dict(
                reads=len(d["memory"]) - d["shared"],
                memory=len(d["memory"]),
                points=len(d["ops"]),
                width=d["width"],
            )
            assert traits is None or traits == props
            traits = props
            fragments.append(option(grid=(grid[0] // f, 1, 1), f=f, mask=False, single=True))
    if traits:
        return seal("fragments", traits, fragments)
    if type(independent) is int and independent >= 0:
        g = geometry.proof(text, grid)
        if not g:
            return keep()
        # Equal-span accesses may have a mask on the final tile. Infer capacity
        # only for full buffers and disjoint destination storage.
        if not all(
            len(a) > 1
            and all(x and x[0] == prod(grid) * g["width"] and x[1] for x in a)
            and len(set(x[2] for x in a)) == len(a)
            for a in layout
        ):
            return keep()
        w = g["width"]
        extent = g["extent"]
        axis = g["axis"]
        items = []
        pred = any("tt.load " in s and "," in s.split(" : ")[0] for s in text.splitlines())
        for x in [w] + sorted({256, 512, 1024, 2048, 4096} - {w}):
            if extent % x or x * peak > cost19.LIMIT * w:
                continue
            if x != w and axis and x == extent:
                continue
            grid2 = list(grid)
            grid2[axis] = extent // x
            items.append(
                option(grid=tuple(grid2), width=x, single=bool(x != w and pred and prod(grid2) > C))
            )
        if len(items) > 1:
            return seal(
                "independent",
                {k: g[k] for k in ("work", "streams", "heavy", "width", "axis", "extent")},
                items,
                C,
                dict(index=independent),
            )
    return keep()


def cost_log(pool, v):
    """Domain costs are compared within one operator only; returned values are logarithms."""
    k = pool["kind"]
    s = pool["info"]
    cores = pool["cores"]
    tasks = prod(v["grid"])
    waves = ceil(tasks / cores)
    if k == "anchor":
        return 0.0
    if k == "contraction":
        x = cube_cost.feature(s, v["bn"], v["bk"], cores)
        return math.fsum(r * w for r, w in zip(x, cube_cost.params(), strict=True))
    if k == "independent":
        w = v["width"]
        work = max(s["streams"] * w / 128, (s["work"] + 3 * s["heavy"]) * w / 64)
        return math.log(waves * (80 + work) * (1.25 if v["single"] else 1.0))
    f = v["f"]
    memory = 0
    if k == "fragments":
        work = ceil(s["width"] / 64) * (3 * s["reads"] + s["points"]) * f
        service = 100 + 16 * s["memory"] + work + (f - 1) * s["reads"] * 5
    else:
        chunks = [ceil(i / 64) for i in s["sizes"]]
        lift = sum(x for x, b in zip(chunks, s["excludable"], strict=True) if b)
        compare = (2 if v["mask"] else 11) * lift
        if k == "shared":
            row = chunks[0]
            m = len(chunks)
            work = row * (s["points"] + 2 * m + 2 * s["inputs"] + 2)
            service = 156 + 68 * m + s["shared"] * row + f * (work + compare)
        else:
            service = 110 + (196 if s["scalar"] else 96 * len(chunks) if s["independent"] else 0)
            service += f * (4 * sum(chunks) + compare)
            if s["scalar"]:
                memory = min(cores, tasks) * 32 / f
    return math.log(waves * service + memory)


def capacity_failure(pool, candidate, unit):
    """Bind an actual failed allocator invocation to the proposed grid. No string-only opt-out."""
    if candidate not in pool["items"][1:]:
        raise ValueError("cannot reject anchor or external variant")
    read = lambda p: json.loads(p.read_bytes())
    meta = read(unit / "M.json")
    if list(meta["grid"]) != list(candidate["grid"]):
        raise ValueError("different launch")
    for file in sorted(unit.glob("*/result.json")):
        if not read(file)["returncode"]:
            continue
        path = file.with_name("passes.mlir")
        if not path.is_file():
            continue
        data = path.read_bytes()
        m = re.search(rb"ub overflow, requires (\d+) bits while (\d+) bits available!", data)
        if not m:
            continue
        if int(m[1]) <= int(m[2]) or int(m[2]) <= 0:
            continue
        return dict(
            space=pool["space"],
            key=candidate["key"],
            reason="capacity",
            required_bits=int(m[1]),
            available_bits=int(m[2]),
            evidence_sha256=hashlib.sha256(data).hexdigest(),
        )
    raise ValueError("no typed allocation failure")


def choose(pool, declined=()):
    """The full fixed policy, wave heuristic and joint proposal see the same survivors.

    Only documented native allocation failures can prune candidates here. An
    output mismatch is a failed comparison, never a reason to drop one arm.
    """
    if pool["space"] != digest({k: v for k, v in pool.items() if k != "space"}):
        raise ValueError("changed candidate space")
    original = pool["items"][0]
    known = {x["key"] for x in pool["items"]}
    blocked = set()
    for item in declined:
        if not (
            item["space"] == pool["space"]
            and item["key"] in known
            and item["key"] not in blocked
            and item["key"] != original["key"]
            and item["reason"] == "capacity"
            and item["required_bits"] > item["available_bits"] > 0
            and re.fullmatch(r"[0-9a-f]{64}", item["evidence_sha256"])
        ):
            raise ValueError("invalid rejection")
        blocked.add(item["key"])
    menu = [v for v in pool["items"] if v["key"] not in blocked]
    cores = pool["cores"]

    def waves(v):
        return ceil(prod(v["grid"]) / cores)

    def size(v):
        return v.get("f", v.get("width", v.get("bn", 1)))

    def suffix(v):
        return -int(v.get("mask", False)), abs(v.get("bk", 256) - 256)

    # Uncosted, largest legal geometry, with a deterministic K and mask tie-breaker.
    largest = min(menu, key=lambda v: (-size(v), *suffix(v)))
    # A stronger control pays no fitted cost and chooses the smallest grouping
    # that attains the fewest core waves, preferring the submitted geometry on ties in maps.
    base = size(original)

    def key(v):
        delta = abs(math.log2(size(v) / base)) if pool["kind"] == "independent" else size(v)
        return waves(v), delta, *suffix(v)

    wave = min(menu, key=key)
    scores = {v["key"]: cost_log(pool, v) for v in menu}
    if not all(math.isfinite(x) for x in scores.values()):
        raise ValueError("invalid cost")
    top = min(menu, key=lambda x: scores[x["key"]])
    gain = scores[original["key"]] - scores[top["key"]]
    proposed = top if gain > math.log(1.10 if pool["kind"] == "fragments" else 1.05) else original
    return dict(
        space=pool["space"],
        shared_pool=digest(sorted(v["key"] for v in menu)),
        rejected=sorted(blocked),
        choices=dict(F=original, A=largest, W=wave, C=proposed),
        log_cost=scores,
        estimated_gain_log=gain,
    )


def materialize(pool, candidate, text, layout):
    """Return a TTIR rewrite or an updated constant map. Binding and validation are external."""
    if candidate not in pool["items"]:
        raise ValueError("candidate not in space")
    original = pool["items"][0]
    if candidate == original:
        return text, {}, {}
    kind = pool["kind"]
    g = original["grid"]
    if kind == "contraction":
        return text, {idx: candidate[k] for k, idx in pool["common"]["knobs"].items()}, {}
    if kind == "independent":
        return text, {pool["common"]["index"]: candidate["width"]}, {}
    f = candidate["f"]
    if kind == "fragments":
        new, proof = stripes19.rewrite(text, g, f, layout)
    elif kind == "shared":
        new, proof = sharedrow19.rewrite(text, g, f, layout) if f > 1 else (text, {})
        if candidate["mask"]:
            new, proof["exclude"] = axis19.lift(new)
    else:
        if kind != "reduction":
            raise ValueError("unrecognised rewrite")
        new, proof = row19.rewrite(text, g, f, candidate["mask"])
    if new == text:
        raise ValueError("empty rewrite")
    return new, {}, proof


def bind_partition(arm, decision):
    """Choose from the actual common native objects. Never use binary size as a performance proxy."""
    if arm not in ("P", "F", "A", "W", "R", "M", "G", "C"):
        raise ValueError("unknown arm")
    if arm == "P":
        return "p0"
    if arm in ("M", "R", "C"):
        return decision["decision"]["roles"]["M"]
    return cost19.greedy(decision)
