"""Horizontal fusion of independently mapped row reductions.

A single TTIR program receives adjacent complete rows. The within-row reduce
and the element precision of the producer and consumer are preserved.
Only affine, unmasked full rows with a single scalar output qualify.
"""

from .axis19 import *
from collections import defaultdict


def analyze(text, grid):
    if not pure(text) or "%vfrow" in text or len(grid) != 3 or list(grid[1:]) != [1, 1]:
        return
    r = reductions(text)
    if len(r) != 1 or len(r[0]["shape"]) != 1 or text.count('"tt.reduce"') != 1:
        return
    item = r[0]
    pos = item["line"]
    width = item["shape"][0]
    if grid[0] <= 0 or width < 32 or grid[0] * width >= 2**31:
        return
    lines = text.splitlines()
    pre = {}
    post = {}
    locs = {}
    uses = defaultdict(list)
    pid = None
    idx = None
    store = None
    for j, s in enumerate(lines):
        if pos <= j <= pos + 4 or not s.startswith("    "):
            continue
        v = body(s)
        if v == "tt.return":
            continue
        if v.startswith("tt.store "):
            if store or not re.fullmatch(
                r"tt.store " + ID + ", " + ID + r" : !tt.ptr<f(16|32)>", v
            ):
                return
            store = words(v)
            for w in store:
                uses[w].append("store")
            continue
        if " = " not in v:
            return
        key, expr = v.split(" = ", 1)
        if not re.fullmatch(ID, key) or key in locs:
            return
        opcode = expr.split()[0]
        args = words(expr)
        for w in args:
            uses[w].append(key)
        if opcode == "tt.get_program_id":
            if pid or expr != "tt.get_program_id x : i32":
                return
            pid = key
        elif opcode == "tt.make_range":
            if (
                idx
                or expr
                != f"tt.make_range {{end = {width} : i32, start = 0 : i32}} : tensor<{width}xi32>"
            ):
                return
            idx = key
        elif opcode not in {
            "arith.constant",
            "tt.splat",
            "tt.addptr",
            "tt.load",
            "arith.addi",
            "arith.muli",
            "arith.addf",
            "arith.subf",
            "arith.mulf",
            "arith.divf",
            "arith.negf",
            "arith.extf",
            "arith.truncf",
            "math.absf",
            "math.exp",
            "math.sqrt",
            "math.rsqrt",
            "math.log",
            "arith.maximumf",
            "arith.minimumf",
            "arith.maxnumf",
            "arith.minnumf",
        }:
            return
        if "tensor<" in expr and any(int(w) != width for w in re.findall(r"tensor<(\d+)x", expr)):
            return
        locs[key] = j
        (pre if j < pos else post)[key] = (opcode, args, expr)
    if not pid or not idx or not store or len(store) != 2:
        return
    out, val = store
    if pid not in pre or idx not in pre or out not in locs:
        return
    allops = {**pre, **post}
    if not (
        allops[out][0] == "tt.addptr"
        and len(allops[out][1]) == 2
        and allops[out][1][1] == pid
        and uses[out] == ["store"]
    ):
        return
    target = allops[out][1][0]
    if not re.fullmatch(r"%arg\d+", target):
        return
    scale = [k for k in uses[pid] if k != out]
    if len(scale) != 1 or scale[0] not in pre:
        return
    k = scale[0]
    if pre[k][0] != "arith.muli" or len(pre[k][1]) != 2:
        return
    constants = [u for u in pre[k][1] if u != pid]
    if len(constants) != 1:
        return
    step = constants[0]
    if step not in pre or pre[step][2] != f"arith.constant {width} : i32" or uses[step] != [k]:
        return
    if len(uses[k]) != 1 or len(uses[idx]) != 1:
        return
    sp = uses[k][0]
    joint = uses[idx][0]
    if sp not in pre or joint not in pre:
        return
    if pre[sp][0] != "tt.splat" or uses[sp] != [joint]:
        return
    if pre[joint][0] != "arith.addi" or sorted(pre[joint][1]) != sorted((sp, idx)):
        return
    if any(k not in pre or pre[k][0] != "tt.addptr" for k in uses[joint]):
        return
    sources = set()
    nloads = 0
    for key, (op, args, expr) in pre.items():
        if key == out:
            continue
        if op == "tt.load":
            if len(args) != 1 or args[0] not in pre:
                return
            optr, pargs, _ = pre[args[0]]
            if optr != "tt.addptr" or len(pargs) != 2 or pargs[1] != joint:
                return
            if pargs[0] not in pre:
                return
            tag, a, _ = pre[pargs[0]]
            if tag != "tt.splat" or len(a) != 1 or not re.fullmatch(r"%arg\d+", a[0]):
                return
            sources.add(a[0])
            nloads += 1
    if not sources or target in sources:
        return
    if item["source"] not in pre:
        return
    # Only scalars originating from the reduction and scalar float constants
    # are liftable into a per-row epilogue.
    live = {item["output"]}
    const = set()
    for key, (op, args, expr) in post.items():
        if key == out:
            continue
        if (
            op
            not in (
                "arith.addf",
                "arith.subf",
                "arith.mulf",
                "arith.divf",
                "arith.truncf",
                "arith.negf",
                "math.sqrt",
                "math.rsqrt",
                "math.exp",
                "math.absf",
                "math.log",
            )
            or "tensor<" in expr
        ):
            return
        if not args or not any(a in live for a in args):
            return
        for a in args:
            if a not in live:
                if a not in pre or not re.fullmatch(r"arith.constant .+ : f32", pre[a][2]):
                    return
                const.add(a)
        live.add(key)
    if val not in live:
        return
    dtype = re.search(r"!tt.ptr<(f16|f32)>", allops[out][2])
    if not dtype:
        return
    return dict(
        steps=locs[step],
        width=width,
        row=pid,
        ptr=target,
        output=out,
        address=locs[out],
        const=sorted(const),
        dtype=dtype[1],
        matrix=sorted(sources),
        loads=nloads,
        reduce=item,
        store=next(j for j, l in enumerate(lines) if body(l).startswith("tt.store ")),
    )


def pack(text, grid, factor):
    info = analyze(text, grid)
    if not info or factor not in (2, 4, 8, 16) or grid[0] % factor:
        raise ValueError("not a packable reduction")
    r = info["reduce"]
    pos = r["line"]
    width = info["width"]
    n = factor * width
    ty = info["dtype"]
    src = r["source"]
    pid = info["row"]
    ptr = info["ptr"]
    dst = info["output"]
    tptr = f"tensor<{factor}x!tt.ptr<{ty}>>"
    tint = f"tensor<{factor}xi32>"
    new = []
    rows = [
        f"%vfrow_step = arith.constant {factor} : i32",
        f"%vfrow_start = arith.muli {pid}, %vfrow_step : i32",
        f"%vfrow_delta = tt.make_range {{end = {factor} : i32, start = 0 : i32}} : {tint}",
        f"%vfrow_splat = tt.splat %vfrow_start : i32 -> {tint}",
        f"%vfrow_idx = arith.addi %vfrow_splat, %vfrow_delta : {tint}",
        f"%vfrow_base = tt.splat {ptr} : !tt.ptr<{ty}> -> {tptr}",
        f"{dst} = tt.addptr %vfrow_base, %vfrow_idx : {tptr}, {tint}",
    ]
    constants = {name: "%vfrow_c" + str(i) for i, name in enumerate(info["const"])}
    for i, s in enumerate(text.splitlines()):
        if i == info["steps"]:
            s = s.replace(f"constant {width} : i32", f"constant {n} : i32")
        if i == info["address"]:
            new.extend("    " + v for v in rows)
            continue
        if i == info["store"]:
            s = s.replace(f"!tt.ptr<{ty}>", tptr)
        elif i < pos and s.startswith("    "):
            s = s.replace(f"tensor<{width}x", f"tensor<{n}x")
            s = s.replace(f"end = {width} : i32", f"end = {n} : i32")
        elif i == pos:
            for a, b in constants.items():
                new.append(f"    {b} = tt.splat {a} : f32 -> tensor<{factor}xf32>")
            new.append(
                f"    %vfrow_2d = tt.reshape {src} : tensor<{n}xf32> -> tensor<{factor}x{width}xf32>"
            )
            s = s.replace("(" + src + ")", "(%vfrow_2d)").replace(
                "axis = 0 : i32", "axis = 1 : i32"
            )
        elif i == pos + 4:
            s = s.replace(
                f"tensor<{width}xf32>) -> f32",
                f"tensor<{factor}x{width}xf32>) -> tensor<{factor}xf32>",
            )
        elif i > pos + 4 and s.startswith("    ") and " = " in s:
            expr, _, meta = s.partition(" loc(")
            for a, b in constants.items():
                expr = re.sub(re.escape(a) + r"\b", b, expr)
            expr = re.sub(r"\bf(16|32)\b", lambda m: f"tensor<{factor}x{m[0]}>", expr)
            s = expr + (_ + meta if _ else "")
        new.append(s)
    return "\n".join(new) + "\n", dict(info=info, rows_per_program=factor)


def describe(text, grid):
    from . import broad19

    return analyze(text, grid) or broad19.analyze(text, grid)


def rewrite(text, grid, factor=1, masked=False):
    if factor > 1 and not analyze(text, grid):
        from . import broad19

        return broad19.rewrite(text, grid, factor, masked)
    proof = {}
    if factor != 1:
        text, proof["pack"] = pack(text, grid, factor)
    if masked:
        text, proof["exclude"] = lift(text)
    return text, proof
