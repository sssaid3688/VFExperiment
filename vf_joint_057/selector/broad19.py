"""Horizontal coarsening of complete row reductions with full-width consumers.

Preserve the row-major address map and factor only the independent outer row.
All floating operations and their order remain in SSA; loaded sources and the
destination must be contiguous, separately checked at binding time.
"""

from .axis19 import body, words, ID, re, pure, reductions, lift


def analyze(text, grid):
    if not pure(text) or "%vfb_" in text or len(grid) != 3 or list(grid[1:]) != [1, 1]:
        return
    items = reductions(text)
    if not items or len(items) != text.count('"tt.reduce"'):
        return
    width = items[0]["shape"][0]
    if width < 32 or grid[0] < 1 or width * grid[0] >= 2**31:
        return
    if any(a["shape"] != [width] or a["axis"] != 0 for a in items):
        return
    reductions_at = {a["line"]: a for a in items}
    inside = {a["line"] + k for a in items for k in (1, 2, 3, 4)}
    types = {}
    args = {}
    loc = {}
    uses = {}
    constants = set()
    matrix = set()
    stores = []
    scalars = []
    splats = []
    inputs = 0
    ptr = {}
    stride = None
    row = None
    idx = None
    combined = None
    ops = {
        "arith.addf",
        "arith.subf",
        "arith.mulf",
        "arith.divf",
        "arith.negf",
        "arith.extf",
        "arith.truncf",
        "math.absf",
        "math.sqrt",
        "math.rsqrt",
        "math.exp",
        "math.log",
        "arith.maximumf",
        "arith.minimumf",
        "arith.maxnumf",
        "arith.minnumf",
    }
    for i, s in enumerate(text.splitlines()):
        if not s.startswith("    ") or i in inside:
            continue
        t = body(s)
        if t == "tt.return":
            continue
        if i in reductions_at:
            r = reductions_at[i]
            k = r["output"]
            if types.get(r["source"]) != "lane" or k in types:
                return
            types[k] = "scalar"
            uses.setdefault(r["source"], []).append(k)
            continue
        if t.startswith("tt.store"):
            a = words(t)
            if len(a) != 2 or a[0] not in ptr or types.get(a[1]) != "lane":
                return
            if "volatile" in t:
                return
            stores.append(ptr[a[0]])
            continue
        if " = " not in t:
            return
        name, e = t.split(" = ", 1)
        if name in types or not re.fullmatch(ID, name):
            return
        args[name] = a = words(e)
        loc[name] = i
        for k in a:
            uses.setdefault(k, []).append(name)
        op = e.split()[0]
        if "tensor<" in e and any(int(d) != width for d in re.findall(r"tensor<(\d+)x", e)):
            return
        ab = [types.get(k) for k in a]
        if op == "arith.constant":
            if e == f"arith.constant {width} : i32":
                if stride:
                    return
                stride = name
                category = "step"
            elif re.fullmatch(r"arith.constant [^\s]+ : f32", e):
                category = "const"
            elif re.fullmatch(
                r"arith.constant dense<[0-9eExA-F+.\-]+> : tensor<\d+xf(?:16|32)>", e
            ):
                category = "lane"
            else:
                return
        elif op == "tt.get_program_id":
            if row or e != "tt.get_program_id x : i32":
                return
            row = name
            category = "row"
        elif op == "tt.make_range":
            if (
                idx
                or e
                != f"tt.make_range {{end = {width} : i32, start = 0 : i32}} : tensor<{width}xi32>"
            ):
                return
            idx = name
            category = "range"
        elif op == "arith.muli" and set(ab) == {"step", "row"}:
            category = "start"
        elif op == "arith.addi" and set(ab) == {"splat_start", "range"}:
            if combined:
                return
            combined = name
            category = "index"
        elif op == "tt.splat" and len(a) == 1:
            if re.fullmatch("%arg[0-9]+", a[0]) and "!tt.ptr<" in e:
                category = "base"
            elif ab == ["start"]:
                category = "splat_start"
            elif ab == ["scalar"]:
                if e != f"tt.splat {a[0]} : f32 -> tensor<{width}xf32>":
                    return
                category = "lane"
                splats.append([i, name, a[0]])
            else:
                return
        elif op == "tt.addptr" and ab == ["base", "index"]:
            ptr[name] = args[a[0]][0]
            category = "address"
        elif op == "tt.load" and ab == ["address"]:
            matrix.add(ptr[a[0]])
            inputs += 1
            category = "lane"
        elif op in ops and ab:
            if set(ab) == {"lane"} and "tensor<" in e:
                category = "lane"
            elif "scalar" in ab and set(ab) <= {"scalar", "const"} and e.endswith(" : f32"):
                category = "scalar"
                scalars.append(i)
                constants.update(k for k in a if types[k] == "const")
            else:
                return
        else:
            return
        types[name] = category
    if not (stride and row and idx and combined and splats and matrix and len(stores) == 1):
        return
    if stores[0] in matrix:
        return
    if any(len(uses.get(v, [])) != 1 for v in (stride, row, idx)):
        return
    if any(t == "scalar" and not uses.get(k) for k, t in types.items()):
        return
    return dict(
        width=width,
        ptr=stores[0],
        matrix=sorted(matrix),
        steps=loc[stride],
        loads=inputs,
        scalars=scalars,
        const=[[loc[k], k] for k in sorted(constants)],
        splats=splats,
        terms=items,
        output="matrix",
    )


def rewrite(text, grid, factor, masked):
    desc = analyze(text, grid)
    if desc is None or factor not in (2, 4, 8, 16) or grid[0] % factor:
        raise ValueError("unsupported grouped row")
    w = desc["width"]
    n = w * factor
    ty = f"tensor<{factor}xf32>"
    lane = f"tensor<{n}xf32>"
    tile = f"tensor<{factor}x{w}xf32>"
    small = f"tensor<{factor}x1xf32>"
    heads = {a["line"]: a for a in desc["terms"]}
    tails = {i + 4 for i in heads}
    broadcast = {i: (k, x) for i, k, x in desc["splats"]}
    const = {i: (k, f"%vfb_c{i}") for i, k in desc["const"]}
    new = []
    for i, line in enumerate(text.splitlines()):
        if not line.startswith("    "):
            new.append(line)
            continue
        e, sep, where = line.partition(" loc(")
        if i == desc["steps"]:
            e = e.replace(f"constant {w} : i32", f"constant {n} : i32")
        if i in heads:
            r = heads[i]
            orig = r["source"]
            x = f"%vfb_2d{i}"
            new.append(f"    {x} = tt.reshape {orig} : {lane} -> {tile}")
            e = e.replace("(" + orig + ")", "(" + x + ")").replace(
                "axis = 0 : i32", "axis = 1 : i32"
            )
        elif i in tails:
            e = e.replace(f"tensor<{w}xf32>) -> f32", f"{tile}) -> {ty}")
        elif i in broadcast:
            k, src = broadcast[i]
            u = f"%vfb_col{i}"
            v = f"%vfb_mat{i}"
            new.extend(
                [
                    f"    {u} = tt.expand_dims {src} {{axis = 1 : i32}} : {ty} -> {small}",
                    f"    {v} = tt.broadcast {u} : {small} -> {tile}",
                ]
            )
            e = f"    {k} = tt.reshape {v} : {tile} -> {lane}"
        elif i in desc["scalars"]:
            for k, v in const.values():
                e = re.sub(re.escape(k) + r"\b", v, e)
            e = e.replace(" : f32", " : " + ty)
        else:
            e = e.replace(f"tensor<{w}x", f"tensor<{n}x").replace(
                f"end = {w} : i32", f"end = {n} : i32"
            )
        new.append(e + sep + where)
        if i in const:
            k, v = const[i]
            new.append(f"    {v} = tt.splat {k} : f32 -> {ty}")
    proof = dict(rows_per_program=factor, info=desc)
    text = "\n".join(new) + "\n"
    if masked:
        text, proof["exclude"] = lift(text)
    return text, proof
