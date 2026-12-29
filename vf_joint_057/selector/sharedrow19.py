"""Independent row reductions whose epilogues may reuse shared read-only vectors.

This experimental pass consumes TTIR only. It proves a distinct full matrix store,
contiguous row loads, and invariant vector loads. It retains every FP16 boundary.
A full-width lane mask can be erased only after proving the predicate for all lanes.
"""

from .axis19 import body, words, ID, pure, reductions, re
import math, collections

FLOAT = {
    "arith.addf",
    "arith.subf",
    "arith.mulf",
    "arith.divf",
    "arith.negf",
    "arith.extf",
    "arith.truncf",
    "arith.maxnumf",
    "arith.minnumf",
    "arith.maximumf",
    "arith.minimumf",
    "math.absf",
    "math.exp",
    "math.log",
    "math.sqrt",
    "math.rsqrt",
    "math.erf",
}


def need(x):
    if not x:
        raise ValueError("unsupported independent rows")


def signature(text, grid, tensors):
    try:
        return analyze(text, grid, tensors)
    except (ValueError, IndexError, KeyError, TypeError, OverflowError, AttributeError):
        return None


def analyze(text, grid, tensors):
    need(
        pure(text)
        and text.count("tt.func ") == 1
        and text.count("tt.return") == 1
        and "%vfshare" not in text
    )
    need(
        len(grid) == 3
        and list(grid[1:]) == [1, 1]
        and type(grid[0]) is int
        and grid[0] > 0
        and tensors
    )
    terms = reductions(text)
    need(
        terms
        and len(terms) == text.count('"tt.reduce"')
        and all(t["shape"] == terms[0]["shape"] and t["axis"] == 0 for t in terms)
    )
    (w,) = terms[0]["shape"]
    n = grid[0]
    need(32 <= w and w % 16 == 0 and n * w < 2**31)
    (header,) = [x for x in text.splitlines() if x.lstrip().startswith("tt.func public ")]
    ptr = [int(k) for k in re.findall(r"%arg(\d+): !tt\.ptr<f16>", header)]
    need(ptr == list(range(len(ptr))) and len(ptr) == len(re.findall(r"%arg\d+:", header)))
    heads = {x["line"]: x for x in terms}
    inner = {i + j for i in heads for j in (1, 2, 3, 4)}
    kind = {f"%arg{i}": "base" for i in ptr}
    addr = {f"%arg{i}": [i, "shared"] for i in ptr}
    defs = {}
    pid = None
    index = None
    scale = None
    step = None
    loads = []
    stores = []
    const = []
    broadcast = []
    payload = []
    scalars = []
    flags = []

    def record(k, group):
        need(k not in kind)
        kind[k] = group

    for i, line in enumerate(text.splitlines()):
        if i in inner or not line.startswith("    "):
            continue
        op = body(line)
        if op == "tt.return":
            continue
        if i in heads:
            r = heads[i]
            need(kind[r["source"]] == "payload")
            record(r["output"], "result")
            continue
        if op.startswith("tt.store "):
            a = words(op)
            need(len(a) in (2, 3) and kind[a[0]] == "address" and kind[a[1]] == "payload")
            need(addr[a[0]][1] == "matrix" and (len(a) == 2 or kind[a[2]] == "true"))
            need(op == "tt.store " + ", ".join(a) + f" : tensor<{w}x!tt.ptr<f16>>")
            stores.append(dict(line=i, arg=addr[a[0]][0], src=a[1], masked=len(a) == 3))
            continue
        key, v = op.split(" = ", 1)
        need(re.fullmatch(ID, key))
        a = words(v)
        tags = [kind[k] for k in a]
        tag = v.split()[0]
        defs[key] = i
        if tag == "tt.get_program_id":
            need(pid is None and v == "tt.get_program_id x : i32")
            pid = key
            group = "pid"
        elif tag == "tt.make_range":
            need(
                index is None
                and v == f"tt.make_range {{end = {w} : i32, start = 0 : i32}} : tensor<{w}xi32>"
            )
            index = key
            group = "lanes"
        elif tag == "arith.constant":
            need(not a)
            if v == f"arith.constant {w} : i32":
                need(scale is None)
                scale = key
                group = "width"
            elif v == f"arith.constant dense<{w}> : tensor<{w}xi32>":
                group = "bound"
            elif re.fullmatch(r"arith.constant [0-9.+eExA-F\-]+ : f32", v):
                group = "number"
            elif re.fullmatch(
                r"arith.constant dense<[-0-9.+eExA-F]+> : tensor<" + str(w) + r"xf(?:16|32)>", v
            ):
                group = "payload"
                payload.append(i)
            else:
                raise ValueError()
        elif tag == "arith.muli":
            need(sorted(tags) == ["pid", "width"] and step is None and v.endswith(" : i32"))
            step = key
            group = "offset"
        elif tag == "tt.addptr":
            if tags == ["base", "offset"]:
                need(v == f"tt.addptr {a[0]}, {a[1]} : !tt.ptr<f16>, i32")
                addr[key] = [addr[a[0]][0], "matrix"]
                group = "row"
            else:
                need(
                    tags == ["view", "lanes"]
                    and v == f"tt.addptr {a[0]}, {a[1]} : tensor<{w}x!tt.ptr<f16>>, tensor<{w}xi32>"
                )
                addr[key] = addr[a[0]]
                group = "address"
        elif tag == "tt.splat":
            if tags in (["row"], ["base"]):
                need(v == f"tt.splat {a[0]} : !tt.ptr<f16> -> tensor<{w}x!tt.ptr<f16>>")
                addr[key] = addr[a[0]]
                group = "view"
            else:
                need(tags == ["result"] and v == f"tt.splat {a[0]} : f32 -> tensor<{w}xf32>")
                broadcast.append(dict(line=i, src=a[0], symbol=key))
                group = "payload"
        elif tag == "arith.cmpi":
            need(
                tags == ["lanes", "bound"]
                and v == f"arith.cmpi slt, {a[0]}, {a[1]} : tensor<{w}xi32>"
            )
            flags.append(i)
            group = "true"
        elif tag == "tt.load":
            need(tags in (["address"], ["address", "true", "payload"]))
            need(v == "tt.load " + ", ".join(a) + f" : tensor<{w}x!tt.ptr<f16>>")
            arg, mode = addr[a[0]]
            loads.append(dict(line=i, arg=arg, mode=mode, symbol=key, masked=len(a) == 3))
            group = "payload"
        elif tag == "arith.select":
            need(
                tags == ["true", "payload", "payload"]
                and v.startswith("arith.select " + ", ".join(a) + " : ")
            )
            need(
                re.fullmatch(
                    r"tensor<" + str(w) + r"xi1>, tensor<" + str(w) + r"xf(?:16|32)>",
                    v.split(" : ")[1],
                )
            )
            payload.append(i)
            group = "payload"
        elif tag in FLOAT:
            need(a and "fastmath" not in v and "{" not in v)
            if all(s == "payload" for s in tags):
                need(
                    re.findall(r"tensor<" + str(w) + r"xf(?:16|32)>", v)
                    and len(re.findall(r"tensor<" + str(w) + r"xf(?:16|32)>", v))
                    == v.count("tensor<")
                )
                payload.append(i)
                group = "payload"
            else:
                need(
                    "result" in tags
                    and set(tags) <= {"result", "number"}
                    and v.endswith(" : f32")
                    and "tensor<" not in v
                )
                scalars.append(i)
                group = "result"
                const.extend(k for k in a if kind[k] == "number")
        else:
            raise ValueError()
        record(key, group)
    need(pid and step and index and scale and len(stores) == 1 and loads and broadcast)
    matrix = sorted(set(q["arg"] for q in loads if q["mode"] == "matrix"))
    shared = sorted(set(q["arg"] for q in loads if q["mode"] == "shared"))
    output = stores[0]["arg"]
    used = set(matrix + shared)
    need(matrix and shared and output not in used and not set(matrix).intersection(shared))
    need(
        used | {output} == set(ptr)
        and min([q["line"] for q in loads] + [stores[0]["line"]]) > defs[index] > defs[pid]
    )
    for call in tensors:
        need(len(call) == len(ptr))
        for j in ptr:
            need(call[j] and call[j][1] and call[j][0] == (w if j in shared else n * w))
            if j != output:
                need(call[j][2] != call[output][2])
    return dict(
        width=w,
        rows=n,
        loads=loads,
        store=stores[0],
        shared=shared,
        matrix=matrix,
        reductions=terms,
        scale=defs[scale],
        index=defs[index],
        lane=index,
        row=pid,
        scalars=scalars,
        constants=[[defs[k], k] for k in sorted(set(const))],
        broadcast=broadcast,
        ops=payload,
        flags=flags,
    )


def rewrite(text, grid, f, tensors):
    d = analyze(text, grid, tensors)
    need(type(f) is int and 1 < f <= 16 and d["rows"] % f == 0)
    w = d["width"]
    s = f * w
    idx = d["lane"]
    u = d["row"]
    mat = f"tensor<{f}x{w}xf32>"
    vec = f"tensor<{f}xf32>"
    small = f"tensor<{f}x1xf32>"
    half = f"tensor<{f}x{w}xf16>"
    row = f"tensor<{w}xf16>"
    one = f"tensor<1x{w}xf16>"
    col = f"tensor<{w}xi32>"
    wide = f"tensor<{s}xi32>"
    flat = f"tensor<{s}xf16>"
    ptr = f"tensor<{s}x!tt.ptr<f16>>"
    operations = {x["line"]: x for x in d["loads"]}
    broadcast = {x["line"]: x for x in d["broadcast"]}
    constants = {i: (k, "%vfsharec" + str(i)) for i, k in d["constants"]}
    heads = {r["line"]: r for r in d["reductions"]}
    tails = {i + 4 for i in heads}
    out = []

    def emit(m):
        out.append("    " + m)

    for i, line in enumerate(text.splitlines()):
        if i == d["index"]:
            out.append(line)
            for m in [
                f"%vfshare_count = arith.constant {s} : i32",
                f"%vfshare_start = arith.muli {u}, %vfshare_count : i32",
                f"%vfshare_ix = tt.make_range {{end = {s} : i32, start = 0 : i32}} : {wide}",
                f"%vfshare_s = tt.splat %vfshare_start : i32 -> {wide}",
                f"%vfshare_linear = arith.addi %vfshare_s, %vfshare_ix : {wide}",
            ]:
                emit(m)
        elif i in operations or i == d["store"]["line"]:
            x = operations[i] if i in operations else d["store"]
            name = f"%vfshare{i}"
            arg = "%arg" + str(x["arg"])
            is_read = i in operations
            if x.get("mode") == "shared":
                # Shared vector loads in the input have no row offset and are
                # safe to broadcast within a program. Predicates are all true.
                p = f"tensor<{w}x!tt.ptr<f16>>"
                emit(f"{name}a = tt.splat {arg} : !tt.ptr<f16> -> {p}")
                emit(f"{name}p = tt.addptr {name}a, {idx} : {p}, {col}")
                emit(f"{name}v = tt.load {name}p : {p}")
                emit(f"{name}e = tt.expand_dims {name}v {{axis = 0 : i32}} : {row} -> {one}")
                emit(f"{x['symbol']} = tt.broadcast {name}e : {one} -> {half}")
            else:
                emit(f"{name}a = tt.splat {arg} : !tt.ptr<f16> -> {ptr}")
                emit(f"{name}p = tt.addptr {name}a, %vfshare_linear : {ptr}, {wide}")
                if is_read:
                    emit(f"{name}d = tt.load {name}p : {ptr}")
                    emit(f"{x['symbol']} = tt.reshape {name}d : {flat} -> {half}")
                else:
                    emit(f"{name}d = tt.reshape {x['src']} : {half} -> {flat}")
                    emit(f"tt.store {name}p, {name}d : {ptr}")
        elif i in heads:
            out.append(line.replace("axis = 0 : i32", "axis = 1 : i32"))
        elif i in tails:
            out.append(line.replace(f"tensor<{w}xf32>) -> f32", f"{mat}) -> {vec}"))
        elif i in broadcast:
            r = broadcast[i]
            name = f"%vfsharer{i}"
            emit(f"{name} = tt.expand_dims {r['src']} {{axis = 1 : i32}} : {vec} -> {small}")
            emit(f"{r['symbol']} = tt.broadcast {name} : {small} -> {mat}")
        elif i in d["flags"]:
            symbol = body(line).split(" = ")[0]
            emit(f"{symbol} = arith.constant dense<true> : tensor<{f}x{w}xi1>")
        elif i in d["ops"]:
            out.append(line.replace(f"tensor<{w}x", f"tensor<{f}x{w}x"))
        elif i in d["scalars"]:
            for k, name in constants.values():
                line = re.sub(re.escape(k) + r"\b", name, line)
            out.append(line.replace(" : f32", " : " + vec))
        else:
            out.append(line)
            if i in constants:
                k, v = constants[i]
                emit(f"{v} = tt.splat {k} : f32 -> {vec}")
    candidate = "\n".join(out) + "\n"
    checked = reductions(candidate)
    need(
        len(checked) == len(heads) and all(r["axis"] == 1 and r["shape"] == [f, w] for r in checked)
    )
    return candidate, dict(factor=f, descriptor=d)


def propose(d, cores, peak):
    """A screening hypothesis for complete row kernels. Native capacity is a hard check."""
    if d is None or cores < 1 or peak <= 0:
        return
    rows = d["rows"]
    w = d["width"]
    options = []
    for f in (1, 2, 4, 8, 16):
        if f > 1 and (rows % f or f * w > 10240 or peak * f > 2 * (248 * 1024)):
            continue
        groups = rows // f
        waves = math.ceil(groups / cores)
        issue = 156 + 68 * len(d["reductions"])
        load = len(d["shared"]) * math.ceil(w / 64)
        work = math.ceil(w / 64) * (
            len(d["ops"]) + 2 * len(d["reductions"]) + 2 * len(d["matrix"]) + 2
        )
        options.append(
            dict(f=f, groups=groups, waves=waves, cost=waves * (issue + load + f * work))
        )
    best = min(options, key=lambda v: v["cost"])
    chosen = best if best["cost"] < 0.95 * options[0]["cost"] else options[0]
    return dict(menu=options, proposed=chosen, maximum=options[-1])
