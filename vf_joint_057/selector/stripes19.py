"""Experimental horizontal fusion of disjoint TTIR row fragments.

For q consecutive program instances, each pointer is either a shared read
or advances by a statically verified row stride. All written intervals must
tile a distinct contiguous output exactly. No source-name dispatch.
"""

import math, re, collections
from dataclasses import dataclass


@dataclass(frozen=True)
class Base:
    arg: int
    stride: int
    symbol: str


@dataclass(frozen=True)
class Access:
    base: Base
    lanes: int
    column: int


ID = r"%\w+"
POINTS = {
    "arith." + op
    for op in (
        "extf",
        "truncf",
        "addf",
        "subf",
        "mulf",
        "divf",
        "negf",
        "maximumf",
        "minimumf",
        "maxnumf",
        "minnumf",
        "cmpf",
        "select",
    )
} | {"math." + op for op in ("absf", "sqrt", "rsqrt", "log", "exp", "erf")}


def require(flag):
    if not flag:
        raise ValueError("not a disjoint fragment map")


def body(line):
    return line.strip().split(" loc(")[0]


def signature(text, grid, factor, tensors):
    try:
        return inspect(text, grid, factor, tensors)
    except (ValueError, IndexError, KeyError, AttributeError, TypeError, OverflowError):
        return None


def inspect(text, grid, factor, tensors):
    rows = grid[0]
    require(
        len(grid) == 3
        and tuple(grid[1:]) == (1, 1)
        and type(factor) is int
        and 1 < factor <= 64
        and rows > 0
        and rows % factor == 0
        and tensors
        and "%vfsg" not in text
    )
    require(text.count("tt.func ") == 1 and text.count("tt.return") == 1)
    (header,) = [v for v in text.splitlines() if v.lstrip().startswith("tt.func public ")]
    ptr = {}
    scalars = {}
    constants = {}
    dense = {}
    payload = set()
    for a, t in re.findall(r"(%arg\d+): (!tt\.ptr<f16>|i32)(?=[ ,)])", header):
        if t == "i32":
            scalars[a] = 0
        else:
            ptr[a] = Base(int(a[4:]), 0, a)
    require(len(ptr) >= 2 and len(ptr) + len(scalars) == len(re.findall(r"%arg\d+:", header)))
    lanes = pid = None
    w = 0
    views = {}
    memory = []
    ops = []
    extents = {}
    # A scalar tracked as zero does not change inside a group. A positive
    # coefficient is restricted to an unshifted multiple of the program id.
    # Runtime scalar operands may contribute only to invariant addresses.
    for n, line in enumerate(text.splitlines()):
        if not line.startswith("    "):
            continue
        s = body(line)
        if s == "tt.return":
            continue
        key, sep, op = s.partition(" = ")
        if not sep:
            key = None
            op = s
        require(key is None or re.fullmatch(ID, key))
        kind = op.split()[0]
        args = re.findall(ID, op.split(" : ")[0])
        if kind == "tt.get_program_id":
            require(pid is None and op == "tt.get_program_id x : i32")
            pid = key
            scalars[key] = 1
            pid_line = n
        elif kind == "tt.make_range":
            r = re.fullmatch(
                r"tt.make_range \{end = (\d+) : i32, start = 0 : i32\} : tensor<(\d+)xi32>", op
            )
            require(lanes is None and r[1] == r[2])
            lanes = key
            w = int(r[1])
            lane_line = n
            require(w >= 16 and w % 16 == 0 and w * factor <= 4096)
        elif kind == "arith.constant":
            scalar = re.fullmatch(r"arith.constant (\d+) : i32", op)
            vector = re.fullmatch(r"arith.constant dense<(\d+)> : tensor<(\d+)xi32>", op)
            fp = re.fullmatch(r"arith.constant dense<[^<>]+> : tensor<(\d+)xf(16|32)>", op)
            if scalar:
                constants[key] = int(scalar[1])
                scalars[key] = 0
            elif vector:
                dense[key] = (int(vector[1]), int(vector[2]))
            elif fp:
                payload.add(key)
                ops.append(n)
                extents[n] = int(fp[1])
            else:
                raise ValueError()
        elif kind in ("arith.muli", "arith.addi", "arith.subi", "arith.divsi", "arith.remsi"):
            a, b = args
            require(op == f"{kind} {a}, {b} : i32")
            if scalars[a] == scalars[b] == 0:
                scalars[key] = 0
            elif kind == "arith.muli":
                if a in constants:
                    a, b = b, a
                stride = scalars[a] * constants[b]
                require(0 < stride and stride * rows < 2**31)
                scalars[key] = stride
            elif (
                kind == "arith.divsi"
                and a == pid
                and constants[b] > 0
                and constants[b] % factor == 0
            ):
                scalars[key] = 0
            else:
                raise ValueError()
        elif kind == "tt.addptr":
            a, b = args
            if a in ptr:
                base = ptr[a]
                require(
                    base.symbol == a
                    and a == f"%arg{base.arg}"
                    and op == f"tt.addptr {a}, {b} : !tt.ptr<f16>, i32"
                )
                step = scalars[b]
                require(not step or step % 16 == 0)
                ptr[key] = Base(base.arg, step, key)
            else:
                t = views[a]
                require(
                    w and op == f"tt.addptr {a}, {b} : tensor<{w}x!tt.ptr<f16>>, tensor<{w}xi32>"
                )
                if b == lanes:
                    require(not t.lanes)
                    views[key] = Access(t.base, 1, t.column)
                else:
                    col, width = dense[b]
                    require(width == w and col % 16 == 0 and t.column + col + w < 2**31)
                    views[key] = Access(t.base, t.lanes, t.column + col)
        elif kind == "tt.splat":
            (a,) = args
            m = re.fullmatch(r"tt.splat %\w+ : !tt.ptr<f16> -> tensor<(\d+)x!tt.ptr<f16>>", op)
            require(m and int(m[1]) == w)
            views[key] = Access(ptr[a], 0, 0)
        elif kind in ("tt.load", "tt.store"):
            v = views[args[0]]
            read = kind == "tt.load"
            require(v.lanes == 1 and w and "volatile" not in op)
            if read:
                require(key and op == f"tt.load {args[0]} : tensor<{w}x!tt.ptr<f16>>")
                payload.add(key)
            else:
                require(
                    key is None
                    and v.base.stride
                    and args[1] in payload
                    and op == f"tt.store {args[0]}, {args[1]} : tensor<{w}x!tt.ptr<f16>>"
                )
            memory.append(
                dict(
                    line=n,
                    output=not read,
                    arg=v.base.arg,
                    symbol=v.base.symbol,
                    stride=v.base.stride,
                    col=v.column,
                    value=key if read else args[1],
                )
            )
        elif kind in POINTS:
            require(w and key and args and all(a in payload for a in args))
            types = re.findall(r"tensor<(\d+)x(?:f16|f32|i1)>", op)
            require(len(types) == op.count("tensor<") and types and all(int(x) == w for x in types))
            require("fastmath" not in op and "{" not in op)
            payload.add(key)
            ops.append(n)
        else:
            raise ValueError()
    require(pid and lanes and ops and all(x == w for x in extents.values()))
    written = collections.defaultdict(list)
    inputs = set()
    bounds = {}
    for record in memory:
        a = record["arg"]
        step = record["stride"]
        col = record["col"]
        if step:
            require(step >= col + w and step * rows < 2**31)
            require(bounds.setdefault(a, step) == step)
        if record["output"]:
            written[a].append(col)
        else:
            inputs.add(a)
    require(inputs and written and set(written).isdisjoint(inputs))
    for a, cols in written.items():
        require(sorted(cols) == list(range(0, bounds[a], w)) and len(cols) * w == bounds[a])
    used = set(written) | inputs
    for call in tensors:
        require(all(call[a] and call[a][1] for a in used))
        for a, step in bounds.items():
            require(call[a][0] == rows * step)
        for rec in memory:
            require(call[rec["arg"]][0] >= rec["col"] + w)
        for a in written:
            require(all(call[a][2] != call[b][2] for b in used if b != a))
    require(sum(map(len, written.values())) >= 2 or any(not x["stride"] for x in memory))
    return dict(
        rows=rows,
        factor=factor,
        width=w,
        lanes=lanes,
        lane_line=lane_line,
        pid=pid,
        pid_line=pid_line,
        memory=memory,
        ops=ops,
        stores=sum(map(len, written.values())),
        shared=sum(not x["stride"] for x in memory),
    )


def rewrite(text, grid, factor, tensors):
    desc = inspect(text, grid, factor, tensors)
    w = desc["width"]
    g = factor
    lines = text.splitlines(keepends=True)

    def emit(records):
        return "".join("    " + s + "\n" for s in records)

    p = desc["pid"]
    lane = desc["lanes"]
    row = f"tensor<{g}xi32>"
    col = f"tensor<{w}xi32>"
    coord = f"tensor<{g}x{w}xi32>"
    a = f"tensor<{g}x1xi32>"
    b = f"tensor<1x{w}xi32>"
    lines[desc["pid_line"]] = emit(
        [
            "%vfsgprogram = tt.get_program_id x : i32",
            f"%vfsgfactor = arith.constant {g} : i32",
            f"{p} = arith.muli %vfsgprogram, %vfsgfactor : i32",
        ]
    )
    start = [
        f"%vfsgi = tt.make_range {{end = {g} : i32, start = 0 : i32}} : {row}",
        f"%vfsgj = tt.expand_dims {lane} {{axis = 0 : i32}} : {col} -> {b}",
        f"%vfsgcols = tt.broadcast %vfsgj : {b} -> {coord}",
    ]
    for step in sorted({m["stride"] for m in desc["memory"] if m["stride"]}):
        z = f"%vfsgstep{step}"
        start.extend(
            [
                f"{z} = arith.constant dense<{step}> : {row}",
                f"{z}m = arith.muli %vfsgi, {z} : {row}",
                f"{z}e = tt.expand_dims {z}m {{axis = 1 : i32}} : {row} -> {a}",
                f"{z}r = tt.broadcast {z}e : {a} -> {coord}",
                f"{z}x = arith.addi {z}r, %vfsgcols : {coord}",
            ]
        )
    lines[desc["lane_line"]] += emit(start)
    for i in desc["ops"]:
        lines[i] = lines[i].replace(f"tensor<{w}x", f"tensor<{g}x{w}x")
    for rec in desc["memory"]:
        i = rec["line"]
        step = rec["stride"]
        data = rec["value"]
        base = rec["symbol"]
        k = rec["col"]
        tag = f"%vfsgop{i}"
        shape = f"{g}x{w}" if step else str(w)
        ptr = f"tensor<{shape}x!tt.ptr<f16>>"
        ty = coord if step else col
        idx = f"%vfsgstep{step}x" if step else lane
        vec = [
            f"{tag}b = tt.splat {base} : !tt.ptr<f16> -> {ptr}",
            f"{tag}p = tt.addptr {tag}b, {idx} : {ptr}, {ty}",
        ]
        addr = tag + "p"
        if k:
            vec += [
                f"{tag}k = arith.constant dense<{k}> : {ty}",
                f"{tag}q = tt.addptr {addr}, {tag}k : {ptr}, {ty}",
            ]
            addr = tag + "q"
        if rec["output"]:
            vec += [f"tt.store {addr}, {data} : {ptr}"]
        elif step:
            vec += [f"{data} = tt.load {addr} : {ptr}"]
        else:
            half = f"tensor<{w}xf16>"
            one = f"tensor<1x{w}xf16>"
            mat = f"tensor<{g}x{w}xf16>"
            vec += [
                f"{tag}r = tt.load {addr} : {ptr}",
                f"{tag}e = tt.expand_dims {tag}r {{axis = 0 : i32}} : {half} -> {one}",
                f"{data} = tt.broadcast {tag}e : {one} -> {mat}",
            ]
        lines[i] = emit(vec)
    return "".join(lines), desc


def choose(text, grid, tensors, cores, peak):
    if not (cores > 0 and 0 < peak <= 248 * 1024):
        return None
    choices = []
    rows = grid[0]
    for factor in range(2, min(64, rows) + 1):
        if rows % factor or factor * peak > 248 * 1024:
            continue
        d = signature(text, grid, factor, tensors)
        if not d:
            continue

        def estimate(f):
            blocks = rows // f
            waves = math.ceil(blocks / cores)
            reads = len(d["memory"]) - d["shared"]
            instructions = math.ceil(d["width"] / 64) * (reads * 3 + len(d["ops"])) * f
            issue = 100 + len(d["memory"]) * 16
            gather = (f - 1) * reads * 5
            return dict(
                factor=f, waves=waves, blocks=blocks, score=waves * (issue + instructions + gather)
            )

        if not choices:
            choices.append(estimate(1))
        choices.append(estimate(factor))
    if not choices:
        return None
    best = min(choices, key=lambda z: z["score"])
    chosen = best if best["score"] < choices[0]["score"] * 0.9 else choices[0]
    return dict(menu=choices, chosen=chosen, static=choices[-1])
