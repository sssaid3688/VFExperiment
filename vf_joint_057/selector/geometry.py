"""Recognize an independent, contiguous TTIR axis and verify a second specialization.

No name, model, timing record, or argument spelling is consumed by this module.
All unknown operations, nonuniform reductions and ambiguous index maps keep their
original launch. Width substitutions are validated before any alternative runs.
"""

from math import prod, ceil
from hashlib import sha256
import re


def proof(text, grid):
    if len(grid) != 3 or grid[2] != 1 or min(grid) < 1:
        return None
    lines = [s.strip().split(" loc(")[0] for s in text.splitlines() if s.startswith("    ")]
    ops = {}
    constants = {}
    pids = {}
    pointers = {}
    access = []
    stores = 0
    axes = {}
    range_id = None
    width = None
    work = 0
    heavy = 0
    for line in lines:
        if line.startswith("tt.return"):
            continue
        result, _, op = line.partition(" = ")
        if not _:
            result = None
            op = line
        if not op:
            return None
        kind = op.split()[0]
        operands = re.findall(r"%\w+", op.split(" : ")[0])
        if result:
            ops[result] = (kind, operands)
        if kind == "tt.make_range":
            match = re.match(r"tt.make_range \{end = (\d+) : i32, start = 0 : i32\}", op)
            if not match or range_id:
                return None
            range_id = result
            width = int(match[1])
        elif kind == "tt.get_program_id":
            axis = op.split()[1]
            if axis not in ("x", "y") or axis in pids.values():
                return None
            pids[result] = axis
        elif kind == "arith.constant":
            match = re.fullmatch(r"arith.constant (\d+) : i32", op)
            if match:
                constants[result] = int(match[1])
            elif not re.match(r"arith.constant dense<[^<>[\]]+> : tensor<", op):
                return None
        elif kind == "tt.addptr":
            if len(operands) != 2:
                return None
            base, idx = operands
            tag, args = ops.get(base, ("", []))
            if tag != "tt.splat" or len(args) != 1 or not re.fullmatch(r"%arg\d+", args[0]):
                return None
            pointers[result] = (args[0], idx)
        elif kind in ("tt.load", "tt.store"):
            if not operands or operands[0] not in pointers or "volatile" in op:
                return None
            if kind == "tt.store":
                stores += 1
            access.append(pointers[operands[0]])
        elif kind in ("tt.splat", "arith.muli", "arith.addi", "arith.cmpi", "arith.andi"):
            pass
        elif kind in (
            "arith.addf",
            "arith.subf",
            "arith.mulf",
            "arith.divf",
            "arith.negf",
            "arith.truncf",
            "arith.extf",
            "arith.maximumf",
            "arith.minimumf",
            "arith.select",
            "math.absf",
            "math.sqrt",
            "math.exp",
            "math.erf",
            "math.rsqrt",
            "math.log",
        ):
            work += 1
            heavy += kind in (
                "arith.divf",
                "math.exp",
                "math.erf",
                "math.log",
                "math.sqrt",
                "math.rsqrt",
            )
        else:
            return None
    if not range_id or stores != 1 or len(access) < 2 or not pids:
        return None
    if len(pids) == 1:
        if set(pids.values()) != {"x"} or grid[1] != 1:
            return None
        axis = 0
    elif len(pids) == 2:
        axis = 1
    else:
        return None

    # Index polynomials (row coefficient, tile coefficient, lane coefficient).
    def affine(key):
        if key == range_id:
            return (0, 0, 1)
        if key in pids:
            return (0, 1, 0) if pids[key] == "xy"[axis] else (1, 0, 0)
        kind, args = ops[key]
        if kind == "tt.splat":
            return affine(args[0])
        if kind == "arith.muli":
            a, b = args
            if a in constants:
                a, b = b, a
            return tuple(v * constants[b] for v in affine(a))
        if kind == "arith.addi":
            return tuple(a + b for a, b in zip(affine(args[0]), affine(args[1])))
        raise ValueError("non-affine")

    extent = grid[axis] * width
    if prod(grid) * width >= 2**31:
        return None
    expected = (extent if axis else 0, width, 1)
    try:
        if any(affine(idx) != expected for ptr, idx in access):
            return None
    except (KeyError, IndexError, ValueError, RecursionError):
        return None
    # Do not allow uses of program id or lane index in the payload. Masks
    # and data must reference the combined invariant index.
    tile_pid = next(k for k, v in pids.items() if v == "xy"[axis])

    def users(key):
        return [k for k, (_, args) in ops.items() if key in args]

    mul = users(tile_pid)
    if len(mul) != 1 or ops[mul[0]][0] != "arith.muli":
        return None
    factor = [x for x in ops[mul[0]][1] if constants.get(x) == width]
    if len(factor) != 1 or users(factor[0]) != mul:
        return None
    splat = users(mul[0])
    if len(splat) != 1 or ops[splat[0]][0] != "tt.splat":
        return None
    join = users(range_id)
    if len(join) != 1 or users(splat[0]) != join or ops[join[0]][0] != "arith.addi":
        return None
    if sorted(ops[join[0]][1]) != sorted([range_id, splat[0]]):
        return None
    for line in lines:
        if line.startswith("tt.store") and set(re.findall(r"%\w+", line)) & {
            range_id,
            tile_pid,
            mul[0],
            splat[0],
        }:
            return None
    if set(re.findall(r"tensor<(\d+)x", text)) != {str(width)}:
        return None
    norm = []
    for line in lines:
        line = line.replace("tensor<" + str(width) + "x", "tensor<Wx")
        line = line.replace("end = " + str(width) + " : i32", "end = W : i32")
        if line.startswith(factor[0] + " = "):
            line = factor[0] + " = arith.constant W : i32"
        norm.append(re.sub(re.escape(factor[0]) + r"\b", "%WIDTH", line))
    return dict(
        axis=axis,
        width=width,
        extent=extent,
        work=work,
        heavy=heavy,
        streams=len(access),
        signature=sha256("\n".join(norm).encode()).hexdigest(),
    )


# The native target's UB allocator permits 2031616 bits. Each alternative
# must be buildable in all comparison roles, including the unfused reference.
# Use peak memory from the original compilation as a conservative screen.
UB_LIMIT_BYTES = 2031616 // 8


def peak_bytes(decision):
    return max(obj["features"]["peak_ub_bytes"] for obj in decision["objects"].values())


def options(info, grid, cores, peak=0):
    axis = info["axis"]
    extent = info["extent"]
    default = info["width"]
    menu = []
    for width in sorted({256, 512, 1024, 2048, 4096, default}):
        if extent % width:
            continue
        if width > default and (peak <= 0 or width * peak >= UB_LIMIT_BYTES * default):
            continue
        # Keep independent row-pitch and tile-width constants distinguishable.
        if axis and width == extent and width != default:
            continue
        g = list(grid)
        g[axis] = extent // width
        count = prod(g)
        waves = ceil(count / cores)
        # Fixed issue cost plus per-vector compute and memory service. A partial
        # final wave costs one launch on the critical core.
        service = max(
            info["streams"] * width / 128, (info["work"] + 3 * info["heavy"]) * width / 64
        )
        cost = waves * (80 + service)
        menu.append(dict(width=width, grid=g, tasks=count, waves=waves, service=service, cost=cost))
    return menu


def recommend(info, grid, cores, peak=0):
    menu = options(info, grid, cores, peak)
    anchor = next(v for v in menu if v["width"] == info["width"])
    best = min(menu, key=lambda v: (v["cost"], v != anchor, v["width"]))
    return dict(
        peak_bytes=peak,
        ub_limit=UB_LIMIT_BYTES,
        menu=menu,
        original=anchor,
        proposed=best if best["cost"] < 0.95 * anchor["cost"] else anchor,
    )
