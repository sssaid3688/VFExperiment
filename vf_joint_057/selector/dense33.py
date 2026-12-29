"""Prove and canonicalize statically full, disjoint contiguous TTIR maps.

This is an additional candidate, never a default replacement. No floating-point
instructions are changed, and unknown integer dataflow is rejected.
"""

from hashlib import sha256
import re, math
from . import geometry

SSA = re.compile(r"%\w+")
INT32 = 2**31


class Ineligible(ValueError):
    pass


def require(predicate, reason):
    if not predicate:
        raise Ineligible(reason)


def digest(s):
    return sha256(s.encode()).hexdigest()


def closed(text, grid, layout):
    # Geometry independently re-derives each addptr polynomial and the single store.
    shape = geometry.proof(text, grid)
    require(shape and text.count("tt.func ") == 1, "not a linear map")
    width = shape["width"]
    size = math.prod(grid) * width
    require(0 < size < INT32 and "%vfdense" not in text, "invalid index domain")
    require(len(layout) == 1 and len(layout[0]) >= 2, "unknown binding")
    for i, binding in enumerate(layout[0]):
        require(
            len(binding) == 3 and binding[0] >= size and binding[1] is True and binding[2] == i,
            "not disjoint",
        )
    pointers = {}
    ptrargs = {}
    limits = {}
    truths = set()
    inequalities = []
    edits = {}
    drop = set()
    seen = set()
    touched = []

    def record(name, lo, hi):
        require(0 <= lo <= hi < INT32, "invalid signed bounds")
        limits[name] = (lo, hi)

    def bounds(name):
        require(name in limits, "unknown interval")
        return limits[name]

    for lineno, line in enumerate(text.splitlines()):
        if not line.startswith("    "):
            continue
        code, loc, tail = line.strip().partition(" loc(")
        lhs, mark, rhs = code.partition(" = ")
        if not mark:
            lhs, rhs = None, lhs
        kind = rhs.split()[0]
        operands, colon, types = rhs.partition(" : ")
        args = SSA.findall(operands)
        if lhs:
            require(lhs not in seen, "not SSA")
            seen.add(lhs)
        if kind == "tt.get_program_id":
            axis = rhs.split()[1]
            require(axis in ("x", "y"), "pid")
            record(lhs, 0, grid["xy".index(axis)] - 1)
        elif kind == "tt.make_range":
            record(lhs, 0, width - 1)
        elif kind == "arith.constant":
            a = re.fullmatch(r"arith.constant (\d+) : i32", rhs)
            b = re.fullmatch(r"arith.constant dense<(\d+)> : tensor<\d+xi32>", rhs)
            if not a and not b:
                require(
                    re.fullmatch(
                        r"arith.constant dense<[^<>[\]]+> : tensor<\d+x(?:bf16|f16|f32|f64)>", rhs
                    ),
                    "non-splat constant",
                )
                continue
            value = int((a or b)[1])
            record(lhs, value, value)
        elif kind == "tt.splat":
            require(len(args) == 1, "splat arity")
            match = re.fullmatch(r"%arg(\d+)", args[0])
            if match:
                require("!tt.ptr<" in types and int(match[1]) < len(layout[0]), "pointer")
                ptrargs[lhs] = int(match[1])
                continue
            record(lhs, *bounds(args[0]))
        elif kind in ("arith.addi", "arith.muli"):
            require(len(args) == 2, "integer arity")
            a, b = map(bounds, args)
            if kind == "arith.addi":
                record(lhs, a[0] + b[0], a[1] + b[1])
            else:
                record(lhs, a[0] * b[0], a[1] * b[1])
        elif kind == "arith.cmpi":
            require(re.fullmatch(r"arith.cmpi slt, %\w+, %\w+", operands), "invalid predicate")
            left, right = map(bounds, args)
            require(left[1] < right[0], "partial tile or unresolved mask")
            inequalities.append([lhs, left, right])
            truths.add(lhs)
        elif kind == "arith.andi":
            require(len(args) == 2 and all(a in truths for a in args), "unknown conjunction")
            truths.add(lhs)
        elif kind == "tt.addptr":
            require(
                len(args) == 2 and args[0] in ptrargs and bounds(args[1]) == (0, size - 1),
                "partial address",
            )
            pointers[lhs] = ptrargs[args[0]]
            edits[lineno] = (
                f"{lhs} = tt.addptr {args[0]}, %vfdenseIndex" + colon + types + loc + tail
            )
            continue
        elif kind in ("tt.load", "tt.store"):
            isload = kind == "tt.load"
            expected = 1 if isload else 2
            require(
                args and args[0] in pointers and operands == kind + " " + ", ".join(args),
                "access format",
            )
            require(len(args) in ((1, 2, 3) if isload else (2, 3)), "access arity")
            if len(args) > expected:
                require(args[expected] in truths, "unproved access")
            if not isload:
                require(
                    args[1] not in limits and args[1] not in truths and args[1] in seen,
                    "integer output",
                )
            touched.append((pointers[args[0]], kind))
            prefix = f"{lhs} = " if lhs else ""
            edits[lineno] = (
                prefix + kind + " " + ", ".join(args[:expected]) + colon + types + loc + tail
            )
            continue
        else:
            require(
                not any(
                    a in limits
                    or a in truths
                    or a in pointers
                    or a in ptrargs
                    or a.startswith("%arg")
                    for a in args
                ),
                "index used in payload",
            )
            continue
        drop.add(lineno)
    require(len(inequalities) > 0, "no proved predicates to remove")
    stores = [p for p, k in touched if k == "tt.store"]
    require(
        len(stores) == 1 and all(p != stores[0] for p, k in touched if k == "tt.load"),
        "read-write overlap",
    )
    require({p for p, k in touched} == set(range(len(layout[0]))), "unused binding")
    return shape, size, inequalities, touched, edits, drop


def rewrite(text, grid, layout, width=None):
    shape, size, inequalities, touched, edits, drop = closed(text, grid, layout)
    old = shape["width"]
    width = old if width is None else width
    require(
        type(width) == int and width >= 16 and width & (width - 1) == 0 and size % width == 0,
        "uncovered width",
    )
    new_grid = (size // width, 1, 1)
    prelude = [
        "%vfdensePid = tt.get_program_id x : i32",
        f"%vfdenseWidth = arith.constant {width} : i32",
        "%vfdenseStart = arith.muli %vfdensePid, %vfdenseWidth : i32",
        f"%vfdenseRange = tt.make_range {{end = {width} : i32, start = 0 : i32}} : tensor<{width}xi32>",
        f"%vfdenseBlock = tt.splat %vfdenseStart : i32 -> tensor<{width}xi32>",
        f"%vfdenseIndex = arith.addi %vfdenseBlock, %vfdenseRange : tensor<{width}xi32>",
    ]
    lines = []
    for n, line in enumerate(text.splitlines()):
        if n == min(drop):
            lines.extend("    " + code for code in prelude)
        if n in drop:
            continue
        if n in edits:
            line = "    " + edits[n]
        lines.append(
            line.replace(f"tensor<{old}x", f"tensor<{width}x") if line.startswith("    ") else line
        )
    out = "\n".join(lines) + ("\n" if text.endswith("\n") else "")
    proof = geometry.proof(out, new_grid)
    require(
        proof and proof["axis"] == 0 and proof["width"] == width and proof["extent"] == size,
        "failed reproving map",
    )
    require(all(shape[k] == proof[k] for k in ["streams", "work", "heavy"]), "changed payload")
    return out, dict(
        original=digest(text),
        candidate=digest(out),
        before=shape,
        after=proof,
        checks=inequalities,
        streams=touched,
        layout=layout,
        grid=list(grid),
        newgrid=list(new_grid),
        coverage=size,
    )
