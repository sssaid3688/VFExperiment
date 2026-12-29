"""TTIR proof for fusing consecutive contraction chunks and adjacent output tiles.

Verify both original and proposed programs. Reject unrecognised data, masking,
stride, scale, tail, loop, alias or epilogue operations. The expression tree
and the logical dimensions are compared independent of their concrete tiling.
Only affine integer index calculations are interpreted.
"""

import ast, math, re, textwrap, json
from .axis19 import ID, body, words, sha_text
from dataclasses import dataclass


# Symbolic coefficients of program X, program Y, loop IV, lane 0, lane 1, constant.
@dataclass(frozen=True)
class Expr:
    x: int = 0
    y: int = 0
    t: int = 0
    a: int = 0
    b: int = 0
    c: int = 0

    def tup(self):
        return self.x, self.y, self.t, self.a, self.b, self.c

    def __add__(self, other):
        if not isinstance(other, Expr):
            raise ValueError()
        return Expr(*(x + y for x, y in zip(self.tup(), other.tup())))

    def __mul__(self, o):
        if not isinstance(o, Expr):
            raise ValueError()
        if self.literal:
            return Expr(*(self.c * v for v in o.tup()))
        if o.literal:
            return Expr(*(o.c * v for v in self.tup()))
        raise ValueError()

    @property
    def literal(self):
        return not any(self.tup()[:-1])

    def expand(self, axis):
        if self.b or axis not in (0, 1):
            raise ValueError()
        if axis == 0:
            return Expr(self.x, self.y, self.t, 0, self.a, self.c)
        return self


@dataclass(frozen=True)
class Pointer:
    arg: int
    idx: Expr

    def expand(self, axis):
        return Pointer(self.arg, self.idx.expand(axis))


@dataclass(frozen=True)
class Predicate:
    bounds: frozenset

    def expand(self, axis):
        return Predicate(frozenset((l.expand(axis), r) for l, r in self.bounds))


def single_dot(text, grid):
    try:
        return _contract(text, tuple(grid))
    except (
        AttributeError,
        IndexError,
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        ZeroDivisionError,
    ):
        return None


def _contract(text, grid):
    if len(grid) != 3 or grid[2] != 1 or min(grid) <= 0:
        return
    if text.count("tt.dot ") != 1 or text.count("scf.for ") != 1:
        return
    if any(
        x in text
        for x in (
            "scf.if",
            "tt.atomic",
            "tt.trans",
            "volatile",
            "tt.extern_elementwise",
            "tt.call",
            "tt.inline_asm",
        )
    ):
        return
    dot = re.search(
        r" = tt.dot .*? : tensor<(\d+)x(\d+)xf16> \* tensor<(\d+)x(\d+)xf16> -> tensor<(\d+)x(\d+)xf32>",
        text,
    )
    if not dot:
        return
    bm, bk, q, bn, r, s = map(int, dot.groups())
    if bk != q or bm != r or bn != s or min(bm, bn, bk) < 16:
        return
    M = Expr(x=bm, a=1)
    N = Expr(y=bn, b=1)
    KA = Expr(t=bk, b=1)
    KB = Expr(t=bk, a=1)
    env = {}
    reads = {}
    out = None
    state = 0
    product = None
    end = False

    def val(x):
        if x not in env and re.fullmatch(r"%arg\d+", x):
            return Pointer(int(x[4:]), Expr())
        return env[x]

    def index(p):
        if not isinstance(p, Pointer):
            raise ValueError()
        return p

    def bounds(key):
        b = val(key)
        if not isinstance(b, Predicate):
            raise ValueError()
        return b.bounds

    def fp(t):
        if not isinstance(t, str):
            raise ValueError()
        return t

    for full in text.splitlines():
        if not full.startswith("    "):
            continue
        line = body(full)
        if line == "tt.return":
            end = True
            continue
        if end:
            return
        if line.startswith("scf.yield "):
            if state != 1 or words(line) != [product]:
                return
            state = 2
            continue
        if line == "}":
            if state != 2:
                return
            state = 3
            continue
        if line.startswith("tt.store "):
            a = words(line)
            if state != 3 or out is not None or len(a) not in (2, 3):
                return
            out = index(val(a[0])), fp(val(a[1])), bounds(a[2]) if len(a) == 3 else frozenset()
            continue
        key, sep, expr = line.partition(" = ")
        if not sep or not re.fullmatch(ID, key):
            return
        op = expr.split()[0]
        a = words(expr)
        if op == "arith.constant":
            im = re.fullmatch(
                r"arith.constant (?:dense<)?(-?\d+)>? : (?:tensor<(?:\d+x)*)?i32>?", expr
            )
            fl = re.fullmatch(
                r"arith.constant (?:dense<)?(-?[0-9A-F.xeE+-]+)>? : (?:tensor<(?:\d+x)*)?(f16|f32)>?",
                expr,
            )
            if im:
                v = Expr(c=int(im[1]))
            elif fl:
                v = f"const({fl[1]},{fl[2]})"
            else:
                return
        elif op == "tt.get_program_id":
            if expr.split()[1] not in ("x", "y"):
                return
            v = Expr(**{expr.split()[1]: 1})
        elif op == "tt.make_range":
            if "start = 0 : i32" not in expr:
                return
            v = Expr(a=1)
        elif op == "tt.splat" or op == "tt.broadcast":
            v = val(a[0])
        elif op == "tt.expand_dims":
            z = val(a[0])
            axis = int(re.search(r"axis = (\d+)", expr)[1])
            v = f"expand{axis}({z})" if isinstance(z, str) else z.expand(axis)
        elif op in ("arith.addi", "arith.muli"):
            u, w = map(val, a)
            if not isinstance(u, Expr) or not isinstance(w, Expr):
                return
            v = u + w if op.endswith("addi") else u * w
        elif op == "tt.addptr":
            p = index(val(a[0]))
            v = Pointer(p.arg, p.idx + val(a[1]))
        elif op == "arith.cmpi":
            if not expr.startswith("arith.cmpi slt,"):
                return
            u, w = map(val, a)
            if not w.literal or w.c <= 0:
                return
            v = Predicate(frozenset({(u, w.c)}))
        elif op == "arith.andi":
            v = Predicate(bounds(a[0]) | bounds(a[1]))
        elif op == "tt.load":
            if len(a) not in (1, 3):
                return
            ptr = index(val(a[0]))
            if len(a) == 3 and not re.fullmatch(
                r"const\(0(?:\.0+)?(?:e\+0+)?,f(?:16|32)\)", fp(val(a[2]))
            ):
                return
            dims = re.search(r": tensor<((?:\d+x)+)!tt\.ptr<f(?:16|32)>>", expr)
            if not dims:
                return
            extents = tuple(map(int, dims[1][:-1].split("x")))
            reads[key] = (ptr, bounds(a[1]) if len(a) == 3 else frozenset(), state, extents)
            v = f"in[{ptr.arg}]"
        elif op == "scf.for":
            pat = (
                r"scf.for ("
                + ID
                + r") = ("
                + ID
                + r") to ("
                + ID
                + r") step ("
                + ID
                + r") iter_args\(("
                + ID
                + r") = ("
                + ID
                + r")\) -> \(tensor<\d+x\d+xf32>\)\s+: i32 \{"
            )
            match = re.fullmatch(pat, expr)
            if not match or state:
                return
            iv, lo, hi, step, acc, init = match.groups()
            if val(lo) != Expr() or val(step) != Expr(c=1) or not val(hi).literal:
                return
            if not re.fullmatch(r"const\(0(?:\.0+)?(?:e\+0+)?,f32\)", fp(val(init))):
                return
            loops = val(hi).c
            env[iv] = Expr(t=1)
            env[acc] = "acc"
            v = "dot"
            state = 1
        elif op == "tt.dot":
            if state != 1 or len(a) != 3 or a[2] != acc:
                return
            lhs, rhs = a[:2]
            product = key
            v = "product"
        elif op in {
            "arith.extf",
            "arith.truncf",
            "arith.addf",
            "arith.subf",
            "arith.mulf",
            "arith.divf",
            "arith.negf",
            "math.absf",
            "math.exp",
            "math.sqrt",
            "math.rsqrt",
            "arith.maximumf",
            "arith.minimumf",
            "arith.maxnumf",
            "arith.minnumf",
        }:
            if state == 1:
                return
            v = (
                op
                + "("
                + ",".join(fp(val(x)) for x in a)
                + "):"
                + expr.rsplit("x", 1)[-1].rstrip(">")
            )
        else:
            return
        env[key] = v
    if not (out and product and end and state == 3):
        return
    pa, am, sa, la = reads[lhs]
    pb, bmasks, sb, lb = reads[rhs]
    po, tree, om = out
    if la != (bm, bk) or lb != (bk, bn):
        return
    if sa != 1 or sb != 1 or "dot" not in tree or pa.arg == po.arg or pb.arg == po.arg:
        return
    k = pa.idx.a
    n = pb.idx.t // bk
    if (
        k < 1
        or n < 1
        or pa.idx != M * Expr(c=k) + KA
        or pb.idx != KB * Expr(c=n) + N
        or po.idx != M * Expr(c=n) + N
    ):
        return
    sizes = {v for u, v in am | om if u == M}
    if len(sizes) > 1:
        return
    m = next(iter(sizes), grid[0] * bm)
    if grid[:2] != (math.ceil(m / bm), math.ceil(n / bn)) or loops != math.ceil(k / bk):
        return
    if max(grid[0] * bm * k, loops * bk * n, grid[0] * bm * n) + max(bm, bn, bk) >= 2**31:
        return

    def check(preds, spec):
        return all(x in spec and spec[x][0] == v for x, v in preds) and all(
            full or (x, v) in preds for x, (v, full) in spec.items()
        )

    ms = (m, m % bm == 0)
    ns = (n, n % bn == 0)
    ks = (k, k % bk == 0)
    if (
        not check(am, {M: ms, KA: ks})
        or not check(bmasks, {N: ns, KB: ks})
        or not check(om, {M: ms, N: ns})
    ):
        return
    extras = {}
    for name, (p, mask, region, extents) in reads.items():
        if name in (lhs, rhs):
            continue
        if region == 1 or p.arg in (pa.arg, pb.arg, po.arg) or p.arg in extras:
            return
        # A rank-one extra is indexed before its later leading-axis expansion.
        # Prove its own tail bound before canonicalizing the physical lane.
        if extents == (bn,):
            lane = Expr(y=bn, a=1)
            if p.idx != lane or not check(mask, {lane: ns}):
                return
            if not re.search(
                r"expand0\((?:arith\.(?:extf|truncf)\()?in\[" + str(p.arg) + r"\]", tree
            ):
                return
            extras[p.arg] = "column"
        elif extents == (1, bn) and p.idx == N and check(mask, {N: ns}):
            extras[p.arg] = "column"
        elif extents == (bm, bn) and p.idx == M * Expr(c=n) + N and check(mask, {N: ns, M: ms}):
            extras[p.arg] = "output"
        else:
            return
    return dict(
        m=m,
        n=n,
        k=k,
        bm=bm,
        bn=bn,
        bk=bk,
        lhs=pa.arg,
        rhs=pb.arg,
        out=po.arg,
        extras=[[i, v] for i, v in sorted(extras.items())],
        post=tree,
    )


def knobs(src, names, consts, meta):
    """Locate constexpr positions from use sites, independent of argument spelling."""
    try:
        tree = ast.parse(textwrap.dedent(src))
    except SyntaxError:
        return

    def primitive(call, name):
        return (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == name
        )

    def pid1(c):
        return (
            primitive(c, "program_id")
            and len(c.args) == 1
            and isinstance(c.args[0], ast.Constant)
            and c.args[0].value == 1
        )

    loop = set()
    col = set()
    lanes = set()
    for node in ast.walk(tree):
        if primitive(node, "cdiv") and len(node.args) == 2 and isinstance(node.args[1], ast.Name):
            loop.add(node.args[1].id)
        if primitive(node, "arange") and len(node.args) == 2 and isinstance(node.args[1], ast.Name):
            lanes.add(node.args[1].id)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            for operand, c in [(node.left, node.right), (node.right, node.left)]:
                if pid1(operand) and isinstance(c, ast.Name):
                    col.add(c.id)

    def match(collection, required):
        return [
            i
            for i, name in enumerate(names)
            if name in collection & lanes and consts.get(i) == required
        ]

    bn = match(col, meta["bn"])
    bk = match(loop, meta["bk"])
    if len(bn) != 1 or len(bk) != 1 or bn == bk:
        return
    return dict(bn=bn[0], bk=bk[0])
