"""Conservative, host-only TTIR axis analysis. No knowledge of entry symbols."""

from dataclasses import dataclass, asdict
from math import prod
import re, hashlib

ID = r"%[a-zA-Z_0-9]+"


def sha_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def body(line):
    return line.split(" loc(")[0].strip()


def words(line):
    return re.findall(ID, line.split(" : ")[0])


def values(text):
    return [body(s) for s in text.splitlines() if s.startswith("    ")]


def pure(text):
    return all(
        k not in text
        for k in (
            "scf.",
            "tt.dot",
            "tt.atomic",
            "tt.inline_asm",
            "tt.call",
            "volatile",
            "tt.extern_elementwise",
            "tt.print",
            "tt.assert",
        )
    )


def reductions(text):
    """Only single-value, first-order floating reductions in canonical form."""
    result = []
    lines = text.splitlines()
    for i, s in enumerate(lines):
        if ' = "tt.reduce"' not in s:
            continue
        h = re.fullmatch(
            r"(\s+)(" + ID + r') = "tt.reduce"\((' + ID + r")\) <\{axis = (\d+) : i32\}> \(\{", s
        )
        if not h or i + 4 >= len(lines):
            continue
        spaces, out, src, axis = h.groups()
        blk, mathop, ret, end = lines[i + 1 : i + 5]
        args = re.findall(r"(" + ID + r"): f32\b", blk)
        if not blk.strip().startswith("^bb0(") or len(args) != 2:
            continue
        m = re.fullmatch(
            r"("
            + ID
            + r") = arith\.(maxnumf|minnumf|maximumf|minimumf|addf) ("
            + ID
            + r"), ("
            + ID
            + r") : f32",
            body(mathop),
        )
        if not m or list(m.groups()[2:]) != args:
            continue
        if body(ret) != "tt.reduce.return " + m[1] + " : f32":
            continue
        ty = re.fullmatch(
            r"\}\) : \(tensor<((?:\d+x)+)f32>\) -> (f32|tensor<(?:\d+x)+f32>)", body(end)
        )
        if not ty:
            continue
        shape = [int(v) for v in ty[1][:-1].split("x")]
        ax = int(axis)
        if ax >= len(shape) or not all(0 < v < 2**30 for v in shape):
            continue
        other = shape[:ax] + shape[ax + 1 :]
        want = "tensor<" + "".join(str(v) + "x" for v in other) + "f32>" if other else "f32"
        if ty[2] != want:
            continue
        result.append(dict(line=i, axis=ax, source=src, output=out, shape=shape, op=m[2]))
    return result


def lift(text):
    """Factor per-lane NaN exclusion out of the horizontal maximum/minimum.

    The baseline reduction starts with -inf or +inf. Replace unordered lanes by
    that same identity, then apply the target's native propagating reduction.
    The mask is kept even for well-behaved inputs. No finite-math assumption.
    """
    if "%vfaxis" in text:
        raise ValueError("reserved temporary")
    lines = text.splitlines(keepends=True)
    changes = []
    for item in reversed(reductions(text)):
        op = item["op"]
        if op not in ("maxnumf", "minnumf"):
            continue
        idx = item["line"]
        d = "".join(str(v) + "x" for v in item["shape"])
        t = "tensor<" + d + "f32>"
        mask = "tensor<" + d + "i1>"
        init = "0xFF800000" if op == "maxnumf" else "0x7F800000"
        src = item["source"]
        base = "%vfaxis" + str(idx)
        before = lines[idx]
        indent = before[: len(before) - len(before.lstrip())]
        extra = [
            f"{base}_fill = arith.constant dense<{init}> : {t}",
            f"{base}_ok = arith.cmpf oeq, {src}, {src} : {t}",
            f"{base}_data = arith.select {base}_ok, {src}, {base}_fill : {mask}, {t}",
        ]
        lines[idx + 2] = lines[idx + 2].replace("arith." + op, "arith." + op[:3] + "imumf")
        lines[idx] = "".join(indent + x + "\n" for x in extra) + before.replace(
            "(" + src + ")", "(" + base + "_data)"
        )
        changes.append(dict(axis=item["axis"], op=op, shape=item["shape"], init=init))
    if not changes:
        raise ValueError("no reducible operation")
    return "".join(lines), changes[::-1]
