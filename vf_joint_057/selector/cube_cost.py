"""Predict the relative service of different windows of an affine contraction."""

import json, math
from pathlib import Path
from functools import lru_cache
from hashlib import sha256


def menu(d):
    """Use candidate axes rather than operator identifiers or model keys."""
    h = d["bm"]
    original = (d["bn"], d["bk"])
    plans = [original]
    # Keep the submitted tile, and independent neighbouring K and N windows.
    # 512 / 256 / 128 are powers of two within the target L0A/B bounds.
    for col, size in [(64, 256), (128, 256), (64, 512), (128, 128)]:
        if col < original[0] or size < original[1]:
            continue
        if col % original[0] or size % original[1]:
            continue
        if max(2 * h * size, 2 * col * size) > 65536 or 4 * h * col > 262144:
            continue
        if size > d["k"] or (col > d["n"] and col != original[0]):
            continue
        if (col, size) not in plans:
            plans.append((col, size))
    return plans


def feature(d, width, size, cores):
    m, k, n = d["m"], d["k"], d["n"]
    h = d["bm"]
    a = math.ceil(m / h)
    b = math.ceil(n / width)
    steps = math.ceil(k / size)
    tasks = a * b
    waves = math.ceil(tasks / cores)
    slots = max(1, cores)
    hot = min(1.0, (2.0 * k * n) / (96.0 * 2**20))
    wide = min(1.0, max(0.0, math.log2(h / 16) / 2))
    load = size * (h + width) * 2
    work = h * size * width
    ratio = waves / (tasks / slots)
    c = math.log2(width / 64.0)
    r = math.log2(size / 128.0)
    # Each pair has the same logical DAG but different grid, loop and tile.
    # Inputs are continuous descriptors. No shape, benchmark or entry ID.
    return [
        math.log(waves),
        math.log(steps),
        math.log(load / 32768),
        math.log(work / 131072),
        math.log(ratio),
        1.0 / waves,
        math.log(1 + steps * waves),
        math.log(1 + load / 32768),
        math.log(1 + work / 262144),
        float(waves - tasks / slots),
        min(1.0, tasks / slots),
        c * hot,
        r * hot,
        c * wide,
        r * wide,
        wide * math.log(ratio),
        hot * math.log(ratio),
        c * r,
        c * c,
        r * r,
        c * math.log(1 + k / 4096.0),
        r * math.log(1 + k / 4096.0),
        c * math.log(1 + n / 4096.0),
        r * math.log(1 + n / 4096.0),
        (steps * size - k) / k,
        (b * width - n) / n,
        c * hot * wide,
        r * hot * wide,
    ]


def fit(groups, penalty=0.25):
    """Ridge fit to within-specialization log time differences. One weight per shape."""
    count = len(feature(dict(m=1, n=1, k=1, bm=16), 64, 64, 28))
    sums = [[float(i == j) * penalty for j in range(count)] + [0.0] for i in range(count)]
    for group in groups:
        fv = [feature(x["meta"], x["meta"]["bn"], x["meta"]["bk"], 28) for x in group]
        n = len(group)
        for i, a in enumerate(group):
            for j, b in enumerate(group[:i]):
                diff = [s - t for s, t in zip(fv[i], fv[j])]
                dy = math.log(a["us"] / b["us"])
                for row, x in zip(sums, diff):
                    for idx, y in enumerate(diff + [dy]):
                        row[idx] += 2 * x * y / (n * (n - 1))
    for k in range(count):
        pivot = sums[k][k]
        assert pivot > 1e-12
        sums[k] = [x / pivot for x in sums[k]]
        for j in range(count):
            if k != j:
                sums[j] = [x - sums[j][k] * v for x, v in zip(sums[j], sums[k])]
    return [r[-1] for r in sums]


@lru_cache(None)
def params():
    return json.loads(Path(__file__).with_name("model19.json").read_text())["coef"]


def predict(d, cores, coef=None):
    if coef is None:
        coef = params()
    plans = menu(d)
    scores = []
    for n, k in plans:
        vec = feature(d, n, k, cores)
        assert len(vec) == len(coef)
        score = math.fsum(x * y for x, y in zip(coef, vec))
        scores.append(
            dict(
                bn=n,
                bk=k,
                logcost=score,
                logical_programs=math.ceil(d["m"] / d["bm"]) * math.ceil(d["n"] / n),
                steps=math.ceil(d["k"] / k),
            )
        )
    best = min(scores, key=lambda x: x["logcost"])
    gain = scores[0]["logcost"] - best["logcost"]
    return dict(
        choices=scores,
        proposed=best if gain > math.log(1.05) else scores[0],
        predicted_gain=math.exp(gain),
    )
