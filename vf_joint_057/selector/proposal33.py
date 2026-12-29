"""Structural eligibility only. Neither object IDs nor development timings enter eligibility."""

import math
from . import dense33
from .buffer30 import digest, extend


def propose(pool, ballot, text, layout):
    if pool["kind"] != "independent":
        return []
    grid = pool["items"][0]["grid"]
    try:
        _, info = dense33.rewrite(text, grid, layout)
    except dense33.Ineligible:
        return []
    # Give both policies the exact same tile sizes that already survived the resource checks.
    widths = sorted({t["width"] for t in pool["items"] if t["key"] in ballot["log_cost"]})
    todo = []
    for width in widths:
        if width < 16 or width & (width - 1) or info["coverage"] % width:
            continue
        new, proof = dense33.rewrite(text, grid, layout, width)
        spec = dict(mask_free=True, width=width, grid=proof["newgrid"], single=False)
        todo.append(dict(item=dict(key=digest(spec), **spec), certificate=digest(proof)))
    return todo


def approved(item, row):
    feat = row["objects"]["offset"]["features"]
    tasks = math.prod(item["grid"])
    return 0 < feat["vf_calls"] <= tasks and 0 < feat["peak_ub_bytes"] <= 248 * 1024
