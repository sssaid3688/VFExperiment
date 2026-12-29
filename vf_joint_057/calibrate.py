"""Refit the single VF-057 allowance on development data only, without writing weights."""

import csv
import math
from pathlib import Path

if __package__:
    from . import guard57
else:
    import guard57


def estimate(path):
    with path.open(encoding="utf-8", newline="") as stream:
        source = list(csv.DictReader(stream))
    rows = []
    for r in source:
        dims = {k: int(r[k]) for k in ("m", "n", "k", "bm", "wcol", "ccol")}
        if min(dims.values()) <= 0:
            raise ValueError("Invalid tiling dimensions")
        gap, host, rotate = map(float, (r["gap"], r["host"], r["rotate"]))
        if not all(map(math.isfinite, (gap, host, rotate))):
            raise ValueError("Missing or non-finite calibration evidence")
        rows.append(dict(**dims, optimism=gap - min(host, rotate)))
    used = sum(t["m"] < t["bm"] and t["ccol"] > t["wcol"] for t in rows)
    if not used:
        raise ValueError("No applicable development examples")
    return len(rows), used, guard57.allowance(rows)


if __name__ == "__main__":
    total, n, allowance = estimate(Path(__file__).parent / "data" / "development.csv")
    print(f"Development rows used: {n}/{total}")
    print(f"RMS allowance: {allowance}")
    print(f"Required guarded log gap: > {0.025 + allowance}")
