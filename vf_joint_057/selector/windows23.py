"""Affine N and K window frontier. Inputs come from a contraction proof, never a benchmark name."""

import math


def windows(d):
    h, w, r = (d[k] for k in ("bm", "bn", "bk"))
    assert min(h, w, r) > 0
    # Neighbor and boundary tiles under the same L0 A, B, C limits as the old selector.
    candidates = [(w, r), (64, 256), (128, 256), (64, 512), (128, 128)]
    for n in (32, 64, 128, 256, 512):
        feasible = [
            k for k in (64, 128, 256, 512, 1024) if max(h, n) * k * 2 <= 65536 and k <= d["k"]
        ]
        if feasible:
            candidates.append((n, max(feasible)))
    answer = []
    for n, k in candidates:
        if max(h, n) * k * 2 > 65536 or h * n * 4 > 262144:
            continue
        if n > d["n"] or k > d["k"]:
            continue
        if n % w and w % n:
            continue
        if k % r or not (n % 16 == k % 16 == 0):
            continue
        if (n, k) not in answer:
            answer.append((n, k))
    return answer
