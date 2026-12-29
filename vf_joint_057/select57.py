"""VF-057 binding of the frozen joint scorer and its calibrated decision.

Both entry points require admitted native candidates. They never read measured
times, request identities or operator labels. "Cr" is the calibrated role.
"""

from functools import lru_cache
from pathlib import Path
import hashlib
import json

from . import guard57
from .selector import cost21, frontier20, policy33, safety21

if not __debug__:
    raise RuntimeError("Run without -O to retain the frozen policy's checks.")

# One scalar fitted on the development split. See calibrate.py for the estimator.
ALLOWANCE = 0.30799249016471475
_BASE = Path(__file__).resolve().parent / "selector"
_DIGESTS = {
    "calibrated21.json": "7348aaf12aa2d0aa712ba98ac66c41429dae17652da79eb831a9182bd540d397",
    "matrix23.json": "522ab5c75dc327a0d9c04e87d75a9a6b80019e7557b62efee42f0264cfe43ae3",
    "model19.json": "d978c4f6d88ebc398a0cb8377367b9bc7e3a8932ce4d88182d8955d2e5705002",
}


@lru_cache(maxsize=1)
def _models():
    weights = {}
    for name, expected in _DIGESTS.items():
        raw = (_BASE / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Frozen weights changed: {name}")
        weights[name] = json.loads(raw)
    return weights["calibrated21.json"], weights["matrix23.json"]


def select(pool, ballot, rows):
    """Rank an admitted pool and return bindings for P, W, C and Cr plus diagnostics.

    pool/ballot are the effective launch space and structural choices. rows maps
    each admitted schedule key to its native objects, counters and launch grid.
    The output identifies existing binaries. This function never launches them.
    """
    model, _ = _models()
    if not rows or set(rows) != set(ballot["log_cost"]):
        raise ValueError("Expected one native row per admitted schedule")
    if ballot["space"] != pool["space"]:
        raise ValueError("Inconsistent launch space")
    choices, detail = cost21.decide(pool, ballot, rows, model)
    events = {}
    for role in ("P", "W", "C"):
        key, plan = choices[role]
        row = rows[key]
        obj = row["objects"][plan]
        if plan != "p0" and not obj["legal"]:
            raise ValueError("Invalid native partition")
        events[role] = dict(key=key, plan=plan, grid=list(row["grid"]), binary=obj["sha"])

    # Apply the frozen guard once, after the ordinary C decision. The pre-existing
    # cost21 "Z" role is an unrelated historical ablation, never the deployed Cr.
    _, route, gap = guard57.evaluate(pool, events, detail, ALLOWANCE)
    events["Cr"] = events[route].copy()
    detail.update(route=route, affine_gap=gap, allowance=ALLOWANCE)
    return events, detail


def select_bank(bank):
    """Use a checked device-side candidate bank with the original event binder."""
    if not bank.record["full"]:
        raise ValueError("Candidate bank is incomplete")
    serialized = safety21.check_bank(bank)
    events, detail = select(bank.pool, bank.ballot, bank.rows)
    chosen = events["Cr"]
    event = bank.event(chosen["key"], chosen["plan"])
    if event["binary"] != chosen["binary"] or list(event["grid"]) != chosen["grid"]:
        raise ValueError("Bound binary/grid differs from the calibrated choice")
    return event, dict(detail, serialized=serialized)


def reconstruct(record):
    """Reconstruct the shared admissible pool from pre-ranking compiler evidence."""
    _, prior = _models()
    ballot = frontier20.choose(record["pool"], record["capacity"])
    current = policy33.effective(dict(record, ballot=ballot), prior)
    return current["pool"], current["ballot"]
