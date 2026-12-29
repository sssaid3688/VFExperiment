"""Offline reconstruction for the unified expanded vector menu."""

from . import ledger25, policy26


def effective(record, model):
    r = ledger25.effective(record, model)
    extra = record["extra26"]
    hybrid = record["extra25"]["matrix"]
    if hybrid:
        from . import stores26

        assert extra is None
        p, v, dead = stores26.accept(
            hybrid, record["pool"], r["pool"], r["ballot"], model["margin"]
        )
        return dict(
            r, pool=p, ballot=v, items={k: m for k, m in r["items"].items() if k not in dead}
        )
    pool, ballot = policy26.effective(r["pool"], r["ballot"], record["extra24"]["pairs"], extra)
    if not extra:
        return r
    refs = dict(r["items"])
    for t in extra["entries"]:
        if "rejection" in t:
            continue
        key = t["proposal"]["item"]["key"]
        assert key not in refs
        refs[key] = dict(sha=t["sha"], branch=t["branch"])
    assert set(refs) == set(ballot["log_cost"])
    return dict(r, pool=pool, ballot=ballot, items=refs)
