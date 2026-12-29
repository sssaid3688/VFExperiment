"""Offline reconstruction for the unified expanded vector menu."""

from . import ledger26, policy30


def effective(record, model):
    r = ledger26.effective(record, model)
    extra = record["extra30"]
    pool, ballot = policy30.effective(r["pool"], r["ballot"], record, extra)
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
