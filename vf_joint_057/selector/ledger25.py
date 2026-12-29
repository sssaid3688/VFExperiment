"""Reconstruct the common candidate set from semantic and resource proofs."""

from . import ledger23, policy23, policy25, epilogue25


def effective(record, model):
    ext = record.get("extra25", {}).get("matrix")
    if not ext:
        return ledger23.effective(record, model)
    assert record["extra23"]["matrix"] is None and epilogue25.applies(record["pool"])
    assert not record["capacity"]
    pool, ballot = policy25.extended(record["pool"], record["ballot"], ext, model)
    refs = dict(record["items"])
    for trial in ext["case"]:
        for proved, name in ((False, "base"), (True, "proved")):
            if name not in trial:
                continue
            key = policy23.make_tag(trial["item"], proved)["key"]
            if key in refs:
                assert not proved and trial["previous"] == key and refs[key]["sha"] == trial[name]
            else:
                refs[key] = dict(sha=trial[name])
    assert set(refs) == set(ballot["log_cost"]) == {t["key"] for t in pool["items"]}
    return dict(record, pool=pool, ballot=ballot, items=refs)
