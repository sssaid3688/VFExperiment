"""Derive the complete launch identity from the frozen base menu and the proof extension."""

from . import affine23, policy23


def effective(record, model):
    matrix = record["extra23"]["matrix"]
    if not affine23.applies(record["pool"]):
        assert matrix is None
        return record
    assert matrix and not record["capacity"]
    pool, ballot = policy23.extended(record["pool"], record["ballot"], matrix["case"], model)
    refs = dict(record["items"])
    for trial in matrix["case"]:
        for proved, name in ((False, "base"), (True, "proved")):
            if name not in trial:
                continue
            item = policy23.make_tag(trial["item"], proved)
            key = item["key"]
            if key in refs:
                assert not proved and trial["previous"] == key and refs[key]["sha"] == trial[name]
            else:
                refs[key] = dict(sha=trial[name])
    assert set(refs) == set(ballot["log_cost"]) == {t["key"] for t in pool["items"]}
    return dict(record, pool=pool, ballot=ballot, items=refs)
