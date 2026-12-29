"""Common correctness condition on the TTIR contraction family, before role selection."""

from math import prod
import json, hashlib

FLAG = "--set-cv-pipeline-mode=off"


def required(pool):
    if pool["kind"] != "contraction":
        assert not pool["common"].get("verify_cross_wave", False)
        return False
    s = pool["info"]
    post = bool(s["extras"] or s["post"] != "arith.truncf(dot):f16")
    multi = any(prod(item["grid"]) > pool["cores"] for item in pool["items"])
    assert pool["common"]["mixed"] == post and pool["common"]["verify_cross_wave"] == (
        post and multi
    )
    return post and multi


def check_unit(pool, unit, plans):
    needed = required(pool)
    for plan in plans:
        cmd = json.loads((unit / plan / "command.json").read_bytes())
        opt = [x for x in cmd["argv"] if x.startswith("--set-cv-pipeline-mode")]
        assert opt == ([FLAG] if needed else []), (unit, plan, opt)


def check_bank(bank):
    for key, row in bank.rows.items():
        check_unit(
            bank.pool,
            bank.paths[key] / "units/0",
            [p for p in row["objects"] if p not in ("sink", "offset", "replay", "bundle")],
        )
        if "bundle" in row["objects"]:
            assert not required(bank.pool) and "offset" in row["objects"]
            cmd = json.loads(bank.bundle_files[key].with_name("command.json").read_bytes())
            assert "--vf-region-search=10" in cmd["argv"] and FLAG not in cmd["argv"]
        if "replay" in row["objects"]:
            assert not required(bank.pool) and "offset" in row["objects"]
            cmd = json.loads(bank.replay_files[key].with_name("command.json").read_bytes())
            assert "--vf-region-search=9" in cmd["argv"] and FLAG not in cmd["argv"]
        if "offset" in row["objects"]:
            dense = key in bank.identity.get("mask_free", {})
            if dense:
                assert bank.pool["kind"] == "independent" and set(row["objects"]) == {"offset"}
                receipt = bank.paths[key] / "units/0/decision.json"
                assert (
                    bank.identity["mask_free"][key]
                    == hashlib.sha256(receipt.read_bytes()).hexdigest()
                )
            assert not required(bank.pool) and (
                "sink" in row["objects"]
                or (
                    set(row["objects"]) == {"offset"}
                    and (
                        key in bank.identity.get("wide26", {})
                        or key in bank.identity.get("automatic30", {})
                        or dense
                    )
                )
            )
            cmd = json.loads(bank.offset_files[key].with_name("command.json").read_bytes())
            assert "--vf-region-search=8" in cmd["argv"] and FLAG not in cmd["argv"]
        if "sink" in row["objects"]:
            assert not required(bank.pool)
            cmd = json.loads(bank.sink_files[key].with_name("command.json").read_bytes())
            assert "--vf-region-search=4" in cmd["argv"] and FLAG not in cmd["argv"]
    return required(bank.pool)
