"""Resolve Daily latest across both native jobs. Never remove a parent-directory wheel."""
import json
import os
from pathlib import Path
import traceback

import obs_publish as obs
from package_plan import stale_latest_keys
from upload_plan import list_project, obs_prefix, stat_object, uses_latest
from wheel_contract import TARGETS, expected_rows, wheel_name


def read_report(folder, run_id, branch, arch):
    path = folder / f"daily-{run_id}-{TARGETS[arch][1]}" / branch / "upload.json"
    try:
        data = json.loads(path.read_bytes())
        if (data["build_id"], data["branch"], data["arch"]) == (run_id, branch, arch):
            return data
    except (OSError, ValueError, TypeError, KeyError):
        pass
    print(f"::warning::Missing or mismatched report: {path}")
    return {}


def remove(client, key):
    status, message = obs.resp_status(client.deleteObject(obs.DEFAULT_BUCKET, key))
    if not obs.is_ok(status):
        raise RuntimeError(f"Could not remove {key}: {status} {message}")
    print(f"Removed {key}")


def rollback(client, keys, run_id):
    # A runner may fail after PUT but before sending its artifact. Derive keys from the
    # pinned plan and check the object's writer, never trust an artifact as a delete list.
    for key in keys:
        try:
            head = client.getObjectMetadata(obs.DEFAULT_BUCKET, key)
            status, message = obs.resp_status(head)
            if status == 404:
                continue
            if not obs.is_ok(status):
                raise RuntimeError(f"Could not check {key}: {status} {message}")
            if dict(head.header).get("fla-run") == run_id:
                remove(client, key)
        except Exception:
            traceback.print_exc()
            print(f"::error::Could not roll back {key}")


def check_group(client, candidates, reports, run_id):
    stale = []
    for key, row in candidates.items():
        latest, name = key.rsplit("/", 1)
        parent = latest.removesuffix("/latest") + "/" + name
        receipt, = (r for r in reports[row["arch"]]["verified"] if r["wheel"] == name)
        if (receipt["build_id"] != run_id or receipt["sha"] != row["sha"]
                or not {parent, key}.issubset(receipt["objects"])):
            raise ValueError(f"Unexpected Daily receipt for {name}")
        identity = obs.RemoteObject(receipt["size"], receipt["md5"])
        listing = list_project(client, obs.DEFAULT_BUCKET, latest)
        if listing.get(key) != identity or stat_object(client, parent) != identity:
            raise RuntimeError(f"OBS objects changed before latest cleanup: {name}")
        old = stale_latest_keys(listing, latest, [name])
        if len(old) > 200:
            raise RuntimeError(f"Too many obsolete latest objects under {latest}")
        stale.extend(old)
    return stale


def finalize(client, plan, run_id, folder):
    if plan["channel"] != "daily" or not run_id:
        raise ValueError("Expected a Daily plan and run attempt")
    rows = expected_rows(plan)
    failed = False
    for item in plan["branches"]:
        branch = item["branch"]
        if not uses_latest(branch):
            continue
        reports = {arch: read_report(folder, run_id, branch, arch) for arch in TARGETS}
        # A2 ARM covers A2/A3 on both CPUs. A5 x86 covers A5 on both CPUs.
        groups = {"arm": {}, "x86": {}}
        for row in rows:
            if row["branch"] != branch:
                continue
            owner = "x86" if row["soc"] == TARGETS["x86"][0] else "arm"
            name = wheel_name(row["package"], branch, row["date"], row["sha"], row["wheel_arch"])
            groups[owner][f"{obs_prefix('daily', row['package'])}/latest/{name}"] = row
        for owner, candidates in groups.items():
            label = f"{branch} {TARGETS[owner][1]} {owner}"
            try:
                if reports[owner].get("smoke_passed") is not True:
                    raise ValueError(f"Missing or failed smoke test: {label}")
                stale = check_group(client, candidates, reports, run_id)
            except Exception:
                traceback.print_exc()
                failed = True
                print(f"::error::Rolling back latest for {label}")
                rollback(client, candidates, run_id)
                continue
            # Never roll back new files once old-version cleanup has started.
            for key in stale:
                try:
                    remove(client, key)
                except Exception:
                    traceback.print_exc()
                    failed = True
            print(f"Verified latest for {label}: {len(candidates)} wheels")
    return int(failed)


if __name__ == "__main__":
    client = obs.build_client(obs.DEFAULT_ENDPOINT, os.environ["OBS_ACCESS_KEY"], os.environ["OBS_SECRET_KEY"])
    try:
        raise SystemExit(finalize(client, json.loads(os.environ["PLAN_JSON"]), os.environ["FLA_DAILY_RUN_ID"],
                                  Path("native-reports")))
    finally:
        client.close()
