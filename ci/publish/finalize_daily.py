"""Decide once for both CPUs, then finalize each wheel on its original build runner."""
import json
import os
from pathlib import Path
import sys
import traceback

import obs_publish as obs
from daily_latest import approved_path, remove, resolve, stat_object
from package_plan import stale_latest_keys
from upload_plan import list_project, obs_prefix, uses_latest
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


def check_group(client, candidates, reports, run_id):
    verified = {}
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
        verified[name] = [identity.size, identity.etag, receipt["sha256"]]
    return verified


def candidates(plan):
    if plan["channel"] != "daily":
        raise ValueError("Expected a Daily plan")
    for row in expected_rows(plan):
        if uses_latest(row["branch"]):
            name = wheel_name(row["package"], row["branch"], row["date"], row["sha"], row["wheel_arch"])
            yield f"{obs_prefix('daily', row['package'])}/latest/{name}", row


def decide(client, plan, run_id, folder):
    # A2 ARM covers A2/A3 on both CPUs. A5 x86 covers A5 on both CPUs.
    groups = {}
    for key, row in candidates(plan):
        owner = "x86" if row["soc"] == TARGETS["x86"][0] else "arm"
        groups.setdefault((row["branch"], owner), {})[key] = row
    approved = {}
    for (branch, owner), group in groups.items():
        reports = {arch: read_report(folder, run_id, branch, arch) for arch in TARGETS}
        label = f"{branch} {TARGETS[owner][1]} {owner}"
        try:
            if reports[owner].get("smoke_passed") is not True:
                raise ValueError(f"Missing or failed smoke test: {label}")
            approved.update(check_group(client, group, reports, run_id))
        except Exception:
            traceback.print_exc()
            print(f"::error::Rolling back latest for {label}")
    return approved


def finalize(client, plan, run_id, arch, approved):
    # The plan, never the artifact, selects the local paths and OBS keys to change.
    if arch not in TARGETS or not run_id or not isinstance(approved, dict):
        raise ValueError("Expected native architecture, run attempt and approvals")
    root = Path(os.environ["FLA_PKG_RUN_ROOT"])
    failed = False
    for key, row in candidates(plan):
        if row["arch"] != arch:
            continue
        latest, name = key.rsplit("/", 1)
        try:
            if name not in approved:
                failed = True
                resolve(client, key, run_id)
                continue
            size, etag, sha256 = approved[name]
            slot = f"{row['soc']}-{arch}"
            wheel = root / "out" / "daily" / row["branch"] / "wheels" / slot / name
            resolve(client, key, run_id, approval=(wheel, obs.RemoteObject(size, etag), sha256))
            listing = list_project(client, obs.DEFAULT_BUCKET, latest)
            old = stale_latest_keys(listing, latest, [name])
            if listing.get(key) != obs.RemoteObject(size, etag) or len(old) > 200:
                raise RuntimeError(f"Unexpected latest contents before cleanup: {name}")
            for stale in old:
                remove(client, stale)
                approved_path(stale).unlink(missing_ok=True)
            print(f"Verified and retained {name} on {arch}")
        except Exception:
            failed = True
            traceback.print_exc()
            print(f"::error::Could not finalize {key}")
    return int(failed)


if __name__ == "__main__":
    plan = json.loads(os.environ["PLAN_JSON"])
    run_id = os.environ["FLA_DAILY_RUN_ID"]
    client = obs.build_client(obs.DEFAULT_ENDPOINT, os.environ["OBS_ACCESS_KEY"], os.environ["OBS_SECRET_KEY"])
    try:
        if sys.argv[1:] == ["decide"]:
            approved = decide(client, plan, run_id, Path("native-reports"))
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf8") as stream:
                print("approved=" + json.dumps(approved, separators=(",", ":")), file=stream)
        else:
            raise SystemExit(finalize(client, plan, run_id, os.environ["DAILY_ARCH"],
                                      json.loads(os.environ["APPROVED_JSON"])))
    finally:
        client.close()
