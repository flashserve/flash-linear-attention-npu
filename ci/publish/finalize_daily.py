"""Approve complete smoke groups, then archive the matching local builds on each runner."""
import json
import os
from pathlib import Path
import re
import sys
import traceback

from package_plan import build_matrix, build_slot
from regression import should_run_atk
from upload_plan import upload
from wheel_contract import TARGETS, checked_wheel, expected_rows, wheel_name


def read_report(folder, run_id, branch, arch, slot):
    path = folder / f"daily-{run_id}-{slot}" / branch / "upload.json"
    try:
        data = json.loads(path.read_bytes())
        if (data["build_id"], data["branch"], data["arch"], data["slot"]) == (run_id, branch, arch, slot):
            return data
    except (OSError, ValueError, TypeError, KeyError):
        pass
    print(f"::warning::Missing or mismatched report: {path}")
    return {}


def candidates(plan):
    if plan["channel"] != "daily":
        raise ValueError("Expected a Daily plan")
    for row in expected_rows(plan):
        if row["branch"] != "main" and should_run_atk("daily", row["branch"]):
            name = wheel_name(row["package"], row["branch"], row["date"], row["sha"], row["wheel_arch"])
            yield name, row


def decide(plan, run_id, folder):
    # A2 ARM covers both CPUs of A2/A3. A5 x86 covers both CPUs of A5.
    groups = {}
    for name, row in candidates(plan):
        owner = "x86" if row["soc"] == TARGETS["x86"][0] else "arm"
        groups.setdefault((row["branch"], owner), {})[name] = row
    approved = {}
    for (branch, owner), group in groups.items():
        slots = {build_slot(plan, row): row["arch"] for row in group.values()}
        reports = {slot: read_report(folder, run_id, branch, arch, slot) for slot, arch in slots.items()}
        try:
            if reports[TARGETS[owner][1]].get("smoke_passed") is not True:
                raise ValueError("Missing or failed regression")
            # Approval uses CPU-validated build receipts, independent of both immediate uploads.
            digests = {}
            for name, row in group.items():
                receipt, = (r for r in reports[build_slot(plan, row)]["built"] if r["wheel"] == name)
                if (receipt["build_id"] != run_id or any(receipt[k] != v for k, v in row.items())
                        or not re.fullmatch(r"[0-9a-f]{64}", receipt["sha256"])):
                    raise ValueError(f"Unexpected build receipt for {name}")
                digests[name] = receipt["sha256"]
            approved.update(digests)
        except (KeyError, TypeError, ValueError) as error:
            print(f"::error::Not archiving {branch} {TARGETS[owner][1]} group: {error}")
    return approved


def archive_matrix(plan, approved):
    slots = {build_slot(plan, row) for name, row in candidates(plan) if name in approved}
    return {"include": [job for job in build_matrix(plan)["include"] if job["platform"] in slots]}


def finalize(plan, run_id, arch, approved, slot=None):
    if arch not in TARGETS or not run_id or not isinstance(approved, dict):
        raise ValueError("Expected native architecture, run attempt and approvals")
    root = Path(os.environ["FLA_PKG_RUN_ROOT"])
    slot = slot or TARGETS[arch][1]
    failed = False
    for name, row in candidates(plan):
        if row["arch"] != arch or build_slot(plan, row) != slot or name not in approved:
            continue
        try:
            # The plan selects local files and OBS keys. Reports only provide expected digests.
            wheel, info = checked_wheel(root, plan, row, run_id)
            if info["sha256"] != approved[name]:
                raise ValueError(f"Native wheel differs from approved build: {name}")
            upload(wheel, info, os.environ["OBS_ACCESS_KEY"], os.environ["OBS_SECRET_KEY"], "history")
        except Exception:
            failed = True
            traceback.print_exc()
            print(f"::error::Could not archive {name}")
    return int(failed)


if __name__ == "__main__":
    plan = json.loads(os.environ["PLAN_JSON"])
    run_id = os.environ["FLA_DAILY_RUN_ID"]
    if sys.argv[1:] == ["decide"]:
        approved = decide(plan, run_id, Path("native-reports"))
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf8") as stream:
            print("approved=" + json.dumps(approved, separators=(",", ":")), file=stream)
            print("matrix=" + json.dumps(archive_matrix(plan, approved), separators=(",", ":")), file=stream)
        if not approved and any(candidates(plan)):
            raise SystemExit("No complete Daily regression group passed")
    else:
        raise SystemExit(finalize(plan, run_id, os.environ["DAILY_ARCH"],
                                   json.loads(os.environ["APPROVED_JSON"]), os.environ["BUILD_SLOT"]))
