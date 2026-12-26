"""Run one native builder, one OBS queue and one device queue per architecture."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import regression
from build_wheels import build_native
from package_plan import atomic_write
from upload_plan import upload
from wheel_contract import SOC_TO_PACKAGE, TARGETS, expected_rows


def checkout(repo, sha):
    # The Actions checkout contains all refs. Keep build mounts independent of
    # the control checkout and of each other, including their Git object files.
    subprocess.run(["git", "clone", "-q", "--no-hardlinks", "--no-checkout", ".", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "checkout", "-q", "--detach", sha], check=True)


def attempt(label, action, *args, **kwargs):
    """Report failures immediately without cancelling work on unrelated wheels."""
    try:
        action(*args, **kwargs)
        return True
    except Exception:
        traceback.print_exc()
        print(f"::error::{label} failed", flush=True)
        return False


def run():
    credentials = os.environ.pop("OBS_ACCESS_KEY", ""), os.environ.pop("OBS_SECRET_KEY", "")
    env = os.environ.copy()
    plan = json.loads(env["PLAN_JSON"])
    run_models = plan.get("run_models", False)
    arch = env["DAILY_ARCH"]
    target = TARGETS[arch][0]
    rows = [r for r in expected_rows(plan) if r["arch"] == arch]
    if not rows:
        raise ValueError("No wheels to build")
    # Start the next branch's target before spending time on the other tiers.
    rows.sort(key=lambda r: r["soc"] != target)
    root = Path(env["FLA_PKG_RUN_ROOT"])
    reports = Path(env["REPORTS"]).resolve()
    built = {r["branch"]: [] for r in rows}
    uploaded = {branch: [] for branch in built}
    failed = False
    pending = []
    smoke = {}
    unavailable = set()

    def publish(wheel, info):
        receipt = upload(wheel, info, *credentials)
        uploaded[info["branch"]].append(receipt)

    with tempfile.TemporaryDirectory(prefix="fla-sources-") as sources, \
            ThreadPoolExecutor(max_workers=1) as publisher, ThreadPoolExecutor(max_workers=1) as devices:
        for row in rows:
            branch, soc = row["branch"], row["soc"]
            dest = reports / branch
            dest.mkdir(parents=True, exist_ok=True)
            run_atk = regression.should_run_atk(plan["channel"], branch)
            if soc == target and not run_atk:
                (dest / "summary.md").write_text("### 全量 ATK · 按计划跳过\n", encoding="utf-8")
                if not run_models:
                    (dest / "models.md").write_text("### 模型回归 · 本次未安排\n", encoding="utf-8")
            repo = Path(sources) / branch
            if branch in unavailable:
                continue
            if not repo.exists() and not attempt(f"Checkout {branch}", checkout, repo, row["sha"]):
                # A failed checkout can leave a valid HEAD but incomplete source files.
                unavailable.add(branch)
                failed = True
                continue
            label = f"{branch}/{soc}/{arch}"
            print(f"Building {label} at {row['sha']}", flush=True)
            try:
                wheel, info = build_native(repo, root, plan, row, env["FLA_DAILY_RUN_ID"],
                                           env["FLA_PKG_DOCKER_IMAGE"], built[branch])
            except Exception:
                failed = True
                traceback.print_exc()
                print(f"::error::Build or verification failed for {label}", flush=True)
                continue
            pending.append(publisher.submit(attempt, f"OBS {label}", publish, wheel, info))
            if soc == target and (run_atk or run_models):
                test_env = dict(env, DAILY_BRANCH=branch, REPORTS=str(dest))
                print(f"Queued local regression for {label}", flush=True)
                job = devices.submit(attempt, f"Regression {label}", subprocess.run,
                                     ["bash", "ci/publish/run_regression.sh"], env=test_env, check=True)
                pending.append(job)
                if run_atk:
                    smoke[branch] = job

    # All work is joined, including independent work after a build, OBS or ATK failure.
    if not all(future.result() for future in pending):
        failed = True
    count = len(SOC_TO_PACKAGE)
    for branch, results in built.items():
        dest = reports / branch
        receipts = uploaded[branch]
        report = {"verified": receipts}
        if plan["channel"] == "daily":
            report.update(build_id=env["FLA_DAILY_RUN_ID"], branch=branch, arch=arch,
                          smoke_passed=branch in smoke and smoke[branch].result())
        atomic_write(dest / "upload.json", report)
        (dest / "build.md").write_text(f"### 构建校验 · {len(results)}/{count} 个 wheel 通过\n", encoding="utf-8")
        (dest / "upload.md").write_text(f"### OBS 源端校验 · {len(receipts)}/{count} 个 wheel 通过\n", encoding="utf-8")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(run())
