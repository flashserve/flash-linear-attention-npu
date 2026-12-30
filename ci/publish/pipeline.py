"""Run the wheels assigned to one native runner, with independent upload queues."""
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
from package_plan import atomic_write, build_slot
from upload_plan import build_destinations, upload
from wheel_contract import TARGETS, expected_rows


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


def run(smoke_ready=None):
    # Strip all upload credentials before spawning checkout, build and regression processes.
    mirror = os.environ.pop("OBS_ACCESS_KEY", ""), os.environ.pop("OBS_SECRET_KEY", "")
    packages = os.environ.pop("PACKAGES_AK", ""), os.environ.pop("PACKAGES_SK", "")
    staging = os.environ.pop("STAGING_AK", ""), os.environ.pop("STAGING_SK", "")
    env = os.environ.copy()
    plan = json.loads(env["PLAN_JSON"])
    run_models = plan.get("run_models", False)
    arch = env["DAILY_ARCH"]
    target = TARGETS[arch][0]
    slot = env.get("BUILD_SLOT", TARGETS[arch][1])
    rows = [r for r in expected_rows(plan) if r["arch"] == arch and build_slot(plan, r) == slot]
    if not rows:
        raise ValueError("No wheels to build")
    priority = [r for r in rows if plan["channel"] == "daily" and r["soc"] == target
                and regression.should_run_atk("daily", r["branch"])]
    remaining = [r for r in rows if r not in priority]
    remaining.sort(key=lambda r: (not regression.should_run_atk(plan["channel"], r["branch"]), r["soc"] != target))
    root = Path(env["FLA_PKG_RUN_ROOT"])
    reports = Path(env["REPORTS"]).resolve()
    built = {r["branch"]: [] for r in rows}
    validated = {branch: [] for branch in built}
    destinations = build_destinations(plan["channel"])
    uploaded = {branch: {dest: [] for dest in destinations} for branch in built}
    failed = False
    pending = []
    transfers = []
    smoke = {}
    unavailable = set()

    def publish(wheel, info, destination):
        if destination == "staging":
            receipt = upload(wheel, info, *staging, destination, packages=packages)
        else:
            receipt = upload(wheel, info, *mirror, destination)
        uploaded[info["branch"]][destination].append(receipt)

    with tempfile.TemporaryDirectory(prefix="fla-sources-") as sources, \
            ThreadPoolExecutor(max_workers=1) as staging_queue, \
            ThreadPoolExecutor(max_workers=1) as mirror_queue, \
            ThreadPoolExecutor(max_workers=1) as devices:
        def schedule(row):
            branch, soc = row["branch"], row["soc"]
            dest = reports / branch
            dest.mkdir(parents=True, exist_ok=True)
            run_atk = regression.should_run_atk(plan["channel"], branch)
            if not run_atk or slot != TARGETS[arch][1]:
                (dest / "summary.md").write_text("### 全量 ATK · 按计划跳过\n", encoding="utf-8")
                if not run_models:
                    (dest / "models.md").write_text("### 模型回归 · 本次未安排\n", encoding="utf-8")
            repo = Path(sources) / branch
            if branch in unavailable:
                return False
            if not repo.exists() and not attempt(f"Checkout {branch}", checkout, repo, row["sha"]):
                # A failed checkout can leave a valid HEAD but incomplete source files.
                unavailable.add(branch)
                return False
            label = f"{branch}/{soc}/{arch}"
            print(f"Building {label} at {row['sha']}", flush=True)
            try:
                wheel, info = build_native(repo, root, plan, row, env["FLA_DAILY_RUN_ID"],
                                           env["FLA_PKG_DOCKER_IMAGE"], built[branch])
            except Exception:
                traceback.print_exc()
                print(f"::error::Build or verification failed for {label}", flush=True)
                return False
            validated[branch].append(info)
            for destination in uploaded[branch]:
                queue = staging_queue if destination == "staging" else mirror_queue
                name = f"OBS {destination} {label}"
                if smoke_ready is None:
                    pending.append(queue.submit(attempt, name, publish, wheel, info, destination))
                else:
                    transfers.append((name, queue.submit(publish, wheel, info, destination)))
            if soc == target and (run_atk or run_models):
                test_env = dict(env, DAILY_BRANCH=branch, REPORTS=str(dest), RUN_ATK="1" if run_atk else "0")
                print(f"Queued local regression for {label}", flush=True)
                job = devices.submit(attempt, f"Regression {label}", subprocess.run,
                                     ["bash", "ci/publish/run_regression.sh"], env=test_env, check=True)
                if row in priority:
                    smoke[branch] = job.result()
                    status = "notice" if smoke[branch] else "error"
                    outcome = "passed" if smoke[branch] else "failed"
                    print(f"::{status}::Daily smoke {label} {outcome}", flush=True)
                else:
                    pending.append(job)
            return True

        for row in priority:
            branch = row["branch"]
            if not schedule(row):
                failed = True
                smoke[branch] = False
            summary = reports / branch / "summary.md"
            if not summary.is_file():
                summary.write_text(f"### {branch} · {arch} · ATK 未完成，请检查构建和运行日志\n", encoding="utf-8")
        # Report the local verdict before joining either upload queue. Keep the same
        # native manifests, source checkouts and upload workers for the remaining wheels.
        if smoke_ready is not None:
            smoke_ready(smoke)
        elif not all(smoke.values()):
            failed = True
        for row in remaining:
            if not schedule(row):
                failed = True

    for label, future in transfers:
        if not attempt(label, future.result):
            failed = True
    if not all(future.result() for future in pending):
        failed = True
    for branch, results in built.items():
        count = sum(row["branch"] == branch for row in rows)
        dest = reports / branch
        receipts = uploaded[branch]
        report = {"verified": receipts if plan["channel"] == "daily" else receipts["release"]}
        if plan["channel"] == "daily":
            report.update(build_id=env["FLA_DAILY_RUN_ID"], branch=branch, arch=arch, slot=slot,
                          built=validated[branch],
                          smoke_passed=smoke.get(branch, False))
        atomic_write(dest / "upload.json", report)
        (dest / "build.md").write_text(f"### 构建校验 · {len(results)}/{count} 个 wheel 通过\n", encoding="utf-8")
        summary = "".join(f"### OBS {name} · {len(items)}/{count} 个 wheel 通过\n"
                          for name, items in receipts.items())
        (dest / "upload.md").write_text(summary, encoding="utf-8")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(run())
