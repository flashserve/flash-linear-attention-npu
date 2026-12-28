"""Run one native builder, independent OBS queues and one device queue per architecture."""
from __future__ import annotations

import argparse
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
from upload_plan import build_destinations, upload
from wheel_contract import SOC_TO_PACKAGE, TARGETS, checked_wheel, expected_rows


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


def resume_smoke(root, plan, row, run_id, image, reports):
    """Carry only the validated first wheel from this runner and attempt into the final report."""
    branch = row["branch"]
    report = json.loads((reports / branch / "smoke.json").read_bytes())
    if (report["build_id"], report["arch"], report["branch"]) != (run_id, row["arch"], branch):
        raise ValueError("Different Daily smoke attempt, architecture or branch")
    if not report["built"]:
        raise ValueError("Smoke wheel did not pass build and CPU verification")
    if set(report["verified"]) != set(build_destinations("daily")):
        raise ValueError("Missing Daily upload destinations")
    _, info = checked_wheel(root, plan, row, run_id)
    if report["built"] != [info] or info["image"] != image:
        raise ValueError("Daily smoke wheel or image changed")
    manifest = root / "out" / "daily" / branch / "manifest.json"
    result, = json.loads(manifest.read_bytes())["results"]
    return [result], [info], report["verified"], report["smoke_passed"] is True


def run(phase="all"):
    # Strip all upload credentials before spawning checkout, build and regression processes.
    mirror = os.environ.pop("OBS_ACCESS_KEY", ""), os.environ.pop("OBS_SECRET_KEY", "")
    packages = os.environ.pop("PACKAGES_AK", ""), os.environ.pop("PACKAGES_SK", "")
    staging = os.environ.pop("STAGING_AK", ""), os.environ.pop("STAGING_SK", "")
    env = os.environ.copy()
    plan = json.loads(env["PLAN_JSON"])
    run_models = plan.get("run_models", False)
    arch = env["DAILY_ARCH"]
    target = TARGETS[arch][0]
    rows = [r for r in expected_rows(plan) if r["arch"] == arch]
    if not rows:
        raise ValueError("No wheels to build")
    priority = [r for r in rows if plan["channel"] == "daily" and r["soc"] == target
                and regression.should_run_atk("daily", r["branch"])]
    if phase == "smoke":
        if not priority:
            return 0
        if env.get("GITHUB_OUTPUT"):
            with open(env["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
                print("planned=true", file=stream)
        rows = priority
    else:
        rows.sort(key=lambda r: (not regression.should_run_atk(plan["channel"], r["branch"]), r["soc"] != target))
        if phase == "remaining":
            rows = [r for r in rows if r not in priority]
    root = Path(env["FLA_PKG_RUN_ROOT"])
    reports = Path(env["REPORTS"]).resolve()
    built = {r["branch"]: [] for r in rows}
    validated = {branch: [] for branch in built}
    destinations = build_destinations(plan["channel"])
    uploaded = {branch: {dest: [] for dest in destinations} for branch in built}
    failed = False
    pending = []
    smoke = {}
    unavailable = set()

    if phase == "remaining":
        for row in priority:
            branch = row["branch"]
            try:
                built[branch], validated[branch], uploaded[branch], smoke[branch] = resume_smoke(
                    root, plan, row, env["FLA_DAILY_RUN_ID"], env["FLA_PKG_DOCKER_IMAGE"], reports)
            except (OSError, ValueError, KeyError, TypeError):
                traceback.print_exc()
                print(f"::error::No verified smoke wheel for {branch}/{arch}. Continuing other builds.", flush=True)
                failed = True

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
            validated[branch].append(info)
            for destination in uploaded[branch]:
                queue = staging_queue if destination == "staging" else mirror_queue
                pending.append(queue.submit(attempt, f"OBS {destination} {label}",
                                            publish, wheel, info, destination))
            if soc == target and (run_atk or run_models):
                test_env = dict(env, DAILY_BRANCH=branch, REPORTS=str(dest), RUN_ATK="1" if run_atk else "0")
                print(f"Queued local regression for {label}", flush=True)
                job = devices.submit(attempt, f"Regression {label}", subprocess.run,
                                     ["bash", "ci/publish/run_regression.sh"], env=test_env, check=True)
                pending.append(job)
                if row in priority:
                    smoke[branch] = job.result()
                    status = "notice" if smoke[branch] else "error"
                    outcome = "passed" if smoke[branch] else "failed"
                    print(f"::{status}::Daily smoke {label} {outcome}", flush=True)

    # All work is joined, including independent work after a build, OBS or ATK failure.
    if not all(future.result() for future in pending):
        failed = True
    count = len(SOC_TO_PACKAGE)
    for branch, results in built.items():
        dest = reports / branch
        receipts = uploaded[branch]
        report = {"verified": receipts if plan["channel"] == "daily" else receipts["release"]}
        if plan["channel"] == "daily":
            report.update(build_id=env["FLA_DAILY_RUN_ID"], branch=branch, arch=arch,
                          built=validated[branch],
                          smoke_passed=smoke.get(branch, False))
        if phase == "smoke":
            if not (dest / "summary.md").is_file():
                (dest / "summary.md").write_text(f"### {branch} · {arch} · ATK 未完成，请检查构建和运行日志\n",
                                                 encoding="utf-8")
            atomic_write(dest / "smoke.json", report)
            continue
        atomic_write(dest / "upload.json", report)
        (dest / "build.md").write_text(f"### 构建校验 · {len(results)}/{count} 个 wheel 通过\n", encoding="utf-8")
        summary = "".join(f"### OBS {name} · {len(items)}/{count} 个 wheel 通过\n"
                          for name, items in receipts.items())
        (dest / "upload.md").write_text(summary, encoding="utf-8")
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("smoke", "remaining", "all"), nargs="?", default="all")
    raise SystemExit(run(parser.parse_args().phase))
