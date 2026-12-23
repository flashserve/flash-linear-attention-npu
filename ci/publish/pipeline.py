"""Run one native builder, one OBS queue and one device queue per architecture."""
from __future__ import annotations

import base64
import json
import os
import subprocess
import tempfile
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import regression
from build_wheels import build_native
from package_plan import DEFAULT_REPO, atomic_write, request_json
from upload_plan import upload
from wheel_contract import SHA_RE, SOC_TO_PACKAGE, TARGETS, expected_rows

UPSTREAM = f"https://github.com/{DEFAULT_REPO}.git"
# Bound the number of single-blob requests per branch. Use a fresh fetch for larger gaps.
MAX_BLOB_REQUESTS = 32


def restore_blobs(git, sha, token):
    # A partial clone can have the commit and all trees but lack source blobs.
    # Check only this snapshot, not unrelated history or submodule commits.
    tree = subprocess.check_output([*git, "ls-tree", "-r", sha])
    entries = (line.split(maxsplit=3) for line in tree.splitlines())
    blobs = sorted({oid for _, kind, oid, _ in entries if kind == b"blob"})
    types = subprocess.check_output([*git, "cat-file", "--batch-check=%(objecttype)"],
                                    input=b"\n".join(blobs) + b"\n").splitlines()
    missing = [oid.decode("ascii") for oid, kind in zip(blobs, types, strict=True) if kind != b"blob"]
    if not blobs or len(missing) > MAX_BLOB_REQUESTS:
        raise ValueError(f"Incomplete source tree for {sha}: {len(missing)} missing blobs")
    if missing:
        print(f"::warning::Restoring {len(missing)} missing blobs for {sha}", flush=True)
    for oid in missing:
        data = request_json(f"https://api.github.com/repos/{DEFAULT_REPO}/git/blobs/{oid}", token, attempts=3)
        if data.get("encoding") != "base64" or data.get("sha") != oid:
            raise RuntimeError(f"Unexpected GitHub blob for {oid}")
        contents = base64.b64decode(data["content"])
        actual = subprocess.check_output([*git, "hash-object", "-w", "--stdin"], input=contents)
        if actual.strip().decode("ascii") != oid:
            raise RuntimeError(f"Git blob integrity check failed for {oid}")


def checkout_tree(repo, sha, token):
    git = ["git", "-C", str(repo)]
    restore_blobs(git, sha, token)
    subprocess.run([*git, "checkout", "-q", "--detach", sha], check=True)
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != sha:
        raise ValueError(f"Unexpected checkout for {sha}")
    subprocess.run([*git, "diff", "--quiet", sha, "--"], check=True)


def checkout(repo, sha, token=""):
    if not SHA_RE.fullmatch(sha):
        raise ValueError("Expected a pinned commit SHA")
    with tempfile.TemporaryDirectory(dir=repo.parent) as tmp:
        source = Path(tmp) / "local"
        try:
            subprocess.run(["git", "clone", "-q", "--no-hardlinks", "--no-checkout", ".", str(source)],
                           check=True)
            checkout_tree(source, sha, token)
        except (subprocess.CalledProcessError, ValueError) as exc:
            # A fetch into the same repository may skip objects reachable from a known commit.
            print(f"::warning::Local checkout failed ({exc}), fetching pinned commit {sha}", flush=True)
            source = Path(tmp) / "upstream"
            subprocess.run(["git", "init", "-q", str(source)], check=True)
            subprocess.run(["git", "-C", str(source), "fetch", "--quiet", "--depth=1", "--no-tags",
                            "--no-recurse-submodules", UPSTREAM, sha],
                           check=True, env=dict(os.environ, GIT_TERMINAL_PROMPT="0"), timeout=300)
            checkout_tree(source, sha, token)
        source.rename(repo)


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
    token = os.environ.pop("GITHUB_TOKEN", "")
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
            if not repo.exists() and not attempt(f"Checkout {branch}", checkout, repo, row["sha"], token):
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
                pending.append(devices.submit(attempt, f"Regression {label}", subprocess.run,
                                              ["bash", "ci/publish/run_regression.sh"], env=test_env, check=True))

    # All work is joined, including independent work after a build, OBS or ATK failure.
    if not all(future.result() for future in pending):
        failed = True
    count = len(SOC_TO_PACKAGE)
    for branch, results in built.items():
        dest = reports / branch
        receipts = uploaded[branch]
        atomic_write(dest / "upload.json", {"verified": receipts})
        (dest / "build.md").write_text(f"### 构建校验 · {len(results)}/{count} 个 wheel 通过\n", encoding="utf-8")
        (dest / "upload.md").write_text(f"### OBS 源端校验 · {len(receipts)}/{count} 个 wheel 通过\n", encoding="utf-8")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(run())
