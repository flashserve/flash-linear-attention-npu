"""Validate manual model inputs and aggregate complete per-platform reports."""
import argparse
from datetime import date
import ipaddress
import json
import os
from pathlib import Path, PurePosixPath
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from package import resolve, validate_build, validate_version
from run import plan

def matrix(platforms, custom="", defaults=""):
    if platforms not in ("both", "a2", "a5"):
        raise ValueError("Platforms must be both, a2 or a5")
    if not (custom or defaults):
        raise ValueError("Configure MODEL_REGRESSION_SERVERS or supply the servers input")
    servers = json.loads(custom or defaults)
    rows = []
    for tier in (("a2", "a5") if platforms == "both" else (platforms,)):
        server = servers[tier]
        ipaddress.ip_address(server["host"])
        labels = server["labels"]
        if not isinstance(labels, list) or not labels or any(not isinstance(x, str) or not x.strip() for x in labels):
            raise ValueError("Each selected server needs a non-empty runner label array")
        if server["arch"] not in ("aarch64", "x86_64"):
            raise ValueError("Unsupported server CPU architecture")
        cpu_label = "arm64" if server["arch"] == "aarch64" else "x64"
        if not {"self-hosted", "linux", cpu_label} <= {label.lower() for label in labels}:
            raise ValueError("Runner labels must include self-hosted, Linux and the selected CPU architecture")
        root = PurePosixPath(server["ci_root"])
        if (not root.is_absolute() or ".." in root.parts or str(root) in ("/", "/home", "/tmp")
                or any(c in str(root) for c in "\r\n")):
            raise ValueError("ci_root must be a dedicated absolute CI directory")
        rows.append(dict(platform=tier, arch="arch22" if tier == "a2" else "arch35",
                         host=server["host"], cpu=server["arch"], labels=labels, ci_root=str(root),
                         soc="ascend910b" if tier == "a2" else "ascend950",
                         image="fla-npu-ci:9.1.0-910b" if tier == "a2" else "fla-npu-ci:9.1.0-950"))
    return {"include": rows}


def registered_runners(repository, token):
    """Read all pages with a preparation-only credential; never send it to a runner."""
    if not token:
        raise ValueError("MODEL_RUNNER_READ_TOKEN is required for live runner selection checks")
    if len(repository.split("/")) != 2 or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._/" for c in repository):
        raise ValueError("Invalid GitHub repository name")
    runners = []
    page = 1
    while True:
        request = Request(f"https://api.github.com/repos/{repository}/actions/runners?per_page=100&page={page}",
                          headers={"Authorization": "Bearer " + token, "Accept": "application/vnd.github+json"})
        try:
            with urlopen(request, timeout=30) as response:
                data = json.load(response)
        except HTTPError as exc:
            raise ValueError(f"Runner inventory request failed (HTTP {exc.code}); check Administration: read permission") from None
        except URLError:
            raise ValueError("Runner inventory request failed; no model jobs will be dispatched") from None
        batch = data["runners"]
        runners.extend(batch)
        if len(runners) == data["total_count"]:
            if len({r["id"] for r in runners}) != len(runners):
                raise ValueError("Runner inventory contains duplicate IDs; retry preparation")
            return runners
        if not batch or len(runners) > data["total_count"]:
            raise ValueError("Runner inventory changed or is incomplete; retry preparation")
        page += 1


def bind_runners(result, runners):
    """Count offline matches too: coming back online must not change the route."""
    for row in result["include"]:
        wanted = {label.lower() for label in row["labels"]}
        matches = [r for r in runners if wanted <= {label["name"].lower() for label in r["labels"]}]
        if len(matches) != 1:
            raise ValueError(f"{row['platform']}: expected exactly one registered runner, found {len(matches)}; use a unique label")
        runner = matches[0]
        if runner["status"] != "online":
            raise ValueError(f"{row['platform']}: the selected runner is offline")
        row["runner_id"] = runner["id"]
    return result


def aggregate(root, platforms, version, head_sha, run_id, attempt):
    expected = {c["id"] for c in plan(date.today())}
    lines = ["# 模型回归结果", "", f"待测包版本：`{version or '源码分支'}`", "",
             "| 平台 | 结果 | 用例 | CPU 命中 | CPU 补算 |", "|---|---|---:|---:|---:|"]
    success = True
    for tier in platforms:
        reports = list(root.glob(f"model-cases-{tier}-*/model-cases/summary.json"))
        ok = False
        report = {}
        if len(reports) == 1:
            report = json.loads(reports[0].read_bytes())
            ok = (report.get("platform") == tier and report.get("head_sha") == head_sha
                  and str(report.get("run_id")) == run_id and str(report.get("attempt")) == attempt
                  and report.get("package_version", "") == version
                  and set(report.get("cases", {})) == expected and report.get("executed") == len(expected)
                  and all(v is True for v in report["cases"].values()) and bool(expected))
            if version:
                package_path = reports[0].with_name("package.json")
                package = json.loads(package_path.read_bytes()) if package_path.exists() else {}
                ok = ok and package.get("version") == version and package.get("platform") == tier
                ok = ok and len(package.get("sha256", "")) == 64 and bool(package.get("imported_path"))
        success = success and ok
        lines.append(f"| {tier.upper()} | {'通过' if ok else '失败/报告不完整'} | {report.get('executed', 0)}/{len(expected)} | "
                     f"{report.get('cpu_cache_hits', 0)} | {report.get('cpu_computed', 0)} |")
    return success, "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "summarize"))
    parser.add_argument("--root", type=Path, default=Path("model-results"))
    args = parser.parse_args()
    selected = os.getenv("MODEL_PLATFORMS", "both")
    version = os.getenv("CI_MODEL_PACKAGE_VERSION", "")
    if args.action == "prepare":
        build = os.getenv("CI_MODEL_LOCAL_BUILD", "")
        if build:
            if os.environ["MODEL_SOURCE"] != "package":
                raise ValueError("Only package mode accepts local_build")
            validate_build(build)
        result = matrix(selected, os.getenv("MODEL_SERVERS", ""), os.getenv("MODEL_DEFAULT_SERVERS", ""))
        bind_runners(result, registered_runners(os.environ["GITHUB_REPOSITORY"], os.getenv("MODEL_RUNNER_READ_TOKEN", "")))
        if os.environ["MODEL_SOURCE"] == "package":
            channel = os.environ["CI_MODEL_CHANNEL"]
            validate_version(version, channel)
            if not build:
                for row in result["include"]:
                    resolve(row["platform"], version, channel, row["cpu"])
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            output.write("matrix=" + json.dumps(result, separators=(",", ":")) + "\n")
    else:
        tiers = ("a2", "a5") if selected == "both" else (selected,)
        ok, summary = aggregate(args.root, tiers, version, os.environ["CI_ACCURACY_HEAD_SHA"],
                                os.environ["GITHUB_RUN_ID"], os.environ["GITHUB_RUN_ATTEMPT"])
        if os.getenv("CI_MODEL_LOCAL_BUILD"):
            summary += "\n模型结果来自本地 wheel。构建提交及镜像 SHA256 请查看独立核验任务。\n"
        target = json.loads(os.getenv("MODEL_TARGET", "{}"))
        if target:
            summary += "\n源码与测试版本\n\n```json\n" + json.dumps(target, ensure_ascii=False, indent=2) + "\n```\n"
        print(summary)
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf8") as output:
            output.write(summary)
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
