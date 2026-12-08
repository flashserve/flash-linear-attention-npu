"""Validate manual model inputs and aggregate complete per-platform reports."""
import argparse
from datetime import date
import ipaddress
import json
import os
from pathlib import Path
import sys

from package import resolve, validate_version
from run import plan

DEFAULT_SERVERS = {
    "a2": {"host": "179.184.3.3", "arch": "aarch64", "labels":
           ["self-hosted", "linux", "ARM64", "npu", "flash-linear-attention-npu", "fla-ci-standby"]},
    "a5": {"host": "179.228.2.2", "arch": "x86_64", "labels":
           ["self-hosted", "linux", "X64", "npu", "ascend950", "flash-linear-attention-npu-a5", "fla-ci-preferred"]},
}


def matrix(platforms, custom=""):
    if platforms not in ("both", "a2", "a5"):
        raise ValueError("Platforms must be both, a2 or a5")
    servers = json.loads(custom) if custom else DEFAULT_SERVERS
    rows = []
    for tier in (("a2", "a5") if platforms == "both" else (platforms,)):
        server = servers[tier]
        ipaddress.ip_address(server["host"])
        labels = server["labels"]
        if not isinstance(labels, list) or not labels or any(not isinstance(x, str) or not x.strip() for x in labels):
            raise ValueError("Each selected server needs a non-empty runner label array")
        if server["arch"] not in ("aarch64", "x86_64"):
            raise ValueError("Unsupported server CPU architecture")
        rows.append(dict(platform=tier, arch="arch22" if tier == "a2" else "arch35",
                         host=server["host"], cpu=server["arch"], labels=labels,
                         soc="ascend910b" if tier == "a2" else "ascend950",
                         image="fla-npu-ci:9.1.0-910b" if tier == "a2" else "fla-npu-ci:9.1.0-950"))
    return {"include": rows}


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
        result = matrix(selected, os.getenv("MODEL_SERVERS", ""))
        if os.environ["MODEL_SOURCE"] == "package":
            channel = os.environ["CI_MODEL_CHANNEL"]
            validate_version(version, channel)
            for row in result["include"]:
                resolve(row["platform"], version, channel, row["cpu"])
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            output.write("matrix=" + json.dumps(result, separators=(",", ":")) + "\n")
    else:
        tiers = ("a2", "a5") if selected == "both" else (selected,)
        ok, summary = aggregate(args.root, tiers, version, os.environ["CI_ACCURACY_HEAD_SHA"],
                                os.environ["GITHUB_RUN_ID"], os.environ["GITHUB_RUN_ATTEMPT"])
        print(summary)
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf8") as output:
            output.write(summary)
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
