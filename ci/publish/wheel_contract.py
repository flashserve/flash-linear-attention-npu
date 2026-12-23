"""Check the pinned build plan and the exact wheels shared by OBS and NPU regression."""
from __future__ import annotations

import datetime as dt
import email.parser
import hashlib
import zipfile
from pathlib import Path
import json
import re

SCHEMA = "fla-npu-daily-plan-v1"
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
SOC_TO_PACKAGE = {
    "ascend910b": "flash_linear_attention_npu_a2",
    "ascend910_93": "flash_linear_attention_npu_a3",
    "ascend950": "flash_linear_attention_npu_a5",
}
ARCH_TO_WHEEL = {"arm": "aarch64", "x86": "x86_64"}
TARGETS = {"arm": ("ascend910b", "A2"), "x86": ("ascend950", "A5")}


def cann_version(plan):
    if plan["channel"] == "release" and "cann" not in plan:
        return "9.2.1"
    version = plan.get("cann", {}).get("version", "")
    if plan["channel"] != "daily" or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("Expected a pinned Daily CANN snapshot or the stable Release environment")
    return version


def validate_date(value: str) -> str:
    if not re.fullmatch(r"[0-9]{8}", value):
        raise ValueError("daily 日期必须为 YYYYMMDD")
    dt.datetime.strptime(value, "%Y%m%d")
    return value


def version_for(branch: str, date: str, sha: str) -> str:
    validate_date(date)
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("daily 需要完整的 40 位 commit SHA")
    if branch == "main":
        return f"0.dev{date}+main.{sha[:7]}"
    match = re.fullmatch(r"v([0-9]+(?:\.[0-9]+)+)", branch)
    if not match:
        raise ValueError(f"不支持的 daily 分支: {branch}")
    return f"{match[1]}.dev{date}+{sha[:7]}"


def wheel_name(package: str, branch: str, date: str, sha: str, arch: str,
               release_version: str = "") -> str:
    version = release_version or version_for(branch, date, sha)
    return f"{package}-{version}-py3-none-manylinux_2_34_{arch}.whl"


def validate_plan(plan: dict, expected_date: str = "") -> list[dict[str, str]]:
    validate_date(str(plan.get("date", "")))
    if expected_date and plan.get("date") != expected_date:
        raise RuntimeError(f"daily plan 日期不匹配: {plan.get('date')} != {expected_date}")
    if plan.get("channel", "daily") == "release":
        version = plan.get("release_version", "")
        rows = plan.get("branches")
        if (plan.get("schema") != "fla-npu-release-plan-v1"
                or not re.fullmatch(r"[0-9]+[.][0-9]+[.][0-9]+", version)
                or not isinstance(rows, list) or len(rows) != 1
                or rows[0].get("branch") != "v" + version
                or not SHA_RE.fullmatch(rows[0].get("sha", ""))
                or plan.get("run_models") is not True):
            raise ValueError("Invalid pinned Release plan")
        return rows
    if plan.get("release_version"):
        raise ValueError("A Daily plan cannot specify a release version")
    if plan.get("channel", "daily") != "daily" or plan.get("schema") != SCHEMA:
        raise RuntimeError(f"daily plan schema 不支持: {plan.get('schema')!r}")
    rows = plan.get("branches")
    if not isinstance(rows, list):
        raise RuntimeError("daily plan branches 不是列表")
    seen: set[str] = set()
    for row in rows:
        branch = str(row.get("branch", ""))
        sha = str(row.get("sha", "")).lower()
        if not branch or branch in seen or not SHA_RE.fullmatch(sha):
            raise RuntimeError(f"daily plan 分支记录非法: {row!r}")
        row["sha"] = sha
        version_for(branch, plan["date"], sha)
        seen.add(branch)
    return rows


def expected_rows(plan: dict) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for branch in validate_plan(plan):
        for soc, package in SOC_TO_PACKAGE.items():
            for arch, wheel_arch in ARCH_TO_WHEEL.items():
                rows.append({
                    "branch": branch["branch"],
                    "sha": branch["sha"],
                    "date": plan["date"],
                    "version": (plan["release_version"] if plan.get("channel") == "release"
                                else version_for(branch["branch"], plan["date"], branch["sha"])),
                    "soc": soc,
                    "package": package,
                    "arch": arch,
                    "wheel_arch": wheel_arch,
                })
    return rows


def sha256(stream) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def local_wheel(root, plan, branch, arch, run_id):
    soc, target = TARGETS[arch]
    row, = (r for r in expected_rows(plan)
            if (r["branch"], r["arch"], r["soc"]) == (branch, arch, soc))
    return checked_wheel(root, plan, row, run_id, target)


def checked_wheel(root, plan, row, run_id, target=None):
    channel = plan.get("channel", "daily")
    branch, arch, soc = row["branch"], row["arch"], row["soc"]
    name = wheel_name(row["package"], branch, row["date"], row["sha"], row["wheel_arch"],
                      release_version=plan.get("release_version", ""))
    out = root / "out" / channel / branch
    manifest = json.loads((out / "manifest.json").read_bytes())
    expected = {"branch": branch, "head_sha": row["sha"],
                "package_version": row["version"], "build_type": channel}
    if channel == "daily":
        expected["daily_date"] = row["date"]
    else:
        expected["release_version"] = row["version"]
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Local build does not match the planned version: {name}")
    build_id = manifest.get("daily_run_id")
    if not run_id or build_id != run_id:
        raise ValueError(f"Expected workflow run and attempt {run_id}, found {build_id} for {name}.")
    result, = (item for item in manifest["results"]
               if item["soc"] == soc and item["arch"] == arch)
    if result["status"] != "success" or result["wheels"] != [name]:
        raise ValueError(f"Missing successful build for {name}")
    wheel = out / "wheels" / f"{soc}-{arch}" / name
    receipt, = (r for r in result["cpu_install_checks"] if r["wheel"] == name)
    if wheel.is_symlink() or not wheel.resolve().is_relative_to(out.resolve()):
        raise ValueError(f"Wheel must be inside the build directory: {name}")
    with wheel.open("rb") as stream:
        digest = sha256(stream)
    if (receipt["status"], receipt["arch"], receipt["sha256"]) != ("success", arch, digest):
        raise ValueError(f"CPU install evidence or SHA256 mismatch: {name}")
    version = cann_version(plan)
    if (receipt.get("channel"), receipt.get("image_id"), receipt.get("cann_version")) != (
            channel, manifest["image"], version):
        raise ValueError(f"CPU install environment differs from the planned build: {name}")
    return wheel, dict(row, target=target, wheel=name, sha256=digest, build_id=build_id,
                       channel=channel, run_models=plan.get("run_models", False), image=manifest["image"],
                       cann_version=version)


def verify_wheel_version(path: Path, expected: str) -> None:
    if path.name.split("-")[1] != expected:
        raise RuntimeError(f"wheel 文件名版本不匹配: {path.name}, expected={expected}")
    with zipfile.ZipFile(path) as archive:
        metadata = [name for name in archive.namelist() if name.endswith('.dist-info/METADATA')]
        if len(metadata) != 1:
            raise RuntimeError(f"wheel METADATA 不唯一: {path}")
        message = email.parser.Parser().parsestr(archive.read(metadata[0]).decode('utf-8'))
        if message.get('Version') != expected:
            raise RuntimeError(f"wheel 内部 METADATA 版本不匹配: {path}")


def planned_wheels(root, plan, branch, arch, run_id):
    rows = [r for r in expected_rows(plan) if (r["branch"], r["arch"]) == (branch, arch)]
    if not rows:
        raise ValueError("No wheels for this branch and architecture")
    wheels = [checked_wheel(root, plan, row, run_id) for row in rows]
    for path, info in wheels:
        verify_wheel_version(path, info["version"])
    return wheels
