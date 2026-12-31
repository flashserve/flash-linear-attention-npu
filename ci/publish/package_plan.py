"""Pin Daily and Release inputs before dispatching work to native runners."""
from __future__ import annotations

import ast
import datetime as dt
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from nightly_cann import resolve_snapshot
from wheel_contract import SCHEMA, SHA_RE, TARGETS, validate_date, validate_plan

# China Standard Time has no daylight-saving transitions.  A fixed UTC+08:00
# timezone keeps the planner portable even on minimal Python installations
# without the optional tzdata package.
TIMEZONE = dt.timezone(dt.timedelta(hours=8), name="Asia/Shanghai")
DAILY_CUTOFF = dt.time(1, 45)  # Fixed Asia/Shanghai cutoff, independent of dispatch time.
DEFAULT_REPO = "flashserve/flash-linear-attention-npu"
DEFAULT_BRANCHES = ("v26.10.0", "v26.11.0", "v26.12.0")
ARM_A5_RUNNER = "fla-npu-a2-179-167-3-2"
ARM_A5_SLOT = "A5-arm"
DEFAULT_RUNNERS = {
    "arm": "fla-npu-a2-179-183-5-2",
    "x86": "fla-npu-a5-179-228-2-2",
}


def is_formal_release(release: dict, branch: str) -> bool:
    if release.get("draft") or release.get("prerelease"):
        return False
    tag = release.get("tag_name", "")
    if tag in (f"{branch}-release", f"release-{branch}-release"):
        return True
    # A bare branch tag was sometimes used for daily builds. Accept it only
    # when it has a wheel with the exact formal version, without a local suffix.
    if tag == branch:
        version = branch.removeprefix("v")
        return any(
            str(asset.get("name", "")).startswith("flash_linear_attention_npu_")
            and f"-{version}-" in str(asset.get("name", ""))
            and str(asset.get("name", "")).endswith(".whl")
            for asset in release.get("assets") or []
        )
    return False


def parse_iso(value: str) -> dt.datetime | None:
    if not value:
        return None
    parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def request_json(url: str, token: str, attempts: int = 6,
                 allow_not_found: bool = False):
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "fla-npu-daily-plan",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    transient = (urllib.error.URLError, TimeoutError, OSError)
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=45) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code == 404 and allow_not_found:
                return None
            if exc.code < 500 or attempt + 1 == attempts:
                raise RuntimeError(f"GitHub API 请求失败: HTTP {exc.code}: {url}") from exc
        except transient as exc:
            if attempt + 1 == attempts:
                raise RuntimeError(
                    f"GitHub API 请求失败: {type(exc).__name__}: {url}") from exc
        wait = min(60, 5 * (2 ** attempt))
        print(f"[daily-plan] GitHub 网络异常，{wait}s 后重试 "
              f"({attempt + 1}/{attempts - 1})", file=sys.stderr, flush=True)
        time.sleep(wait)
    raise RuntimeError(f"GitHub API 请求失败: {url}")


def release_effective_at(release: dict, branch: str,
                         cutoff_utc: dt.datetime) -> bool:
    if not is_formal_release(release, branch):
        return False
    published = parse_iso(str(release.get("published_at") or
                              release.get("created_at") or ""))
    # A published GitHub Release normally has published_at.  If a compatible
    # API omits it, fail closed and treat the formal release as already active.
    return published is None or published <= cutoff_utc


def has_formal_release(branch: str, repo: str, api: str, token: str,
                       cutoff_utc: dt.datetime) -> tuple[bool, str]:
    if branch == "main":
        return False, ""
    for tag in (f"{branch}-release", f"release-{branch}-release", branch):
        url = (f"{api.rstrip('/')}/repos/{repo}/releases/tags/"
               f"{urllib.parse.quote(tag, safe='')}")
        release = request_json(url, token, allow_not_found=True)
        if release and release_effective_at(release, branch, cutoff_utc):
            return True, str(release.get("html_url") or tag)
    return False, ""


def resolve_commit(branch: str, repo: str, api: str, token: str,
                   cutoff_utc: dt.datetime) -> str:
    query = urllib.parse.urlencode({
        "sha": branch,
        "until": cutoff_utc.isoformat().replace("+00:00", "Z"),
        "per_page": 1,
    })
    url = f"{api.rstrip('/')}/repos/{repo}/commits?{query}"
    commits = request_json(url, token)
    if not isinstance(commits, list) or not commits:
        raise RuntimeError(
            f"分支 {branch} 在截点 {cutoff_utc.isoformat()} 前没有可构建提交")
    sha = str(commits[0].get("sha", "")).lower()
    if not SHA_RE.fullmatch(sha):
        raise RuntimeError(f"分支 {branch} 返回了非法 commit SHA: {sha!r}")
    return sha


def build_plan(day: dt.date, branches: list[str],
               repo: str, api: str, token: str) -> dict:
    cutoff_local = dt.datetime.combine(day, DAILY_CUTOFF, tzinfo=TIMEZONE)
    cutoff_utc = cutoff_local.astimezone(dt.timezone.utc)
    selected: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []
    for branch in dict.fromkeys(branches):
        if branch != "main" and not re.fullmatch(
                r"v[0-9]+(?:[.][0-9A-Za-z_-]+)+", branch):
            raise RuntimeError(f"不支持的 daily 分支格式: {branch}")
        released, release_url = has_formal_release(
            branch, repo, api, token, cutoff_utc)
        if released:
            skipped.append({"branch": branch, "reason": "formal-release",
                            "release": release_url})
            continue
        sha = resolve_commit(branch, repo, api, token, cutoff_utc)
        selected.append({"branch": branch, "sha": sha})

    return {
        "schema": SCHEMA,
        "version_scheme": "daily-date-sha7-no-g-v2",
        "resolution": "scheduled-cutoff",
        "date": day.strftime("%Y%m%d"),
        "timezone": "Asia/Shanghai",
        "cutoff": cutoff_local.isoformat(),
        "cutoff_utc": cutoff_utc.isoformat().replace("+00:00", "Z"),
        "repo": repo,
        "branches": selected,
        "skipped": skipped,
    }


def arm_helper_available(token):
    """Freeze the A5 ARM assignment once, before dispatching any native jobs."""
    if not token:
        return False
    url = f"https://api.github.com/repos/{DEFAULT_REPO}/actions/runners?per_page=100"
    try:
        data = request_json(url, token, attempts=1)
        for runner in data["runners"]:
            if runner["name"] != ARM_A5_RUNNER:
                continue
            labels = {label["name"].lower() for label in runner["labels"]}
            return (runner["status"] == "online" and runner["busy"] is False
                    and {"self-hosted", "linux", "arm64", ARM_A5_RUNNER} <= labels)
    except (RuntimeError, KeyError, ValueError, TypeError) as error:
        print(f"::warning::Cannot check ARM helper ({type(error).__name__}), using primary ARM")
    return False


def workflow_plan(channel, event, env, day):
    """Freeze the choice of suites and both native builds in the same plan."""
    token = env.get("GITHUB_TOKEN", "")
    api = "https://api.github.com"
    if channel == "release":
        if event != "workflow_dispatch" or env.get("RELEASE_ENABLED") != "true":
            raise ValueError("Release requires manual dispatch and RELEASE_ENABLED=true")
        version = env.get("RELEASE_VERSION", "")
        if not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:[.](?:0|[1-9][0-9]*)){2}", version):
            raise ValueError("RELEASE_VERSION must be X.Y.Z")
        branch = "v" + version
        ref = request_json(f"{api}/repos/{DEFAULT_REPO}/git/ref/heads/{branch}", token)
        obj = ref.get("object", {})
        if ref.get("ref") != f"refs/heads/{branch}" or obj.get("type") != "commit":
            raise ValueError(f"Expected an exact release branch refs/heads/{branch}")
        plan = dict(schema="fla-npu-release-plan-v1", date=day.strftime("%Y%m%d"),
                    repo=DEFAULT_REPO, timezone="Asia/Shanghai", release_version=version,
                    branches=[dict(branch=branch, sha=obj["sha"])], run_models=True)
    elif channel == "daily":
        if event != "workflow_dispatch":
            raise ValueError(f"Daily requires workflow_dispatch, got {event}")
        scope = env.get("DAILY_SCOPE", "version")
        if scope not in ("version", "main"):
            raise ValueError(f"Unknown Daily scope: {scope}")
        weekday = (env.get("DAILY_MODEL_WEEKDAY") or "0") if scope == "version" else "0"
        if not re.fullmatch("[0-7]", weekday):
            raise ValueError("DAILY_MODEL_WEEKDAY must be 0 (off) or 1..7 (Monday..Sunday)")
        branches = ["main"] if scope == "main" else list(DEFAULT_BRANCHES)
        plan = build_plan(day, branches, DEFAULT_REPO, api, token)
        plan["run_models"] = day.isoweekday() == int(weekday)
        if plan["branches"]:
            plan["split_arm"] = arm_helper_available(env.get("DAILY_RUNNER_READ_TOKEN"))
            runner = ARM_A5_RUNNER if plan["split_arm"] else DEFAULT_RUNNERS["arm"]
            print(f"Daily {scope}: A5 ARM build assigned to {runner}")
    else:
        raise ValueError(f"Unsupported channel: {channel}")
    plan["channel"] = channel
    if validate_plan(plan):
        plan["cann"] = resolve_snapshot()
    return plan


def atomic_write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def wheel_identity(name: str, package: str) -> tuple[str, str, str] | None:
    """Strictly identify only wheels belonging to the new daily contract."""
    match = re.fullmatch(
        re.escape(package) + r"-(0|[0-9]+(?:\.[0-9]+)+)\.dev([0-9]{8})"
        r"\+(main\.)?(?:[0-9a-f]{7}|g[0-9a-f]{7,8})-py3-none-manylinux_2_34_(aarch64|x86_64)\.whl",
        name,
    )
    if not match:
        return None
    base, date, main, arch = match.groups()
    if (base == "0") != bool(main):
        return None
    validate_date(date)
    return ("main" if main else f"v{base}", date, arch)


def stale_latest_keys(remote: dict, prefix: str, names: list[str]) -> list[str]:
    """Apply the same version rules to fresh OBS listings before sync and cleanup."""
    package = prefix.split("/")[-2].replace("-", "_")
    targets = {}
    for name in names:
        identity = wheel_identity(name, package)
        if identity is None:
            raise ValueError(f"无法识别 daily wheel: {name}")
        branch, date, arch = identity
        if (branch, arch) in targets:
            raise ValueError(f"同一分支和架构只能发布一个 daily wheel: {name}")
        targets[branch, arch] = (date, name)

    stale = []
    for key in remote:
        if not key.startswith(prefix + "/"):
            continue
        name = key[len(prefix) + 1:]
        identity = wheel_identity(name, package)
        if identity is None:
            continue
        branch, date, arch = identity
        if (branch, arch) not in targets:
            continue
        day, expected = targets[branch, arch]
        if date > day:
            raise ValueError(f"latest 已存在更晚日期，拒绝回退: {name}")
        if date == day and name != expected:
            raise ValueError(f"latest 同日版本冲突，拒绝替换: {name} vs {expected}")
        if date < day:
            stale.append(key)
    return stale


def prepare_version_hook(repo: Path) -> None:
    """Inject the packaging override after every clean checkout, before building.

    The source operator code stays at the pinned commit. This small packaging
    hook affects both the wheel filename and its internally generated METADATA.
    A source reset removes the hook; every daily build installs it again.
    """
    path = repo / "scripts/fla_npu_artifacts.py"
    source = path.read_text(encoding="utf-8")
    marker = "# fla-npu-publish: daily version override v3 sha7 no-g"
    if marker in source:
        return
    tree = ast.parse(source)
    functions = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name == "get_package_version"]
    if len(functions) != 1:
        raise RuntimeError(f"源码版本接口已变化，拒绝注入: {path}")
    body = functions[0].body
    start = 1 if isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str) else 0
    line = body[start].lineno - 1
    lines = source.splitlines(keepends=True)
    hook = (
        f"    {marker}\n"
        "    explicit = os.getenv('FLA_NPU_PACKAGE_VERSION', '').strip()\n"
        "    if explicit and os.getenv('FLA_PKG_BUILD_TYPE') == 'daily':\n"
        "        import re\n"
        "        if not re.fullmatch(r'(0|[0-9]+(?:\\.[0-9]+)+)\\.dev[0-9]{8}\\+(?:main\\.)?[0-9a-f]{7}', explicit):\n"
        "            raise ValueError('Invalid daily package version: ' + explicit)\n"
        "        return explicit\n"
    )
    updated = "".join(lines[:line]) + hook + "".join(lines[line:])
    ast.parse(updated)
    path.write_text(updated, encoding="utf-8")


def build_slot(plan, row):
    """Use the same owner for compilation, the report and local historical upload."""
    if (plan.get("split_arm") and row["arch"] == "arm" and row["soc"] == TARGETS["x86"][0]):
        return ARM_A5_SLOT
    return TARGETS[row["arch"]][1]


def build_matrix(plan):
    if not validate_plan(plan):
        return {"include": []}
    jobs = [
        dict(arch=arch, runner=runner, platform=TARGETS[arch][1],
             cpu="ARM64" if arch == "arm" else "X64")
        for arch, runner in DEFAULT_RUNNERS.items()
    ]
    if plan.get("split_arm"):
        jobs.append(dict(arch="arm", runner=ARM_A5_RUNNER, platform=ARM_A5_SLOT, cpu="ARM64"))
    return {"include": jobs}


if __name__ == "__main__":
    env = os.environ
    plan = workflow_plan(env["CHANNEL"], env["GITHUB_EVENT_NAME"], env, dt.datetime.now(TIMEZONE).date())
    print(json.dumps(plan, indent=2))
    with open(env["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        for key, value in (("plan", plan), ("matrix", build_matrix(plan))):
            print(key + "=" + json.dumps(value, separators=(",", ":")), file=output)
        print("attempt=" + env["GITHUB_RUN_ATTEMPT"], file=output)
        print("has_builds=" + json.dumps(bool(plan["branches"])), file=output)
