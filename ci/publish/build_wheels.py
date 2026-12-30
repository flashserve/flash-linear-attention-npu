"""Build and validate one native wheel for a pinned source."""
from __future__ import annotations

import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path

import build_env
from package_plan import atomic_write, prepare_version_hook
from prepare_publish_dependencies import HELPER
from wheel_contract import ARCH_TO_WHEEL, cann_version, checked_wheel, verify_wheel_version

PACKAGE_DIR = Path(__file__).resolve().parent
# Resolve parallelism in the build container, independently of the runner's affinity
# and of OpenMP settings used by numerical tests.
BUILD_PARALLELISM = """\
jobs=${FLA_PKG_BUILD_JOBS:-$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)}
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || { echo "FLA_PKG_BUILD_JOBS must be positive" >&2; exit 2; }
export FLA_NPU_BUILD_ARGS="-j$jobs" OPS_CPU_NUMBER="$jobs"
export CMAKE_BUILD_PARALLEL_LEVEL="$jobs" MAX_JOBS="$jobs" MAKEFLAGS="-j$jobs"
echo "[pkg] Parallel build jobs: $jobs"
"""

WHEEL_GLOB = "flash_linear_attention_npu*-*.whl"


def log(message: str) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[pkg][{stamp}] {message}", flush=True)


def env_or(name: str, default: str) -> str:
    value = os.getenv(name, "").strip()
    return value or default


def read_public_version(repo_root: Path) -> str:
    """Read the release version declared by the checked-out source tree."""
    version_file = repo_root / "fla" / "__init__.py"
    try:
        text = version_file.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"无法读取版本文件 {version_file}: {exc}") from exc
    match = re.search(r'^__version__\s*=\s*[\'\"]([^\'\"]+)[\'\"]',
                      text, re.MULTILINE)
    if not match:
        raise RuntimeError(f"无法从 {version_file} 解析 __version__")
    return match.group(1).strip()


def prepare_release_version(repo_root: Path, expected_version: str) -> str:
    """Promote only the matching .dev0 marker in the build checkout.

    The Git commit stays unchanged. The next checkout restores the source version for Daily.
    """
    actual_version = read_public_version(repo_root)
    if not re.fullmatch(r"\d+\.\d+\.\d+", expected_version):
        raise RuntimeError(f"正式版本号必须是 X.Y.Z: {expected_version}")
    if actual_version == expected_version:
        return actual_version
    if actual_version != expected_version + ".dev0":
        raise RuntimeError(
            f"正式包版本不匹配: RELEASE_VERSION={expected_version}，"
            f"源码 fla/__init__.py={actual_version}")
    version_file = repo_root / "fla" / "__init__.py"
    text = version_file.read_text(encoding="utf-8")
    pattern = r'^(?P<prefix>__version__\s*=\s*)(?P<quote>[\'\"])(?P<version>[^\'\"]+)(?P=quote)'
    matches = list(re.finditer(pattern, text, flags=re.MULTILINE))
    if len(matches) != 1 or matches[0].group("version") != actual_version:
        raise RuntimeError("正式包版本声明不唯一，拒绝自动适配")
    match = matches[0]
    text = text[:match.start("version")] + expected_version + text[match.end("version"):]
    version_file.write_text(text, encoding="utf-8")
    log(f"正式版本适配（仅构建工作区）: {actual_version} -> {expected_version}; "
        "仅修改 fla/__init__.py 的版本声明，源码 commit 不变")
    return actual_version


BUILD_ENV_NAMES = (
    "FLA_PKG_BUILD_JOBS",
    "FLA_NPU_BRANCH_NAME",
    "FLA_NPU_COMMIT_ID",
    "FLA_NPU_PACKAGE_VERSION",
    "FLA_NPU_DISABLE_LOCAL_VERSION",
    "FLA_NPU_BUILD_OFFLINE_BUNDLE",
    "FLA_PKG_BUILD_TYPE",
    "CI_SEED_THIRD_PARTY",
    "PIP_NO_CACHE_DIR",
    "CCACHE_DISABLE",
)


def docker_image(arch: str, x86_image: str = "") -> str:
    if arch == "x86":
        return x86_image or build_env.X86_IMAGE
    return env_or("FLA_PKG_DOCKER_IMAGE", build_env.ARM_IMAGE)


def wheel_check_version_args() -> str:
    if env_or("FLA_PKG_BUILD_TYPE", "daily") == "release":
        return ""
    expected = os.getenv("FLA_NPU_PACKAGE_VERSION", "").strip()
    return " --expect-version " + shlex.quote(expected) if expected else " --allow-local-version"


DEPENDENCY_SCRIPTS = (PACKAGE_DIR / "prepare_publish_dependencies.py", HELPER)


def reuse_dependencies() -> bool:
    return (env_or("FLA_PKG_NO_CACHE", "0") != "1"
            and os.getenv("CI_SEED_THIRD_PARTY", "true") == "true")


def dependency_preparation_command(repo: str = "/workspace/daily-src") -> str:
    return ("python3 /workspace/prepare_publish_dependencies.py --repo " + shlex.quote(repo)
            + ("" if reuse_dependencies() else " --fresh") + "\n")


def clean_build_state(repo_root: Path) -> None:
    """清掉仓库下的 build/ 与 third_party/。

    不同 SOC / 分支的中间产物互相污染会导致编译偶发失败，每个组合
    编译前都调用；依赖校验后复制或下载到本次构建的 third_party。
    """
    for sub in ("build", "build_out", "output", "third_party"):
        target = repo_root / sub
        if target.is_symlink():
            target.unlink()
        elif target.is_dir():
            shutil.rmtree(target)


def run_logged(argv: list, log_file: Path, prefix: str = "",
               env: dict | None = None, cwd: Path | None = None) -> int:
    """执行命令，输出同时打到本脚本 stdout 与日志文件。"""
    print(f"$ {' '.join(shlex.quote(a) for a in argv)}", flush=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with open(log_file, "a", encoding="utf-8") as handle:
        handle.write(f"$ {' '.join(shlex.quote(a) for a in argv)}\n")
        process = subprocess.Popen(
            argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            env=env, cwd=str(cwd) if cwd else None, text=True, bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            handle.write(line)
            handle.flush()
            print(f"{prefix}{line}", end="", flush=True)
        returncode = process.wait()
        handle.write(f"[exit={returncode}]\n")
    return returncode


def build_local(repo_root: Path, soc: str, wheel_dir: Path, log_file: Path,
                arch: str = "arm", x86_image: str = "") -> list[Path]:
    if platform.machine() != ARCH_TO_WHEEL[arch]:
        raise RuntimeError(f"宿主架构 {platform.machine()} 无法本地构建 {arch}")
    image = docker_image(arch, x86_image)

    inspect = subprocess.run(["docker", "image", "inspect", image],
                              capture_output=True, text=True)
    if inspect.returncode != 0:
        raise RuntimeError(
            f"无法访问专用 Docker 镜像 {image}: {inspect.stderr.strip()[-500:]}\n"
            f"请检查 Docker 权限并执行 python3 {PACKAGE_DIR / 'build_env.py'} --check")

    # 不同 SOC 在同一个本机目录串行构建，切换前清理上一次的产物。
    clean_build_state(repo_root)

    # Resolve once so a concurrent CI image upgrade cannot change this build
    # or its ownership-cleanup environment halfway through the operation.
    image_id = json.loads(inspect.stdout)[0]["Id"]
    log(f"{arch} 本地编译镜像: {image} ({image_id})")
    wheel_dir.mkdir(parents=True, exist_ok=True)
    allow_local = wheel_check_version_args()
    no_cache = env_or("FLA_PKG_NO_CACHE", "0") == "1"
    # /workspace/repo is reserved for device jobs by the A2 runner.
    source = "/workspace/daily-src"
    prepare_dependencies = dependency_preparation_command(source)
    command = (
        "set -e\n"
        "source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh 2>/dev/null "
        "|| source /usr/local/Ascend/ascend-toolkit/set_env.sh\n"
        f"cd {source}\n"
        + BUILD_PARALLELISM + prepare_dependencies +
        f"FLA_NPU_SOC={soc} python3 scripts/build_wheel.py "
        f"--wheel-dir /workspace/pkg-out\n"
        "tier=$(python3 -c \"import sys; sys.path.insert(0, 'scripts'); "
        "from fla_npu_artifacts import get_tier; print(get_tier())\")\n"
        "python3 scripts/check_pypi_wheel.py /workspace/pkg-out/*.whl "
        "--expect-tier \"$tier\" --expect-arch \"$(uname -m)\""
        + allow_local
    )
    argv = [
        "docker", "run", "--rm",
        "--name", f"fla-publish-{soc}-{arch}-{int(time.time())}",
        "--network", "host",
        # Match repository CI; restore bind-mount ownership in finally below.
        "--user", "0:0",
        "-v", f"{repo_root}:{source}",
        "-v", f"{wheel_dir}:/workspace/pkg-out",
        "-e", f"FLA_NPU_SOC={soc}",
        "-e", "TORCH_DEVICE_BACKEND_AUTOLOAD=0",
        "-e", "HOME=/tmp",
    ]
    for script in DEPENDENCY_SCRIPTS:
        argv += ["-v", f"{script}:/workspace/{script.name}:ro"]
    # Keep the runner's seed outside the checkout and the ownership cleanup.
    root = os.getenv("FLA_PKG_RUN_ROOT")
    if root and os.getenv("FLA_PKG_BUILD_TYPE") == "daily" and reuse_dependencies():
        seed = Path(root) / "cache/third_party"
        if seed.is_dir():
            argv += ["-v", f"{seed}:/opt/fla-ci/third_party:ro"]
    if no_cache:
        argv += ["-e", "PIP_NO_CACHE_DIR=1", "-e", "CCACHE_DISABLE=1"]
    for name in BUILD_ENV_NAMES:
        value = os.getenv(name, "").strip()
        if value:
            argv += ["-e", f"{name}={value}"]
    argv += [image_id, "bash", "-lc", command]

    try:
        returncode = run_logged(argv, log_file, prefix="    ")
    finally:
        # Shared CI images may need root for their toolkit scripts. Only the
        # two task-owned bind mounts are chowned; symlinks are not followed.
        subprocess.run([
            "docker", "run", "--rm", "--network", "none", "--user", "0:0",
            "--entrypoint", "chown",
            "-v", f"{repo_root}:{source}",
            "-v", f"{wheel_dir}:/workspace/pkg-out",
            image_id, "-Rh", f"{os.getuid()}:{os.getgid()}",
            source, "/workspace/pkg-out",
        ], check=True)
    if returncode != 0:
        raise RuntimeError(f"{arch} 容器编译失败 (soc={soc}, exit={returncode})，详见日志 {log_file}")

    wheels = sorted(wheel_dir.glob(WHEEL_GLOB))
    if not wheels:
        raise RuntimeError(f"{arch} 编译完成但未找到 wheel (soc={soc})，详见日志 {log_file}")
    return wheels


def build_native(repo, root, plan, row, run_id, image, results):
    """Append to this branch's manifest only after the native CPU check succeeds."""
    sha, branch, arch, soc = (row[k] for k in ("sha", "branch", "arch", "soc"))
    version = row["version"]
    if platform.machine() != ARCH_TO_WHEEL[arch]:
        raise RuntimeError("Build requires the native runner for this architecture")
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if head != sha:
        raise RuntimeError(f"Source HEAD differs from the planned commit {sha}")
    channel = plan["channel"]
    os.environ.update(FLA_PKG_BUILD_TYPE=channel, FLA_NPU_BRANCH_NAME=branch, FLA_NPU_COMMIT_ID=sha,
                      FLA_PKG_DOCKER_IMAGE=image, FLA_PKG_X86_DOCKER_IMAGE=image)
    for name in ("FLA_NPU_PACKAGE_VERSION", "FLA_NPU_DISABLE_LOCAL_VERSION", "FLA_NPU_BUILD_OFFLINE_BUNDLE"):
        os.environ.pop(name, None)
    if channel == "daily":
        os.environ["FLA_NPU_PACKAGE_VERSION"] = version
        prepare_version_hook(repo)
    else:
        prepare_release_version(repo, version)
        os.environ.update(FLA_NPU_DISABLE_LOCAL_VERSION="TRUE", FLA_NPU_BUILD_OFFLINE_BUNDLE="TRUE")

    out = root / "out" / channel / branch
    if not results:
        (out / "manifest.json").unlink(missing_ok=True)
    slot = f"{soc}-{arch}"
    folder = out / "wheels" / slot
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    wheel, = build_local(repo, soc, folder, out / "logs" / f"{slot}.log", arch=arch, x86_image=image)
    verify_wheel_version(wheel, version)
    receipt = build_env.ensure_cpu_install(wheel, arch, channel, cann_version(plan))
    result = dict(soc=soc, arch=arch, status="success", wheels=[wheel.name],
                  cpu_install_checks=[receipt])
    # Readers can open the manifest while the next wheel is being built.
    atomic_write(out / "manifest.json", dict(
        branch=branch, head_sha=sha, package_version=version, release_version=plan.get("release_version", ""),
        build_type=channel, daily_date=plan["date"], daily_run_id=run_id, image=image, results=[*results, result]))
    verified = checked_wheel(root, plan, row, run_id)
    results.append(result)
    return verified
