"""Validate a local wheel and run the planned models and full ATK suites in Docker."""
from __future__ import annotations

import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from wheel_contract import local_wheel

# Temporary Daily limit while NPU capacity is constrained.
DAILY_ATK_BRANCHES = {"v26.12.0"}


def should_run_atk(channel, branch):
    return channel != "daily" or branch in DAILY_ATK_BRANCHES


def enabled_groups(smoke, target):
    _, entries = smoke.load_catalog()
    groups = [group for entry in entries
              if entry["platform"] == target and entry.get("ci_enabled", True)
              for group in smoke.groups_for(entry)]
    if not groups or not all(cases for _, cases in groups):
        raise ValueError(f"No enabled cases or empty group for {target}")
    return groups


def execute(smoke, group, device, reports):
    start = time.monotonic()
    suite, cases = group
    op, name = suite["op"], suite["group"]
    dest = reports / op / name
    dest.mkdir(parents=True)
    result = dict(op=op, group=name, cases=len(cases), device=device, error="")
    # Saved tensors can be large. Retain reports and execution evidence only.
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / name
        try:
            smoke.run_suite(suite, [smoke.seeded_case(op, c) for c in cases], Path(tmp), device)
        except Exception as exc:
            result["error"] = str(exc) or type(exc).__name__
            (dest / "failure.log").write_text(traceback.format_exc())
            print(f"::error::{op}/{name} failed (see ATK artifact)", flush=True)
        for pattern in ("atk.log", "events.*", "cache/report/*", "atk_output/*/report/*"):
            for path in folder.glob(pattern):
                if path.is_file():
                    copy = dest / path.relative_to(folder)
                    copy.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, copy)
        events = folder / "events.dut"
        result["dut"] = len(events.read_text().splitlines()) if events.exists() else 0
    result["seconds"] = round(time.monotonic() - start, 3)
    return result


def balance_groups(groups, devices, durations):
    """Assign the longest suites first, always to the least loaded device."""
    if devices < 1:
        raise ValueError("ATK requires at least one device")
    default = statistics.median(durations.values()) if durations else 1
    loads = [0] * devices
    batches = [[] for _ in loads]

    def seconds(group):
        return durations.get(group[0]["group"], default)

    for group in sorted(groups, key=seconds, reverse=True):
        device = min(range(devices), key=loads.__getitem__)
        batches[device].append(group)
        loads[device] += seconds(group)
    return batches


def run(smoke, meta, reports, devices):
    groups = enabled_groups(smoke, meta["target"])
    if meta.get("channel") == "daily":
        history = json.loads(Path(__file__).with_name("atk_group_durations.json").read_bytes())
        batches = balance_groups(groups, devices, history[meta["target"]])
    else:
        batches = [groups[i::devices] for i in range(devices)]

    def worker(device):
        return [execute(smoke, group, device, reports) for group in batches[device]]

    with ThreadPoolExecutor(max_workers=devices) as pool:
        results = [r for batch in pool.map(worker, range(devices)) for r in batch]
    results.sort(key=lambda r: (r["op"], r["group"]))
    failed = [r for r in results if r["error"]]
    total = sum(r["cases"] for r in results)
    verified = sum(r["cases"] for r in results if not r["error"])
    (reports / "results.json").write_text(json.dumps(dict(meta, results=results), indent=2))
    lines = [
        f"### {meta['target']} · {meta['version']} · {'❌ 失败' if failed else '✅ 通过'}",
        f"Runner `{meta['runner']}` · 源码 `{meta['sha']}` · 测试 `{meta['tests']}`",
        f"构建来源 `{meta.get('build_id') or '未记录'}`",
        f"\n`{meta['wheel']}`  \nSHA256 `{meta['sha256']}`",
        f"\n{len(set(r['op'] for r in results))} 个算子，{len(results)} 组，"
        f"{len(failed)} 组失败。完整通过的组覆盖 {verified}/{total} 条用例。",
        "\n| 算子 | 用例组 | 计划 | DUT 记录 | 结果 |", "|---|---|---:|---:|---|",
    ]
    for r in results:
        error = " ".join(r["error"].split()).replace("|", "&#124;")[:400]
        status = f"❌ {error}" if error else "✅"
        lines.append(f"| {r['op']} | {r['group']} | {r['cases']} | {r['dut']} | {status} |")
    (reports / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    return int(bool(failed))


def run_regressions(smoke, meta, reports, devices):
    model_status = 0
    if meta.get("run_models"):
        model_status = 1
        try:
            dest = reports / "model-cases"
            date = meta["date"]
            env = dict(os.environ, CI_ACCURACY_HEAD_SHA=meta["sha"], CI_MODEL_PACKAGE_VERSION=meta["version"],
                       ATEN_CPU_CAPABILITY="default", OMP_NUM_THREADS="2",
                       OPENBLAS_NUM_THREADS="1", KDA_BWD_ATK_CPU_THREADS="1")
            with tempfile.TemporaryDirectory(prefix="model-atk-") as scratch:
                env["ATK_TASK_OUTPUT_PATH"] = scratch
                result = subprocess.run([
                    sys.executable, "ci/model_cases/run.py", "--platform", meta["target"].lower(),
                    "--date", f"{date[:4]}-{date[4:6]}-{date[6:]}", "--device", "0", "--report-dir", str(dest),
                ], env=env)
            summary = json.loads((dest / "summary.json").read_bytes())
            passed = sum(summary["cases"].values())
            total = summary["expected"]
            if (result.returncode == 0 and summary.get("passed") and passed == len(summary["cases"]) == total > 0
                    and summary.get("head_sha") == meta["sha"] and summary.get("package_version") == meta["version"]):
                model_status = 0
            message = f"{passed}/{total} 通过" + ("，任务失败" if model_status else "")
        except Exception:
            traceback.print_exc()
            message = "执行失败或未生成完整报告"
    else:
        message = "本次未安排"
    (reports / "models.md").write_text(f"### {meta['target']} 模型回归 · {message}\n", encoding="utf-8")
    if not should_run_atk(meta["channel"], meta["branch"]):
        return model_status
    # Full ATK is independent of the optional model verdict, including failures.
    atk_status = run(smoke, meta, reports, devices)
    return model_status or atk_status


def main():
    if sys.argv[1] == "prepare":
        env = os.environ
        root = Path(env.get("FLA_PKG_RUN_ROOT", Path.home() / ".local/state/fla-daily"))
        run_id = env["FLA_DAILY_RUN_ID"]
        wheel, meta = local_wheel(root, json.loads(env["PLAN_JSON"]), env["DAILY_BRANCH"],
                                  env["DAILY_ARCH"], run_id)
        if platform.machine() != meta["wheel_arch"]:
            raise ValueError(f"Wrong CPU for {wheel.name}")
        meta.update(runner=env["RUNNER_NAME"], tests=env["GITHUB_SHA"])
        (Path(env["REPORTS"]) / "wheel.json").write_text(json.dumps(meta, indent=2))
        print(wheel)
        return 0
    if sys.argv[1] != "run":
        raise ValueError("Expected prepare or run")
    sys.path.insert(0, str(Path("tests/atk/smoke").resolve()))
    import run as smoke
    reports = Path("/reports")
    return run_regressions(smoke, json.loads((reports / "wheel.json").read_bytes()), reports, int(sys.argv[2]))


if __name__ == "__main__":
    sys.exit(main())
