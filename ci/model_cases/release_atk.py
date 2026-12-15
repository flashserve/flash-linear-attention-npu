"""Run every enabled ATK group for the release wheel verified by the model job."""

import argparse
import json
import os
from pathlib import Path
import sys
import traceback


def full_plan(smoke, platform):
    # Same switch and per-case exclusions as smoke/run.py matrix, without a Git range.
    _, entries = smoke.load_catalog()
    groups = []
    for entry in entries:
        if entry["platform"] == platform.upper() and entry.get("ci_enabled", True):
            groups.extend(smoke.groups_for(entry))
    if not groups or any(not cases for _, cases in groups):
        raise ValueError(f"Empty ATK selection for {platform}")
    return groups


def write_summary(folder, report):
    rows = report["groups"]
    passed = sum(row["cases"] for row in rows if row["passed"])
    report["passed_cases"] = passed
    report["passed"] = len(rows) == report["expected_groups"] and passed == report["expected_cases"]
    (folder / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    lines = [f"## Release 全量 ATK · {report['platform'].upper()} · {report['version']}", "",
             f"完整通过的组覆盖 {passed}/{report['expected_cases']} 条，"
             f"已检查 {len(rows)}/{report['expected_groups']} 组。", "",
             f"Wheel SHA256 `{report['sha256']}`", "",
             "| 算子 | 组 | 计划用例 | 结果 |", "| --- | --- | ---: | --- |"]
    for row in rows:
        status = "通过" if row["passed"] else "失败或不完整"
        lines.append(f"| {row['op']} | {row['group']} | {row['cases']} | {status} |")
    (folder / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def execute(smoke, platform, device, folder):
    package = json.loads((folder / "package.json").read_bytes())
    if (package["channel"] != "release" or package["platform"] != platform
            or not package.get("imported_path") or not package.get("opp_path")):
        raise ValueError("Missing release wheel installation evidence")
    groups = full_plan(smoke, platform)
    report = dict(platform=platform, version=package["version"], sha256=package["sha256"],
                  run_id=os.environ["CI_ACCURACY_RUN_ID"], attempt=os.environ["CI_ACCURACY_RUN_ATTEMPT"],
                  head_sha=os.environ["CI_ACCURACY_HEAD_SHA"], expected_groups=len(groups),
                  expected_cases=sum(len(cases) for _, cases in groups), groups=[])
    write_summary(folder, report)
    for suite, cases in groups:
        op = suite["op"]
        output = folder / op
        output.mkdir(exist_ok=True)
        row = dict(op=op, group=suite["group"], cases=len(cases), passed=False)
        try:
            # run_suite checks every DUT and both CPU traces, accuracy and saved outputs.
            seeded = [smoke.seeded_case(op, case) for case in cases]
            evidence = smoke.run_suite(suite, seeded, output, device)
            if len(evidence) != len(cases):
                raise ValueError(f"Incomplete ATK evidence for {op}/{suite['group']}")
            row["passed"] = True
        except Exception as exc:
            row["error"] = str(exc)
            traceback.print_exc()
        report["groups"].append(row)
        write_summary(folder, report)
    return report["passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=("a2", "a5"), required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests/atk/smoke"))
    import run as smoke

    if not execute(smoke, args.platform, args.device, args.report_dir):
        raise SystemExit("Release ATK failed. See release-atk/summary.md")


if __name__ == "__main__":
    main()
