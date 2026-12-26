"""Run both model suites on the current CI runtime and save each verdict as it finishes."""
import argparse
from datetime import date
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

from daily_plan import daily_plan
from verdict import passed


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cpu_reference_cache import ReferenceCacheMiss


def read(name):
    return json.loads((HERE / name).read_bytes())


def plan(day):
    if not any((HERE / name).exists() for name in ("kda_cases.json", "gdn_cases.json")):
        return []
    return resolve_cases(day, read("kda_cases.json"), read("gdn_cases.json"))


def resolve_cases(day, kda_catalog, gdn):
    kda = daily_plan(kda_catalog, day)
    cases = [dict(c, suite="gdn", id=c["name"], dimension=gdn["dimension"], chunk_size=gdn["chunk_size"],
                  tensor_seed=gdn["seed"]) for c in gdn["cases"]]
    cases.extend(dict(c, suite="kda", cu_seqlens=kda["cu_seqlens"].get(c.get("group"))) for c in kda["cases"])
    if any(not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", c["id"]) for c in cases):
        raise ValueError("Model IDs must be safe report filenames")
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Duplicate model case IDs")
    return cases


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def execute(case, args, result):
    import torch
    import torch_npu  # Register the NPU backend.

    torch.set_num_threads(2)
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    name = torch.npu.get_device_name(device)
    if ("910B" if args.platform == "a2" else "950") not in name:
        raise RuntimeError(f"Expected {args.platform}, found {name}")
    result["hardware"] = name
    with torch.no_grad():
        if case["suite"] == "kda":
            import kda
            result["passed"] = kda.run_case(case, case["cu_seqlens"], device, result)
        else:
            import gdn
            torch.manual_seed(case["tensor_seed"])
            if case["entry"] == "prefill":
                result["passed"] = gdn.run_prefill(case, case["dimension"], case["chunk_size"], device,
                                                   args.platform, result)
            else:
                result["passed"] = gdn.run_decode(case, case["dimension"], device, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True, type=date.fromisoformat)
    parser.add_argument("--platform", required=True, choices=("a2", "a5"))
    parser.add_argument("--device", default=0, type=int)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--case", help="Run one model case by its catalog ID")
    parser.add_argument("--selected", nargs="+", help="Run exactly these catalog IDs in separate processes")
    parser.add_argument("--case-timeout", type=int, default=int(os.getenv("CI_MODEL_CASE_TIMEOUT", "3600")))
    args = parser.parse_args()
    if args.case_timeout <= 0:
        parser.error("--case-timeout must be positive")
    args.report_dir.mkdir(parents=True, exist_ok=True)
    cases = plan(args.date)
    if args.case:
        case = next((c for c in cases if c["id"] == args.case), None)
        if case is None:
            parser.error(f"Unknown case {args.case}")
        start = time.monotonic()
        result = dict(case, passed=False)
        try:
            execute(case, args, result)
        except ReferenceCacheMiss as exc:
            result.update(passed=False, status="cache_miss", error=str(exc))
        except Exception:
            result.update(passed=False, status="error", error=traceback.format_exc())
        result.setdefault("status", "passed" if result["passed"] else "accuracy_failed")
        result["seconds"] = round(time.monotonic() - start, 2)
        save(args.report_dir / (args.case + ".json"), result)
        print(args.case, result["passed"], result.get("error", ""), flush=True)
        return 0 if result["passed"] else 1

    if args.selected:
        selected = set(args.selected)
        missing = selected - {c["id"] for c in cases}
        if missing:
            parser.error(f"Unknown model cases: {sorted(missing)}")
        cases = [case for case in cases if case["id"] in selected]
    report = dict(platform=args.platform, date=args.date.isoformat(), head_sha=os.getenv("CI_ACCURACY_HEAD_SHA"),
                  run_id=os.getenv("CI_ACCURACY_RUN_ID"), attempt=os.getenv("CI_ACCURACY_RUN_ATTEMPT"), cases={})
    report.update(expected=len(cases), expected_cpu_references=sum(4 if c["suite"] == "kda" else 1 for c in cases),
                  cache_mode=os.getenv("CI_MODEL_CACHE_MODE", "auto"), cpu_cache_missing=0,
                  package_version=os.getenv("CI_MODEL_PACKAGE_VERSION"), cpu_references={})
    path = args.report_dir / "summary.json"
    if not cases:
        report.update(cpu_cache_hits=0, cpu_computed=0, executed=0)
        save(path, report)
        print("[CI][MODELS] No model cases registered", flush=True)
        return 1
    save(path, report)
    report.update(cpu_cache_hits=0, cpu_computed=0, executed=0)
    for case in cases:
        ident = case["id"]
        detail = args.report_dir / (ident + ".json")
        print(f"[CI][MODELS] RUN {ident}", flush=True)
        detail.unlink(missing_ok=True)
        # Isolate large cases so CPU and NPU allocations are released even after an error.
        try:
            child = subprocess.run([sys.executable, __file__, *sys.argv[1:], "--case", ident],
                                   check=False, timeout=args.case_timeout)
            returncode = child.returncode
        except subprocess.TimeoutExpired:
            returncode = 124
            save(detail, dict(case, passed=False, status="timeout", error=f"Case exceeded {args.case_timeout}s"))
        if not detail.is_file():
            save(detail, dict(case, passed=False, error=f"Case process exited {returncode} without a report"))
        row = json.loads(detail.read_bytes())
        ok = returncode == 0 and passed(case, row, args.platform)
        references = row.get("cpu_references", {})
        report["cpu_references"][ident] = references
        report["cpu_cache_missing"] += sum(r.get("status") == "missing" for r in references.values())
        cache = row.get("cpu_cache", {})
        report["cpu_cache_hits"] += sum(cache.values())
        report["cpu_computed"] += len(cache) - sum(cache.values())
        report["executed"] += 1
        report["cases"][ident] = ok
        save(path, report)
    print(f"[CI][MODELS] {sum(report['cases'].values())}/{len(cases)} passed, "
          f"{report['cpu_cache_hits']} CPU hits, {report['cpu_computed']} computed", flush=True)
    report["passed"] = len(report["cases"]) == len(cases) and all(report["cases"].values())
    report["cpu_reference_records"] = sum(len(rows) for rows in report["cpu_references"].values())
    save(path, report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
