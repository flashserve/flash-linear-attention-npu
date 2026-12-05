"""Discover and run the passing FLA ATK smoke suites. Requires Python 3.10+."""

import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2] / "ci"))
from smoke_cache import ResultCache, digest, source_digest

REFERENCE_SHA = "72d372032214b8866cd6073431b0d478e7744ba5"
STANDARD = "cv_fused_double_benchmark"
PLATFORM_ARCH = {"A2": "arch22", "A5": "arch35"}


def read(path):
    return json.loads(path.read_bytes())


def load_catalog():
    roots = {}
    suites = []
    for path in sorted((ROOT / "cases").glob("*/suite.json")):
        op = path.parent.name
        entry = read(path)
        if not entry["platforms"]:
            raise ValueError(f"No platforms registered in {path}")
        roots[op] = entry["source_root"]
        for platform, enabled in entry["platforms"].items():
            if platform not in PLATFORM_ARCH or not isinstance(enabled, bool):
                raise ValueError(f"Invalid platform configuration in {path}")
            suite = {"op": op, "platform": platform}
            if "native_accuracy_count" in entry:
                suite["native_accuracy_count"] = entry["native_accuracy_count"]
            if not enabled:
                suite["ci_enabled"] = False
            suites.append(suite)
    return roots, suites


def affected_pairs(pairs, roots, base, head, repo, native_ops=()):
    # Disabling rename detection returns both the deleted and the added path.
    # NUL delimiters preserve file names containing tabs, spaces and newlines.
    data = subprocess.check_output(
        ["git", "diff", "--name-only", "--no-renames", "-z", base, head, "--", "fla/ops/ascendc/", "tests/atk/smoke/",
         "tests/atk/common/", *(f"tests/atk/{op}/" for op in native_ops)],
        cwd=repo,
    )
    paths = {os.fsdecode(raw) for raw in data.split(b"\0") if raw and not raw.lower().endswith(b".md")}
    # Bundled references can import other operators' references. Exercise their
    # consumers too when changing the Python harness, reference code or catalog.
    if any(path.endswith(".py") and path.startswith("tests/atk/smoke/") for path in paths):
        return pairs
    changed_ops = {
        op for op, root in roots.items()
        if any(path == root or path.startswith(root + "/") for path in paths)
    }
    changed_ops.update(op for op in native_ops
                       if any(path.startswith((f"tests/atk/{op}/", "tests/atk/common/")) for path in paths))
    return {(op, platform) for op, platform in pairs
            if op in changed_ops or f"tests/atk/smoke/cases/{op}/suite.json" in paths
            or any(f"tests/atk/smoke/cases/{op}/{directory}/cases.json" in paths
                   for directory in (PLATFORM_ARCH[platform], platform))}


def case_path(suite):
    folder = ROOT / "cases" / suite["op"]
    platform = suite["platform"]
    path = folder / PLATFORM_ARCH[platform] / "cases.json"
    # Other pending case batches may still use the original platform directory.
    legacy = folder / platform / "cases.json"
    return legacy if not path.exists() and legacy.is_file() else path


def validate_cases(suite, cases):
    identities = {(case["id"], case["name"]) for case in cases}
    if not cases or len(identities) != len(cases) or len(cases) != suite["count"]:
        raise ValueError(
            f"Invalid case count or duplicate identity in {suite['group']}"
        )
    for case in cases:
        acc = case["standard"]["acc"]
        accepted_apis = {"fla_smoke", Path(suite["reference"]).stem}
        if (list(acc) if isinstance(acc, dict) else [acc]) != [STANDARD] or case["api_type"] not in accepted_apis:
            raise ValueError(
                f"Unexpected executor or standard in {suite['group']}/{case['id']}"
            )


def groups_for(entry):
    if "native_accuracy_count" in entry:
        op = entry["op"]
        directory = ROOT.parent / op
        reference = f"executor_{op}.py"
        for name in (reference, "scripts/run_accuracy.sh", "scripts/compare_saved_outputs.py"):
            if not (directory / name).is_file():
                raise ValueError(f"Missing native ATK entry point: {directory / name}")
        cases = read(directory / f"atk_{op}.json")
        suite = dict(entry, group=f"{op}-{entry['platform']}-upstream",
                     count=entry["native_accuracy_count"], reference=reference)
        validate_cases(suite, cases)
        yield suite, cases
        return
    path = case_path(entry)
    groups = read(path)
    if not isinstance(groups, list) or not groups:
        raise ValueError(f"Expected a nonempty list of ATK groups in {path}")
    seen = set()
    for group in groups:
        cases = group.pop("cases")
        name = group["group"]
        if not name or Path(name).name != name or name == ".." or name in seen:
            raise ValueError(f"Invalid or duplicate ATK group {name!r} in {path}")
        seen.add(name)
        reference = group["reference"]
        if (
            Path(reference).name != reference
            or not reference.startswith("executor_")
            or not reference.endswith(".py")
            or not (path.parent.parent / reference).is_file()
        ):
            raise ValueError(f"Invalid or missing reference {reference!r} for {name}")
        suite = {**group, **entry}
        validate_cases(suite, cases)
        yield suite, cases


def verify_upstream_checkout(path):
    path = path.resolve()
    commit = subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != REFERENCE_SHA:
        raise ValueError(f"work_tool HEAD must be {REFERENCE_SHA}; received {commit}")
    subprocess.run(
        ["git", "-C", str(path), "diff", "--quiet", "HEAD", "--", "FLA_ATK"], check=True
    )
    if not (path / "FLA_ATK/common").is_dir():
        raise ValueError("work_tool checkout must include FLA_ATK")


def metrics_passed(row, shapes):
    details = row["精度详情"]
    if isinstance(details, str):
        try:
            details = json.loads(details)
        except ValueError:
            details = ast.literal_eval(details)
    outputs = [
        entry
        for group in details.values()
        if isinstance(group, list)
        for entry in group
        if isinstance(entry, dict)
    ]
    expected_files = {f"output_{i}.pt" for i in range(len(shapes))}
    return not (
        row.get("cpu_cpu_golden_精度通过") is not True
        or len(outputs) != len(expected_files)
        or {e.get("filename") for e in outputs} != expected_files
        or any(
            e.get("result") is not True
            or not (
                e.get("new_benchmark_indicate")
                or any(
                    "Benchmark_" in str(value) or "相对误差比例" in str(value)
                    for value in e.values()
                )
            )
            for e in outputs
        )
    )


def check_report(folder, cases):
    reports = list(folder.glob("atk_output/*/report/*.json")) or list(
        folder.glob("atk_output/*/report/*.xlsx")
    )
    if len(reports) != 1:
        raise ValueError(f"Expected one ATK report in {folder}, found {len(reports)}")
    report = reports[0]
    if report.suffix == ".xlsx":
        import openpyxl

        book = openpyxl.load_workbook(report, read_only=True, data_only=True)
        try:
            it = iter(book.active.values)
            header = next(it)
            rows = [dict(zip(header, row)) for row in it]
        finally:
            book.close()
    else:
        rows = read(report)
        if isinstance(rows, dict):
            rows = rows.get("statistic")
        if not isinstance(rows, list):
            raise ValueError(f"Expected ATK accuracy rows in {report}")
    expected = {(c["id"], c["name"]) for c in cases}
    roles = {}
    for role in ("dut", "low", "high"):
        seen = {}
        for line in (folder / f"events.{role}").read_text(encoding="utf8").splitlines():
            ident, name, tensors = json.loads(line)
            if (ident, name) in seen or not tensors:
                raise ValueError(
                    f"Missing outputs or duplicate {role} record for {ident}/{name}"
                )
            seen[ident, name] = [shape for shape, dtype in tensors]
        if set(seen) != expected:
            raise ValueError(f"{role} did not execute the complete suite in {folder}")
        roles[role] = seen
    if roles["dut"] != roles["low"] or roles["dut"] != roles["high"]:
        raise ValueError(f"DUT and CPU reference shapes differ in {folder}")
    evidence = {}
    seen = set()
    failures = []
    for row in rows:
        config = row["用例json信息"]
        if isinstance(config, str):
            config = json.loads(config)
        acc = config["standard"]["acc"]
        if (list(acc) if isinstance(acc, dict) else [acc]) != [STANDARD]:
            raise ValueError(f"Unexpected accuracy standard in {report}")
        key = config["id"], config["name"]
        if key not in expected or key in seen:
            raise ValueError(f"Unexpected report entry {key} in {report}")
        seen.add(key)
        shapes = roles["dut"][key]
        if metrics_passed(row, shapes):
            # ATK's unused performance columns contain NaN in accuracy-only runs.
            accuracy = {field: row[field] for field in ("用例json信息", "cpu_cpu_golden_精度通过", "精度详情")}
            evidence[key] = {"row": accuracy, "shapes": shapes}
        else:
            failures.append(key)
    if seen != expected or failures:
        raise ValueError(
            f"{len(expected - seen)} missing, {len(failures)} failed: {failures[:20]} ({report})"
        )
    return [evidence[c["id"], c["name"]] for c in cases]


def seeded_case(op, case):
    if case.get("default_seed") is not None:
        return case
    seed = 1 + int(digest([op, case["id"], case["name"]])[:8], 16) % (2**31 - 1)
    return {**case, "default_seed": seed}


def run_suite(suite, cases, output, device):
    folder = output / suite["group"]
    folder.mkdir(exist_ok=True)
    # ATK consumes a flat list and one execution configuration per invocation.
    config = folder / "pending.json"
    instrumented = [{**case, "api_type": "fla_smoke"} for case in cases]
    config.write_text(json.dumps(instrumented, ensure_ascii=False), encoding="utf8")
    env = os.environ.copy()
    for flag in (
        "KDA_ATK_KERNEL_SEMANTICS",
        "KDA_ATK_VISIBLE_OUTPUTS",
        "CHUNK_FWD_O_A5_OPT",
    ):
        env.pop(flag, None)
    env.update(
        FLA_ATK_SUITE=json.dumps(suite),
        FLA_ATK_TRACE=str(folder / "events"),
        GDN_ATK_BENCHMARK_ARCH=PLATFORM_ARCH[suite["platform"]],
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        KDA_ATK_REFERENCE_WORKERS="1",
    )
    if suite.get("mode") == "state":
        env.update(
            KDA_ATK_KERNEL_SEMANTICS="state",
            KDA_ATK_VISIBLE_OUTPUTS="attn_out,final_state",
        )
    if suite.get("mode") == "opt":
        env["CHUNK_FWD_O_A5_OPT"] = "1"
    command = [
        "atk",
        "node",
        "--name",
        "npu_dut",
        "--backend",
        "npu",
        "--devices",
        str(device),
        "-o",
        str(folder),
        "node",
        "--name",
        "cpu_golden",
        "--backend",
        "cpu",
        "-o",
        str(folder),
        "task",
        "-c",
        str(config),
        "-p",
        str(ROOT / "executor.py"),
        "--task",
        "accuracy",
        "-sp",
        "-mt",
        "1",
        "-to",
        "300",
        "--bm_device",
        "cpu",
        "--save_report_json",
    ]
    print(f"Running {suite['group']} ({len(cases)} cases): {folder}", flush=True)
    with (folder / "atk.log").open("w", encoding="utf8") as log:
        run = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)

    run.check_returncode()
    return check_report(folder, cases)


def operator_sources(op):
    repo = ROOT.parents[2]
    cases = ROOT / "cases"
    catalog = read(cases / op / "suite.json")
    dependencies = catalog.get("cache_reference_dirs")
    # Undeclared imports in older catalogs may reach into any sibling reference.
    if dependencies is None:
        directories = [cases]
    else:
        if not isinstance(dependencies, list) or any(
            not isinstance(name, str) or not name.isidentifier() for name in dependencies
        ):
            raise ValueError(f"Invalid cache_reference_dirs for {op}")
        directories = [cases / name for name in (op, "common", *dependencies)]
    implementation = repo / catalog["source_root"]
    paths = []
    for directory in [implementation, *directories]:
        if not directory.is_dir():
            raise ValueError(f"Missing cache input directory {directory}")
        for path in directory.rglob("*"):
            if not path.is_file() or path.suffix.lower() in {".md", ".pyc"} or "__pycache__" in path.parts:
                continue
            if path.is_relative_to(cases):
                parts = path.relative_to(cases).parts
                if len(parts) == 2 and parts[1] == "suite.json":
                    continue
                if len(parts) == 3 and parts[1] in (*PLATFORM_ARCH, *PLATFORM_ARCH.values()) and parts[2] == "cases.json":
                    continue
            paths.append(path)
    return source_digest(repo, paths)


def valid_cached_case(record, case):
    try:
        evidence = record["evidence"]
        row = evidence["row"]
        config = row["用例json信息"]
        if isinstance(config, str):
            config = json.loads(config)
        return (isinstance(record["origin"], dict)
                and (config["id"], config["name"]) == (case["id"], case["name"])
                and bool(evidence["shapes"]) and metrics_passed(row, evidence["shapes"]))
    except (AttributeError, IndexError, KeyError, TypeError, SyntaxError, ValueError):
        return False


def previous_cases(cache, scope, wanted, snapshot):
    found = {}
    # Try the exact manifest first. Older successful manifests can supply any remaining cases.
    candidates = [snapshot, *(p.name.removesuffix(".json.gz")
                              for p in cache.root.glob(f"{scope}-*.json.gz") if p.name != snapshot + ".json.gz")]
    for key in candidates:
        entry = cache.get(key)
        if entry and isinstance(entry["value"], dict):
            for case_key in (wanted.keys() - found.keys()) & entry["value"].keys():
                record = entry["value"][case_key]
                if valid_cached_case(record, wanted[case_key]):
                    found[case_key] = record
        if len(found) == len(wanted):
            return found, key == snapshot
    return found, False


def run_native_accuracy(suite, cases, output, device, *, complete):
    op = suite["op"]
    directory = ROOT.parent / op
    log_path = output / "atk.log"
    cache = ResultCache()
    cache_key = None
    if complete and cache.root:
        # The native script runs the whole manifest and checks the saved DUT tensors.
        files = [directory / suite["reference"], *directory.glob("scripts/*.py"),
                 directory / "scripts/run_accuracy.sh", *(ROOT.parent / "common").glob("*.py")]
        try:
            inputs = [suite, cases, operator_sources(op), source_digest(ROOT.parents[2], files)]
            cache_key = cache.key("atk-native-accuracy", inputs)
        except (OSError, ValueError, KeyError) as exc:
            print(f"[smoke-cache] Cannot identify sources for {op}, running fresh: {exc}", file=sys.stderr)
        hit = cache.get(cache_key) if cache_key else None
        if hit and isinstance(hit["value"], str):
            report = output / "cache" / "report"
            report.mkdir(parents=True)
            (report / "reused.json").write_text(json.dumps(hit, ensure_ascii=False), encoding="utf8")
            log_path.write_text(hit["value"], encoding="utf8")
            print(f"Reused {len(cases)} verified cases: {log_path}", flush=True)
            return

    env = dict(os.environ, ATK_OUTPUT_ROOT=str(output))
    for key in ("ACCURACY_START", "ACCURACY_END"):
        env.pop(key, None)
    with log_path.open("w", encoding="utf8") as log:
        subprocess.run(["bash", str(directory / "scripts/run_accuracy.sh"), str(device)],
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    result, = output.glob("*/atk_output/*/output")
    report, = (result.parent / "report").glob("*.json")
    expected = {case["id"]: case["name"] for case in cases}
    rows = read(report)["statistic"]
    passed = {}
    for row in rows:
        case = row["用例json信息"]
        if isinstance(case, str):
            case = json.loads(case)
        if row.get("cpu_cpu_lowp_精度通过") is True:
            passed[case["id"]] = case["name"]
    # The comparator discovers cases from DUT files. Reject incomplete runs explicitly.
    saved_ids = [int(path.parent.name) for path in (result / "npu_npu_dut").rglob("output_0.pt")]
    compare = subprocess.run([sys.executable, str(directory / "scripts/compare_saved_outputs.py"), str(result)],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with log_path.open("a", encoding="utf8") as log:
        log.write(compare.stdout)
    print(compare.stdout, end="", flush=True)
    compare.check_returncode()
    if len(expected) != len(cases) or len(rows) != len(cases) or passed != expected or sorted(saved_ids) != sorted(expected):
        raise ValueError(f"Incomplete native ATK results or failed CPU reference: {report}")
    if cache_key:
        cache.put(cache_key, compare.stdout)


def run_operator(selected, output, device, *, complete):
    op = selected[0][0]["op"]
    if "native_accuracy_count" in selected[0][0]:
        (suite, cases), = selected
        run_native_accuracy(suite, cases, output, device, complete=complete)
        return
    selected = [(suite, [seeded_case(op, case) for case in cases]) for suite, cases in selected]
    cache = ResultCache()
    scope = None
    if complete and cache.root:
        try:
            scope = cache.key("atk-operator-v2", [op, selected[0][0]["platform"], operator_sources(op)])
        except (OSError, ValueError, KeyError) as exc:
            print(f"[smoke-cache] Cannot identify sources for {op}, running fresh: {exc}", file=sys.stderr)
    if not scope:
        count = sum(len(cases) for _, cases in selected)
        print(f"[smoke-cache] ATK {op}: 0 reused, {count} to run", flush=True)
        for suite, cases in selected:
            run_suite(suite, cases, output, device)
        return
    wanted = {}
    groups = []
    for suite, cases in selected:
        settings = {k: v for k, v in suite.items() if k != "count"}
        keys = [digest([settings, case]) for case in cases]
        wanted.update(zip(keys, cases, strict=True))
        groups.append((suite, keys))
    snapshot = f"{scope}-{digest(sorted(wanted))}"
    records, exact = previous_cases(cache, scope, wanted, snapshot)
    hits = len(records)
    print(f"[smoke-cache] ATK {op}: {hits} reused, {len(wanted) - hits} to run", flush=True)
    for suite, keys in groups:
        reused = [dict(id=wanted[k]["id"], name=wanted[k]["name"], key=k, **records[k])
                  for k in keys if k in records]
        if reused:
            report = output / suite["group"] / "cache" / "report"
            report.mkdir(parents=True)
            (report / "reused.json").write_text(json.dumps(reused, ensure_ascii=False), encoding="utf8")
        pending = [k for k in keys if k not in records]
        if pending:
            evidence = run_suite(suite, [wanted[k] for k in pending], output, device)
            for key, value in zip(pending, evidence, strict=True):
                records[key] = {"origin": cache.origin(), "evidence": value}
    # Publish one immutable manifest only after every group's remaining cases passed.
    if not exact and cache.put(snapshot, records):
        print(f"[smoke-cache] ATK {op}: saved {len(records)} verified cases", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    matrix = actions.add_parser("matrix", help="Print a GitHub Actions include matrix")
    matrix.add_argument("--git-range", nargs=2, metavar=("BASE", "HEAD"))
    affected = actions.add_parser("affected", help="List changed smoke operators for one CI platform")
    affected.add_argument("--git-range", nargs=2, metavar=("BASE", "HEAD"), required=True)
    affected.add_argument("--platform", choices=PLATFORM_ARCH.values(), required=True)
    actions.add_parser("validate", help="Check every case file without an NPU")
    run = actions.add_parser("run", help="Run the suites for one platform and operator")
    run.add_argument("--op", required=True)
    run.add_argument("--platform", choices=PLATFORM_ARCH.values(), required=True)
    run.add_argument(
        "--reference",
        type=Path,
        help="Optionally verify the pinned upstream checkout; execution uses the bundled references",
    )
    run.add_argument(
        "--device", type=int, default=0, help="Logical NPU in the CI container"
    )
    run.add_argument("--output", type=Path, default=Path("atk-results"))
    run.add_argument("--group", help="Run a single suite for local reproduction")
    args = parser.parse_args()
    roots, suites = load_catalog()
    bundled = [s for s in suites if "native_accuracy_count" not in s]
    indexed = {case_path(s) for s in bundled}
    if len(indexed) != len(bundled) or indexed != set(
        (ROOT / "cases").glob("*/*/*.json")
    ):
        raise ValueError("Expected one cases.json per operator and platform registered by suite.json")
    if args.action in ("matrix", "affected"):
        pairs = {(s["op"], s["platform"]) for s in suites if s.get("ci_enabled", True)}
        if args.git_range:
            native_ops = {s["op"] for s in suites if "native_accuracy_count" in s}
            pairs = affected_pairs(pairs, roots, *args.git_range, ROOT.parents[2], native_ops)
        pairs = sorted(pairs)
        if args.action == "affected":
            for op, platform in pairs:
                if PLATFORM_ARCH[platform] == args.platform:
                    print(op)
            return
        print(
            json.dumps(
                {
                    "include": [
                        {"op": op, "platform": PLATFORM_ARCH[platform]} for op, platform in pairs
                    ]
                },
                separators=(",", ":"),
            )
        )
    elif args.action == "validate":
        counts = [len(cases) for entry in suites for _, cases in groups_for(entry)]
        print(f"{sum(counts)} cases in {len(counts)} groups across {len(suites)} platform suites")
    else:
        selected = [
            (suite, cases)
            for entry in suites
            if PLATFORM_ARCH[entry["platform"]] == args.platform and entry["op"] == args.op
            for suite, cases in groups_for(entry)
            if not args.group or args.group == suite["group"]
        ]
        if not selected:
            parser.error("No passing cases are registered for this selection")
        if args.reference is not None:
            verify_upstream_checkout(args.reference)
        args.output.mkdir(parents=True, exist_ok=True)
        output = Path(
            tempfile.mkdtemp(
                prefix=f"{args.op}-{args.platform}-", dir=args.output.resolve()
            )
        )
        run_operator(selected, output, args.device, complete=args.group is None)


if __name__ == "__main__":
    main()
