"""Discover and run the passing FLA ATK smoke suites. Requires Python 3.10+."""

import argparse
import ast
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2] / "ci"))
from smoke_changes import changed_paths, cmake_contents, device_source_roots, python_dependencies, repo_git
from smoke_digest import digest, source_digest

REFERENCE_SHA = "72d372032214b8866cd6073431b0d478e7744ba5"
STANDARD = "cv_fused_double_benchmark"
PLATFORM_ARCH = {"A2": "arch22", "A5": "arch35"}
ARCH_PLATFORM = {arch: platform for platform, arch in PLATFORM_ARCH.items()}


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
        for field, pattern in (("stable_adapters", r"[a-z][a-z0-9_]*"), ("kernel_arch_dirs", r"arch[0-9]+")):
            values = entry.get(field, [])
            if not isinstance(values, list) or any(not isinstance(v, str) or not re.fullmatch(pattern, v) for v in values):
                raise ValueError(f"Invalid {field} in {path}")
        exclusions = entry.get("excluded_case_ids", {})
        if (not isinstance(exclusions, dict) or exclusions.keys() - entry["platforms"].keys()
                or (exclusions and "shared_accuracy_count" not in entry)):
            raise ValueError(f"Invalid platform exclusions in {path}")
        roots[op] = entry["source_root"]
        seen = set()
        for name, enabled in entry["platforms"].items():
            platform = ARCH_PLATFORM.get(name, name)
            if platform not in PLATFORM_ARCH or platform in seen or not isinstance(enabled, bool):
                raise ValueError(f"Invalid platform configuration in {path}")
            seen.add(platform)
            suite = {"op": op, "platform": platform}
            if "shared_accuracy_count" in entry:
                suite["shared_accuracy_count"] = entry["shared_accuracy_count"]
            if name in exclusions:
                suite["excluded_case_ids"] = exclusions[name]
            if entry.get("verify_saved_outputs"):
                suite["verify_saved_outputs"] = True
            if not enabled:
                suite["ci_enabled"] = False
            suites.append(suite)
    return roots, suites


def manifest_path(entry):
    op = entry["op"]
    if "shared_accuracy_count" in read(ROOT / "cases" / op / "suite.json"):
        return f"tests/atk/smoke/cases/{op}/atk_{op}.json"
    return case_path(entry).relative_to(ROOT.parents[2]).as_posix()


def reference_dirs(op):
    cases = ROOT / "cases"
    names = read(cases / op / "suite.json").get("cache_reference_dirs")
    if names is None:
        return {p.name for p in cases.iterdir() if p.is_dir()}
    if not isinstance(names, list) or any(not isinstance(n, str) or not n.isidentifier() for n in names):
        raise ValueError(f"Invalid cache_reference_dirs for {op}")
    return {op, "common", *names}


def stable_consumers(roots):
    consumers = {}
    unknown = set()
    for op in roots:
        adapters = read(ROOT / "cases" / op / "suite.json").get("stable_adapters")
        if adapters is None:
            unknown.add(op)
            continue
        for adapter in adapters:
            path = f"torch_custom/fla_npu/csrc/src/stable_{adapter}.cpp"
            consumers.setdefault(path, set()).add(op)
    return {path: ops | unknown for path, ops in consumers.items()}


def selection_kind(op, platform, roots, paths, adapters=None):
    manifest = manifest_path(dict(op=op, platform=platform))
    prefix = "tests/atk/smoke/cases/"
    local = reference_dirs(op)
    device_roots = tuple(root + "/" for root in device_source_roots(ROOT.parents[2], roots[op]))
    # A dependent operator may compile sources under different architecture
    # switches. Narrow only the suite's own verified platform directories.
    entry = read(ROOT / "cases" / op / "suite.json")
    other_arch_dirs = tuple(
        f"{roots[op]}/op_kernel/{arch}/" for arch in entry.get("kernel_arch_dirs", [])
        if arch != PLATFORM_ARCH[platform]
    )
    for path in paths:
        if path.startswith(prefix):
            owner, _, tail = path[len(prefix):].partition("/")
            if owner == "common" and tail.endswith(".py"):
                if not (ROOT / "cases" / owner / tail).exists() or ROOT / "cases" / owner / tail in cpu_source_files(op):
                    return "all"
                continue
            if (owner == op and tail == "suite.json") or (owner in local and tail.endswith(".py")):
                return "all"
        elif path == "tests/atk/smoke/saved_outputs.py":
            if entry.get("verify_saved_outputs"):
                return "all"
        elif path.startswith("torch_custom/fla_npu/csrc/src/stable_") and path.endswith(".cpp"):
            if adapters is None:
                adapters = stable_consumers(roots)
            if path not in adapters or op in adapters[path]:
                return "all"
        elif path.startswith(("tests/atk/smoke/", "common/", "torch_custom/", "cmake/")) or path in {
                "CMakeLists.txt", "ci/smoke_changes.py", "ci/smoke_digest.py", "ci/cpu_reference_cache.py", "ci/run_checks.sh", "ci/run_ci_container.sh"}:
            return "all"
        elif path.startswith(other_arch_dirs):
            continue
        elif path.startswith(device_roots) or (
                path.startswith("fla/") and not path.startswith("fla/ops/ascendc/")):
            return "all"
    return "manifest" if manifest in paths else None


def affected_pairs(pairs, roots, base, head, repo):
    paths = changed_paths(repo, base, head)
    adapters = stable_consumers(roots)
    return {(op, platform) for op, platform in pairs if selection_kind(op, platform, roots, paths, adapters)}


def prior_rows(entry, base):
    path = manifest_path(entry)
    repo = ROOT.parents[2]
    if not repo_git(repo, "ls-tree", "-z", base, "--", path):
        return {}
    groups = json.loads(repo_git(repo, "show", f"{base}:{path}"))
    if "shared_accuracy_count" in entry:
        group = next(groups_for(entry))[0]
        return {(group["group"], c["id"], c["name"]): selection_signature(group, c) for c in groups}
    return {(group["group"], c["id"], c["name"]): selection_signature(group, c)
            for group in groups for c in group["cases"]}


def selection_signature(group, case):
    settings = {k: v for k, v in group.items() if k not in {"count", "cases", "op", "platform", "ci_enabled", "shared_accuracy_count"}}
    return digest([settings, case])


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
    if "shared_accuracy_count" in entry:
        op = entry["op"]
        directory = ROOT / "cases" / op
        reference = f"executor_{op}.py"
        if not (directory / reference).is_file():
            raise ValueError(f"Missing ATK executor: {directory / reference}")
        cases = read(directory / f"atk_{op}.json")
        suite = dict(entry, group=f"{op}-{entry['platform']}-upstream",
                     count=entry["shared_accuracy_count"], reference=reference, output="native",
                     require_fp64_golden=True)
        validate_cases(suite, cases)
        excluded = suite.pop("excluded_case_ids", [])
        if not isinstance(excluded, list) or any(type(i) is not int for i in excluded):
            raise ValueError(f"Expected integer case IDs to exclude in {suite['group']}")
        if excluded:
            ids = set(excluded)
            if len(ids) != len(excluded) or not ids <= {c["id"] for c in cases}:
                raise ValueError(f"Duplicate or unknown excluded case IDs in {suite['group']}")
            cases = [c for c in cases if c["id"] not in ids]
            if not cases:
                raise ValueError(f"No enabled cases in {suite['group']}")
            suite["count"] = len(cases)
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


class AccuracyFailure(ValueError):
    """A complete ATK report with numerical failures, keyed by case ID and name."""

    def __init__(self, failures, report):
        self.failures = tuple(failures)
        super().__init__(f"0 missing, {len(failures)} failed: {failures[:20]} ({report})")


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
    if (
        not isinstance(row.get("cpu_cpu_golden_精度通过"), bool)
        or row.get("运行结果", "SUCCESS") != "SUCCESS"
        or len(outputs) != len(expected_files)
        or {e.get("filename") for e in outputs} != expected_files
        or any(
            not isinstance(e.get("result"), bool)
            or not (
                e.get("new_benchmark_indicate")
                or any(
                    "Benchmark_" in str(value) or "相对误差比例" in str(value)
                    for value in e.values()
                )
            )
            for e in outputs
        )
    ):
        raise ValueError("Invalid or incomplete ATK output metrics")
    return row["cpu_cpu_golden_精度通过"] and all(e["result"] for e in outputs)


def check_report(folder, cases, *, verify_saved_outputs=False):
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
        if not metrics_passed(row, shapes):
            failures.append(key)
        # ATK's unused performance columns contain NaN in accuracy-only runs.
        accuracy = {field: row[field] for field in ("用例json信息", "cpu_cpu_golden_精度通过", "精度详情")}
        evidence[key] = {"row": accuracy, "shapes": shapes}
    if seen != expected:
        raise ValueError(
            f"{len(expected - seen)} missing, {len(failures)} failed: {failures[:20]} ({report})"
        )
    records = [evidence[c["id"], c["name"]] for c in cases]
    if verify_saved_outputs:
        # Validate every first-pass output before allowing a subset to be retried.
        from saved_outputs import failed_output_ids

        output_root, = folder.glob("atk_output/*/output")
        failed_ids = failed_output_ids(output_root, cases, records)
        failures = sorted(set(failures) | {key for key in expected if key[0] in failed_ids})
    if failures:
        raise AccuracyFailure(failures, report)
    return records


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
    env.update(reference_env(suite, cases, folder))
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
    if suite.get("verify_saved_outputs"):
        command.extend(["--save_data", "output", "--syc_dataset"])
    print(f"Running {suite['group']} ({len(cases)} cases): {folder}", flush=True)
    with (folder / "atk.log").open("w", encoding="utf8") as log:
        run = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)

    events = folder / "events.cpu-cache"
    if events.is_file():
        rows = [json.loads(line) for line in events.read_text().splitlines()]
        hits = sum(hit for _, _, _, hit in rows)
        dut = folder / "events.dut"
        counts = dict(cpu_hits=hits, cpu_computed=len(rows) - hits,
                      npu_executed=len(dut.read_text().splitlines()) if dut.is_file() else 0)
        report_dir = folder / "cache/report"
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "cpu-cache.json").write_text(json.dumps(counts), encoding="utf8")
        print(f"[CI][ATK] {suite['group']}: {counts}", flush=True)
    run.check_returncode()
    return check_report(folder, cases, verify_saved_outputs=suite.get("verify_saved_outputs", False))


def cpu_source_files(op, reference=None):
    cases = ROOT / "cases"
    candidates = {p for name in reference_dirs(op) for p in (cases / name).rglob("*.py")}
    if reference is None:
        pending = {p for p in candidates if not p.is_relative_to(cases / "common")}
    else:
        pending = {cases / op / reference}
    # Follow bundled imports and scripts loaded by filename (e.g. via importlib).
    # Keep all matches for ambiguous basenames in declared sibling directories.
    return python_dependencies(candidates, pending)


def cpu_sources(op, reference=None):
    return source_digest(ROOT, cpu_source_files(op, reference) | {ROOT / "cpu_dispatch.py"})


def reference_env(suite, cases, folder):
    if not (os.getenv("CI_CPU_REFERENCE_DIR") or os.getenv("CI_CPU_REFERENCE_BASE")):
        return {}
    settings = {k: v for k, v in suite.items() if k not in {"count", "group", "ci_enabled", "shared_accuracy_count", "verify_saved_outputs"}}
    source = cpu_sources(suite["op"], suite["reference"])
    keys = []
    for case in cases:
        config = {k: v for k, v in case.items() if k not in {"standard", "uuid"}}
        keys.append([case["id"], case["name"], digest([source, settings, config])])
    path = folder / "cpu-keys.json"
    path.write_text(json.dumps(keys), encoding="utf8")
    return {"FLA_ATK_CPU_KEYS": str(path)}


def run_operator(selected, output, device):
    failed = []
    for suite, cases in selected:
        try:
            run_suite(suite, [seeded_case(suite["op"], c) for c in cases], output, device)
        except Exception:
            # Each group has its own ATK invocation and report directory.
            failed.append(suite["group"])
            print(f"[CI][ATK] Failed {suite['op']}/{suite['group']} (logs: {output / suite['group']})",
                  file=sys.stderr, flush=True)
            traceback.print_exc()
    if failed:
        raise SystemExit(f"[CI][ATK] {suite['op']} failed groups: {', '.join(failed)}")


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
    run.add_argument("--case-id", type=int, action="append", help="Select ATK case IDs within the groups")
    run.add_argument("--group", help="Run a single suite for local reproduction")
    args = parser.parse_args()
    roots, suites = load_catalog()
    bundled = [s for s in suites if "shared_accuracy_count" not in s]
    indexed = {case_path(s) for s in bundled}
    if len(indexed) != len(bundled) or indexed != set(
        (ROOT / "cases").glob("*/*/*.json")
    ):
        raise ValueError("Expected one cases.json per operator and platform registered by suite.json")
    if args.action in ("matrix", "affected"):
        pairs = {(s["op"], s["platform"]) for s in suites if s.get("ci_enabled", True)}
        if args.git_range:
            pairs = affected_pairs(pairs, roots, *args.git_range, ROOT.parents[2])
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
        base = os.getenv("CI_ATK_BASE_SHA")
        entry = next(s for s in suites if s["op"] == args.op and PLATFORM_ARCH[s["platform"]] == args.platform)
        if base:
            kind = selection_kind(args.op, entry["platform"], roots, changed_paths(ROOT.parents[2], base, "HEAD"))
            if not kind:
                selected = []
            elif kind == "manifest":
                old = prior_rows(entry, base)
                selected = [(g, [c for c in rows if old.get((g["group"], c["id"], c["name"]))
                                 != selection_signature(g, c)]) for g, rows in selected]
        if args.case_id:
            ids = set(args.case_id)
            if ids - {c["id"] for _, rows in selected for c in rows}:
                parser.error("Requested case ID is absent from the selection")
            selected = [(g, [c for c in rows if c["id"] in ids]) for g, rows in selected]
        selected = [(g, rows) for g, rows in selected if rows]
        print(f"[CI][ATK] {sum(len(rows) for _, rows in selected)} selected", flush=True)
        run_operator(selected, output, args.device)


if __name__ == "__main__":
    main()
