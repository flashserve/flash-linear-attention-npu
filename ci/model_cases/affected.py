"""Select model rows against the same tested merge parent as operator ATK."""
import argparse
from datetime import date
from functools import lru_cache
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from smoke_changes import TORCH_TEST_DIR, changed_paths, device_source_roots, python_dependencies, repo_git

OPERATORS = {
    "kda": ("kda/chunk_kda_fwd", "kda/chunk_kda_bwd"),
    "prefill": ("gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd",),
    "decode": ("gdn/recurrent_gdn/recurrent_gated_delta_rule",),
}
REFERENCE_FILES = {
    "kda-forward": ("chunk_kda_fwd/executor_chunk_kda_fwd_v2.py",),
    "kda-backward": ("chunk_kda_bwd/executor_chunk_kda_bwd_arch22.py",),
    "prefill": ("chunk_gated_delta_rule_fwd/gdn_reference.py",),
    "decode": (),
}


@lru_cache(maxsize=None)
def reference_files(role):
    folder = REPO / "tests/atk/smoke/cases"
    if role == "decode":
        return {HERE / "recurrent_reference.py"}
    return python_dependencies(set(folder.rglob("*.py")), {folder / f for f in REFERENCE_FILES[role]})


def affects_route(route, paths, platform):
    roots = set()
    for op in OPERATORS[route]:
        roots.update(device_source_roots(REPO, "fla/ops/ascendc/" + op))
    adapters = {Path(root).name for root in roots}
    arch = "arch22" if platform == "a2" else "arch35"
    roles = ("kda-forward", "kda-backward") if route == "kda" else (route,)
    refs = {p.relative_to(REPO).as_posix() for role in roles for p in reference_files(role)}
    for path in paths:
        if path in refs or path == ("ci/model_cases/kda.py" if route == "kda" else "ci/model_cases/gdn.py"):
            return True
        if path in ("ci/model_cases/daily_plan.py", "examples/chunk_kda.py") and route == "kda":
            return True
        if path.startswith("ci/model_cases/"):
            if Path(path).name not in {"kda_cases.json", "gdn_cases.json", "kda.py", "gdn.py",
                                       "daily_plan.py", "recurrent_reference.py", "run_branch.sh"}:
                return True
            continue
        if path.startswith(("tests/atk/smoke/cases/", TORCH_TEST_DIR)):
            continue
        # The arch22 fused prefill pipeline includes this standalone kernel header.
        if (route == "prefill" and platform == "a2" and
                path == "fla/ops/ascendc/gdn/chunk_gdn_fwd/solve_tri/op_kernel/solve_tri_fp32.h"):
            return True
        if path.startswith("torch_custom/fla_npu/csrc/src/stable_") and path.endswith(".cpp"):
            if Path(path).stem.removeprefix("stable_") in adapters:
                return True
            continue
        if path.startswith(("cmake/", "common/", "torch_custom/", "tests/atk/smoke/")) or path in {
            "CMakeLists.txt", "ci/run_checks.sh", "ci/run_ci_container.sh", "ci/smoke_changes.py",
            "ci/cpu_reference_cache.py", "ci/smoke_digest.py",
        }:
            return True
        if path.startswith("fla/") and not path.startswith("fla/ops/ascendc/"):
            return True
        if any(path.startswith(root + "/") for root in roots):
            if not (set(Path(path).parts) & ({"arch22", "arch35", "arch92"} - {arch})):
                return True
    return False


def select(base, platform):
    from run import read, resolve_cases

    paths = changed_paths(REPO, base, "HEAD")
    day = date.today()
    catalogs = {s: read(s + "_cases.json") for s in ("kda", "gdn")}
    cases = resolve_cases(day, catalogs["kda"], catalogs["gdn"])
    old = dict(catalogs)
    added = set()
    for suite in catalogs:
        path = f"ci/model_cases/{suite}_cases.json"
        if path in paths:
            if repo_git(REPO, "ls-tree", base, "--", path):
                old[suite] = json.loads(repo_git(REPO, "show", f"{base}:{path}"))
            else:
                added.add(suite)
    prior = {c["id"]: c for c in resolve_cases(day, old["kda"], old["gdn"])}
    routes = {route for route in OPERATORS if affects_route(route, paths, platform)}
    return [c["id"] for c in cases if c.get("entry", "kda") in routes or c["suite"] in added
            or prior.get(c["id"]) != c]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--platform", choices=("a2", "a5"), required=True)
    args = parser.parse_args()
    for ident in select(args.base, args.platform):
        print(ident)
