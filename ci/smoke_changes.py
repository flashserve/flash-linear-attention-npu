"""Shared Git change, device dependency and CPU reference source discovery for CI smoke tests."""
import ast
from functools import lru_cache
import os
from pathlib import Path
import re
import subprocess


TORCH_TEST_DIR = "torch_custom/fla_npu/test/"
# Legacy entry names that differ from their registered operator.
TORCH_TEST_ALIASES = {
    "fwd_h": "chunk_gated_delta_rule_fwd_h", "fwd_o": "chunk_fwd_o", "fwd_o_generalization": "chunk_fwd_o",
    "bwd_dhu": "chunk_gated_delta_rule_bwd_dhu", "bwd_dhu_gva": "chunk_gated_delta_rule_bwd_dhu",
    "chunk_kda": "chunk_kda_fwd", "chunk_kda_staging": "chunk_kda_fwd",
    "chunk_kda_bwd_intra_wrapper": "chunk_kda_bwd_intra",
    "solve_tri_tnd": "solve_tri", "solve_tri_triton_bsnd": "solve_tri",
}
TEST_PLATFORMS = {"ascend910b": "a2", "arch22": "a2", "a2": "a2", "ascend950": "a5",
                  "arch35": "a5", "a5": "a5", "ascend910_93": "a3", "a3": "a3"}
TORCH_TEST_DRIVERS = {"run_gdn_fwd_h.sh": "fwd_h", "run_gdn_fwd_o.sh": "fwd_o",
                      "run_bwd_dhu_gva_cases.sh": "bwd_dhu_gva"}


@lru_cache(maxsize=1)
def operator_names():
    sources = Path(__file__).resolve().parents[1] / "fla/ops/ascendc"
    return {p.parent.name for p in sources.rglob("op_host") if p.is_dir()}


def torch_test_target(path):
    """Return (operator, required platform or None) for a standalone operator test."""
    if not path.startswith(TORCH_TEST_DIR):
        return None
    filename = path[len(TORCH_TEST_DIR):]
    if filename in TORCH_TEST_DRIVERS:
        return TORCH_TEST_ALIASES[TORCH_TEST_DRIVERS[filename]], None
    match = re.fullmatch(r"test_(npu_)?([a-z0-9_]+)\.py", filename)
    if not match:
        return None
    name = match[2]
    platform = None
    for token, target in TEST_PLATFORMS.items():
        marker = re.search(rf"(?:^|_){token}(?=_|$)", name)
        if marker:
            platform = target
            name = (name[:marker.start()] + name[marker.end():]).strip("_")
            break
    if match[1] or name in TORCH_TEST_ALIASES or name in operator_names():
        return TORCH_TEST_ALIASES.get(name, name), platform
    return None


def repo_git(repo, *args):
    # The CI image may run as root against the runner user's mounted checkout.
    return subprocess.check_output(["git", "-c", f"safe.directory={repo.resolve().as_posix()}", *args], cwd=repo)


def changed_paths(repo, base, head):
    data = repo_git(repo, "diff", "--name-only", "--no-renames", "-z", base, head)
    paths = {os.fsdecode(p) for p in data.split(b"\0") if p and not p.lower().endswith(b".md")}
    root_build = "CMakeLists.txt"
    if root_build in paths and all(repo_git(repo, "ls-tree", rev, "--", root_build) for rev in (base, head)):
        if cmake_contents(repo_git(repo, "show", f"{base}:{root_build}")) == cmake_contents(
            repo_git(repo, "show", f"{head}:{root_build}")
        ):
            paths.remove(root_build)
    return paths


def cmake_contents(data):
    # Drop ordinary comments. Quoted and bracket arguments can contain literal
    # newlines and '#' characters (e.g. when CMake generates a source file).
    tokens = (
        rb'\\.|"(?:\\.|[^"\\])*"'          # escaped characters and quoted arguments
        rb'|#?\[(=*)\[.*?\]\1\]'           # preserve bracket literals and block comments
        rb'|(?P<comment>^[ \t]*#(?!\[=*\[)[^\n]*(?:\n|$)|#[^\n]*)'
    )
    return re.sub(tokens, lambda m: b"" if m["comment"] is not None else m[0], data, flags=re.M | re.S)


def device_source_roots(repo, root):
    # Fused operators also compile kernels from other operator directories. Follow
    # the same repository-relative roots used by their op_host CMake configuration.
    pending = {root}
    seen = set()
    while pending:
        source = pending.pop()
        seen.add(source)
        cmake = repo / source / "op_host/CMakeLists.txt"
        if cmake.is_file():
            code = "\n".join(line.partition("#")[0] for line in cmake.read_text(encoding="utf8").splitlines())
            paths = re.findall(r"fla/ops/ascendc/[A-Za-z0-9_/]+", code)
            pending.update(p for p in paths if p not in seen and (repo / p / "op_host").is_dir())
    return seen


def literal_imports(module):
    """Recognize literal dynamic imports, including aliases and relative module names."""
    loaders = {"__import__"}
    for node in ast.walk(module):
        if isinstance(node, ast.ImportFrom) and node.module == "importlib":
            loaders.update(a.asname or a.name for a in node.names if a.name == "import_module")
    for node in ast.walk(module):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not ((isinstance(func, ast.Attribute) and func.attr == "import_module")
                or (isinstance(func, ast.Name) and func.id in loaders)):
            continue
        name = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "name"), None)
        if isinstance(name, ast.Constant) and isinstance(name.value, str):
            yield from name.value.split(".")


def python_dependencies(candidates, pending):
    sources = set()
    while pending:
        sources.update(pending)
        used = set()
        for path in pending:
            module = ast.parse(path.read_bytes())
            used.update(literal_imports(module))
            for node in ast.walk(module):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    for name in [getattr(node, "module", "") or "", *(a.name for a in node.names)]:
                        used.update(name.split("."))
                elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.endswith(".py"):
                    used.add(Path(node.value).stem)
        pending = {p for p in candidates if p.stem in used} - sources
    return sources
