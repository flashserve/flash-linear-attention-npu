#!/usr/bin/env python3
"""Classify the files changed by a PR for the device CI pipeline.

The device job merges the PR before invoking this script.  A merge commit is
therefore the most reliable source of the PR file list: ``HEAD^1`` is the
base that was tested and ``HEAD`` contains the PR changes.  The classifier is
kept in ``ci/`` so the workflow can evolve without changing the workflow
definition itself.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Sequence

if __package__:
    from .smoke_changes import cmake_contents, device_source_roots
else:
    from smoke_changes import cmake_contents, device_source_roots


ASCENDC_PREFIX = "fla/ops/ascendc/"
TEST_PREFIXES = ("tests/", "examples/", "ci/", ".github/")


def _normalise(path: str) -> str:
    path = path.strip().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path


def paths_from_name_status(lines: Iterable[str]) -> list[str]:
    """Extract all paths from ``git diff --name-status`` output.

    Renames and copies contain both the old and new path.  Considering both
    sides keeps a rename out of the fast paths if the old path was outside
    the new path's classification.
    """

    paths: list[str] = []
    for line in lines:
        fields = line.rstrip("\r\n").split("\t")
        if not fields:
            continue
        status = fields[0]
        if status.startswith(("R", "C")) and len(fields) >= 3:
            candidates = fields[1:3]
        elif len(fields) >= 2:
            candidates = [fields[1]]
        else:
            candidates = [fields[0]]
        for path in candidates:
            path = _normalise(path)
            if path:
                paths.append(path)
    return paths


def _operator_roots(repo_root: Path) -> list[str]:
    """List repository-relative operator directories, deepest first."""

    root = repo_root / "fla" / "ops" / "ascendc"
    roots: set[str] = set()
    for cmake in root.rglob("CMakeLists.txt"):
        parts = cmake.relative_to(repo_root).parts
        if "tests" in parts:
            continue
        end = parts.index("op_host") if "op_host" in parts else -1
        roots.add("/".join(parts[:end]))
    return sorted(roots, key=len, reverse=True)


def _operator_root_for_path(path: str, roots: Sequence[str]) -> str | None:
    """Return the deepest supported operator ancestor for an AscendC path."""

    # Match an actual operator root, instead of merely matching a directory
    # name.  A kernel can contain an ``internal/operators/chunk_fwd_o``
    # directory whose name is itself a supported operator, but that directory
    # is not the build root for a file below the parent operator.
    for operator_root in roots:
        if path == operator_root or path.startswith(operator_root + "/"):
            return operator_root
    return None


def _has_public_api(op: Path) -> bool:
    # aclnn_exclude disables generation but still permits hand-written APIs.
    host = op / "op_host"
    if any(host.glob("op_api/aclnn_*.h")) or any(op.glob("op_api/aclnn_*.h")):
        return True
    cmake = host / "CMakeLists.txt"
    if not cmake.is_file():
        cmake = op / "CMakeLists.txt"
    if not cmake.is_file():
        return False
    code = cmake_contents(cmake.read_bytes())
    return bool(re.search(rb'\badd_modules_sources\s*\([^)]*\bACLNNTYPE\s+"?aclnn\b', code))


def _build_targets(repo: Path, roots: Sequence[str], changed: set[str]) -> list[str]:
    """Resolve each internal source to a unique public build, or require a full build."""
    targets = {op for op in changed if _has_public_api(repo / op)}
    internal = changed - targets
    if internal:
        # The smoke selector follows transitive CMake source dependencies.
        # Nested internal_ops can also be added via relative add_subdirectory.
        public = targets | {op for op in set(roots) - changed if _has_public_api(repo / op)}
        sources = {op: device_source_roots(repo, op) for op in public}
        for child in internal:
            owners = {
                op for op, deps in sources.items()
                if child in deps or child.startswith(op + "/internal_ops/")
            }
            if len(owners) != 1:
                print(
                    f"[CI] Falling back to a full build for {child}. Public targets: {sorted(owners)}",
                    file=sys.stderr,
                )
                return []
            targets.update(owners)
    return sorted(Path(op).name for op in targets)


def _is_documentation(path: str) -> bool:
    lower = path.lower()
    return (
        lower.endswith(".md")
        or lower == "licenses"
        or lower.startswith("licenses/")
        or lower == "docs"
        or lower.startswith("docs/")
    )


def _is_test_only(path: str) -> bool:
    return any(path == prefix[:-1] or path.startswith(prefix) for prefix in TEST_PREFIXES)


def classify_paths(paths: Sequence[str], repo_root: Path | None = None) -> tuple[str, list[str]]:
    """Return ``(scope, operators)`` for a changed path list.

    Scope values are ``docs-only``, ``tests-only``, ``partial`` and ``full``.
    An empty or unrecognised change list fails closed to ``full``.
    """

    normalised = sorted({_normalise(path) for path in paths if _normalise(path)})
    root = Path(repo_root or Path(__file__).resolve().parents[1])
    if not normalised:
        return "full", []

    code = [path for path in normalised if not _is_documentation(path)]
    if not code:
        return "docs-only", []
    sources = [path for path in code if not _is_test_only(path)]
    if not sources:
        return "tests-only", []
    if any(not path.startswith(ASCENDC_PREFIX) for path in sources):
        return "full", []

    roots = _operator_roots(root)
    changed = set()
    for path in sources:
        op = _operator_root_for_path(path, roots)
        if op is None:
            return "full", []
        changed.add(op)
    targets = _build_targets(root, roots, changed)
    return ("partial", targets) if targets else ("full", [])


def _git_changed_paths(base: str, head: str) -> list[str]:
    result = subprocess.run(
        ["git", "-c", "core.quotePath=false", "diff", "--name-status", "-M", base, head],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    return paths_from_name_status(result.stdout.splitlines())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--git-range", nargs=2, metavar=("BASE", "HEAD"))
    parser.add_argument("--paths-from-stdin", action="store_true")
    args = parser.parse_args(argv)

    if args.git_range:
        try:
            paths = _git_changed_paths(*args.git_range)
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"[CI][ERROR] Unable to inspect changed files: {exc}", file=sys.stderr)
            return 2
    else:
        # This mode is useful for unit tests and local reproductions.  It
        # accepts either one path per line or name-status records.
        paths = paths_from_name_status(sys.stdin)
    scope, operators = classify_paths(paths)
    print(scope)
    print(",".join(operators))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
