"""Select native OPP targets and stage Python DSL sources for a formal wheel."""
from __future__ import annotations

from pathlib import Path
import shutil

from check_build_ops import discover_supported_ops, is_build_all, parse_ops_filter, validate_ops_filter
from fla_npu_artifacts import dsl_operators, get_tier, selected_dsl_operators, wheel_build_selection


def native_ops_filter(repo_root: Path, build_args: str | None = None):
    """Return the native filter, or None for an explicitly DSL-only adapter wheel."""
    raw, _ = wheel_build_selection(build_args)
    if is_build_all(raw):
        return raw
    native = set(discover_supported_ops(repo_root))
    supported = native | dsl_operators() if get_tier() == "a5" else native
    if not validate_ops_filter(raw, source="FLA_NPU_OPS/--ops", repo_root=repo_root,
                               supported=sorted(supported), origin="wheel operator selection"):
        raise SystemExit(1)
    return ",".join(name for name in parse_ops_filter(raw) if name in native) or None


def stage_dsl_sources(package: Path, *, adapter_only: bool):
    """Prune setuptools' complete package copy to the requested DSL sources."""
    selected = selected_dsl_operators()
    directory = package / "ops/catlass_dsl"
    if not selected and directory.is_dir():
        shutil.rmtree(directory)
    else:
        for name in dsl_operators(package) - selected:
            (directory / (name + ".py")).unlink()
            (directory / "kernels" / (name + ".py")).unlink()
        if selected != dsl_operators(package):
            raise RuntimeError("Selected CATLASS DSL wrapper/kernel sources are missing from build_py")
    if adapter_only and (package / "opp").is_dir():
        shutil.rmtree(package / "opp")
