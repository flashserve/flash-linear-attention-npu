# SPDX-License-Identifier: BSD-3-Clause
"""Build the optional 910B VDN device payload into the selected wheel."""

import os
import re
import shutil
import subprocess


def split_vdn_selection(raw):
    """Return the native OPP filter and whether to build the separate VDN payload."""
    from check_build_ops import is_build_all, parse_ops_filter

    names = parse_ops_filter(raw)
    opp_names = [name for name in names if name != "vdn_forward"]
    return ",".join(opp_names), is_build_all(raw) or "vdn_forward" in names


def stage_vdn_pipeline(repo, package, build_dir):
    from fla_npu_artifacts import get_soc

    _, build_vdn = split_vdn_selection(os.getenv("FLA_NPU_OPS", ""))
    if not build_vdn or get_soc() != "ascend910b":
        return
    source = repo / "fla/ops/ascendc/vdn/vdn_forward"
    build = build_dir / "build"
    subprocess.run(["cmake", "-S", str(source), "-B", str(build)], check=True)
    subprocess.run(["cmake", "--build", str(build), "-j2"], check=True)
    library = build / "libvdn_dynamic_device.so"
    symbols = subprocess.check_output(["nm", "-D", "--defined-only", str(library)], text=True)
    if not re.search(r" vdn_dynamic_forward$", symbols, re.MULTILINE):
        raise RuntimeError("VDN device library is missing the vdn_dynamic_forward launcher")
    target = package / "ops/vdn"
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(library, target)
