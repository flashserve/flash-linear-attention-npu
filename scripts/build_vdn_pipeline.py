"""Build the optional 910B VDN device payload into the selected wheel."""
import os
from pathlib import Path
import re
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
    if get_soc() != "ascend910b" or not build_vdn:
        return
    toolkit = Path(os.getenv("ASCEND_HOME_PATH", "")) / "compiler/version.info"
    match = re.search(r"^Version=(\d+)\.(\d+)", toolkit.read_text(), re.MULTILINE)
    if not match or tuple(map(int, match.groups())) < (8, 5):
        raise RuntimeError("The Ascend 910B VDN pipeline requires CANN 8.5 or newer.")
    source = repo / "fla/ops/ascendc/vdn/vdn_forward_manual"
    subprocess.run(["bash", str(source / "build.sh"), str(build_dir), str(package / "ops/vdn")],
                   check=True)
