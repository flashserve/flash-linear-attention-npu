"""Build the optional 910B VDN device payload into the selected wheel."""
import os
from pathlib import Path
import re
import subprocess


def stage_vdn_pipeline(repo, package, build_dir):
    from fla_npu_artifacts import get_soc

    selection = set(filter(None, re.split(r"[,;\s]+", os.getenv("FLA_NPU_OPS", ""))))
    if get_soc() != "ascend910b" or (selection and "vdn_forward" not in selection):
        return
    toolkit = Path(os.getenv("ASCEND_HOME_PATH", "")) / "compiler/version.info"
    match = re.search(r"^Version=(\d+)\.(\d+)", toolkit.read_text(), re.MULTILINE)
    if not match or tuple(map(int, match.groups())) < (8, 5):
        raise RuntimeError("The Ascend 910B VDN pipeline requires CANN 8.5 or newer.")
    source = repo / "fla/ops/ascendc/vdn/vdn_forward_manual"
    subprocess.run(["bash", str(source / "build.sh"), str(build_dir), str(package / "ops/vdn")],
                   check=True)
