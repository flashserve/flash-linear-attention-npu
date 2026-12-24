#!/usr/bin/env bash
# Source inside a disposable container. Arguments are the receipt, wheel directory and output report.
install_local_wheel() {
    local target
    # Recheck the mounted file before pip sees it, even if the host path was replaced.
    python3 - "$1" "$2" <<'PY'
import hashlib, json, sys
from pathlib import Path
from ci.publish.build_env import installed_cann, matches_cann

info = json.loads(Path(sys.argv[1]).read_bytes())
versions = installed_cann()
if not matches_cann(versions, info["cann_version"], daily=info["channel"] == "daily"):
    raise SystemExit(f"Unexpected CANN versions {versions}, expected {info['cann_version']}")
wheel = Path(sys.argv[2]) / info["wheel"]
if wheel.name != info["wheel"] or wheel.is_symlink() or list(wheel.parent.glob("*.whl")) != [wheel]:
    raise SystemExit("Expected exactly the planned wheel")
with wheel.open("rb") as f:
    digest = hashlib.sha256()
    for block in iter(lambda: f.read(1024 * 1024), b""):
        digest.update(block)
    if digest.hexdigest() != info['sha256']:
        raise SystemExit('Mounted wheel SHA256 mismatch')
PY
    target=$(mktemp -d /tmp/fla-package.XXXXXXXX)
    python3 -m pip install --no-index --no-deps --target "$target" "$2"/*.whl
    export PYTHONPATH="$target${PYTHONPATH:+:$PYTHONPATH}"
    python3 ci/atk_release.py
    source ci/installed_opp.sh
    configure_installed_fla_npu_opp
    python3 - "$target" "$1" "$3" <<'PY'
from importlib import metadata
import json
import os
from pathlib import Path
import sys
import torch
import torch_npu
import fla_npu

info = json.loads(Path(sys.argv[2]).read_bytes())
package = Path(sys.argv[1]).resolve() / "fla_npu"
if Path(fla_npu.__file__).resolve().parent != package or Path(os.environ["FLA_NPU_OPP_PATH"]).resolve() != package / "opp":
    raise SystemExit("FLA import or OPP path does not belong to the selected wheel")
if metadata.version(info["package"]) != info["version"]:
    raise SystemExit("Installed package version differs from the plan")
info.update(imported_path=fla_npu.__file__, opp_path=str(package / "opp"),
            torch=torch.__version__, torch_npu=torch_npu.__version__, cann=os.getenv("ASCEND_HOME_PATH"))
Path(sys.argv[3]).write_text(json.dumps(info, indent=2) + "\n")
PY
}
