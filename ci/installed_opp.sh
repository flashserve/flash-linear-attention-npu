#!/usr/bin/env bash

configure_installed_fla_npu_opp() {
    local package_dir
    local vendor_dir
    local env_script
    local layer_environment
    package_dir="$(python3 - <<'PY'
import importlib.util
from pathlib import Path

spec = importlib.util.find_spec("fla_npu")
if spec is None or spec.origin is None:
    raise SystemExit("[CI][ERROR] Installed fla_npu package is not discoverable")
print(Path(spec.origin).resolve().parent)
PY
)"
    vendor_dir="${package_dir}/opp/vendors/fla_npu_transformer"
    layer_environment="$(python3 - "$package_dir" <<'PY'
import importlib.util
import os
from pathlib import Path
import shlex
import sys

package = Path(sys.argv[1]).resolve()
if importlib.util.find_spec("fla_npu_wheel_overlay") is not None:
    import fla_npu_wheel_overlay as layers
    base = package / "opp/vendors" / layers.BASE / layers.LIBRARY
    if not base.is_file():
        raise SystemExit(f"[CI][ERROR] Expected a base wheel with embedded OPP. Missing {base}")
    vendors = layers.environment_vendors(package)
    if vendors is not None:
        if not vendors or not layers.enabled():
            raise SystemExit("[CI][ERROR] Selected OPP is missing or disabled")
        layers.runtime_plan(package)  # Revalidate the selected adapter/OPP contract.
        for vendor in vendors:
            if not (vendor / layers.LIBRARY).is_file():
                raise SystemExit(f"[CI][ERROR] Missing selected OPP library: {vendor}")
        print(layers.shell_environment(package))
        print("export FLA_NPU_OP_API_LIB=" + shlex.quote(str(base)))
        library_path = os.pathsep.join([str(v / "op_api/lib") for v in vendors]
                                      + [os.environ.get("LD_LIBRARY_PATH", "")])
        print("export LD_LIBRARY_PATH=" + shlex.quote(library_path))
PY
)" || return
    if [[ -n "$layer_environment" ]]; then
        eval "$layer_environment"
        export FLA_NPU_OPP_PATH="${package_dir}/opp"
        echo "[CI] Selected OPP libraries: ${FLA_NPU_OP_API_LIBS}"
        return
    fi
    if [[ ! -f "${vendor_dir}/op_api/lib/libcust_opapi.so" ]]; then
        echo "[CI][ERROR] Installed fla_npu OPP is incomplete." >&2
        return 1
    fi
    env_script="${vendor_dir}/bin/set_env.bash"
    if [[ -f "$env_script" ]]; then
        # Preserve the generated overlay-first order and multi-library Stable
        # lookup, falling back to the base vendor for unmodified operators.
        set +u
        source "$env_script"
        set -u
    else
        # Keep compatibility with older wheels that predate the environment
        # script and only expose a single package-local vendor.
        export ASCEND_CUSTOM_OPP_PATH="${vendor_dir}${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}}"
        export FLA_NPU_OP_API_LIB="${vendor_dir}/op_api/lib/libcust_opapi.so"
    fi
    export FLA_NPU_OPP_PATH="${package_dir}/opp"
    export LD_LIBRARY_PATH="${vendor_dir}/op_api/lib:${LD_LIBRARY_PATH:-}"
}
