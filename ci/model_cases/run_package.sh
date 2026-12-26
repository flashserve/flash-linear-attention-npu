#!/usr/bin/env bash
# Runs only inside the disposable, platform-matched CI image.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
for script in /usr/local/Ascend/cann/set_env.sh /usr/local/Ascend/ascend-toolkit/latest/set_env.sh /usr/local/Ascend/ascend-toolkit/set_env.sh; do
    if [[ -f "$script" ]]; then source "$script"; break; fi
done
set -u
report="${CI_TMPDIR:?}/model-cases"
release_atk=false
if [[ "${1:-}" == --release-atk ]]; then
    release_atk=true
    report="$CI_TMPDIR/release-atk"
    set -- --tested-release "$CI_TMPDIR/model-package.json"
fi
mkdir -p "$report"
python3 ci/atk_release.py
# A non-root runner may have no user site directory at Python startup.
target="$(mktemp -d /tmp/fla-model-site-XXXXXXXX)"
export PYTHONPATH="$target${PYTHONPATH:+:$PYTHONPATH}"
python3 ci/model_cases/package.py --platform "${CI_ACCURACY_PLATFORM:?}" \
    --channel "${CI_MODEL_CHANNEL:?}" --version "${CI_MODEL_PACKAGE_VERSION:?}" \
    --report "$report/package.json" --target "$target" --retain-dir "$CI_TMPDIR" --install "$@"
source ci/installed_opp.sh
configure_installed_fla_npu_opp
python3 - "$report/package.json" <<'PY'
import json, os, sys
from pathlib import Path
import torch
import torch_npu
import fla_npu
path = Path(sys.argv[1])
report = json.loads(path.read_bytes())
package = Path(report["package_path"]).resolve()
if Path(fla_npu.__file__).resolve().parent != package:
    raise SystemExit("Imported fla_npu does not belong to the installed wheel")
opp = Path(os.environ["FLA_NPU_OPP_PATH"]).resolve()
if opp != package / "opp":
    raise SystemExit("The selected OPP does not belong to the tested wheel")
report.update(opp_path=str(opp), torch_npu=torch_npu.__version__, torch=torch.__version__,
              cann=os.getenv("ASCEND_HOME_PATH"), imported_path=fla_npu.__file__)
path.write_text(json.dumps(report, indent=2) + "\n")
PY
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 KDA_BWD_ATK_CPU_THREADS=1
if [[ "$release_atk" == true ]]; then
    exec python3 ci/model_cases/release_atk.py --platform "$CI_ACCURACY_PLATFORM" \
        --device "${CI_CONTAINER_DEVICE:-0}" --report-dir "$report"
fi
export ATK_TASK_OUTPUT_PATH="${CI_TMPDIR}/model-atk"
mkdir -p "$ATK_TASK_OUTPUT_PATH"
python3 ci/model_cases/run.py --date "$(TZ=Asia/Shanghai date +%F)" \
    --platform "$CI_ACCURACY_PLATFORM" --device "${CI_CONTAINER_DEVICE:-0}" --report-dir "$report"
