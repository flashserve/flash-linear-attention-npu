#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

set +e
if [[ -n "${KDA_ATK_ACTIVATE:-}" ]]; then
    source "${KDA_ATK_ACTIVATE}"
elif [[ -f /home/w00982176/atk213_env/activate.sh ]]; then
    source /home/w00982176/atk213_env/activate.sh
fi
set -e
if ! command -v atk >/dev/null 2>&1; then
    printf 'ATK activation failed: atk executable not found\n' >&2
    exit 2
fi
if [[ -d /home/fwx1109978/A5_Test_Fix/lib64 ]]; then
    export LD_LIBRARY_PATH=/home/fwx1109978/A5_Test_Fix/lib64:${LD_LIBRARY_PATH:-}
fi
ATK_BIN="${ATK_BIN:-$(command -v atk)}"
ATK_PYTHON="${ATK_PYTHON:-$(command -v python3)}"
export KDA_DEVICE_ID="${KDA_DEVICE_ID:-0}"

cd "${ROOT}"
# ATK can return zero after executor failures; never grade a stale xlsx.
rm -rf -- "${ROOT}/output/atk_output"
set +e
"${ATK_BIN}" task \
    -n "${ROOT}/nodes.yaml" \
    -c "${ROOT}/atk_chunk32_saved.json" \
    -p "${ROOT}" \
    -sp > "${ROOT}/atk.log" 2>&1
status=$?
set -e
report_status=2
if [[ "${status}" -eq 0 ]]; then
    set +e
    "${ATK_PYTHON}" -I "${ROOT}/check_report.py"
    report_status=$?
    set -e
fi
printf 'ATK exit status: %s\nReport status: %s\nLog: %s\n' \
    "${status}" "${report_status}" "${ROOT}/atk.log"
if [[ "${status}" -ne 0 ]]; then
    exit "${status}"
fi
exit "${report_status}"
