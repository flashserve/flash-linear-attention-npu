#!/usr/bin/env bash
set -euo pipefail
: "${KCP_DEVICES:?comma-separated visible devices}" "${KCP_RESULTS:?private directory for tensors}"
here=$(cd "$(dirname "$0")" && pwd)
export KCP_PLUGIN_DIR="$here" ASCEND_RT_VISIBLE_DEVICES="$KCP_DEVICES"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TORCH_EXTENSIONS_DIR="$KCP_RESULTS/ext" ASCEND_WORK_PATH="$KCP_RESULTS" ASCEND_PROCESS_LOG_PATH="$KCP_RESULTS/log"
mkdir -p "$KCP_RESULTS"
atk node --name npu_dut --backend npu --devices 0 -o "$KCP_RESULTS/atk" \
    node --name cpu_golden --backend cpu -o "$KCP_RESULTS/atk" task \
    -c "$1" --task accuracy --bm_device cpu -p "$here/executor_flash_kda_cp.py" \
    -sp --save_data output -to 2000
