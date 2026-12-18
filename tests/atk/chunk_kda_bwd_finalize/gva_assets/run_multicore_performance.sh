#!/usr/bin/env bash
set -euo pipefail
source /opt/cann_weekly/20261021/ascend-toolkit/set_env.sh
export PATH=/data/miniconda3/envs/finalize_gva/bin:$PATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TASK_QUEUE_ENABLE=0
unset GVA_PROFILE
cd /home/yqw/chunk_kda_bwd_finalize_gva/tests/atk/chunk_kda_bwd_finalize/gva_assets
OUT=/home/yqw/finalize_gva_multicore/performance
mkdir -p "$OUT"
atk node --backend npu --devices 0 --port 9160 -o "$OUT/atk" \
    task -c atk_chunk_kda_bwd_finalize_gva_perf.json --task performance_device \
    --performance_data 10,20,20 --save_data profile -sp \
    -p ./executor_chunk_kda_bwd_finalize_gva.py -mt 1 --save_report_json -to 14400 \
    > "$OUT/atk.log" 2>&1
