#!/usr/bin/env bash
set -euo pipefail
source /opt/cann_weekly/20261021/ascend-toolkit/set_env.sh
export PATH=/data/miniconda3/envs/finalize_gva/bin:$PATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /home/yqw/chunk_kda_bwd_finalize_gva/tests/atk/chunk_kda_bwd_finalize/gva_assets
MODE=${1:?accuracy/determinism/memory/memcheck}
DEVICE=${GVA_DEVICE:-4}
PORT=${GVA_PORT:-9090}
OUT=${GVA_OUT:-/home/yqw/finalize_gva_checks_v2/$MODE}
mkdir -p "$OUT"
SUITE=${GVA_SUITE:-atk_chunk_kda_bwd_finalize_gva.json}
case "$MODE" in
  determinism)
    atk node --backend npu --devices "$DEVICE" --port "$PORT" -o "$OUT" task -c "$SUITE" \
      --task accuracy_dc --dc_loop_nums "${DC_LOOP_NUMS:-50}" \
      -p ./executor_chunk_kda_bwd_finalize_gva.py -sp -mt 1 --save_report_json -to 14400 > "$OUT/run.log" 2>&1 ;;
  memory)
    export GVA_MEASURE_MEMORY="$OUT/peaks.jsonl"
    atk node --backend npu --devices "$DEVICE" --port "$PORT" -o "$OUT" task -c "$SUITE" \
      --task run -p ./executor_chunk_kda_bwd_finalize_gva.py -sp -mt 1 \
      --save_report_json -to 14400 > "$OUT/run.log" 2>&1 ;;
  run)
    atk node --backend npu --devices "$DEVICE" --port "$PORT" -o "$OUT" task -c "$SUITE" \
      --task run -p ./executor_chunk_kda_bwd_finalize_gva.py -sp -mt 1 \
      --save_report_json -to 14400 > "$OUT/run.log" 2>&1 ;;
  memcheck)
    touch "$OUT/mssanitizer.log"
    mssanitizer --tool=memcheck --log-file "$OUT/mssanitizer.log" -- \
      atk node --backend npu --devices "$DEVICE" --port "$PORT" -o "$OUT" task -c "$SUITE" \
      --task run --mssanitizer -msl "$OUT/mssanitizer.log" \
      -p ./executor_chunk_kda_bwd_finalize_gva.py -sp -mt 1 \
      --save_report_json -to 14400 > "$OUT/run.log" 2>&1 ;;
  *) echo "Unsupported mode $MODE" >&2; exit 1 ;;
esac
python inspect_results.py "$OUT" > "$OUT/summary.json"
