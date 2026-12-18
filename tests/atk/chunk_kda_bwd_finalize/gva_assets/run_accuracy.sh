#!/usr/bin/env bash
set -euo pipefail
source /opt/cann_weekly/20261021/ascend-toolkit/set_env.sh
export PATH=/data/miniconda3/envs/finalize_gva/bin:$PATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /home/yqw/chunk_kda_bwd_finalize_gva/tests/atk/chunk_kda_bwd_finalize/gva_assets
export KDA_SEED_ROUND=${KDA_SEED_ROUND:-0}
SUITE=${GVA_SUITE:-atk_chunk_kda_bwd_finalize_gva.json}
DEVICE=${GVA_DEVICE:-4}
PORT=${GVA_PORT:-9090}
OUT=${GVA_OUT:-/home/yqw/finalize_gva_accuracy200_v2}
mkdir -p "$OUT"
atk node --backend npu --devices "$DEVICE" --port "$PORT" -o "$OUT" node --backend cpu --port "$PORT" \
  task -c "$SUITE" --task accuracy -p ./executor_chunk_kda_bwd_finalize_gva.py \
  -cp -mt "${GVA_WORKERS:-1}" --save_report_json -to 14400 > "$OUT/accuracy.log" 2>&1
python inspect_results.py "$OUT" > "$OUT/summary.json"
python - "$OUT/summary.json" "$SUITE" <<'PY'
import json,sys
rows=json.load(open(sys.argv[1])); expected=len(json.load(open(sys.argv[2])))
passed=sum(r['run']=='SUCCESS' and r['output_comparisons']==7 and r['passed_outputs']==7 for r in rows)
print(f'PRECISION_ACCEPTANCE total={expected} passed={passed} failed={expected-passed}',flush=True)
if len(rows)!=expected or passed!=expected: raise SystemExit(1)
PY
