#!/usr/bin/env bash
# Reproducible msprof wrapper for ChunkKdaBwdRecompute (warm-L2 or cold-L2 rotating).
# Caller must prepare Python/OPP env (PYTHONPATH, ASCEND_CUSTOM_OPP_PATH, FLA_NPU_DISABLE_PTH=1)
# and physical device mapping. Does not modify PYTHONPATH itself.
# usage: run_msprof_bench.sh <warm|cold> <shapes json> <out_dir> [npu_device_id]
set -euo pipefail
MODE="${1:?warm|cold}"
SHAPES="${2:?shapes json}"
OUT="${3:?output dir}"
DEV="${4:-${NPU_DEVICE_ID:-0}}"
OP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$OUT"
SCRIPT="$OP_DIR/scripts/prof_msprof_multi.py"
EXTRA_ARGS=()
if [[ "$MODE" == "cold" ]]; then
  SCRIPT="$OP_DIR/scripts/prof_msprof_rotate.py"
  EXTRA_ARGS=(8 24)
elif [[ "$MODE" == "warm" ]]; then
  EXTRA_ARGS=(30)
else
  echo "mode must be warm or cold" >&2
  exit 2
fi
PY_BIN="${ATK_PYTHON:-$(command -v python3)}"
exec msprof --output="$OUT" --ai-core=on --aic-mode=task-based --aic-metrics=PipeUtilization \
  "$PY_BIN" "$SCRIPT" "$SHAPES" "${EXTRA_ARGS[@]}"
