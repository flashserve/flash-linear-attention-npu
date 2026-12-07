#!/usr/bin/env bash
# Run all 44 chunk32 accuracy cases in the parent chunk_kda_fwd suite.
# Optional overrides are accepted but no KDA/ATK environment variables are required.
set -euo pipefail

ACTION=${1:-accuracy}
DEVICE=${2:-0}
SUITE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ATK_BIN=${ATK:-atk}
OUT=${ATK_OUTPUT_ROOT:-$SUITE_DIR/atk_output}/$ACTION

if [[ -n "${CANN_ENV:-}" ]]; then
    # shellcheck disable=SC1090
    source "$CANN_ENV"
elif [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    # shellcheck disable=SC1090
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
if [[ -n "${ATK_ENV:-}" ]]; then
    # shellcheck disable=SC1090
    source "$ATK_ENV/bin/activate"
fi
if [[ -n "${FLA_NPU_ENV:-}" ]]; then
    # shellcheck disable=SC1090
    source "$FLA_NPU_ENV"
fi

# chunk32 defaults. Existing user settings take precedence only when explicitly set.
export KDA_ATK_KERNEL_SEMANTICS=${KDA_ATK_KERNEL_SEMANTICS:-state}
export KDA_ATK_VISIBLE_OUTPUTS=${KDA_ATK_VISIBLE_OUTPUTS:-attn_out,final_state}
export KDA_ATK_REFERENCE_WORKERS=${KDA_ATK_REFERENCE_WORKERS:-1}
export KDA_ATK_REFERENCE_CACHE_ENTRIES=${KDA_ATK_REFERENCE_CACHE_ENTRIES:-2}
export ATK_GM_INIT_MODE=${ATK_GM_INIT_MODE:-off}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export GOTO_NUM_THREADS=${GOTO_NUM_THREADS:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}

# Optional range override for debugging; the default is the complete 44-case set.
CASE_START=${ACCURACY_START:-48}
CASE_END=${ACCURACY_END:-92}

run_atk() {
    local suite=$1 task=$2
    shift 2
    "$ATK_BIN" node --name npu_dut --backend npu --devices "$DEVICE" -o "$OUT" \
        node --name cpu_reference --backend cpu -o "$OUT" \
        task -c "$SUITE_DIR/$suite" --task "$task" --bm_device cpu \
        -p "$SUITE_DIR/executor_chunk_kda_fwd.py" -sp -mt 1 -to 14400 "$@"
}

case "$ACTION" in
    accuracy)
        run_atk atk_chunk_kda_fwd.json accuracy -s "$CASE_START" -e "$CASE_END"
        ;;
    performance)
        run_atk atk_chunk_kda_fwd_perf.json performance_device
        ;;
    mssanitizer)
        mssanitizer "$ATK_BIN" node --name npu_dut --backend npu --devices "$DEVICE" -o "$OUT" \
            node --name cpu_reference --backend cpu -o "$OUT" \
            task -c "$SUITE_DIR/atk_chunk_kda_fwd_mss.json" --task run --bm_device cpu \
            -p "$SUITE_DIR/executor_chunk_kda_fwd.py" -sp -mt 1 -to 3600
        ;;
    determinism)
        run_atk atk_chunk_kda_fwd_mss.json determinism
        ;;
    *)
        echo "usage: bash run_chunk32_atk.sh [accuracy|performance|mssanitizer|determinism] [device]" >&2
        exit 2
        ;;
esac
