#!/usr/bin/env bash
# Invoked inside the CI image with one locked NPU. The harness and DUT have separate checkouts.
set -eo pipefail
control="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
target="$control/target"
report="${CI_TMPDIR:?}/model-cases"
mkdir -p "$report"
git config --global --add safe.directory "$target"
test "$(git -C "$target" rev-parse HEAD)" = "${CI_ACCURACY_HEAD_SHA:?}"
printf '{"target_sha":"%s","platform":"%s"}\n' "$CI_ACCURACY_HEAD_SHA" "$CI_ACCURACY_PLATFORM" > "$report/target.json"

for script in /usr/local/Ascend/cann/set_env.sh /usr/local/Ascend/ascend-toolkit/latest/set_env.sh /usr/local/Ascend/ascend-toolkit/set_env.sh; do
    if [[ -f "$script" ]]; then source "$script"; break; fi
done
set -u
source "$control/ci/installed_opp.sh"
python3 "$control/ci/atk_release.py"
(
    cd "$target"
    export MAX_JOBS="${CI_JOBS:-8}"
    export CMAKE_BUILD_PARALLEL_LEVEL="$MAX_JOBS" FLA_NPU_BUILD_ARGS="-j$MAX_JOBS"
    if [[ -f ci/prepare_ci_cache.sh ]]; then
        CI_THIRD_PARTY_SEED_DIR="$control/third_party" bash ci/prepare_ci_cache.sh
    fi
    if [[ -f scripts/build_wheel.py ]]; then
        python3 scripts/build_wheel.py
    elif [[ -f pyproject.toml && -f setup.py ]]; then
        python3 -m pip wheel --no-deps --no-build-isolation --wheel-dir dist .
    else
        echo "[MODELS] Target $CI_ACCURACY_HEAD_SHA lacks the FLA wheel providing fla_npu.ops.ascendc for these models." >&2
        exit 1
    fi
    shopt -s nullglob
    wheels=(dist/*.whl)
    if (( ${#wheels[@]} != 1 )); then
        echo "[MODELS] Expected one wheel built from $CI_ACCURACY_HEAD_SHA, found ${#wheels[@]}" >&2
        exit 1
    fi
    python3 -m pip install --no-index --no-deps --force-reinstall "${wheels[0]}"
)
cd "$control"
configure_installed_fla_npu_opp
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 KDA_BWD_ATK_CPU_THREADS=1
export ATK_TASK_OUTPUT_PATH="${CI_TMPDIR}/model-atk"
mkdir -p "$ATK_TASK_OUTPUT_PATH"
if [[ -n "${CI_SMOKE_CACHE_DIR:-}" ]]; then
    CI_SMOKE_RUNTIME="$(python3 ci/smoke_cache.py)" || CI_SMOKE_RUNTIME=""
    export CI_SMOKE_RUNTIME
fi
python3 ci/model_cases/run.py --date "$(TZ=Asia/Shanghai date +%F)" \
    --platform "$CI_ACCURACY_PLATFORM" --device 0 --report-dir "$report"
