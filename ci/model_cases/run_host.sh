#!/usr/bin/env bash
# Shared entry for Actions and the SSH skill. Requires an isolated harness checkout.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
: "${CI_ACCURACY_PLATFORM:?Set a2 or a5}"
: "${CI_MODEL_PACKAGE_VERSION:?Set the complete published version}"
ci_root="${CI_ROOT:?Set the dedicated CI root from the deployment configuration}"
[[ "$ci_root" == /* && "$ci_root" != / ]] || { echo 'CI_ROOT must be an absolute working directory' >&2; exit 2; }
export CI_CACHE_ROOT="$ci_root/cache_root" CI_NPU_LOCK_DIR="$ci_root/tmp/npu-locks"
export CI_TMPDIR=/tmp/fla-model-regression
export CI_MODEL_CHANNEL="${CI_MODEL_CHANNEL:-nightly}" CI_MODEL_CACHE_MODE="${CI_MODEL_CACHE_MODE:-auto}"
export CI_ACCURACY_HEAD_SHA="${CI_MODEL_HARNESS_SHA:-$(git rev-parse HEAD)}"
export CI_ACCURACY_RUN_ID="${GITHUB_RUN_ID:-${CI_ACCURACY_RUN_ID:-local-$(date +%Y%m%d-%H%M%S)-$$}}"
export CI_ACCURACY_RUN_ATTEMPT="${GITHUB_RUN_ATTEMPT:-${CI_ACCURACY_RUN_ATTEMPT:-1}}"
[[ "$CI_ACCURACY_RUN_ID" =~ ^[a-zA-Z0-9_-]+$ && "$CI_ACCURACY_RUN_ATTEMPT" =~ ^[0-9]+$ ]] || exit 2
export CI_HOST_TMPDIR="$ci_root/results/model-regression/$CI_ACCURACY_RUN_ID-$CI_ACCURACY_RUN_ATTEMPT/$CI_ACCURACY_PLATFORM"
case "$CI_ACCURACY_PLATFORM" in
    a2) export CI_SOC=ascend910b CI_IMAGE="${CI_IMAGE:-fla-npu-ci:9.1.0-910b}" ;;
    a5) export CI_SOC=ascend950 CI_IMAGE="${CI_IMAGE:-fla-npu-ci:9.1.0-950}" ;;
    *) exit 2 ;;
esac
case "$CI_MODEL_CACHE_MODE" in
    auto) export CI_CPU_REFERENCE_HOST_DIR="$CI_CACHE_ROOT/atk-reference/main" ;;
    require) unset CI_CPU_REFERENCE_HOST_DIR ;;
    *) echo 'Cache mode must be auto or require' >&2; exit 2 ;;
esac
export CI_CPU_REFERENCE_HOST_BASE="$CI_CACHE_ROOT/atk-reference/main"
export CI_REQUIRE_PRELOADED_IMAGE=true CI_REQUIRE_HEALTHY_NPU=true
export CI_CONTAINER_NAME="fla-model-$CI_ACCURACY_PLATFORM-$CI_ACCURACY_RUN_ID-$CI_ACCURACY_RUN_ATTEMPT"
export CI_CONTAINER_COMMAND='bash ci/model_cases/run_package.sh'
# This entry never applies an incremental PR filter or takes all cards on a preferred CI host.
unset NPU_CI_PR_NUMBER CI_ATK_BASE_SHA NPU_CI_BASE_SHA CI_OPS CI_FULL_RESOURCE_RUNNER_IPS
if [[ "$#" == 1 && "${1:-}" == --release-atk ]]; then
    [[ "$CI_MODEL_CHANNEL" == release && "${CI_MODEL_ATTEMPT:?}" =~ ^[0-9]+$ ]] || exit 2
    model_dir="$ci_root/results/model-regression/$CI_ACCURACY_RUN_ID-$CI_MODEL_ATTEMPT/$CI_ACCURACY_PLATFORM"
    export CI_HOST_TMPDIR="$ci_root/results/release-atk/$CI_ACCURACY_RUN_ID-$CI_ACCURACY_RUN_ATTEMPT/$CI_ACCURACY_PLATFORM"
    export CI_CONTAINER_NAME="fla-release-atk-$CI_ACCURACY_PLATFORM-$CI_ACCURACY_RUN_ID-$CI_ACCURACY_RUN_ATTEMPT"
    export CI_CONTAINER_COMMAND='bash ci/model_cases/run_package.sh --release-atk'
    shopt -s nullglob
    wheels=("$model_dir"/*.whl)
    if (( ${#wheels[@]} != 1 )) || [[ ! -f "${wheels[0]}" || -L "${wheels[0]}" ]]; then
        echo "Expected one retained model wheel in $model_dir" >&2
        exit 1
    fi
    mkdir -p "$(dirname "$CI_HOST_TMPDIR")"
    mkdir "$CI_HOST_TMPDIR"
    cp -- "${CI_MODEL_RECEIPT:?}" "$CI_HOST_TMPDIR/model-package.json"
    cp --reflink=auto -- "${wheels[0]}" "$CI_HOST_TMPDIR/"
elif (( $# == 0 )); then
    mkdir -p "$CI_HOST_TMPDIR"
    package_args=()
    if [[ -n "${CI_MODEL_LOCAL_BUILD:-}" ]]; then
        package_args=(--local-build "$CI_MODEL_LOCAL_BUILD")
        export CI_CONTAINER_COMMAND='bash ci/model_cases/run_package.sh --staged "$CI_TMPDIR/resolved-package.json"'
    fi
    python3 ci/model_cases/package.py --platform "$CI_ACCURACY_PLATFORM" --version "$CI_MODEL_PACKAGE_VERSION" \
        --channel "$CI_MODEL_CHANNEL" --report "$CI_HOST_TMPDIR/resolved-package.json" "${package_args[@]}"
    if [[ -n "${GITHUB_ENV:-}" ]]; then echo "MODEL_REPORT_DIR=$CI_HOST_TMPDIR" >> "$GITHUB_ENV"; fi
else
    echo "Unexpected job type" >&2
    exit 2
fi
set +e
bash ci/run_ci_container.sh 2>&1 | tee "$CI_HOST_TMPDIR/execution.log"
status=${PIPESTATUS[0]}
set -e
if [[ "${1:-}" == --release-atk ]]; then
    summary="$CI_HOST_TMPDIR/release-atk/summary.md"
    if [[ ! -s "$summary" ]]; then
        echo "Missing release ATK summary" >&2
        exit 1
    fi
    if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then cat "$summary" >> "$GITHUB_STEP_SUMMARY"; fi
fi
exit "$status"
