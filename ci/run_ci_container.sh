#!/usr/bin/env bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Tianjin University, Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

image="${CI_IMAGE:-fla-npu-ci:9.1.0-910b}"
dockerfile="${CI_DOCKERFILE:-ci/Dockerfile}"
require_preloaded_image="${CI_REQUIRE_PRELOADED_IMAGE:-false}"
rebuild_image="${CI_REBUILD_IMAGE:-false}"
container_name="${CI_CONTAINER_NAME:-fla-npu-ci-$(date +%s)}"
cache_root="${CI_CACHE_ROOT:-}"
container_tmpdir="${CI_TMPDIR:-}"
host_tmpdir="${CI_HOST_TMPDIR:-}"
timing_root="${CI_TIMING_ROOT:-}"
npu_lock_fds=()
selected_devices=()
full_resources=false
selection_mode=--candidates
probe_host_only=false
container_id_dir=""

# Match complete host addresses, including on runners with a Docker bridge.
read -ra allowed_ips <<< "${CI_FULL_RESOURCE_RUNNER_IPS:-}"
read -ra host_ips <<< "$(hostname -I 2>/dev/null || true)"
for ip in "${host_ips[@]}"; do
    for allowed in "${allowed_ips[@]}"; do
        if [[ "$ip" == "$allowed" ]]; then full_resources=true; fi
    done
done
if [[ "$full_resources" == true ]]; then
    CI_JOBS="$(nproc)"
    CI_CPACK_JOBS="$CI_JOBS"
    selection_mode=--healthy
    echo "[CI] Full-resource runner: $CI_JOBS build jobs"
fi

if [[ -n "${TMPDIR:-}" ]]; then
    mkdir -p "$TMPDIR"
fi

if [[ -z "$cache_root" ]]; then
    if [[ -d /workspace ]]; then
        cache_root="/workspace/flash-linear-attention-npu-ci/cache"
    else
        cache_root="$repo_dir/.ci-cache"
    fi
fi

release_npu_lock() {
    local fd
    for fd in "${npu_lock_fds[@]}"; do
        flock -u "$fd" || true
        exec {fd}>&-
    done
    npu_lock_fds=()
    selected_devices=()
}

cleanup_ci() {
    local status=$?
    trap - EXIT INT TERM
    if [[ -n "$container_id_dir" ]]; then
        if [[ -s "$container_id_dir/id" ]]; then
            # Also handles a container stopped by the stale-commit monitor.
            docker rm -f "$(cat "$container_id_dir/id")" >/dev/null 2>&1 || true
            local cleanup_mounts=(-v "$repo_dir:/ci-repo")
            local cleanup_paths=(/ci-repo)
            if [[ -n "$host_tmpdir" ]]; then
                cleanup_mounts+=(-v "$host_tmpdir:/ci-tmp")
                cleanup_paths+=(/ci-tmp)
            fi
            # Package installation uses root inside the image; return its bind-
            # mounted outputs to the caller without requiring host sudo.
            if ! docker run --rm --network none --user 0:0 --entrypoint bash \
                "${cleanup_mounts[@]}" "$image" \
                -c 'owner="$1"; shift; chown -Rh -- "$owner" "$@"' \
                -- "$(id -u):$(id -g)" "${cleanup_paths[@]}"; then
                echo "[CI][ERROR] Could not return CI outputs to the invoking user." >&2
                if (( status == 0 )); then status=1; fi
            fi
        fi
        if ! { rm -f -- "$container_id_dir/id" && rmdir -- "$container_id_dir"; }; then
            if (( status == 0 )); then status=1; fi
        fi
    fi
    release_npu_lock
    exit "$status"
}

select_npu_policy() {
    local user local_image
    if [[ "${1:-}" == --probe && "$require_preloaded_image" != true ]]; then
        local_image="$(docker image ls --quiet "$image")"
        if [[ -z "$local_image" ]]; then
            # The eventual container user is unknown. Require a host-idle card
            # now and leave the device-open check to the job with the image.
            selection_mode=--idle-healthy
            probe_host_only=true
            return
        fi
    fi
    user="$(docker image inspect --format '{{with index .Config "User"}}{{.}}{{end}}' "$image")"
    case "${user%%:*}" in
        ""|root|0) ;;
        *) selection_mode=--idle-healthy ;;
    esac
}

log_device_share_status() {
    local id="$1" output status
    status=unknown
    if output="$(LC_ALL=C timeout --kill-after=1 3 npu-smi info -t device-share -i "$id" 2>&1)"; then
        status="$(sed -nE 's/^[[:space:]]*Device-share Status[[:space:]]*:[[:space:]]*(True|False)[[:space:]]*$/\1/p' <<< "$output" |
            paste -sd, -)"
    fi
    if [[ "$output" == *"does not support querying device-share"* ]]; then
        status=unsupported
    fi
    echo "[CI] NPU $id Device-share Status: ${status:-unknown}"
}

# A host-idle device may still return EBUSY to the container user.
# Print its physical ID only if that user can open it.
probe_container_device() {
    local id="$1"
    docker run --rm --network none --device "/dev/davinci$id" --entrypoint python3 "$image" -c '
import errno
import os
import sys

device = sys.argv[1]
try:
    fd = os.open("/dev/davinci" + device, os.O_RDONLY)
except OSError as error:
    if error.errno != errno.EBUSY:
        raise
    print(f"[CI] NPU {device} is busy inside the container", file=sys.stderr)
else:
    os.close(fd)
    print(device)
' "$id"
}

# Check again under the CI locks: external jobs do not use our flock files.
locked_devices_available() {
    local candidate_ids="$1" candidate_count="$2" current
    case "$selection_mode" in
        --healthy)
            (( ${#selected_devices[@]} == candidate_count )) || return 1
            current="$(bash ci/detect_npu.sh --healthy)" || return 1
            [[ "$current" == "$candidate_ids" ]]
            ;;
        --idle-healthy)
            current="$(bash ci/detect_npu.sh --idle-healthy)" || return 1
            grep -Fxq -- "${selected_devices[0]}" <<< "$current"
            ;;
    esac
}

acquire_npu_lock() {
    if ! command -v npu-smi >/dev/null 2>&1; then
        echo "[CI][ERROR] npu-smi is not available on host." >&2
        exit 1
    fi
    if ! command -v flock >/dev/null 2>&1; then
        echo "[CI][ERROR] flock is required for NPU locking." >&2
        exit 1
    fi

    local lock_dir="${CI_NPU_LOCK_DIR:-/tmp}"
    local lock_wait_seconds="${CI_NPU_LOCK_WAIT_SECONDS:-14400}"
    local lock_retry_seconds="${CI_NPU_LOCK_RETRY_SECONDS:-10}"
    local failed_rounds=0 max_rounds=20
    local -A share_status_logged=()
    local started_at="$SECONDS"
    local candidate_ids device_env usable
    echo "[CI] NPU selection: $selection_mode"
    mkdir -p "$lock_dir"

    while true; do
        local candidates=()
        candidate_ids="$(bash ci/detect_npu.sh "$selection_mode")"
        if [[ -n "$candidate_ids" ]]; then
            mapfile -t candidates <<< "$candidate_ids"
        elif [[ "$selection_mode" != --idle-healthy ]]; then
            echo "[CI][ERROR] No eligible NPU on host (selection: $selection_mode)." >&2
            exit 1
        fi

        local id
        for id in "${candidates[@]}"; do
            local candidate_lock="${lock_dir}/fla-npu-ci-npu-${id}.lock"
            local fd
            exec {fd}>"$candidate_lock"
            if flock -n "$fd"; then
                if [[ "$selection_mode" == --idle-healthy && "$probe_host_only" == false ]]; then
                    if [[ -z "${share_status_logged[$id]:-}" ]]; then
                        log_device_share_status "$id"
                        share_status_logged[$id]=1
                    fi
                    usable="$(probe_container_device "$id")" || return 1
                    if [[ "$usable" != "$id" ]]; then
                        exec {fd}>&-
                        continue
                    fi
                fi
                npu_lock_fds+=("$fd")
                selected_devices+=("$id")
                if [[ "$selection_mode" != --healthy ]]; then break; fi
            else
                exec {fd}>&-
                if [[ "$selection_mode" == --healthy ]]; then break; fi
            fi
        done
        if (( ${#selected_devices[@]} > 0 )) && locked_devices_available "$candidate_ids" "${#candidates[@]}"; then
            device_env="$(bash ci/detect_npu.sh --env-for "${selected_devices[0]}")"
            eval "$device_env"
            echo "[CI] Locked physical NPUs: ${selected_devices[*]}"
            return
        fi
        # Never hold a partial set while another CI job finishes.
        release_npu_lock

        if (( ++failed_rounds >= max_rounds )); then
            echo "[CI][ERROR] No available NPU after $failed_rounds selection rounds." >&2
            return 1
        fi
        local elapsed=$((SECONDS - started_at))
        if [[ "$lock_wait_seconds" != "0" && "$elapsed" -ge "$lock_wait_seconds" ]]; then
            echo "[CI][ERROR] Timed out waiting for an unlocked NPU after ${lock_wait_seconds}s." >&2
            exit 1
        fi
        echo "[CI] No available NPU in round $failed_rounds/$max_rounds; retrying in ${lock_retry_seconds}s."
        sleep "$lock_retry_seconds"
    done
}

trap cleanup_ci EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ "${1:-}" == --probe-preferred ]]; then
    if [[ "$full_resources" != true ]]; then
        echo "[CI][ERROR] Preferred runner does not match the configured IP list." >&2
        exit 1
    fi
    # Use the build's real lock files. The EXIT trap releases the set immediately.
    select_npu_policy --probe
    CI_NPU_LOCK_WAIT_SECONDS=1 CI_NPU_LOCK_RETRY_SECONDS=1 acquire_npu_lock
    exit 0
fi

if [[ -n "$timing_root" ]]; then
    if [[ "$timing_root" != /* ]]; then
        echo "[CI][ERROR] CI_TIMING_ROOT must be an absolute persistent directory." >&2
        exit 2
    fi
    timing_root="$(realpath -m "$timing_root")"
    for temporary_dir in "$repo_dir" /tmp "${TMPDIR:-/tmp}" "$host_tmpdir" "$cache_root"; do
        [[ -n "$temporary_dir" ]] || continue
        temporary_dir="$(realpath -m "$temporary_dir")"
        if [[ "$timing_root" == "$temporary_dir" || "$timing_root" == "$temporary_dir/"* ]]; then
            echo "[CI][ERROR] CI_TIMING_ROOT must be outside the workspace, tmp and cache." >&2
            exit 2
        fi
    done
    mkdir -p "$timing_root"
    timing_probe="$(mktemp "$timing_root/.write-check.XXXXXX")"
    rm -f "$timing_probe"
    echo "[CI] Persistent stage timing table: $timing_root/stage-timings.csv"
fi

if [[ "$require_preloaded_image" == "true" ]]; then
    if [[ "$rebuild_image" == "true" ]]; then
        echo "[CI][ERROR] CI_REBUILD_IMAGE=true conflicts with CI_REQUIRE_PRELOADED_IMAGE=true." >&2
        exit 2
    fi
    if ! docker image inspect "$image" >/dev/null 2>&1; then
        echo "[CI][ERROR] Required preloaded Docker image is missing: $image" >&2
        echo "[CI][ERROR] Build or load it during runner maintenance; CI will not build this image on demand." >&2
        exit 1
    fi
    echo "[CI] Using required preloaded Docker image: $image"
elif ! docker image inspect "$image" >/dev/null 2>&1 || [[ "$rebuild_image" == "true" ]]; then
    if [[ ! -f "$dockerfile" ]]; then
        echo "[CI][ERROR] Dockerfile does not exist: $dockerfile" >&2
        exit 1
    fi
    echo "[CI] Building Docker image: $image from $dockerfile"
    docker build -t "$image" -f "$dockerfile" .
fi

# NPU containers must use native user-space binaries on the selected runner.
# The same image tag can be preloaded independently on x64 and ARM64 A5 hosts.
host_arch="$(uname -m)"
case "$host_arch" in
    x86_64|amd64) image_arch=amd64 ;;
    aarch64|arm64) image_arch=arm64 ;;
    *)
        echo "[CI][ERROR] Unsupported host architecture: $host_arch; use an x64 or ARM64 runner." >&2
        exit 1
        ;;
esac
image_platform="$(docker image inspect --format '{{.Os}}/{{.Architecture}}' "$image")"
if [[ "$image_platform" != "linux/$image_arch" ]]; then
    echo "[CI][ERROR] Docker image $image uses $image_platform, but this $host_arch runner requires linux/$image_arch." >&2
    echo "[CI][ERROR] Build or load the matching native image during runner maintenance, then retry CI." >&2
    exit 1
fi
echo "[CI] Native Docker image verified: $image_platform (host: $host_arch)"

select_npu_policy
acquire_npu_lock

if [[ "${CI_REQUIRE_HEALTHY_NPU:-false}" == "true" && "${NPU_SELECTED_HEALTH:-}" != "OK" ]]; then
    echo "[CI][ERROR] Selected NPU ${NPU_SELECTED_DEVICE:-unknown} health is ${NPU_SELECTED_HEALTH:-unknown}." >&2
    exit 1
fi

device_args=()
compute_devices=(/dev/davinci[0-9]*)
if [[ "$selection_mode" == --idle-healthy ]]; then
    # A non-root process can fail ACL initialization while enumerating
    # any busy card. Expose only the selected compute device.
    compute_devices=()
    device_args+=(--device "/dev/davinci${selected_devices[0]}")
elif [[ "$full_resources" == true ]]; then
    compute_devices=("${selected_devices[@]/#//dev/davinci}")
fi
for dev in "${compute_devices[@]}" /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc; do
    if [[ -e "$dev" ]]; then
        device_args+=(--device "$dev")
    fi
done
if [[ "$selection_mode" != --idle-healthy && "${CI_DOCKER_PRIVILEGED:-true}" == "true" ]]; then
    device_args=(--privileged "${device_args[@]}")
fi

third_party_cache="${CI_THIRD_PARTY_CACHE:-$cache_root/third_party}"
gdr_accuracy_cache="${CI_GDR_ACCURACY_CACHE:-$cache_root/gdr_accuracy_golden}"
gdr_accuracy_cache_container="/workspace/gdr_accuracy_golden"
mkdir -p "$third_party_cache" "$gdr_accuracy_cache"

if [[ -z "$host_tmpdir" && "$container_tmpdir" == /tmp/* ]]; then
    host_tmpdir="$repo_dir/.ci-tmp/container-tmp"
fi
if [[ -n "$host_tmpdir" ]]; then
    if [[ "$container_tmpdir" != /* ]]; then
        echo "[CI][ERROR] CI_TMPDIR must be an absolute container path when CI_HOST_TMPDIR is set." >&2
        exit 2
    fi
    mkdir -p "$host_tmpdir"
    host_tmpdir="$(realpath "$host_tmpdir")"
    for protected_dir in / /tmp /home "${HOME:-/}" "$repo_dir" "$cache_root" "${TMPDIR:-/tmp}"; do
        protected_dir="$(realpath -m "$protected_dir")"
        if [[ "$protected_dir" == "$host_tmpdir" || "$protected_dir" == "$host_tmpdir/"* ]]; then
            echo "[CI][ERROR] CI_HOST_TMPDIR must be a dedicated temporary subdirectory." >&2
            exit 2
        fi
    done
fi

mount_args=(
    -v "$repo_dir:/workspace/repo"
    -v "$third_party_cache:/workspace/repo/third_party"
    -v "$gdr_accuracy_cache:$gdr_accuracy_cache_container"
    -w /workspace/repo
)
smoke_cache_args=()
# PRs only read the shared main cache, including during protected-workflow rollout.
# Only trusted cache-maintenance/model jobs may opt into writing this same directory.
reference_main="$cache_root/atk-reference/main"
if [[ "${NPU_CI_PR_NUMBER:-}" =~ ^[1-9][0-9]*$ ]]; then
    CI_CPU_REFERENCE_HOST_DIR=""
    CI_CPU_REFERENCE_HOST_BASE="$reference_main"
fi
if [[ -n "${CI_CPU_REFERENCE_HOST_DIR:-}" ]]; then
    if [[ "$(realpath -m "$CI_CPU_REFERENCE_HOST_DIR")" != "$(realpath -m "$reference_main")" ]]; then
        echo "[CI][ERROR] Persistent CPU references must use $reference_main" >&2
        exit 2
    fi
    mkdir -p "$reference_main"
    mount_args+=(-v "$reference_main:/ci-cpu-reference")
    smoke_cache_args+=(-e CI_CPU_REFERENCE_DIR=/ci-cpu-reference)
elif [[ -d "$reference_main" ]]; then
    mount_args+=(-v "$reference_main:/ci-cpu-reference-base:ro")
    smoke_cache_args+=(-e CI_CPU_REFERENCE_BASE=/ci-cpu-reference-base)
fi
runtime_image="$image"
if [[ -n "${CI_SMOKE_CACHE_HOST_DIR:-}" ]] && mkdir -p "$CI_SMOKE_CACHE_HOST_DIR"; then
    image_id="$(docker image inspect --format '{{.Id}}' "$image")" || image_id=""
    if [[ "$image_id" =~ ^sha256:[a-f0-9]{64}$ ]]; then
        runtime_image="$image_id"
        mount_args+=(-v "$CI_SMOKE_CACHE_HOST_DIR:/ci-smoke-cache")
        smoke_cache_args+=(-e CI_SMOKE_CACHE_DIR=/ci-smoke-cache -e CI_SMOKE_IMAGE_ID="$image_id"
                          -e CI_SMOKE_CACHE_DIRTY=/workspace/repo/.ci-tmp/smoke-cache-dirty)
    fi
fi
atk_smoke_ops=""
# The workflow supplies the first parent of the merge actually being tested.
# ops=... diagnostics only compile and do not enter the runtime stage.
atk_base="${CI_ATK_BASE_SHA:-${NPU_CI_BASE_SHA:-}}"
if [[ -n "$atk_base" && "${CI_STAGE:-all}" == "all" && -z "${CI_OPS:-}" ]]; then
    platform="${CI_ACCURACY_PLATFORM:?CI accuracy platform is required for ATK selection}"
    case "${platform,,}" in
        a2) atk_arch=arch22 ;;
        a5) atk_arch=arch35 ;;
        *) echo "[CI][ERROR] Unsupported ATK platform: $platform" >&2; exit 2 ;;
    esac
    atk_smoke_ops="$(python3 tests/atk/smoke/run.py affected --platform "$atk_arch" \
        --git-range "$atk_base" HEAD)"
    if [[ -n "$atk_smoke_ops" ]]; then
        echo "[CI][ATK] ${platform^^}: ${atk_smoke_ops//$'\n'/ }"
    else
        echo "[CI][ATK] No matching operator on ${platform^^}."
    fi
fi
if [[ -n "$host_tmpdir" ]]; then
    mount_args+=(-v "$host_tmpdir:$container_tmpdir")
fi
if [[ -n "$timing_root" ]]; then
    mount_args+=(-v "$timing_root:/ci-timings")
fi
for path in \
    /usr/local/dcmi \
    /usr/local/bin/npu-smi \
    /usr/local/Ascend/driver/lib64 \
    /usr/local/Ascend/driver/version.info \
    /etc/ascend_install.info; do
    if [[ -e "$path" ]]; then
        mount_args+=(-v "$path:$path")
    fi
done

visible_devices="$(IFS=,; echo "${selected_devices[*]}")"
container_selected_device="$NPU_SELECTED_DEVICE"
visibility_args=()
if [[ "$selection_mode" == --idle-healthy ]]; then
    # CANN and npu-smi number the isolated device nodes from zero.
    container_selected_device=0
    CI_CONTAINER_DEVICE=0
else
    visibility_args=(-e ASCEND_RT_VISIBLE_DEVICES="$visible_devices")
fi
echo "[CI] Running $container_name on NPU(s) $visible_devices (${NPU_SELECTED_NAME})"
echo "[CI] third_party cache: $third_party_cache"
echo "[CI] GDR accuracy golden cache: $gdr_accuracy_cache"
echo "[CI] container TMPDIR: ${CI_TMPDIR:-auto}"
if [[ -n "$host_tmpdir" ]]; then
    echo "[CI] container TMPDIR uses bind-mounted host storage"
fi

container_command=(bash ci/run_checks.sh)
if [[ -n "${CI_CONTAINER_COMMAND:-}" ]]; then
    container_command=(bash -lc "$CI_CONTAINER_COMMAND")
fi

container_id_dir="$(mktemp -d "${TMPDIR:-/tmp}/fla-npu-container.XXXXXX")"
docker run --rm \
    --cidfile "$container_id_dir/id" \
    --name "$container_name" \
    --network host \
    --ipc host \
    "${device_args[@]}" \
    "${mount_args[@]}" \
    "${smoke_cache_args[@]}" \
    "${visibility_args[@]}" \
    -e CI_ATK_DEVICE_COUNT="${#selected_devices[@]}" \
    -e NPU_SELECTED_DEVICE="$container_selected_device" \
    -e NPU_SELECTED_NAME="${NPU_SELECTED_NAME}" \
    -e NPU_SELECTED_HEALTH="${NPU_SELECTED_HEALTH}" \
    -e NPU_SELECTED_FREE="${NPU_SELECTED_FREE}" \
    -e NPU_SOC="${NPU_SOC}" \
    -e CI_CONTAINER_DEVICE="${CI_CONTAINER_DEVICE:-0}" \
    -e CI_MODE="${CI_MODE:-quick}" \
    -e CI_STAGE="${CI_STAGE:-all}" \
    -e CI_SOC="${CI_SOC:-${NPU_SOC}}" \
    -e CI_OPS="${CI_OPS:-}" \
    -e CI_ATK_BASE_SHA="$atk_base" \
    -e CI_ATK_SMOKE_OPS="$atk_smoke_ops" \
    -e CI_MODEL_PACKAGE_VERSION="${CI_MODEL_PACKAGE_VERSION:-}" \
    -e CI_MODEL_CHANNEL="${CI_MODEL_CHANNEL:-nightly}" \
    -e CI_MODEL_CACHE_MODE="${CI_MODEL_CACHE_MODE:-auto}" \
    -e CI_MODEL_CASE_TIMEOUT="${CI_MODEL_CASE_TIMEOUT:-3600}" \
    -e CI_JOBS="${CI_JOBS:-}" \
    -e CI_CPACK_JOBS="${CI_CPACK_JOBS:-}" \
    -e CI_FORCE_CLEAN_CACHE="${CI_FORCE_CLEAN_CACHE:-false}" \
    -e CI_LOG_CLEANUP_ENABLED="${CI_LOG_CLEANUP_ENABLED:-true}" \
    -e CI_LOG_RETENTION_DAYS="${CI_LOG_RETENTION_DAYS:-7}" \
    -e CI_LOG_CLEANUP_DIRS="${CI_LOG_CLEANUP_DIRS:-}" \
    -e CI_SEED_THIRD_PARTY="${CI_SEED_THIRD_PARTY:-true}" \
    -e CI_BUILD_TORCH_CUSTOM="${CI_BUILD_TORCH_CUSTOM:-false}" \
    -e CI_RUN_TORCH_TESTS="${CI_RUN_TORCH_TESTS:-false}" \
    -e CI_RUN_EXAMPLE_ST="${CI_RUN_EXAMPLE_ST:-true}" \
    -e CI_RUN_WHEEL_API_CHECK="${CI_RUN_WHEEL_API_CHECK:-false}" \
    -e CI_CHECK_TRITON_API="${CI_CHECK_TRITON_API:-false}" \
    -e CI_RUN_STANDALONE_WHEEL_LAYOUT_CHECK="${CI_RUN_STANDALONE_WHEEL_LAYOUT_CHECK:-false}" \
    -e CI_EXAMPLE_CASES_FILE="${CI_EXAMPLE_CASES_FILE:-ci/example_st_cases.json}" \
    -e CI_EXAMPLE_CASE_FILTER="${CI_EXAMPLE_CASE_FILTER:-}" \
    -e CI_ACCURACY_REPORT_FILE="${CI_ACCURACY_REPORT_FILE:-output/gdr_accuracy_report.json}" \
    -e CI_STAGE_REPORT_FILE="${CI_STAGE_REPORT_FILE:-.ci-tmp/npu-ci-stages.json}" \
    -e CI_STAGE_TIMING_FILE="${timing_root:+/ci-timings/stage-timings.csv}" \
    -e CI_ACCURACY_PLATFORM="${CI_ACCURACY_PLATFORM:-}" \
    -e CI_ACCURACY_HEAD_SHA="${CI_ACCURACY_HEAD_SHA:-${NPU_CI_TARGET_SHA:-}}" \
    -e CI_ACCURACY_RUN_ID="${CI_ACCURACY_RUN_ID:-${GITHUB_RUN_ID:-}}" \
    -e CI_ACCURACY_RUN_ATTEMPT="${CI_ACCURACY_RUN_ATTEMPT:-${GITHUB_RUN_ATTEMPT:-}}" \
    -e NPU_CI_TARGET_SHA="${NPU_CI_TARGET_SHA:-}" \
    -e GITHUB_RUN_ID="${GITHUB_RUN_ID:-}" \
    -e GITHUB_RUN_ATTEMPT="${GITHUB_RUN_ATTEMPT:-}" \
    -e GDR_ACCURACY_CACHE_DIR="$gdr_accuracy_cache_container" \
    -e CI_TEST_OP="${CI_TEST_OP:-}" \
    -e CI_TMPDIR="${CI_TMPDIR:-}" \
    -e CI_TMPDIR_CANDIDATES="${CI_TMPDIR_CANDIDATES:-}" \
    -e CI_TMPDIR_MIN_KB="${CI_TMPDIR_MIN_KB:-}" \
    -e FLA_NPU_SOC="${FLA_NPU_SOC:-${CI_SOC:-${NPU_SOC}}}" \
    -e FLA_NPU_LOCAL_VERSION="${FLA_NPU_LOCAL_VERSION:-}" \
    -e FLA_NPU_TORCH_VERSION="${FLA_NPU_TORCH_VERSION:-}" \
    -e FLA_NPU_CXX11_ABI="${FLA_NPU_CXX11_ABI:-}" \
    "$runtime_image" \
    "${container_command[@]}" &
docker_pid=$!
wait "$docker_pid"
