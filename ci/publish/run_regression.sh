#!/usr/bin/env bash
# The container sees only the selected devices, the checkout, one wheel and the report directory.
set -euo pipefail

if [[ ${1:-} == inside ]]; then
    trap 'chown -R "$3" /reports' EXIT
    set +u
    for script in /usr/local/Ascend/cann/set_env.sh /usr/local/Ascend/ascend-toolkit/latest/set_env.sh /usr/local/Ascend/ascend-toolkit/set_env.sh; do
        if [[ -f "$script" ]]; then source "$script"; break; fi
    done
    set -u
    if [[ -x /opt/daily-atk/bin/atk ]]; then
        export PATH="/opt/daily-atk/bin:$PATH"
    fi
    source ci/publish/install_wheel.sh
    install_local_wheel /reports/wheel.json /wheel /reports/installed.json
    python3 ci/publish/regression.py run "$2"
    exit
fi

case "$DAILY_ARCH" in
    arm) soc=ascend910b ;;
    x86) soc=ascend950 ;;
    *) echo "Unsupported daily architecture: $DAILY_ARCH" >&2; exit 2 ;;
esac
mkdir -p "$REPORTS"
exec > >(tee "$REPORTS/runner.log") 2>&1
wheel=$(python3 ci/publish/regression.py prepare)
echo "ATK wheel: ${wheel##*/}"
ref=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["image"])' "$REPORTS/wheel.json")
image=$(docker image inspect --format '{{.Id}}' "$ref")
echo "ATK image: $image"
name="fla-daily-atk-$GITHUB_RUN_ID-$DAILY_ARCH-$$"
atk_dir=
cleanup() {
    docker rm -f "$name" >/dev/null 2>&1 || true
    if [[ -n "$atk_dir" ]]; then rm -rf -- "$atk_dir"; fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# Only the installer may use the network. It has no devices, checkout or credentials.
args=()
if ! docker run --rm -i --network none --entrypoint bash "$image" \
    -ec 'command -v atk >/dev/null && python3 -' < ci/atk_release.py; then
    echo "Preparing the pinned ATK release in a temporary environment before locking devices"
    # An empty Docker volume is root-owned. The CI account needs a writable venv.
    atk_dir=$(mktemp -d "${RUNNER_TEMP:-/tmp}/daily-atk.XXXXXXXX")
    docker run --rm -i --network host --user "$(id -u):$(id -g)" -e HOME=/tmp \
        -v "$atk_dir:/opt/daily-atk" \
        -e PIP_INDEX_URL=https://repo.huaweicloud.com/repository/pypi/simple \
        --entrypoint bash "$image" -ec '
            python3 -m venv --system-site-packages --without-pip /opt/daily-atk
            /opt/daily-atk/bin/python3 - --install
        ' < ci/atk_release.py
    args+=(-v "$atk_dir:/opt/daily-atk:ro")
fi

mkdir -p "$CI_NPU_LOCK_DIR"
devices=()
# Share PR CI locks and only expose idle devices. CANN numbers the isolated nodes from zero.
for attempt in {1..20}; do
    candidates=$(bash ci/detect_npu.sh --candidates)
    for id in $candidates; do
        limited=false
        if [[ "$RUNNER_NAME" == fla-npu-a2-179-176-3-3 || "$RUNNER_NAME" == fla-npu-a2-179-176-2-3 ]]; then
            [[ "$id" == 3 || "$id" == 4 ]] || continue
            limited=true
        fi
        exec {fd}>"$CI_NPU_LOCK_DIR/fla-npu-ci-npu-$id.lock"
        if flock -n "$fd"; then
            status=$(bash ci/detect_npu.sh --env-for "$id")
            if grep -qx "NPU_SOC=$soc" <<< "$status" && grep -qx NPU_SELECTED_FREE=1 <<< "$status" &&
                { grep -qx NPU_SELECTED_HEALTH=OK <<< "$status" ||
                  { [[ "$limited" == true ]] && grep -qx NPU_SELECTED_HEALTH=Warning <<< "$status"; }; }; then
                devices+=("$id")
                args+=(--device "/dev/davinci$id")
                if (( ${#devices[@]} == 2 )); then break; fi
                continue
            fi
        fi
        exec {fd}>&-
    done
    if (( ${#devices[@]} )); then break; fi
    sleep 10
done
if (( ! ${#devices[@]} )); then echo "::error::No idle $soc device on $RUNNER_NAME"; exit 1; fi
echo "Locked $soc devices: ${devices[*]}"
for dev in /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc; do
    if [[ -e "$dev" ]]; then args+=(--device "$dev"); fi
done
for path in /usr/local/dcmi /usr/local/bin/npu-smi /usr/local/Ascend/driver/lib64 \
            /usr/local/Ascend/driver/version.info /etc/ascend_install.info; do
    if [[ -e "$path" ]]; then args+=(-v "$path:$path:ro"); fi
done
cache="$CI_CACHE_ROOT/atk-reference/main"
if [[ -d "$cache" ]]; then args+=(-v "$cache:/references:ro" -e CI_CPU_REFERENCE_BASE=/references); fi
docker run --rm --name "$name" --network none --shm-size=16g "${args[@]}" \
    -e CI_ACCURACY_RUN_ID="$GITHUB_RUN_ID" -e CI_ACCURACY_RUN_ATTEMPT="${GITHUB_RUN_ATTEMPT:-1}" \
    -v "$PWD/examples:/repo/examples:ro" \
    -v "$PWD/ci:/repo/ci:ro" -v "$PWD/tests/atk/smoke:/repo/tests/atk/smoke:ro" \
    -v "$wheel:/wheel/${wheel##*/}:ro" -v "$REPORTS:/reports" -w /repo \
    --entrypoint bash "$image" ci/publish/run_regression.sh inside "${#devices[@]}" "$(id -u):$(id -g)" &
wait "$!"
