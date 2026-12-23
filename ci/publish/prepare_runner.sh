#!/usr/bin/env bash
# Resolve the native image before publishing credentials or NPU devices are available.
set -euo pipefail
umask 077

# Cache publisher wheels per Python ABI. Keep the temporary directory and its trap local.
install_publisher_deps() (
    python=${1:?missing venv python}
    state=${2:?missing daily state directory}
    requirements=$(dirname "$0")/requirements-publish.txt
    abi=$("$python" -c 'import sysconfig; print(sysconfig.get_config_var("SOABI"))')
    checksum=$(sha256sum "$requirements")
    root="$state/cache/publisher/$abi"
    wheels="$root/${checksum%% *}"
    mkdir -p "$root"
    exec 9>"$root/.prepare.lock"
    flock 9
    if [[ ! -d "$wheels" ]]; then
        stage=$(mktemp -d "$root/.wheels.XXXXXXXX")
        trap 'rm -rf -- "$stage"' EXIT
        options=(--disable-pip-version-check --timeout 45 --retries 3
                 --index-url https://repo.huaweicloud.com/repository/pypi/simple)
        # Ubuntu 22.04 venvs use legacy setup.py for crcmod and need bdist_wheel.
        "$python" -m pip install "${options[@]}" wheel
        "$python" -m pip wheel "${options[@]}" --wheel-dir "$stage" -r "$requirements"
        (cd "$stage" && sha256sum -- *.whl > SHA256SUMS)
        mv -T "$stage" "$wheels"
        trap - EXIT
    fi
    (cd "$wheels" && sha256sum -c SHA256SUMS)
    "$python" -m pip install --disable-pip-version-check --ignore-installed --no-index --find-links "$wheels" -r "$requirements"
)

base=$(cd "$(dirname "$0")" && pwd -P)
arch=${DAILY_ARCH:?}
state="$HOME/.local/state/fla-daily"
case "$arch:$(uname -m)" in arm:aarch64|x86:x86_64) ;; *) echo "Wrong runner architecture: $arch" >&2; exit 2 ;; esac
[[ "$state" = /* ]] || { echo 'Use an absolute daily state path' >&2; exit 2; }
if [[ -n "${GITHUB_WORKSPACE:-}" ]]; then
    case "$(realpath -m "$state")/" in "$(realpath "$GITHUB_WORKSPACE")/"*) echo 'Daily state must live outside checkout' >&2; exit 2 ;; esac
fi
python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' || { echo 'Python 3.10+ required' >&2; exit 2; }
docker info >/dev/null
mkdir -p "$state/tmp"
exec 8>"$state/.prepare.lock"
flock 8
export TMPDIR="$state/tmp"

image=$(python3 "$base/build_env.py" "$arch" --runner)
selection=$(python3 "$base/nightly_cann.py" "$arch" "$image")
read -r id version <<< "$selection"
docker run --rm -i --network none --entrypoint python3 "$id" - inspect "$(uname -m)" "$version" < "$base/build_env.py"

python="$state/venv/bin/python"
if python3 -c 'import ensurepip' 2>/dev/null; then
    python3 -m venv "$state/venv"
    install_publisher_deps "$python" "$state"
else
    # Minimal Ubuntu hosts ship pip separately from ensurepip.
    python3 -m venv --without-pip "$state/venv"
    pipdir=$(python3 -c 'import pathlib, pip; print(pathlib.Path(pip.__file__).resolve().parents[1])')
    PYTHONPATH="$pipdir" install_publisher_deps "$python" "$state"
fi
"$python" -I -c 'from obs import ObsClient'
{
    echo "FLA_PKG_RUN_ROOT=$state"
    echo "FLA_PKG_BUILD_JOBS=$(nproc)"
    echo "FLA_PKG_DOCKER_IMAGE=$id"
    echo "FLA_PKG_X86_DOCKER_IMAGE=$id"
    echo "TMPDIR=$state/tmp"
} >> "$GITHUB_ENV"
echo "Native runner ready: $arch CANN $version $id"
