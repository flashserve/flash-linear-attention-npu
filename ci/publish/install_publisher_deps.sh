#!/usr/bin/env bash
set -euo pipefail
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
"$python" -m pip install --disable-pip-version-check --no-index --find-links "$wheels" -r "$requirements"
