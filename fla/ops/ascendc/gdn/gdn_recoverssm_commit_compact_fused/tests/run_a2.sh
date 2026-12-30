#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Run from a writable build directory after sourcing the CANN set_env.sh.
set -euo pipefail
: "${ASCEND_HOME_PATH:?source the CANN environment first}"
src="$(cd "$(dirname "$0")" && pwd)"
export TMPDIR="$PWD/tmp" ASCEND_WORK_PATH="$PWD" ASCEND_PROCESS_LOG_PATH="$PWD/log"
mkdir -p "$TMPDIR" "$ASCEND_PROCESS_LOG_PATH"
bisheng -x asc --npu-arch="${GDN_ARCH:-dav-2201}" -O2 -std=c++17 -fPIC -shared \
    "$src/launch.asc" -o kernel.so -L"$ASCEND_HOME_PATH/lib64" -lascendcl
g++ -O2 -std=c++17 -I"$ASCEND_HOME_PATH/include" "$src/device.cpp" ./kernel.so \
    -L"$ASCEND_HOME_PATH/lib64" -lascendcl -o smoke
./smoke "${@}"
