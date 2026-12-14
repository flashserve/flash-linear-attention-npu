#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
out=$(mkdir -p "$1" && cd "$1" && pwd)
cmake -S "$src" -B "$out/build"
cmake --build "$out/build" -j2
mkdir -p "$2/manual_tiling"
cp "$out/build/libvdn_dynamic_device.so" "$2/"
nm -D --defined-only "$out/build/libvdn_dynamic_device.so" | grep ' vdn_dynamic_forward$' >/dev/null
grep "^Version=" "$ASCEND_HOME_PATH/compiler/version.info" > "$2/manual_tiling/frontend.version"
