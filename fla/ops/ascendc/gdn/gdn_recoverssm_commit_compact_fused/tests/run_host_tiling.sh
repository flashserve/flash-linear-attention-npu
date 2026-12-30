#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# After sourcing CANN set_env.sh, run bash run_host_tiling.sh [device].
set -euo pipefail
cann=${ASCEND_HOME_PATH:?source the CANN environment first}
src="$(cd "$(dirname "$0")" && pwd)"
build="$(mktemp -d)"
trap 'rm -f "$build/host_tiling" "$build/host.log"; rmdir "$build"' EXIT
"${HOST_CXX:-g++}" -std=c++17 -O0 -D_GLIBCXX_USE_CXX11_ABI=0 \
    -I"$cann/include" -I"$cann/include/tiling" -I"$cann/pkg_inc" -I"$cann/$(uname -m)-linux/pkg_inc" \
    "$src/host_tiling.cpp" -L"$cann/lib64" -lascendcl -lplatform -lregister -ltiling_api -lruntime \
    -lmetadef -lopp_registry -lunified_dlog -lc_sec -o "$build/host_tiling"
ASCEND_SLOG_PRINT_TO_STDOUT=1 ASCEND_GLOBAL_LOG_LEVEL=3 \
    "$build/host_tiling" "${1:-0}" 2>&1 | tee "$build/host.log"

# Associate native CANN diagnostics with the exact descriptor that triggered them.
awk '
    /^CASE / { id = $2; line = "" }
    /Parameter .*GdnRecoverssmCommitCompactFused/ { line = $0 }
    /^PASS / {
        if (id == "nd_56" || id == "near_limit") ok = (line == "")
        else if (id == "capacity") ok = line ~ /55 bytes.*56 bytes/
        else if (id == "overflow") ok = line ~ /convstates.*2305843009213693951/
        else if (id == "plan") ok = line ~ /state_indices.*ND/
        else if (id == "second_layer") ok = line ~ /state.*layer 1.*ND/
        else ok = line ~ /state.*layer 0.*ND/
        if (!ok || id != $2) { print "Unexpected diagnostic for", id; bad = 1 }
        count++
    }
    END { exit (bad || count != 9) }
' "$build/host.log"
