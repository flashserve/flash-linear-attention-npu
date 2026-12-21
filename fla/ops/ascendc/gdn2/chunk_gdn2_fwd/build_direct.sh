#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Source CANN set_env.sh first. Usage: ./build_direct.sh a3|a5 OUTPUT_DIR [CATLASS_INCLUDE]
# launch(stream, buffers, sequence_count, length, heads, scale, lower_bound)
# BF16 BSND, K=V=128, C64. Packed inputs use int64 cumulative lengths.
# buffers: q, k, v, g(fp32), b, w, A_log(fp32), dt_bias(fp32), cu_seqlens or
# nullptr, output, optional final state(fp32 VK), optional chunk states(BF16 VK),
# reserved trace pointer (nullptr), and A3-only scratch (24*51200 floats).
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
out=${2:?Specify an output directory}
flags=()
case "${1:-}" in
    a3)
        arch=dav-2201
        ;;
    a5)
        arch=dav-3510
        include=${3:?Specify the CATLASS include directory}
        flags=(-DCATLASS_ARCH=3510 -I"$include")
        ;;
    *)
        echo "Usage: $0 a3|a5 OUTPUT_DIR [CATLASS_INCLUDE]" >&2
        exit 2
        ;;
esac
mkdir -p "$out"
name="chunk_gdn2_fwd_$1"
bisheng -x asc --npu-arch="$arch" --cce-auto-sync=off -O3 -fPIC -I"$src" "${flags[@]}" \
    -c "$src/op_kernel/$name.cpp" -o "$out/$name.o"
bisheng -shared "$out/$name.o" -lascendcl -o "$out/$name.so"
