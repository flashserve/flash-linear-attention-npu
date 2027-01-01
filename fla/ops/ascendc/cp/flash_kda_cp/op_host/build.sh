#!/usr/bin/env bash
# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
# Standalone A3 operator. Build out of tree with the active CANN toolchain.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
sdk=${ASCEND_HOME_PATH:?source the CANN environment}
shmem=${SHMEM_ROOT:?set SHMEM_ROOT to the SHMEM v1.7.0 build}
out=${1:?provide an output directory}
mkdir -p "$out/include" "$out/lib"
cd "$out"
prepare="$here/../op_kernel/prepare"
# Base and helper bank counts describe fixed GM layout, not active cores.
defs=(-DFLA_CP_GATE_VARIANT=2 -DFLA_CP_BASE_BANKS=16 -DFLA_CP_HELPER_BANKS=8 -DFLA_CP_RESIDENT_TILES=128
      -DFLA_CP_SCAN_VARIANT_ID=2 -DFLA_CP_CUT_PARTS=2 -DFLA_CP_SCAN_PIPELINE=2 -DFLA_CP_LOCAL_X=1
      -DFLA_CP_SESSION -DFLA_CP_MIX -DFLA_CP_DYNAMIC -DFLA_CP_BF16_SUMMARY -DFLA_CP_OVERLAP -DFLA_CP_OVERLAP_SCAN
      -DFLA_CP_FAMILY -DFLA_CP_PAIR -DFLA_CP_COLUMNS)
flags=(-std=c++17 -O2 -fPIC)
compile_variant() {
    bisheng "${defs[@]}" "${flags[@]}" -I"$prepare" -xasc --npu-arch=dav-2201 \
    --cce-auto-infer-kernel-type=false -Wno-macro-redefined -Wno-ignored-attributes \
    -I"$shmem/include" -I"$shmem/src" -I"$shmem/src/device" -I"$sdk/include" \
    -I"$sdk/aarch64-linux/tikcpp/tikcfw" -I"$sdk/aarch64-linux/tikcpp/tikcfw/impl" \
    -I"$sdk/aarch64-linux/tikcpp/tikcfw/interface" -DFFTS_CONFIG=1 \
    -c "$@"
}
objects=()
pids=()
manifest=$(python3 "$here/variants.py")
while read -r assisted route mode; do
    obj="variant_${assisted}_${route}_${mode}.o"
    mr=0
    ragged=0
    opts=()
    if [[ $route == SLICE ]]; then opts+=(-DFLA_CP_ZIGZAG -DFLA_CP_SLICE -DFLA_CP_SCAN_VARIANT); fi
    if [[ $route == ZIGZAG* ]]; then opts+=(-DFLA_CP_ZIGZAG -DFLA_CP_SCAN_VARIANT); fi
    if [[ $route != DIRECT ]]; then opts+=(-DFLA_CP_GROUP_POLL); fi
    if [[ $route == SCAN ]]; then opts+=(-DFLA_CP_SCAN_VARIANT); fi
    if [[ $mode == multi ]]; then
        mr=1
    elif [[ $mode == ragged ]]; then
        ragged=1
        opts+=(-DFLA_CP_RAGGED -DFLA_CP_OUTLINE_PREPARE)
    elif [[ $route == PAIRED || $route == COLUMNS ]]; then
        opts+=(-DFLA_CP_ALIGNED_PREPARE)
        if [[ $route == PAIRED && $assisted == 0 ]]; then opts+=(-DFLA_CP_OUTLINE_PREPARE); fi
    fi
    compile_variant "${opts[@]}" -DFLASH_KDA_CP_ASSISTED="$assisted" -DFLASH_KDA_CP_VARIANT="FLASH_KDA_CP_$route" \
        -DFLASH_KDA_CP_RAGGED="$ragged" -DFLASH_KDA_CP_MULTI_ROOT="$mr" \
        "$here/launch_variant.cpp" -o "$obj" &
    pids+=("$!")
    objects+=("$obj")
done <<< "$manifest"
compile_variant -DFLA_CP_EXTENDED -DFLA_CP_ZIGZAG -DFLA_CP_GROUP_POLL -DFLA_CP_OUTLINE_PREPARE \
    -DFLA_CP_SEPARATE_VARIANTS "$here/launch_extended.cpp" -o extended.o &
objects+=(extended.o)
pids+=("$!")
compile_variant -DFLA_CP_EXTENDED -DFLA_CP_IO -DFLA_CP_ZIGZAG -DFLA_CP_GROUP_POLL -DFLA_CP_OUTLINE_PREPARE \
    -DFLA_CP_SEPARATE_VARIANTS "$here/launch_extended.cpp" -o io.o &
objects+=(io.o)
pids+=("$!")
compile_variant -DFLA_CP_EXTENDED -DFLA_CP_IO -DFLA_CP_SEGMENTS -DFLA_CP_ZIGZAG -DFLA_CP_GROUP_POLL -DFLA_CP_OUTLINE_PREPARE \
    -DFLA_CP_SEPARATE_VARIANTS "$here/launch_extended.cpp" -o segments.o &
objects+=(segments.o)
pids+=("$!")
compile_variant -DFLA_CP_EXTENDED -DFLA_CP_IO -DFLA_CP_PACKED -DFLA_CP_ZIGZAG -DFLA_CP_GROUP_POLL -DFLA_CP_OUTLINE_PREPARE \
    -DFLA_CP_SEPARATE_VARIANTS "$here/launch_extended.cpp" -o packed.o &
objects+=(packed.o)
pids+=("$!")
compile_variant -DFLA_CP_SEPARATE_VARIANTS "$here/launch.cpp" -o launch.o &
pids+=("$!")
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if ((failed)); then exit 1; fi
for unit in plan op_api/flash_kda_cp op_api/aclnn_flash_kda_cp_fwd; do
    "${CXX:-g++}" "${flags[@]}" -D_GLIBCXX_USE_CXX11_ABI=0 -ffp-contract=off -I"$sdk/include/aclnn" -I"$sdk/include" -I"$here" \
        -c "$here/$unit.cpp" -o "${unit##*/}.o"
done
bisheng -shared --cce-fatobj-link --npu-arch=dav-2201 launch.o "${objects[@]}" plan.o flash_kda_cp.o aclnn_flash_kda_cp_fwd.o \
    -L"$shmem/build/lib" -L"$sdk/lib64" -lshmem -lshmem_utils -lascendcl -lruntime -lnnopbase -lopapi \
    -lstdc++ -lm -ldl -lpthread -Wl,--version-script="$here/exports.map" \
    -o lib/libflash_kda_cp.so
cp "$here/op_api/"*.h include/
