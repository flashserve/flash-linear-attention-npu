# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Tianjin University, Ltd.
# Licensed under the BSD 3-Clause License.
# -----------------------------------------------------------------------------------------------------------
unset(chunk_kda_bwd_recompute_depends CACHE)
if("${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend910b" OR "${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend910_93")
    set(chunk_kda_bwd_recompute_depends
        "fla/ops/ascendc/kda/chunk_kda_bwd_finalize"
        CACHE STRING "A2/A3 Cube pipeline and shared backward math headers" FORCE)
endif()
add_op_to_compiled_list()
if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE
        chunk_kda_bwd_recompute_def.cpp
    )
endif()

add_modules_sources(OPTYPE chunk_kda_bwd_recompute ACLNNTYPE aclnn_exclude)
add_ops_compile_options(
    OP_NAME ChunkKdaBwdRecompute
    OPTIONS --cce-auto-sync=off
            -Wno-deprecated-declarations
)
if("${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend950")
    add_ops_compile_options(
        OP_NAME ChunkKdaBwdRecompute
        --cce-auto-sync=off
        COMPUTE_UNIT Ascend950PR_9599
        OPTIONS -mllvm -cce-aicore-dcci-before-kernel-end=false
    )
endif()

if("${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend960dt")
    add_ops_compile_options(
        OP_NAME ChunkKdaBwdRecompute
        COMPUTE_UNIT Ascend960DT_968B7
        OPTIONS --cce-no-dcache-flush
    )
endif()
