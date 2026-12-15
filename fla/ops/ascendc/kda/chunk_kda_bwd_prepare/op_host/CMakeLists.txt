# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Tianjin University, Ltd.
# Licensed under the BSD 3-Clause License.
# -----------------------------------------------------------------------------------------------------------
unset(chunk_kda_bwd_prepare_depends CACHE)
if("${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend910b" OR "${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend910_93")
    set(chunk_kda_bwd_prepare_depends
        "fla/ops/ascendc/kda/chunk_kda_bwd_finalize"
        CACHE STRING "A2/A3 Cube pipeline and packed metadata sources" FORCE)
endif()
add_op_to_compiled_list()
if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE
        chunk_kda_bwd_prepare_def.cpp
    )
endif()

add_modules_sources(OPTYPE chunk_kda_bwd_prepare ACLNNTYPE aclnn_exclude)
add_ops_compile_options(
    OP_NAME ChunkKdaBwdPrepare
    OPTIONS --cce-auto-sync=off
            -Wno-deprecated-declarations
)
