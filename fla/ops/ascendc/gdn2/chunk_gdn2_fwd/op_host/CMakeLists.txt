# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Tianjin University, Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# the BSD 3-Clause License (the "License").
# -----------------------------------------------------------------------------------------------------------

add_op_to_compiled_list()

# Kernel source staging and filtered OPP builds must carry the reused helpers.
# The framework's dependency mechanism also includes their Host registrations.
set(chunk_gdn2_fwd_depends
    "fla/ops/ascendc/kda/chunk_kda_fwd;fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_h;fla/ops/ascendc/kda/chunk_kda_fwd_finalize;fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h"
    CACHE STRING "Source and operator dependencies for GDN2 forward" FORCE)

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE
        chunk_gdn2_fwd_def.cpp
    )
endif()

add_modules_sources(OPTYPE chunk_gdn2_fwd ACLNNTYPE aclnn_exclude)
# Host source files have no __NPU_ARCH__. Keep non-A3 packages on
# the original path; multi-target packages also check the actual SoC at runtime.
if("ascend910_93" IN_LIST ASCEND_COMPUTE_UNIT)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/chunk_gdn2_fwd_tiling.cpp
        TARGET_DIRECTORY ${OPHOST_NAME}_tiling_obj PROPERTIES
        COMPILE_DEFINITIONS GDN2_ENABLE_A3_MIXED)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/op_api/aclnn_chunk_gdn2_fwd.cpp
        TARGET_DIRECTORY ${OPHOST_NAME}_opapi_obj PROPERTIES
        COMPILE_DEFINITIONS GDN2_ENABLE_A3_MIXED)
endif()
add_ops_compile_options(
    OP_NAME ChunkGdn2Fwd
    OPTIONS --cce-auto-sync=off
            -Wno-deprecated-declarations
)
