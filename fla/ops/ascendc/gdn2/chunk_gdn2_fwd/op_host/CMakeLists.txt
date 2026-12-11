# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Tianjin University, Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# the BSD 3-Clause License (the "License").
# -----------------------------------------------------------------------------------------------------------

add_op_to_compiled_list()

# Kernel source staging and filtered OPP builds must carry the reused helpers.
# The framework's dependency mechanism also includes their Host registrations.
set(chunk_gdn2_fwd_depends
    "fla/ops/ascendc/gdn2/chunk_gdn2_fwd_prepare;fla/ops/ascendc/kda/chunk_kda_fwd;fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_h;fla/ops/ascendc/kda/chunk_kda_fwd_finalize;fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h"
    CACHE STRING "Source and operator dependencies for GDN2 forward" FORCE)

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE
        chunk_gdn2_fwd_def.cpp
    )
endif()

add_modules_sources(OPTYPE chunk_gdn2_fwd ACLNNTYPE aclnn_exclude)
add_ops_compile_options(
    OP_NAME ChunkGdn2Fwd
    OPTIONS --cce-auto-sync=off
            -Wno-deprecated-declarations
)
