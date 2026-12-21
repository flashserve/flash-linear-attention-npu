# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Tianjin University, Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# the BSD 3-Clause License (the "License"). Please refer to the License for details.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
# -----------------------------------------------------------------------------------------------------------
add_op_to_compiled_list()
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

# CANN 8.5 separates digits when looking up ChunkGdn2Fwd in ACLNN.
# Keep the canonical file as well for newer runtimes and package tooling.
if(BUILD_OPEN_PROJECT AND NOT ENABLE_BUILT_IN)
    foreach(soc IN LISTS ASCEND_COMPUTE_UNIT)
        install(FILES ${ASCEND_BINARY_OUT_DIR}/${soc}/bin/chunk_gdn2_fwd.json
            DESTINATION packages/vendors/${VENDOR_NAME}_transformer/op_impl/ai_core/tbe/kernel/config/${soc}
            RENAME chunk_gdn_2_fwd.json OPTIONAL)
    endforeach()
endif()
