# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Tianjin University, Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# -----------------------------------------------------------------------------------------------------------
add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE
        chunk_kda_fwd_fused_def.cpp
    )
endif()

add_modules_sources(OPTYPE chunk_kda_fwd_fused ACLNNTYPE aclnn_exclude)

# The standalone chunk32 host adapter adds Exp to its executor. Link the
# installed SDK library because the generated opapi stub omits l0op::Exp.
if(TARGET cust_opapi)
    find_library(FLA_KDA_FUSED_OPAPI NAMES opapi_math opapi
        PATHS "${ASCEND_CANN_PACKAGE_PATH}/lib64"
        NO_DEFAULT_PATH)
    if(NOT FLA_KDA_FUSED_OPAPI)
        message(FATAL_ERROR "Missing CANN libopapi_math or libopapi for ChunkKdaFwdFused")
    endif()
    target_link_libraries(cust_opapi PRIVATE "${FLA_KDA_FUSED_OPAPI}")
endif()

add_ops_compile_options(
    OP_NAME ChunkKdaFwdFused
    OPTIONS --cce-auto-sync=off
            -Wno-deprecated-declarations
)
