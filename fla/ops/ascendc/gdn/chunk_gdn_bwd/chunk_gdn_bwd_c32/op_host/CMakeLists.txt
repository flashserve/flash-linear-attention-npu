# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Tianjin University, Ltd.
# Licensed under the BSD 3-Clause License.
# -----------------------------------------------------------------------------------------------------------
add_op_to_compiled_list()
if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE
        chunk_gdn_bwd_c32_def.cpp
    )
endif()

add_modules_sources(OPTYPE chunk_gdn_bwd_c32 ACLNNTYPE aclnn_exclude)
add_ops_compile_options(
    OP_NAME ChunkGdnBwdC32
    OPTIONS --cce-auto-sync=off
            -Wno-deprecated-declarations
            -I${CMAKE_CURRENT_SOURCE_DIR}/../../../common
)

# Installed kernels no longer share the source tree's gdn/common include path.
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../../../common/gdn_c32_products.h
    DESTINATION ${IMPL_INSTALL_DIR}/ascendc/chunk_gdn_bwd_c32)
