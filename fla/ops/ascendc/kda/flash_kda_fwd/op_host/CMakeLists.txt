# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Tianjin University, Ltd.
# Licensed under the BSD 3-Clause License.
# -----------------------------------------------------------------------------------------------------------
unset(flash_kda_fwd_depends CACHE)
add_op_to_compiled_list()
if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnInner PRIVATE
        flash_kda_fwd_def.cpp
    )
endif()

add_modules_sources(OPTYPE flash_kda_fwd ACLNNTYPE aclnn_inner)
add_ops_compile_options(
    OP_NAME FlashKdaFwd
    OPTIONS -O3 --cce-auto-sync=off
            -Wno-deprecated-declarations
)
