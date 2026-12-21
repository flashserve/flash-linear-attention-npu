# SPDX-License-Identifier: BSD-3-Clause
add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnInner PRIVATE
        vdn_forward_def.cpp
    )
endif()

add_modules_sources(OPTYPE vdn_forward ACLNNTYPE aclnn_inner)
add_ops_compile_options(
    OP_NAME VdnForward
    OPTIONS -DCATLASS_ARCH=2201
            -std=c++17
            -O2
            -Wno-deprecated-declarations
)
