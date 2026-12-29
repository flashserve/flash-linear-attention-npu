# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Tianjin University, Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# the BSD 3-Clause License (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# -----------------------------------------------------------------------------------------------------------

add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE
        causal_conv1d_bwd_def.cpp
    )
    target_compile_definitions(op_host_aclnn PRIVATE
        ASCEND_SOC_VERSION="${ASCEND_COMPUTE_UNIT}"
    )
    add_ops_compile_options(
            OP_NAME CausalConv1dBwd
            OPTIONS --cce-auto-sync=off
                    -Wno-deprecated-declarations
    )
    if("${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend960dt")
        add_ops_compile_options(
            OP_NAME CausalConv1dBwd
            COMPUTE_UNIT Ascend960DT_968B7
            OPTIONS --cce-no-dcache-flush
        )
    endif()
endif()

add_modules_sources(OPTYPE causal_conv1d_bwd ACLNNTYPE aclnn)
