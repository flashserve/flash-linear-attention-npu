# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Tianjin University, Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# -----------------------------------------------------------------------------------------------------------

add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE
        recurrent_kda_def.cpp
    )
endif()

add_modules_sources(OPTYPE recurrent_kda ACLNNTYPE aclnn_exclude)
add_ops_compile_options(
    OP_NAME RecurrentKda
    OPTIONS -Wno-deprecated-declarations
)

if("${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend910b" OR "${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend910_93")
    add_ops_compile_options(
        OP_NAME RecurrentKda
        OPTIONS --cce-auto-sync=off
    )
endif()

if("${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend950")
    add_ops_compile_options(
        OP_NAME RecurrentKda
        OPTIONS --cce-auto-sync=off
                -mllvm -cce-aicore-jump-expand=false
    )
endif()

if("${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend960dt")
    add_ops_compile_options(
        OP_NAME RecurrentKda
        COMPUTE_UNIT Ascend960DT_968B7
        OPTIONS --cce-auto-sync=off
                --cce-no-dcache-flush
    )
endif()

if (BUILD_OPS_RTY_KERNEL) # 回黄kernel
    add_ops_compile_options(
        OP_NAME RecurrentKda
        OPTIONS --cce-auto-sync=off
                -Werror
    )
    if("${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend950")
        add_ops_compile_options(
            OP_NAME RecurrentKda
            OPTIONS -mllvm -cce-aicore-dcci-before-kernel-end=false
        )
    endif()
endif()
