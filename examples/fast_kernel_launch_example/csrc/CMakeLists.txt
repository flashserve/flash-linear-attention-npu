# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# ----------------------------------------------------------------------------
# Adapted for flash-linear-attention-npu by Tianjin University.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

recursive_add_subdirectory()

# Compile the same sources standalone or as the four stages of the composite.
set(GDN_BWD_STAGES chunk_gdn_bwd_intra chunk_fwd_h chunk_gated_delta_rule_bwd_dhu
                   chunk_gated_delta_rule_bwd_finalize)
if(NPU_ARCH MATCHES "^(ascend910b|ascend910_93)$")
    set(GDN_ARCH dav-2201)
elseif(NPU_ARCH STREQUAL "ascend950")
    set(GDN_ARCH dav-3510)
else()
    return()
endif()
foreach(op IN LISTS GDN_BWD_STAGES ITEMS chunk_gated_delta_rule_bwd)
    if(NOT FAST_KERNEL_OP_NAME OR FAST_KERNEL_OP_NAME STREQUAL "chunk_gated_delta_rule_bwd"
       OR FAST_KERNEL_OP_NAME STREQUAL op)
        set(flags "--npu-arch=${GDN_ARCH} --cce-auto-sync=off")
        # DHU and Finalize also disable the end-of-kernel dcache flush on A5.
        if(NPU_ARCH STREQUAL "ascend950" AND op MATCHES "_bwd_(dhu|finalize)$")
            string(APPEND flags " --cce-no-dcache-flush")
        endif()
        add_sources("${flags}" ${op})
    endif()
endforeach()
