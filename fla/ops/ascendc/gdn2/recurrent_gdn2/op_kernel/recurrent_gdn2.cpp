/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file recurrent_gdn2.cpp
 * \brief Thin kernel entry for `recurrent_gdn2` (Ascend 950 only).
 */
#include "recurrent_gdn2_tiling_key.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "arch35/recurrent_gdn2.h"
#else
#error "recurrent_gdn2 only supports Ascend 950 (dav-3510)."
#endif

#include "recurrent_gdn2_tiling_data.h"

using namespace AscendC;
using namespace RecurrentGdn2;

#ifndef TORCH_MODE
template <uint32_t KERNEL_MODE>
__global__ __aicore__ void recurrent_gdn2(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR g, GM_ADDR b, GM_ADDR w,
    GM_ADDR initialState, GM_ADDR cuSeqlens, GM_ADDR ssmStateIndices, GM_ADDR aLog,
    GM_ADDR dtBias, GM_ADDR numAcceptedTokens, GM_ADDR attnOut, GM_ADDR stateOut,
    GM_ADDR finalStateOut, GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    (void)workspaceGM;
    REGISTER_TILING_DEFAULT(RecurrentGdn2TilingData);
    GET_TILING_DATA(tilingData, tilingGM);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    using StateType = typename std::conditional<(KERNEL_MODE & 4u) != 0u, float, bfloat16_t>::type;
    using GateType = typename std::conditional<(KERNEL_MODE & 2u) != 0u, float, bfloat16_t>::type;
    using BwType = typename std::conditional<(KERNEL_MODE & 1u) != 0u, float, bfloat16_t>::type;
    Gdn2Kernel<StateType, GateType, BwType> op(&tilingData);
    op.Init(query, key, value, g, b, w, initialState, cuSeqlens, ssmStateIndices, aLog,
            dtBias, numAcceptedTokens, attnOut, stateOut, finalStateOut);
    op.Process();
}
#endif
