/**
 * Copyright (c) 2025 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file causal_conv1d.cpp
 * \brief CausalConv1d kernel entry functions.
 */

// Arch selection happens here so the shared headers stay arch-agnostic. The
// arch header defines the layout macros consumed by causal_conv1d_tiling_data.h
// and provides the CausalConv1dArch hooks the shared code calls.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
#define K_MAX_SHAPE_DIM 0
#include "arch92/causal_conv1d_arch92.h"
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "arch35/causal_conv1d_regbase.h"
#endif

#include "causal_conv1d_fn.h"
#include "causal_conv1d_update.h"

namespace {

template <typename T, uint32_t runModeKey, uint32_t widthKey, uint32_t strideKey>
__aicore__ inline void RunCausalConv1d(GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR convStates,
                                       GM_ADDR queryStartLoc, GM_ADDR cacheIndices, GM_ADDR hasInitialState,
                                       GM_ADDR numAcceptedTokens, GM_ADDR y, GM_ADDR workspace,
                                       const CausalConv1dTilingData *tilingData, AscendC::TPipe *pipe)
{
    if constexpr (runModeKey == CAUSAL_CONV1D_TPL_RUN_MODE_FN) {
        NsCausalConv1d::RunCausalConv1dFn<T, widthKey>(
            x, weight, bias, convStates, queryStartLoc, cacheIndices, hasInitialState, numAcceptedTokens, y, workspace,
            tilingData, pipe);
    } else {
        NsCausalConv1d::RunCausalConv1dUpdate<T, strideKey>(
            x, weight, bias, convStates, queryStartLoc, cacheIndices, hasInitialState, numAcceptedTokens, y, workspace,
            tilingData, pipe);
    }
}

}

template <uint32_t runModeKey, uint32_t widthKey, uint32_t strideKey>
__global__ __aicore__ void causal_conv1d(GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR convStates,
                                         GM_ADDR queryStartLoc, GM_ADDR cacheIndices, GM_ADDR hasInitialState,
                                         GM_ADDR numAcceptedTokens, GM_ADDR queryStartLocCpu, GM_ADDR cacheIndicesCpu,
                                         GM_ADDR hasInitialStateCpu, GM_ADDR numAcceptedTokensCpu, GM_ADDR y,
                                         GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(CausalConv1dTilingData);
    AscendC::TPipe pipe;
    GET_TILING_DATA(tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    GM_ADDR userWorkspace = workspace;
    if (workspace != nullptr) {
        userWorkspace = AscendC::GetUserWorkspace(workspace);
    }

    GM_ADDR resolvedQueryStartLoc =
        (tilingData.queryStartLocUseCpu != 0) ? queryStartLocCpu : queryStartLoc;
    GM_ADDR resolvedCacheIndices =
        (tilingData.cacheIndicesUseCpu != 0) ? cacheIndicesCpu : cacheIndices;
    GM_ADDR resolvedHasInitialState =
        (tilingData.hasInitialStateUseCpu != 0) ? hasInitialStateCpu : hasInitialState;
    GM_ADDR resolvedNumAcceptedTokens =
        (tilingData.numAcceptedTokensUseCpu != 0) ? numAcceptedTokensCpu : numAcceptedTokens;

    RunCausalConv1d<DTYPE_X, runModeKey, widthKey, strideKey>(
        x, weight, bias, convStates, resolvedQueryStartLoc, resolvedCacheIndices, resolvedHasInitialState,
        resolvedNumAcceptedTokens, y, userWorkspace, &tilingData, &pipe);
}
