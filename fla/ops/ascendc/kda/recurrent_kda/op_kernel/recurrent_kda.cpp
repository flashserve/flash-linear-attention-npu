/**
 * Copyright (c) 2025-2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file recurrent_kda.cpp
 * \brief
 */
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
#include "arch92/recurrent_kda.h"
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "arch35/recurrent_kda.h"
#else
#include "recurrent_kda.h"
#include "arch22/short/short_engine.inc"
#include "arch22/short/decode_engine.inc"
#endif
#include "recurrent_kda_tiling_data.h"
#include "recurrent_kda_tiling_key.h"


using namespace AscendC;
using namespace RecurrentKda;


template <uint32_t KERNEL_MODE>
__global__ __aicore__ void
recurrent_kda(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR gate, GM_ADDR beta, GM_ADDR initialState,
              GM_ADDR cuSeqlens, GM_ADDR ssmStateIndices, GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR numAcceptedTokens,
              GM_ADDR out, GM_ADDR initialStateOut, GM_ADDR finalState, GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    REGISTER_TILING_DEFAULT(RecurrentKdaTilingData);
    GET_TILING_DATA(tilingData, tilingGM);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GM_ADDR stateOutput = tilingData.inplaceFinalState == 1 ? initialStateOut : finalState;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
    if constexpr (KERNEL_MODE <= RKDA_TPL_K_FIRST_FUSED) {
        // A6 的 arch92 引擎自行管理静态 UB 和同步资源，V=256 在引擎内按 DIM 切片。
        InitSocState();
        constexpr bool stateVFirst = KERNEL_MODE == RKDA_TPL_V_FIRST || KERNEL_MODE == RKDA_TPL_V_FIRST_FUSED;
        constexpr bool fusedMode = KERNEL_MODE == RKDA_TPL_V_FIRST_FUSED || KERNEL_MODE == RKDA_TPL_K_FIRST_FUSED;
        RecurrentKdaA6::RecurrentKdaA6Engine<DTYPE_INITIAL_STATE, DTYPE_GATE, DTYPE_BETA,
            stateVFirst, fusedMode> op(&tilingData);
        op.Init(query, key, value, gate, beta, initialState, cuSeqlens, ssmStateIndices,
            aLog, dtBias, numAcceptedTokens, out, stateOutput);
        op.Process();
    }
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    if constexpr (KERNEL_MODE <= RKDA_TPL_K_FIRST_FUSED) {
        // Static Tensor programming owns UB and synchronization without a TPipe.
        InitSocState();
        constexpr bool stateVFirst = KERNEL_MODE != RKDA_TPL_K_FIRST && KERNEL_MODE != RKDA_TPL_K_FIRST_FUSED;
        constexpr bool fusedMode = KERNEL_MODE == RKDA_TPL_V_FIRST_FUSED || KERNEL_MODE == RKDA_TPL_K_FIRST_FUSED;
        RecurrentKdaStand::RecurrentKdaEngine<DTYPE_INITIAL_STATE, DTYPE_GATE, DTYPE_BETA,
            stateVFirst, fusedMode> op(&tilingData);
        op.Init(query, key, value, gate, beta, initialState, cuSeqlens, ssmStateIndices,
            aLog, dtBias, numAcceptedTokens, out, stateOutput);
        op.Process();
    }
#else
    if constexpr (KERNEL_MODE == RKDA_TPL_V_FIRST || KERNEL_MODE == RKDA_TPL_K_FIRST) {
        if constexpr (std::is_same<DTYPE_INITIAL_STATE, float>::value &&
                      std::is_same<DTYPE_GATE, float>::value &&
                      std::is_same<DTYPE_BETA, DTYPE_QUERY>::value) {
            RecurrentKdaArch22::ShortCompactEngine<
                DTYPE_QUERY, DTYPE_ATTN_OUT, KERNEL_MODE == RKDA_TPL_V_FIRST> eng;
            eng.Run(query, key, value, gate, beta, initialState, cuSeqlens, ssmStateIndices,
                    numAcceptedTokens, out, stateOutput, tilingData);
        }
    } else if constexpr (KERNEL_MODE == RKDA_TPL_V_FIRST_FUSED || KERNEL_MODE == RKDA_TPL_K_FIRST_FUSED ||
                         KERNEL_MODE == RKDA_TPL_DECODE64_PRE || KERNEL_MODE == RKDA_TPL_DECODE64_RAW) {
        constexpr bool rawGate = (KERNEL_MODE == RKDA_TPL_K_FIRST_FUSED || KERNEL_MODE == RKDA_TPL_DECODE64_RAW);
        constexpr uint32_t dimD = (KERNEL_MODE == RKDA_TPL_DECODE64_PRE || KERNEL_MODE == RKDA_TPL_DECODE64_RAW) ? 64U : 128U;
        if constexpr (std::is_same<DTYPE_INITIAL_STATE, float>::value &&
                      !std::is_same<DTYPE_QUERY, float>::value &&
                      std::is_same<DTYPE_BETA, DTYPE_QUERY>::value &&
                      (rawGate ? std::is_same<DTYPE_GATE, DTYPE_QUERY>::value
                               : std::is_same<DTYPE_GATE, float>::value)) {
            RecurrentKdaArch22::DecodeEngine<DTYPE_QUERY, DTYPE_ATTN_OUT, rawGate, dimD> eng;
            eng.Run(query, key, value, gate, beta, initialState, cuSeqlens, ssmStateIndices,
                    aLog, dtBias, out, stateOutput, tilingData);
        }
    } else {
        RKDAInitParams initParams{query, key, value, gate, beta, initialState, cuSeqlens, ssmStateIndices,
                                  aLog, dtBias, numAcceptedTokens, out, stateOutput};
        TPipe pipe;
        RKDA<DTYPE_QUERY, DTYPE_ATTN_OUT, DTYPE_INITIAL_STATE> op(&tilingData);
        op.Init(initParams, &pipe);
        op.Process();
    }
#endif
}
