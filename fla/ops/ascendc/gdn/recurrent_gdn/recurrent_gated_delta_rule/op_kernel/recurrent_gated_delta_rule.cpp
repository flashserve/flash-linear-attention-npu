/**
 * Copyright (c) 2025-2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file recurrent_gated_delta_rule.cpp
 * \brief
 */
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "arch35/recurrent_gated_delta_rule.h"
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
#include "arch92/recurrent_gated_delta_rule.h"
#else
#include "arch22/recurrent_gated_delta_rule.h"
#endif
#include "recurrent_gated_delta_rule_tiling_data.h"


using namespace AscendC;
using namespace RecurrentGatedDeltaRule;

namespace RecurrentGatedDeltaRule {

template <int D_T>
struct RGDRDTypeTraits;

template <>
struct RGDRDTypeTraits<RGDR_TPL_BF16> {
    using type = bfloat16_t;
};

template <>
struct RGDRDTypeTraits<RGDR_TPL_FP16> {
    using type = half;
};

template <>
struct RGDRDTypeTraits<RGDR_TPL_FP32> {
    using type = float;
};

} // namespace RecurrentGatedDeltaRule

#ifndef TORCH_MODE
template <int D_T_QKV, int D_T_STATE, int D_T_G, int D_T_BETA, bool USE_QK_L2NORM, bool USE_GATE_IN_KERNEL,
          bool USE_BETA_SIGMOID, bool ALLOW_NEG_EIGVAL>
__global__ __aicore__ void
recurrent_gated_delta_rule(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR beta, GM_ADDR state, GM_ADDR cuSeqlens,
                           GM_ADDR ssmStateIndices, GM_ADDR g, GM_ADDR gk, GM_ADDR numAcceptedTokens,
                           GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR gv, GM_ADDR out,
                           GM_ADDR stateOut, GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    REGISTER_TILING_DEFAULT(RecurrentGatedDeltaRuleTilingData);
    GET_TILING_DATA(tilingData, tilingGM);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    using QkvType = typename RGDRDTypeTraits<D_T_QKV>::type;
    using StateType = typename RGDRDTypeTraits<D_T_STATE>::type;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
    (void)gk;
    (void)gv;
    (void)sizeof(QkvType);
    // A6/arch92: RGDRV2 reads the four fusion switches from tiling data at runtime,
    // so only the three dtype parameters reach the template.
    using BetaType = typename RGDRDTypeTraits<D_T_BETA>::type;
    using GateType = typename RGDRDTypeTraits<D_T_G>::type;
    RecurrentGatedDeltaRuleV2::RGDRV2<bfloat16_t, bfloat16_t, StateType, GateType, BetaType> op(&tilingData);
    RecurrentGatedDeltaRuleV2::RGDRV2InitParams params{
        query, key, value, g, beta, state, cuSeqlens, ssmStateIndices,
        aLog, dtBias, numAcceptedTokens, out, stateOut};
    op.Init(params);
    op.Process();
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    (void)gk;
    (void)gv;
    (void)sizeof(QkvType);
    using BetaType = typename RGDRDTypeTraits<D_T_BETA>::type;
    using GType = typename RGDRDTypeTraits<D_T_G>::type;
    RGDR<bfloat16_t, bfloat16_t, StateType, GType, BetaType, USE_QK_L2NORM, USE_GATE_IN_KERNEL, USE_BETA_SIGMOID,
         ALLOW_NEG_EIGVAL>
        op(&tilingData);
    op.Init(query, key, value, g, beta, state, cuSeqlens, ssmStateIndices,
            aLog, dtBias, numAcceptedTokens, out, stateOut);
    op.Process();
#else
    TPipe pipe;
    RGDR<QkvType, StateType> op(&tilingData);
    RGDRInitParams params{query, key, value, beta, state, cuSeqlens, ssmStateIndices,
                          g, gk, gv, numAcceptedTokens, aLog, dtBias, out};
    op.Init(params, &pipe);
    op.Process();
#endif
}
#endif
