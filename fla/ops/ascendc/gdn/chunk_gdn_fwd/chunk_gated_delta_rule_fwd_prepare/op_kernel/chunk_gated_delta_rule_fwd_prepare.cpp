/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * BSD 3-Clause License.
 */

#include "kernel_operator.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
#include "arch22/chunk_gated_delta_rule_fwd_prepare_standalone.h"
#else
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
#include "arch92/chunk_gated_delta_rule_fwd_prepare.h"
#else
#include "arch35/chunk_gated_delta_rule_fwd_prepare.h"
#endif

namespace ChunkGatedDeltaRuleFwdPrepare {
__aicore__ inline ChunkGatedDeltaRuleFwdStageTilingData LoadPrepareTilingFromGm(GM_ADDR tiling)
{
    ChunkGatedDeltaRuleFwdStageTilingData out{};
    AscendC::GlobalTensor<uint32_t> in;
    in.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(tiling));
    auto *dst = reinterpret_cast<uint8_t *>(&out);
    constexpr uint32_t words = sizeof(ChunkGatedDeltaRuleFwdStageTilingData) / 4U;
    for (uint32_t i = 0; i < words; ++i) {
        const uint32_t w = in.GetValue(i);
        __builtin_memcpy(dst + i * 4U, &w, 4U);
    }
    return out;
}
} // namespace ChunkGatedDeltaRuleFwdPrepare

#ifndef FLA_DIRECT_LAUNCH
using namespace AscendC;

#ifndef DTYPE_A_LOG
#define DTYPE_A_LOG DTYPE_G
#endif

REGISTER_TILING_DEFAULT(ChunkGatedDeltaRuleFwdStageTilingData);

extern "C" __global__ __aicore__ void chunk_gated_delta_rule_fwd_prepare(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR cu_seqlens, GM_ADDR chunk_indices,
    GM_ADDR g_out, GM_ADDR w_out, GM_ADDR u_out, GM_ADDR a_out,
    GM_ADDR q_hat, GM_ADDR k_hat, GM_ADDR q_rstd, GM_ADDR k_rstd, GM_ADDR beta_eff,
    GM_ADDR workspace, GM_ADDR tiling)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#endif
    GET_TILING_DATA_WITH_STRUCT(ChunkGatedDeltaRuleFwdStageTilingData, tilingData, tiling);
    ChunkGatedDeltaRuleFwdPrepare::ChunkGatedDeltaRuleFwdPrepareKernel<DTYPE_G, DTYPE_A_LOG> op;
    op.Init(q, k, v, g, beta, a_log, dt_bias, cu_seqlens, chunk_indices,
            g_out, w_out, u_out, a_out, q_hat, k_hat, q_rstd, k_rstd, beta_eff,
            workspace, tilingData);
    op.Process();
}
#endif
#endif
