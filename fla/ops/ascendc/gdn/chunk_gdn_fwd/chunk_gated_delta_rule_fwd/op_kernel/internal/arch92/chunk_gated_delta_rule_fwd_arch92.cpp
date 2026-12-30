/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 *
 * Ascend960DT (arch92) entry point for ChunkGatedDeltaRuleFwd (native MIX_AIC_1_1 key64).
 */
#include "chunk_gated_delta_rule_fwd_arch92_tiling_key.h"
#include "chunk_gated_delta_rule_fwd_arch92_splitv.h"

template <int D_T_Q, int ROUTE>
__global__ __aicore__ void chunk_gated_delta_rule_fwd(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR beta, GM_ADDR a_storage, GM_ADDR raw_g,
    GM_ADDR gk, GM_ADDR initial_state, GM_ADDR cu_seqlens, GM_ADDR chunk_indices,
    GM_ADDR o, GM_ADDR final_state, GM_ADDR g_cumsum_bth, GM_ADDR A,
    GM_ADDR q_hat, GM_ADDR k_hat, GM_ADDR q_rstd, GM_ADDR k_rstd, GM_ADDR h, GM_ADDR beta_eff,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)a_storage;
    (void)gk;
    (void)chunk_indices;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
    REGISTER_TILING_DEFAULT(ChunkGatedDeltaRuleFwdChunk64::FusedTilingData);
    if constexpr (D_T_Q == GDN_TPL_BF16 && ROUTE == 64) {
        GET_TILING_DATA_WITH_STRUCT(ChunkGatedDeltaRuleFwdChunk64::FusedTilingData, fusedTiling, tiling);
        if (workspace == nullptr) {
            return;
        }
        if ASCEND_IS_AIC {
            ChunkGatedDeltaRuleFwdArch92::RunChunk64PipelineAic(
                q, k, v, raw_g, beta, nullptr, nullptr, cu_seqlens, g_cumsum_bth, A,
                q_hat, k_hat, q_rstd, k_rstd, beta_eff, h, o, initial_state, final_state,
                workspace, fusedTiling);
        } else {
            ChunkGatedDeltaRuleFwdArch92::RunChunk64PipelineAiv(
                q, k, v, raw_g, beta, nullptr, nullptr, cu_seqlens, g_cumsum_bth, A,
                q_hat, k_hat, q_rstd, k_rstd, beta_eff, h, o, initial_state, final_state,
                workspace, fusedTiling);
        }
    } else if constexpr (D_T_Q == GDN_TPL_BF16 && ROUTE == 65) {
        GET_TILING_DATA_WITH_STRUCT(ChunkGatedDeltaRuleFwdChunk64::FusedTilingData, fusedTiling, tiling);
        if (workspace == nullptr) {
            return;
        }
        if ASCEND_IS_AIC {
            ChunkGatedDeltaRuleFwdArch92::RunChunk64SplitVPipelineAic(
                q, k, v, raw_g, beta, nullptr, nullptr, cu_seqlens, g_cumsum_bth, A,
                q_hat, k_hat, q_rstd, k_rstd, beta_eff, h, o, initial_state, final_state,
                workspace, fusedTiling);
        } else {
            ChunkGatedDeltaRuleFwdArch92::RunChunk64SplitVPipelineAiv(
                q, k, v, raw_g, beta, nullptr, nullptr, cu_seqlens, g_cumsum_bth, A,
                q_hat, k_hat, q_rstd, k_rstd, beta_eff, h, o, initial_state, final_state,
                workspace, fusedTiling);
        }
    }
}
