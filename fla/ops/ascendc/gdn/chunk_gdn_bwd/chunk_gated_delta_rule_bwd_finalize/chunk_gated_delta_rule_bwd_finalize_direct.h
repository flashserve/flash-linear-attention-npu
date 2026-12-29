/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef CHUNK_GATED_DELTA_RULE_BWD_FINALIZE_DIRECT_H
#define CHUNK_GATED_DELTA_RULE_BWD_FINALIZE_DIRECT_H

#include <cstddef>
#include <cstdint>

#include "acl/acl.h"
#ifndef FLA_DIRECT_LAUNCH
#define FLA_DIRECT_LAUNCH 1
#endif
#include "op_host/chunk_gated_delta_rule_bwd_finalize_tiling_processor.h"

#if !defined(__NPU_ARCH__)
#include "platform/platform_ascendc.h"
#endif

namespace fla::direct {

using ChunkGatedDeltaRuleBwdFinalizePlan = optiling::ChunkGatedDeltaRuleBwdFinalizePlan;

inline bool MakeChunkGatedDeltaRuleBwdFinalizePlan(
    int64_t B, int64_t HK, int64_t HV, int64_t T, int64_t K, int64_t V, int64_t chunkSize,
    bool isVariable, int64_t seqNum, int64_t totalChunkNum,
    bool stateVFirst, int64_t layout, float scale, bool gIsFp32,
    ChunkGatedDeltaRuleBwdFinalizePlan &plan)
{
#if defined(__NPU_ARCH__)
    (void)B; (void)HK; (void)HV; (void)T; (void)K; (void)V; (void)chunkSize;
    (void)isVariable; (void)seqNum; (void)totalChunkNum; (void)stateVFirst;
    (void)layout; (void)scale; (void)gIsFp32; (void)plan;
    return false;
#else
    const char *socName = aclrtGetSocName();
    auto *platform = platform_ascendc::PlatformAscendCManager::GetInstance(socName);
    if (platform == nullptr) {
        return false;
    }
    const auto arch = platform->GetCurNpuArch();
    const uint32_t aicCoreNum = std::max<uint32_t>(1U, static_cast<uint32_t>(platform->GetCoreNumAic()));
    return optiling::BuildChunkGatedDeltaRuleBwdFinalizeSchedule(
        B, HK, HV, T, K, V, chunkSize, isVariable, seqNum, totalChunkNum,
        stateVFirst, layout, scale, gIsFp32, aicCoreNum,
        static_cast<size_t>(platform->GetLibApiWorkSpaceSize()),
        arch == NpuArch::DAV_2201, arch == NpuArch::DAV_9201, plan);
#endif
}

} // namespace fla::direct

#if defined(__NPU_ARCH__)
#include "kernel_operator.h"
#include "op_kernel/chunk_gated_delta_rule_bwd_finalize.cpp"
#endif

template <int D_T_Q = TPL_BF16, int D_T_G = TPL_FP32,
          bool USE_QK_L2NORM = false, bool USE_BETA_SIGMOID = false,
          bool USE_EXP2 = true, bool ENABLE_MHA_OWNER = false>
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
__global__ __mix__(1, 1) __schedmode__(1) __aicore__ void chunk_gated_delta_rule_bwd_finalize_direct(
#else
__global__ __mix__(1, 2) __schedmode__(1) __aicore__ void chunk_gated_delta_rule_bwd_finalize_direct(
#endif
    __gm__ uint8_t *q, __gm__ uint8_t *k, __gm__ uint8_t *v, __gm__ uint8_t *v_new,
    __gm__ uint8_t *dO, __gm__ uint8_t *du, __gm__ uint8_t *g, __gm__ uint8_t *beta,
    __gm__ uint8_t *h, __gm__ uint8_t *dh, __gm__ uint8_t *A,
    __gm__ uint8_t *q_rstd, __gm__ uint8_t *k_rstd, __gm__ uint8_t *beta_raw,
    __gm__ uint8_t *cu_seqlens, __gm__ uint8_t *chunk_indices,
    __gm__ uint8_t *dq, __gm__ uint8_t *dk, __gm__ uint8_t *dv, __gm__ uint8_t *dbeta,
    __gm__ uint8_t *dg, __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
#if defined(__NPU_ARCH__)
    AscendC::AscendCUtils::SetOverflow(1);
    AscendC::SetSysWorkspaceForce(workspace);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    GDN::ChunkGatedDeltaRuleBwdFinalizeDispatch<
        D_T_Q, D_T_G, USE_QK_L2NORM, USE_BETA_SIGMOID, USE_EXP2, ENABLE_MHA_OWNER>(
        q, k, v, v_new, dO, du, g, beta, h, dh, A, q_rstd, k_rstd, beta_raw,
        cu_seqlens, chunk_indices, dq, dk, dv, dbeta, dg, userWorkspace, tiling);
#else
    (void)q; (void)k; (void)v; (void)v_new; (void)dO; (void)du; (void)g; (void)beta;
    (void)h; (void)dh; (void)A; (void)q_rstd; (void)k_rstd; (void)beta_raw;
    (void)cu_seqlens; (void)chunk_indices; (void)dq; (void)dk; (void)dv; (void)dbeta;
    (void)dg; (void)workspace; (void)tiling;
#endif
}

#endif // CHUNK_GATED_DELTA_RULE_BWD_FINALIZE_DIRECT_H
