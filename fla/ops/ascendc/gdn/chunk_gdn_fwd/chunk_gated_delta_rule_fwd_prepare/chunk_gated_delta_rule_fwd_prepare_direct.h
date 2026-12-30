/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef CHUNK_GATED_DELTA_RULE_FWD_PREPARE_DIRECT_H
#define CHUNK_GATED_DELTA_RULE_FWD_PREPARE_DIRECT_H

#include <cstddef>
#include <cstdint>

#include "acl/acl.h"
#ifndef FLA_DIRECT_LAUNCH
#define FLA_DIRECT_LAUNCH 1
#endif
#include "op_host/chunk_gated_delta_rule_fwd_prepare_tiling_processor.h"

#if !defined(__NPU_ARCH__)
#include "platform/platform_ascendc.h"
#endif

namespace fla::direct {

using ChunkGatedDeltaRuleFwdPreparePlan = optiling::ChunkGatedDeltaRuleFwdPreparePlan;

inline bool MakeChunkGatedDeltaRuleFwdPreparePlan(
    int64_t B, int64_t HK, int64_t HV, int64_t T, int64_t K, int64_t V, int64_t chunkSize,
    bool isVariable, int64_t seqNum, int64_t varlenChunkCount,
    bool useQkL2Norm, bool useGate, bool hasDtBias, bool useBetaSigmoid,
    bool allowNegEigval, bool useExp2, bool outputA,
    int64_t qStorageDtype, int64_t gStorageDtype, int64_t betaStorageDtype,
    ChunkGatedDeltaRuleFwdPreparePlan &plan)
{
#if defined(__NPU_ARCH__)
    (void)B; (void)HK; (void)HV; (void)T; (void)K; (void)V; (void)chunkSize;
    (void)isVariable; (void)seqNum; (void)varlenChunkCount; (void)useQkL2Norm;
    (void)useGate; (void)hasDtBias; (void)useBetaSigmoid; (void)allowNegEigval;
    (void)useExp2; (void)outputA; (void)qStorageDtype; (void)gStorageDtype;
    (void)betaStorageDtype; (void)plan;
    return false;
#else
    const char *socName = aclrtGetSocName();
    auto *platform = platform_ascendc::PlatformAscendCManager::GetInstance(socName);
    if (platform == nullptr) {
        return false;
    }
    const auto arch = platform->GetCurNpuArch();
    return optiling::BuildChunkGatedDeltaRuleFwdPreparePlan(
        B, HK, HV, T, K, V, chunkSize, isVariable, seqNum, varlenChunkCount,
        useQkL2Norm, useGate, hasDtBias, useBetaSigmoid, allowNegEigval, useExp2, outputA,
        qStorageDtype, gStorageDtype, betaStorageDtype,
        static_cast<uint32_t>(platform->GetCoreNumAic()),
        static_cast<uint32_t>(platform->GetCoreNumAiv()),
        static_cast<size_t>(platform->GetLibApiWorkSpaceSize()),
        arch == NpuArch::DAV_2201, arch == NpuArch::DAV_9201, plan);
#endif
}

} // namespace fla::direct

#if defined(__NPU_ARCH__)
#include "kernel_operator.h"
#include "op_kernel/chunk_gated_delta_rule_fwd_prepare.cpp"
#endif

template <typename GateDtype = float, typename ALogDtype = float, typename InputDtype = uint16_t>
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
__global__ __mix__(1, 1) __aicore__ void chunk_gated_delta_rule_fwd_prepare_direct(
#else
__global__ __mix__(1, 2) __aicore__ void chunk_gated_delta_rule_fwd_prepare_direct(
#endif
    __gm__ uint8_t *q, __gm__ uint8_t *k, __gm__ uint8_t *v, __gm__ uint8_t *g, __gm__ uint8_t *beta,
    __gm__ uint8_t *a_log, __gm__ uint8_t *dt_bias, __gm__ uint8_t *cu_seqlens, __gm__ uint8_t *chunk_indices,
    __gm__ uint8_t *g_out, __gm__ uint8_t *w_out, __gm__ uint8_t *u_out, __gm__ uint8_t *a_out,
    __gm__ uint8_t *q_hat, __gm__ uint8_t *k_hat, __gm__ uint8_t *q_rstd, __gm__ uint8_t *k_rstd,
    __gm__ uint8_t *beta_eff, __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
#if defined(__NPU_ARCH__)
    AscendC::SetSysWorkspaceForce(workspace);
#if __NPU_ARCH__ == 2201
    GdnUnifiedPrepare::RunStandaloneDirect<bfloat16_t>(
        q, k, v, g, beta, a_log, dt_bias, cu_seqlens, chunk_indices,
        g_out, w_out, u_out, a_out, q_hat, k_hat, q_rstd, k_rstd, beta_eff, workspace, tiling);
#else
    const auto tilingData = ChunkGatedDeltaRuleFwdPrepare::LoadPrepareTilingFromGm(tiling);
    ChunkGatedDeltaRuleFwdPrepare::ChunkGatedDeltaRuleFwdPrepareKernel<GateDtype, ALogDtype> op;
    op.Init(q, k, v, g, beta, a_log, dt_bias, cu_seqlens, chunk_indices,
            g_out, w_out, u_out, a_out, q_hat, k_hat, q_rstd, k_rstd, beta_eff,
            workspace, tilingData);
    op.Process();
#endif
#else
    (void)q; (void)k; (void)v; (void)g; (void)beta; (void)a_log; (void)dt_bias;
    (void)cu_seqlens; (void)chunk_indices; (void)g_out; (void)w_out; (void)u_out;
    (void)a_out; (void)q_hat; (void)k_hat; (void)q_rstd; (void)k_rstd; (void)beta_eff;
    (void)workspace; (void)tiling;
#endif
}

#endif // CHUNK_GATED_DELTA_RULE_FWD_PREPARE_DIRECT_H
