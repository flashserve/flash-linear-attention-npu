/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef CHUNK_KDA_BWD_RECOMPUTE_DIRECT_H
#define CHUNK_KDA_BWD_RECOMPUTE_DIRECT_H

#include <cstddef>
#include <cstdint>

#include "acl/acl.h"
#ifndef FLA_DIRECT_LAUNCH
#define FLA_DIRECT_LAUNCH 1
#endif
#include "op_host/chunk_kda_bwd_recompute_tiling_processor.h"

#if !defined(__NPU_ARCH__)
#include "platform/platform_ascendc.h"
#endif

namespace fla::direct {

using ChunkKdaBwdRecomputePlan = optiling::ChunkKdaBwdRecomputePlan;
using KdaRecomputeDataType = optiling::KdaRecomputeDataType;

inline bool MakeChunkKdaBwdRecomputePlan(
    int64_t B, int64_t Hk, int64_t Hv, int64_t T,
    KdaRecomputeDataType gateDtype, KdaRecomputeDataType betaDtype,
    int64_t chunkSize, bool useGateInKernel, bool useExp2, float lowerBound,
    bool hasALog, bool hasDtBias,
    bool isVariable, int64_t cuSeqlensLen, int64_t chunkIndicesLen,
    ChunkKdaBwdRecomputePlan &plan,
    int64_t tokenMajorMask = 0)
{
#if defined(__NPU_ARCH__)
    (void)B; (void)Hk; (void)Hv; (void)T; (void)gateDtype; (void)betaDtype;
    (void)chunkSize; (void)useGateInKernel; (void)useExp2; (void)lowerBound;
    (void)hasALog; (void)hasDtBias; (void)isVariable; (void)cuSeqlensLen;
    (void)chunkIndicesLen; (void)plan; (void)tokenMajorMask;
    return false;
#else
    const char *socName = aclrtGetSocName();
    auto *platform = platform_ascendc::PlatformAscendCManager::GetInstance(socName);
    if (platform == nullptr) {
        return false;
    }
    uint64_t ubSize = 0;
    platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    const auto arch = platform->GetCurNpuArch();
    const bool isA5 = arch == NpuArch::DAV_3510;
    const bool isA6 = arch == NpuArch::DAV_9201;
    uint32_t aicNum = static_cast<uint32_t>(platform->GetCoreNumAic());
    uint32_t aivNum = (isA5 || isA6) ? static_cast<uint32_t>(platform->GetCoreNumAiv()) : 0U;
    if (isA5 && aivNum < aicNum * 2U) {
        aivNum = aicNum * 2U;
    }
    if (!optiling::BuildChunkKdaBwdRecomputePlan(
            B, Hk, Hv, T, gateDtype, betaDtype, chunkSize, useGateInKernel, useExp2, lowerBound,
            hasALog, hasDtBias, isVariable, cuSeqlensLen, chunkIndicesLen,
            ubSize, aicNum, static_cast<size_t>(platform->GetLibApiWorkSpaceSize()),
            isA5, isA6, plan, tokenMajorMask)) {
        return false;
    }
    if (isA5) {
        const uint32_t usedAic = static_cast<uint32_t>(plan.tiling.usedAic);
        uint32_t tsch = platform->CalcTschBlockDim(usedAic * 2U, aicNum, aivNum);
        if (tsch >= usedAic) {
            plan.blockDim = tsch;
        }
    }
    return true;
#endif
}

} // namespace fla::direct

#if defined(__NPU_ARCH__)
#include "kernel_operator.h"
#ifndef ASCENDC_TPL_KERNEL
#define ASCENDC_TPL_KERNEL
#endif
using AscendC::DT_BF16;
using AscendC::DT_FLOAT;
#include "op_kernel/chunk_kda_bwd_recompute.cpp"
#endif

template <int D_T_G = 10, int D_T_BETA = 30, int K_DIM = 128>
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
__global__ __mix__(1, 1) __schedmode__(1) __aicore__ void chunk_kda_bwd_recompute_direct(
#else
__global__ __mix__(1, 2) __schedmode__(1) __aicore__ void chunk_kda_bwd_recompute_direct(
#endif
    __gm__ uint8_t *q, __gm__ uint8_t *k, __gm__ uint8_t *v, __gm__ uint8_t *g,
    __gm__ uint8_t *beta, __gm__ uint8_t *a, __gm__ uint8_t *a_log, __gm__ uint8_t *dt_bias,
    __gm__ uint8_t *cu_seqlens, __gm__ uint8_t *chunk_indices,
    __gm__ uint8_t *w, __gm__ uint8_t *u, __gm__ uint8_t *qg, __gm__ uint8_t *kg, __gm__ uint8_t *gk,
    __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
#if defined(__NPU_ARCH__)
    AscendC::AscendCUtils::SetOverflow(1);
    AscendC::SetSysWorkspaceForce(workspace);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    if (userWorkspace == nullptr) {
        userWorkspace = workspace;
    }
    KDA::ChunkKdaBwdRecomputeTilingData tilingData;
    KDA::CopyTilingFromGm(
        reinterpret_cast<const __gm__ KDA::ChunkKdaBwdRecomputeTilingData *>(tiling), tilingData);
    using Traits = KDA::RecomputeKernelTraits<D_T_G, D_T_BETA, K_DIM>;
    KDA::ChunkKdaBwdRecomputeKernelImpl<bfloat16_t, typename Traits::GateT, typename Traits::BetaT>(
        q, k, v, g, beta, a, a_log, dt_bias, cu_seqlens, chunk_indices, w, u, qg, kg, gk, userWorkspace,
        &tilingData);
#else
    (void)q; (void)k; (void)v; (void)g; (void)beta; (void)a; (void)a_log; (void)dt_bias;
    (void)cu_seqlens; (void)chunk_indices; (void)w; (void)u; (void)qg; (void)kg; (void)gk;
    (void)workspace; (void)tiling;
#endif
}

#endif // CHUNK_KDA_BWD_RECOMPUTE_DIRECT_H
