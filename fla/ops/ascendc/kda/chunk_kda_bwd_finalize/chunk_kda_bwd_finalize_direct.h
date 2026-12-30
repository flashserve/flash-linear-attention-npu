/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef CHUNK_KDA_BWD_FINALIZE_DIRECT_H
#define CHUNK_KDA_BWD_FINALIZE_DIRECT_H

#include <cstddef>
#include <cstdint>

#include "acl/acl.h"
#ifndef FLA_DIRECT_LAUNCH
#define FLA_DIRECT_LAUNCH 1
#endif
#include "op_host/op_tiling/chunk_kda_bwd_finalize_tiling_processor.h"

#if !defined(__NPU_ARCH__)
#include "platform/platform_ascendc.h"
#endif

namespace fla::direct {

using ChunkKdaBwdFinalizePlan = optiling::ChunkKdaBwdFinalizePlan;

inline bool MakeChunkKdaBwdFinalizePlan(
    int64_t B, int64_t H, int64_t T, int64_t chunks,
    double scale, double lowerBound, int64_t chunkSize,
    bool hasQkL2Norm, bool outputTokenMajor,
    bool isVariable, int64_t cuSeqlensLen, int64_t chunkIndicesLen,
    ChunkKdaBwdFinalizePlan &plan,
    uint32_t betaMode = 0)
{
#if defined(__NPU_ARCH__)
    (void)B; (void)H; (void)T; (void)chunks; (void)scale; (void)lowerBound; (void)chunkSize;
    (void)hasQkL2Norm; (void)outputTokenMajor; (void)isVariable; (void)cuSeqlensLen;
    (void)chunkIndicesLen; (void)plan; (void)betaMode;
    return false;
#else
    const char *socName = aclrtGetSocName();
    auto *platform = platform_ascendc::PlatformAscendCManager::GetInstance(socName);
    if (platform == nullptr) {
        return false;
    }
    const auto arch = platform->GetCurNpuArch();
    uint32_t aicCoreNum = static_cast<uint32_t>(platform->GetCoreNumAic());
    if (aicCoreNum == 0) {
        aicCoreNum = arch == NpuArch::DAV_3510 ? 28U : 1U;
    }
    return optiling::BuildChunkKdaBwdFinalizePlan(
        B, H, T, chunks, scale, lowerBound, chunkSize, hasQkL2Norm, outputTokenMajor,
        isVariable, cuSeqlensLen, chunkIndicesLen,
        aicCoreNum, static_cast<size_t>(platform->GetLibApiWorkSpaceSize()),
        arch == NpuArch::DAV_2201, arch == NpuArch::DAV_9201, plan, betaMode);
#endif
}

} // namespace fla::direct

#if defined(__NPU_ARCH__)
#include "kernel_operator.h"
#ifndef DTYPE_RAW_G
#define DTYPE_RAW_G bfloat16_t
#endif
#ifndef DTYPE_D_G
#define DTYPE_D_G bfloat16_t
#endif
#ifndef DTYPE_BETA
#define DTYPE_BETA float
#endif
#ifndef DTYPE_D_BETA
#define DTYPE_D_BETA float
#endif
#include "op_kernel/chunk_kda_bwd_finalize.cpp"
#endif

template <bool HAS_QK_L2_NORM = false, typename BetaT = float>
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
__global__ __mix__(1, 1) __schedmode__(1) __aicore__ void chunk_kda_bwd_finalize_direct(
#else
__global__ __mix__(1, 2) __schedmode__(1) __aicore__ void chunk_kda_bwd_finalize_direct(
#endif
    __gm__ uint8_t *q, __gm__ uint8_t *k, __gm__ uint8_t *v, __gm__ uint8_t *gk,
    __gm__ uint8_t *rawG, __gm__ uint8_t *beta, __gm__ uint8_t *aLog, __gm__ uint8_t *dtBias,
    __gm__ uint8_t *akk, __gm__ uint8_t *vNew, __gm__ uint8_t *h, __gm__ uint8_t *dh,
    __gm__ uint8_t *dvScan, __gm__ uint8_t *dAqk, __gm__ uint8_t *dqRaw,
    __gm__ uint8_t *qRstd, __gm__ uint8_t *kRstd,
    __gm__ uint8_t *cuSeqlens, __gm__ uint8_t *chunkIndices,
    __gm__ uint8_t *dq, __gm__ uint8_t *dk, __gm__ uint8_t *dv, __gm__ uint8_t *dBeta,
    __gm__ uint8_t *dG, __gm__ uint8_t *dALog, __gm__ uint8_t *dDtBias,
    __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
#if defined(__NPU_ARCH__)
    AscendC::SetSysWorkspaceForce(workspace);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
#if (__NPU_ARCH__ == 3510) || (__NPU_ARCH__ == 9201)
    const auto tilingData = KDA::LoadChunkKdaBwdFinalizeTiling(tiling);
    KDA::ChunkKdaBwdFinalizeDispatch(
        q, k, v, gk, rawG, beta, aLog, dtBias, akk, vNew, h, dh,
        dvScan, dAqk, dqRaw, qRstd, kRstd, cuSeqlens, chunkIndices,
        dq, dk, dv, dBeta, dG, dALog, dDtBias, userWorkspace, tilingData);
#else
    const auto t = KDA::LoadChunkKdaBwdFinalizeArch22Tiling(tiling);
    KDA::ChunkKdaBwdFinalizeArch22Dispatch<HAS_QK_L2_NORM, BetaT>(
        q, k, v, gk, rawG, beta, aLog, dtBias, akk, vNew, h, dh,
        dvScan, dAqk, dqRaw, qRstd, kRstd, cuSeqlens, chunkIndices,
        dq, dk, dv, dBeta, dG, dALog, dDtBias, userWorkspace, t);
#endif
#else
    (void)q; (void)k; (void)v; (void)gk; (void)rawG; (void)beta; (void)aLog; (void)dtBias;
    (void)akk; (void)vNew; (void)h; (void)dh; (void)dvScan; (void)dAqk; (void)dqRaw;
    (void)qRstd; (void)kRstd; (void)cuSeqlens; (void)chunkIndices;
    (void)dq; (void)dk; (void)dv; (void)dBeta; (void)dG; (void)dALog; (void)dDtBias;
    (void)workspace; (void)tiling;
#endif
}

#endif // CHUNK_KDA_BWD_FINALIZE_DIRECT_H
