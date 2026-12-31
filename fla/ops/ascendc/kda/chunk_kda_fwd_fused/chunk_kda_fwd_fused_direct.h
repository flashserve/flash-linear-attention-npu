/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef CHUNK_KDA_FWD_FUSED_DIRECT_H
#define CHUNK_KDA_FWD_FUSED_DIRECT_H

#include <cstddef>
#include <cstdint>

#include "acl/acl.h"
#ifndef FLA_DIRECT_LAUNCH
#define FLA_DIRECT_LAUNCH 1
#endif
#include "op_host/chunk_kda_fwd_fused_tiling_processor.h"

#if !defined(__NPU_ARCH__)
#include "platform/platform_ascendc.h"
#endif

namespace fla::direct {

using ChunkKdaFwdFusedPlan = optiling::ChunkKdaFwdFusedPlan;

inline bool MakeChunkKdaFwdFusedPlan(
    uint64_t headNum, uint64_t hvNum, uint64_t hvReal, uint64_t seqLen,
    float scale, float lowerBound,
    bool hasInitialState, bool outputFinalState,
    bool isVarlen, uint64_t nSeq, bool headMajorVarlen, bool outTokenMajor,
    bool gIsFp32, bool betaIsFp32,
    ChunkKdaFwdFusedPlan &plan)
{
#if defined(__NPU_ARCH__)
    (void)headNum; (void)hvNum; (void)hvReal; (void)seqLen; (void)scale; (void)lowerBound;
    (void)hasInitialState; (void)outputFinalState; (void)isVarlen; (void)nSeq;
    (void)headMajorVarlen; (void)outTokenMajor; (void)gIsFp32; (void)betaIsFp32; (void)plan;
    return false;
#else
    const char *socName = aclrtGetSocName();
    auto *platform = platform_ascendc::PlatformAscendCManager::GetInstance(socName);
    if (platform == nullptr || platform->GetCurNpuArch() != NpuArch::DAV_3510) {
        return false;
    }
    return optiling::BuildChunkKdaFwdFusedPlan(
        headNum, hvNum, hvReal, seqLen, scale, lowerBound,
        hasInitialState, outputFinalState, isVarlen, nSeq,
        headMajorVarlen, outTokenMajor, gIsFp32, betaIsFp32, platform->GetCoreNumAic(), plan);
#endif
}

} // namespace fla::direct

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "kernel_operator.h"
#include "op_kernel/arch35/chunk_kda_fwd_32.h"
#endif

__global__ __mix__(1, 2) __aicore__ void chunk_kda_fwd_fused_direct(
    __gm__ uint8_t *q, __gm__ uint8_t *k, __gm__ uint8_t *v,
    __gm__ uint8_t *g, __gm__ uint8_t *beta,
    __gm__ uint8_t *a_log, __gm__ uint8_t *dt_bias,
    __gm__ uint8_t *initial_state, __gm__ uint8_t *cu_seqlens,
    __gm__ uint8_t *attn_out, __gm__ uint8_t *final_state,
    __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AscendC::SetSysWorkspaceForce(workspace);
    KdaForward::Chunk32::Run<false>(
        q, k, v, g, beta, a_log, dt_bias, initial_state, cu_seqlens,
        attn_out, final_state, {}, tiling);
#else
    (void)q; (void)k; (void)v; (void)g; (void)beta; (void)a_log; (void)dt_bias;
    (void)initial_state; (void)cu_seqlens; (void)attn_out; (void)final_state;
    (void)workspace; (void)tiling;
#endif
}

__global__ __mix__(1, 2) __aicore__ void chunk_kda_fwd_fused_scores_direct(
    __gm__ uint8_t *q, __gm__ uint8_t *k, __gm__ uint8_t *v,
    __gm__ uint8_t *g, __gm__ uint8_t *beta,
    __gm__ uint8_t *a_log, __gm__ uint8_t *dt_bias,
    __gm__ uint8_t *initial_state, __gm__ uint8_t *cu_seqlens,
    __gm__ uint8_t *attn_out, __gm__ uint8_t *final_state,
    __gm__ uint8_t *aqk, __gm__ uint8_t *akk,
    __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AscendC::SetSysWorkspaceForce(workspace);
    const KdaForward::Chunk32::ExportBuffers exports{aqk, akk};
    KdaForward::Chunk32::Run<false, true>(
        q, k, v, g, beta, a_log, dt_bias, initial_state, cu_seqlens,
        attn_out, final_state, exports, tiling);
#endif
}

// Set plan.tiling.exportSavedValues = 1 before copying tiling to export the five saved tensors.
__global__ __mix__(1, 2) __aicore__ void chunk_kda_fwd_fused_export_direct(
    __gm__ uint8_t *q, __gm__ uint8_t *k, __gm__ uint8_t *v,
    __gm__ uint8_t *g, __gm__ uint8_t *beta,
    __gm__ uint8_t *a_log, __gm__ uint8_t *dt_bias,
    __gm__ uint8_t *initial_state, __gm__ uint8_t *cu_seqlens,
    __gm__ uint8_t *attn_out, __gm__ uint8_t *final_state,
    __gm__ uint8_t *aqk, __gm__ uint8_t *akk,
    __gm__ uint8_t *gk, __gm__ uint8_t *qg, __gm__ uint8_t *kg, __gm__ uint8_t *vNew,
    __gm__ uint8_t *h, __gm__ uint8_t *qHat, __gm__ uint8_t *kHat,
    __gm__ uint8_t *qRstd, __gm__ uint8_t *kRstd, __gm__ uint8_t *betaEff,
    __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AscendC::SetSysWorkspaceForce(workspace);
    const KdaForward::Chunk32::ExportBuffers exports{
        aqk, akk, gk, qg, kg, vNew, h, qHat, kHat, qRstd, kRstd, betaEff};
    KdaForward::Chunk32::Run<true>(
        q, k, v, g, beta, a_log, dt_bias, initial_state, cu_seqlens,
        attn_out, final_state, exports, tiling);
#endif
}

#endif // CHUNK_KDA_FWD_FUSED_DIRECT_H
