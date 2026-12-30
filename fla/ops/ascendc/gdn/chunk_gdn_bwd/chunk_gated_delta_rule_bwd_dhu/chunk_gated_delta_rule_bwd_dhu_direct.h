/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef CHUNK_GATED_DELTA_RULE_BWD_DHU_DIRECT_H
#define CHUNK_GATED_DELTA_RULE_BWD_DHU_DIRECT_H

#include <cstddef>
#include <cstdint>

#include "acl/acl.h"
#ifndef FLA_DIRECT_LAUNCH
#define FLA_DIRECT_LAUNCH 1
#endif
#include "op_host/op_tiling/chunk_gated_delta_rule_bwd_dhu_tiling_processor.h"

#if !defined(__NPU_ARCH__)
#include "platform/platform_ascendc.h"
#endif

namespace fla::direct {

using ChunkGatedDeltaRuleBwdDhuPlan = optiling::ChunkGatedDeltaRuleBwdDhuPlan;
using DhuDataType = optiling::DhuDataType;

inline bool MakeChunkGatedDeltaRuleBwdDhuPlan(
    int64_t B, int64_t HK, int64_t HV, int64_t T, int64_t K, int64_t V,
    DhuDataType qDataType, DhuDataType gDataType,
    bool hasGk, bool useExp2, bool stateVFirst, int64_t layout, bool hasDh0,
    double scale, int32_t chunkSize,
    bool isVariable, int64_t cuSeqlensLen, int64_t chunkIndicesLen,
    ChunkGatedDeltaRuleBwdDhuPlan &plan,
    bool doTokenMajorInput = false)
{
#if defined(__NPU_ARCH__)
    (void)B; (void)HK; (void)HV; (void)T; (void)K; (void)V;
    (void)qDataType; (void)gDataType; (void)hasGk; (void)useExp2; (void)stateVFirst;
    (void)layout; (void)hasDh0; (void)scale; (void)chunkSize;
    (void)isVariable; (void)cuSeqlensLen; (void)chunkIndicesLen; (void)plan; (void)doTokenMajorInput;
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
    return optiling::BuildChunkGatedDeltaRuleBwdDhuPlan(
        B, HK, HV, T, K, V, qDataType, gDataType, hasGk, useExp2, stateVFirst, layout, hasDh0,
        scale, chunkSize, isVariable, cuSeqlensLen, chunkIndicesLen, ubSize,
        static_cast<uint32_t>(platform->GetCoreNumAic()),
        static_cast<size_t>(platform->GetLibApiWorkSpaceSize()),
        arch == NpuArch::DAV_3510, arch == NpuArch::DAV_9201, plan, doTokenMajorInput);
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
using AscendC::DT_FLOAT16;
#include "op_kernel/chunk_gated_delta_rule_bwd_dhu.cpp"
#endif

template <int D_T_Q, int D_T_G, int V, int USE_GK, bool DO_TOKEN_MAJOR = false>
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
__global__ __mix__(1, 1) __schedmode__(1) __aicore__ void chunk_gated_delta_rule_bwd_dhu_direct(
#else
__global__ __mix__(1, 2) __schedmode__(1) __aicore__ void chunk_gated_delta_rule_bwd_dhu_direct(
#endif
    __gm__ uint8_t *q, __gm__ uint8_t *k, __gm__ uint8_t *w, __gm__ uint8_t *d_o,
    __gm__ uint8_t *dv, __gm__ uint8_t *g, __gm__ uint8_t *gk, __gm__ uint8_t *h0,
    __gm__ uint8_t *dht, __gm__ uint8_t *cu_seqlens, __gm__ uint8_t *chunk_indices,
    __gm__ uint8_t *dh, __gm__ uint8_t *dh0, __gm__ uint8_t *dv2,
    __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
#if defined(__NPU_ARCH__)
    (void)h0;
    AscendC::AscendCUtils::SetOverflow(1);
    AscendC::SetSysWorkspaceForce(workspace);
    GM_ADDR userWS = AscendC::GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }
    const auto tilingData = GDN::LoadChunkGatedDeltaRuleBwdDhuTiling(tiling);
    using QType = typename GDN::ChunkGatedDeltaRuleBwdDhuDTypeTraits<D_T_Q>::type;
    using GType = typename GDN::ChunkGatedDeltaRuleBwdDhuDTypeTraits<D_T_G>::type;
    GM_ADDR gate = (USE_GK == 0) ? g : gk;
#if __NPU_ARCH__ == 9201
    if constexpr (V == GDN::DhuArch92::VALUE_DIM && !DO_TOKEN_MAJOR) {
        GDN::ChunkGatedDeltaRuleBwdDhuKernelImpl<QType, GType, V, USE_GK, DO_TOKEN_MAJOR>(
            q, k, w, d_o, dv, gate, dht, cu_seqlens, chunk_indices, dh, dh0, dv2, userWS, &tilingData);
    }
#else
    GDN::ChunkGatedDeltaRuleBwdDhuKernelImpl<QType, GType, V, USE_GK, DO_TOKEN_MAJOR>(
        q, k, w, d_o, dv, gate, dht, cu_seqlens, chunk_indices, dh, dh0, dv2, userWS, &tilingData);
#endif
#else
    (void)q; (void)k; (void)w; (void)d_o; (void)dv; (void)g; (void)gk; (void)h0;
    (void)dht; (void)cu_seqlens; (void)chunk_indices; (void)dh; (void)dh0; (void)dv2;
    (void)workspace; (void)tiling;
#endif
}

#endif // CHUNK_GATED_DELTA_RULE_BWD_DHU_DIRECT_H
