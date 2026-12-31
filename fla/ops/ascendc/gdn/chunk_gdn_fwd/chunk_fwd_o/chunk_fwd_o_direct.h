/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef CHUNK_FWD_O_DIRECT_H
#define CHUNK_FWD_O_DIRECT_H

#include <cstddef>
#include <cstdint>

#include "acl/acl.h"
#ifndef FLA_DIRECT_LAUNCH
#define FLA_DIRECT_LAUNCH 1
#endif
#include "op_host/chunk_fwd_o_tiling_processor.h"

#if !defined(__NPU_ARCH__)
#include "platform/platform_ascendc.h"
#endif

namespace fla::direct {

using ChunkFwdOPlan = optiling::ChunkFwdOPlan;

inline bool MakeChunkFwdOPlan(
    int64_t B, int64_t HK, int64_t HV, int64_t T, int64_t K, int64_t V, int64_t chunkNum,
    int64_t dataType, int64_t gDataType,
    double scale, int64_t chunkSize, bool useExp2, bool stateVFirst, const char *outputLayout,
    bool isVariable, int64_t cuSeqlensLen, int64_t chunkOffsetsLen,
    ChunkFwdOPlan &plan)
{
#if defined(__NPU_ARCH__)
    (void)B; (void)HK; (void)HV; (void)T; (void)K; (void)V; (void)chunkNum;
    (void)dataType; (void)gDataType; (void)scale; (void)chunkSize; (void)useExp2;
    (void)stateVFirst; (void)outputLayout; (void)isVariable; (void)cuSeqlensLen;
    (void)chunkOffsetsLen; (void)plan;
    return false;
#else
    const char *socName = aclrtGetSocName();
    auto *platform = platform_ascendc::PlatformAscendCManager::GetInstance(socName);
    if (platform == nullptr) {
        return false;
    }
    const auto arch = platform->GetCurNpuArch();
    return optiling::BuildChunkFwdOPlan(
        B, HK, HV, T, K, V, chunkNum, dataType, gDataType, scale, chunkSize, useExp2, stateVFirst,
        outputLayout, isVariable, cuSeqlensLen, chunkOffsetsLen,
        static_cast<uint32_t>(platform->GetCoreNumAic()),
        static_cast<size_t>(platform->GetLibApiWorkSpaceSize()),
        arch == NpuArch::DAV_2201, arch == NpuArch::DAV_3510, arch == NpuArch::DAV_9201, plan);
#endif
}

} // namespace fla::direct

#if defined(__NPU_ARCH__)
#include "kernel_operator.h"
#ifndef ASCENDC_TPL_KERNEL
#define ASCENDC_TPL_KERNEL
#endif
#include "op_kernel/chunk_fwd_o.cpp"
#endif

template <bool USE_EXP2 = false, bool OUTPUT_TOKEN_FIRST = false>
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
__global__ __mix__(1, 1) __aicore__ void chunk_fwd_o_direct(
#else
__global__ __mix__(1, 2) __aicore__ void chunk_fwd_o_direct(
#endif
    __gm__ uint8_t *q, __gm__ uint8_t *k, __gm__ uint8_t *v, __gm__ uint8_t *h, __gm__ uint8_t *g,
    __gm__ uint8_t *cu_seqlens, __gm__ uint8_t *chunk_offsets, __gm__ uint8_t *o,
    __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
#if defined(__NPU_ARCH__)
    AscendC::SetSysWorkspaceForce(workspace);
    GM_ADDR user = AscendC::GetUserWorkspace(workspace);
    const auto tilingData = GDN::LoadChunkFwdOTiling(tiling);
    GDN::ChunkFwdODispatch<USE_EXP2, OUTPUT_TOKEN_FIRST>(
        q, k, v, h, g, cu_seqlens, chunk_offsets, o, user, &tilingData);
#else
    (void)q; (void)k; (void)v; (void)h; (void)g;
    (void)cu_seqlens; (void)chunk_offsets; (void)o; (void)workspace; (void)tiling;
#endif
}

#endif // CHUNK_FWD_O_DIRECT_H
