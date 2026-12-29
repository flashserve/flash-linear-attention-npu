/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef CHUNK_KDA_BWD_PREPARE_DIRECT_H
#define CHUNK_KDA_BWD_PREPARE_DIRECT_H

#include <cstddef>
#include <cstdint>

#include "acl/acl.h"
#ifndef FLA_DIRECT_LAUNCH
#define FLA_DIRECT_LAUNCH 1
#endif
#include "op_host/op_tiling/chunk_kda_bwd_prepare_tiling_processor.h"

#if !defined(__NPU_ARCH__)
#include "platform/platform_ascendc.h"
#endif

namespace fla::direct {

using ChunkKdaBwdPreparePlan = optiling::ChunkKdaBwdPreparePlan;

inline bool MakeChunkKdaBwdPreparePlan(
    int64_t B, int64_t H, int64_t T, int64_t chunks,
    double scale, int64_t chunkSize, bool stateVFirst, const char *layout,
    bool isVariable, int64_t cuSeqlensLen, int64_t chunkIndicesLen,
    ChunkKdaBwdPreparePlan &plan,
    bool doTokenMajorInput = false)
{
#if defined(__NPU_ARCH__)
    (void)B; (void)H; (void)T; (void)chunks; (void)scale; (void)chunkSize;
    (void)stateVFirst; (void)layout; (void)isVariable; (void)cuSeqlensLen;
    (void)chunkIndicesLen; (void)plan; (void)doTokenMajorInput;
    return false;
#else
    const char *socName = aclrtGetSocName();
    auto *platform = platform_ascendc::PlatformAscendCManager::GetInstance(socName);
    if (platform == nullptr) {
        return false;
    }
    const auto arch = platform->GetCurNpuArch();
    return optiling::BuildChunkKdaBwdPreparePlan(
        B, H, T, chunks, scale, chunkSize, stateVFirst, layout,
        isVariable, cuSeqlensLen, chunkIndicesLen,
        static_cast<uint32_t>(platform->GetCoreNumAic()),
        static_cast<size_t>(platform->GetLibApiWorkSpaceSize()),
        arch == NpuArch::DAV_3510, arch == NpuArch::DAV_9201, plan, doTokenMajorInput);
#endif
}

} // namespace fla::direct

#if defined(__NPU_ARCH__)
#include "kernel_operator.h"
#include "op_kernel/chunk_kda_bwd_prepare.cpp"
#endif

template <uint32_t INPUT_LAYOUT = KDA::BNSD, bool IS_VARIABLE = false, bool DO_TOKEN_MAJOR = false>
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
__global__ __mix__(1, 1) __schedmode__(1) __aicore__ void chunk_kda_bwd_prepare_direct(
#else
__global__ __mix__(1, 2) __schedmode__(1) __aicore__ void chunk_kda_bwd_prepare_direct(
#endif
    __gm__ uint8_t *aqk, __gm__ uint8_t *vNew, __gm__ uint8_t *dO, __gm__ uint8_t *h,
    __gm__ uint8_t *cuSeqlens, __gm__ uint8_t *chunkIndices,
    __gm__ uint8_t *dAqk, __gm__ uint8_t *dv, __gm__ uint8_t *dqRaw,
    __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
#if defined(__NPU_ARCH__)
    AscendC::SetSysWorkspaceForce(workspace);
    const auto tilingData = KDA::LoadChunkKdaBwdPrepareTiling(tiling);
    KDA::ChunkKdaBwdPrepareDispatch<INPUT_LAYOUT, IS_VARIABLE, DO_TOKEN_MAJOR>(
        aqk, vNew, dO, h, cuSeqlens, chunkIndices, dAqk, dv, dqRaw, workspace, tilingData);
#else
    (void)aqk; (void)vNew; (void)dO; (void)h; (void)cuSeqlens; (void)chunkIndices;
    (void)dAqk; (void)dv; (void)dqRaw; (void)workspace; (void)tiling;
#endif
}

#endif // CHUNK_KDA_BWD_PREPARE_DIRECT_H
