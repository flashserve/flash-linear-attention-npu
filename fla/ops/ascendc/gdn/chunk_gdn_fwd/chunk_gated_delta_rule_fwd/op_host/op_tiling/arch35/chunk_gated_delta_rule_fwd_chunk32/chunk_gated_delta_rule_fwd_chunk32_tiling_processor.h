/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */

/*!
 * \file chunk_gated_delta_rule_fwd_chunk32_tiling_processor.h
 * \brief Pure C++ zero-GE tiling processor for A5 chunk_gated_delta_rule_fwd chunk32.
 */

#ifndef CHUNK_GATED_DELTA_RULE_FWD_CHUNK32_TILING_PROCESSOR_H
#define CHUNK_GATED_DELTA_RULE_FWD_CHUNK32_TILING_PROCESSOR_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "chunk_gated_delta_rule_fwd_32_tiling_data.h"

namespace optiling {

struct ChunkGatedDeltaRuleFwdChunk32Plan {
    ChunkGatedDeltaRuleFwd32TilingData tiling{};
    uint32_t blockDim = 0;
    size_t workspaceSize = 0;
    bool fastInfer = false;
};

inline bool BuildChunkGatedDeltaRuleFwdChunk32Plan(
    int64_t batch, int64_t keyHeads, int64_t valueHeads, int64_t tokens,
    float scale, bool hasInitial, bool initialFp32, bool finalFp32,
    bool stateVFirst, bool allowNegEigval,
    bool exportL2, bool exportGCumsum, bool exportH, bool exportBetaEff,
    bool isVarlen, int64_t seqCount,
    uint32_t aicCoreNum, size_t sysWorkspaceSize,
    ChunkGatedDeltaRuleFwdChunk32Plan &plan)
{
    constexpr int64_t kU32Max = static_cast<int64_t>(UINT32_MAX);
    constexpr int64_t kSeqCountMax = 0x0FFFFFFFLL;
    if (batch <= 0 || keyHeads <= 0 || valueHeads <= 0 || tokens <= 0 || valueHeads % keyHeads != 0) {
        return false;
    }
    const uint64_t headTasks = static_cast<uint64_t>(batch) * static_cast<uint64_t>(valueHeads);
    if (batch > kU32Max || keyHeads > kU32Max || valueHeads > kU32Max ||
        tokens > kU32Max || headTasks > static_cast<uint64_t>(kU32Max)) {
        return false;
    }
    int64_t stateBatch = batch;
    uint32_t seqNum = 0;
    if (isVarlen) {
        if (batch != 1 || seqCount <= 0 || seqCount > kSeqCountMax) {
            return false;
        }
        stateBatch = seqCount;
        seqNum = static_cast<uint32_t>(seqCount);
    }
    if (exportL2) seqNum |= 0x80000000U;
    if (exportGCumsum) seqNum |= 0x40000000U;
    if (exportH) seqNum |= 0x20000000U;
    if (exportBetaEff) seqNum |= 0x10000000U;

    const uint64_t taskCount = static_cast<uint64_t>(stateBatch) * static_cast<uint64_t>(valueHeads);
    const uint32_t aicNum = std::max<uint32_t>(aicCoreNum, 1U);
    const uint32_t blockDim = static_cast<uint32_t>(std::min<uint64_t>(taskCount, aicNum));

    plan = {};
    plan.tiling.B = static_cast<uint32_t>(batch);
    plan.tiling.HV = static_cast<uint32_t>(valueHeads);
    plan.tiling.HK = static_cast<uint32_t>(keyHeads);
    plan.tiling.T = static_cast<uint32_t>(tokens);
    plan.tiling.hasInitial = hasInitial ? 1U : 0U;
    plan.tiling.scale = scale;
    plan.tiling.coreNum = blockDim;
    plan.tiling.seqNum = seqNum;
    plan.tiling.initialFp32 = initialFp32 ? 1U : 0U;
    plan.tiling.finalFp32 = finalFp32 ? 1U : 0U;
    plan.tiling.stateVFirst = stateVFirst ? 1U : 0U;
    plan.tiling.allowNegEigval = allowNegEigval ? 1U : 0U;
    plan.tiling.isOutL2norm = exportL2 ? 1U : 0U;

    plan.blockDim = blockDim;
    plan.workspaceSize = sysWorkspaceSize;
    plan.fastInfer = (!stateVFirst && !allowNegEigval && (seqNum & 0xF0000000U) == 0);
    return true;
}

} // namespace optiling

#endif // CHUNK_GATED_DELTA_RULE_FWD_CHUNK32_TILING_PROCESSOR_H
