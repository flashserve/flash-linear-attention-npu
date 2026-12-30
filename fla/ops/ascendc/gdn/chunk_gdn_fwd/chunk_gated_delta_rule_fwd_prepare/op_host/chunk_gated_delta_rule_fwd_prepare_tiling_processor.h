/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */

/*!
 * \file chunk_gated_delta_rule_fwd_prepare_tiling_processor.h
 * \brief Pure C++ zero-GE tiling processor shared by aclnn and <<<>>> direct launch.
 */

#ifndef CHUNK_GATED_DELTA_RULE_FWD_PREPARE_TILING_PROCESSOR_H
#define CHUNK_GATED_DELTA_RULE_FWD_PREPARE_TILING_PROCESSOR_H

#include <cstddef>
#include <cstdint>
#include <limits>

#include "../op_kernel/chunk_gated_delta_rule_fwd_prepare_struct.h"
#include "../op_kernel/arch22/chunk_gated_delta_rule_fwd_prepare_standalone_tiling.h"

namespace optiling {

constexpr int64_t kPrepareStorageDtypeFp32 = 0;
constexpr int64_t kPrepareStorageDtypeFp16 = 1;
constexpr int64_t kPrepareStorageDtypeBf16 = 27;

struct ChunkGatedDeltaRuleFwdPreparePlan {
    ChunkGatedDeltaRuleFwdStageTilingData tiling{};
    GdnUnifiedPrepare::StandaloneTiling arch22Tiling{};
    uint32_t blockDim = 0;
    size_t workspaceSize = 0;
    bool isArch22 = false;
};

#if !defined(__NPU_ARCH__)
inline bool BuildChunkGatedDeltaRuleFwdPreparePlan(
    int64_t B, int64_t HK, int64_t HV, int64_t T, int64_t K, int64_t V, int64_t chunkSize,
    bool isVariable, int64_t seqNum, int64_t varlenChunkCount,
    bool useQkL2Norm, bool useGate, bool hasDtBias, bool useBetaSigmoid,
    bool allowNegEigval, bool useExp2, bool outputA,
    int64_t qStorageDtype, int64_t gStorageDtype, int64_t betaStorageDtype,
    uint32_t aicCoreNum, uint32_t aivCoreNum, size_t sysWorkspaceSize,
    bool isArch22, bool isArch92,
    ChunkGatedDeltaRuleFwdPreparePlan &plan)
{
    plan = {};
    plan.isArch22 = isArch22;

    if (B <= 0 || HK <= 0 || HV <= 0 || T <= 0 || K != 128 || HV % HK != 0) {
        return false;
    }
    if (allowNegEigval && !useBetaSigmoid) {
        return false;
    }
    if (hasDtBias && !useGate) {
        return false;
    }
    if (isVariable && (B != 1 || seqNum <= 0 || varlenChunkCount <= 0)) {
        return false;
    }

    if (isArch22) {
        const uint64_t nt = isVariable
            ? static_cast<uint64_t>(varlenChunkCount)
            : GdnUnifiedPrepare::CeilDiv(static_cast<uint64_t>(T), static_cast<uint64_t>(chunkSize));
        if (!GdnUnifiedPrepare::MakeStandalonePlan(
                static_cast<uint64_t>(B), static_cast<uint64_t>(HK), static_cast<uint64_t>(HV),
                static_cast<uint64_t>(T), static_cast<uint64_t>(chunkSize), static_cast<uint64_t>(V),
                nt, isVariable, aicCoreNum, aivCoreNum, outputA, plan.arch22Tiling)) {
            return false;
        }
        plan.arch22Tiling.useQkNorm = useQkL2Norm ? 1 : 0;
        plan.arch22Tiling.useGate = useGate ? 1 : 0;
        plan.arch22Tiling.useDtBias = hasDtBias ? 1 : 0;
        plan.arch22Tiling.useBetaSigmoid = useBetaSigmoid ? 1 : 0;
        plan.arch22Tiling.allowNegEigval = allowNegEigval ? 1 : 0;
        plan.arch22Tiling.useExp2 = useExp2 ? 1 : 0;
        uint64_t wsBytes = 0;
        if (!GdnUnifiedPrepare::StandaloneAdd(sysWorkspaceSize, plan.arch22Tiling.userWorkspaceBytes, wsBytes)) {
            return false;
        }
        plan.blockDim = static_cast<uint32_t>(plan.arch22Tiling.cores);
        plan.workspaceSize = static_cast<size_t>(wsBytes);
        return true;
    }

    if ((V != 128 && V != 256) || chunkSize != 64 || qStorageDtype != kPrepareStorageDtypeBf16) {
        return false;
    }
    const int64_t hRatio = HV / HK;
    if (hRatio < 1 || hRatio > 16) {
        return false;
    }
    int64_t coreNum = aicCoreNum > 0 ? static_cast<int64_t>(aicCoreNum)
                                     : (aivCoreNum > 0 ? static_cast<int64_t>(aivCoreNum) : 1);
    const int64_t taskSlots = isArch92 ? 3 : 4;
    const int64_t totalChunks = isVariable
        ? varlenChunkCount * HV
        : ((T + chunkSize - 1) / chunkSize) * B * HV;

    auto &t = plan.tiling;
    t.inputBatchSize = B;
    t.queryKeyHeadCount = HK;
    t.valueHeadCount = HV;
    t.sequenceTokenLength = T;
    t.queryKeyHeadDim = K;
    t.valueHeadDim = V;
    t.valueHeadsPerQueryKeyHead = hRatio;
    t.tokensPerChunk = chunkSize;
    t.packedSequenceCount = isVariable ? seqNum : B;
    t.isVariableLengthPacked = isVariable ? 1 : 0;
    t.hasChunkIndexTable = isVariable ? 1 : 0;
    t.enableQueryKeyL2NormInKernel = useQkL2Norm ? 1 : 0;
    t.enableFusedGateSoftplus = useGate ? 1 : 0;
    t.enableBetaSigmoid = useBetaSigmoid ? 1 : 0;
    t.hasGateDtBias = hasDtBias ? 1 : 0;
    t.hasQueryHatGmOutput = useQkL2Norm ? 1 : 0;
    t.hasKeyHatGmOutput = useQkL2Norm ? 1 : 0;
    t.scaleBetaByTwoWhenNegEigval = allowNegEigval ? 1 : 0;
    t.useExp2ForGateCumsum = useExp2 ? 1 : 0;
    t.queryKeyStorageDtype = qStorageDtype;
    t.gateStorageDtype = gStorageDtype;
    t.betaStorageDtype = betaStorageDtype;
    t.totalChunkTileCount = totalChunks;
    t.hasAOutput = outputA ? 1 : 0;

    plan.blockDim = static_cast<uint32_t>(coreNum);
    plan.workspaceSize = sysWorkspaceSize + static_cast<size_t>(coreNum) * static_cast<size_t>(taskSlots) * 16U * 1024U;
    return true;
}

#endif // !defined(__NPU_ARCH__)

} // namespace optiling

#endif // CHUNK_GATED_DELTA_RULE_FWD_PREPARE_TILING_PROCESSOR_H
