/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */

/*!
 * \file chunk_gated_delta_rule_bwd_finalize_tiling_processor.h
 * \brief Pure C++ zero-GE tiling processor shared by aclnn and <<<>>> direct launch.
 */

#ifndef CHUNK_GATED_DELTA_RULE_BWD_FINALIZE_TILING_PROCESSOR_H
#define CHUNK_GATED_DELTA_RULE_BWD_FINALIZE_TILING_PROCESSOR_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
#include "../op_kernel/arch22/chunk_gated_delta_rule_bwd_finalize_struct.h"
#else
#include "../op_kernel/chunk_gated_delta_rule_bwd_finalize_struct.h"
#endif
#if !defined(__NPU_ARCH__)
#include "../op_kernel/arch22/chunk_gated_delta_rule_bwd_finalize_workspace.h"
#endif

namespace optiling {

struct ChunkGatedDeltaRuleBwdFinalizePlan {
    GDN::ChunkGatedDeltaRuleBwdFinalizeTilingData tiling{};
    uint32_t blockDim = 0;
    size_t workspaceSize = 0;
    bool enableMhaOwner = false;
};

#if !defined(__NPU_ARCH__)
inline bool BuildChunkGatedDeltaRuleBwdFinalizeSchedule(
    int64_t B, int64_t HK, int64_t HV, int64_t T, int64_t K, int64_t V, int64_t chunkSize,
    bool isVariable, int64_t seqNum, int64_t totalChunkNum,
    bool stateVFirst, int64_t layout, float scale,
    bool gIsFp32, uint32_t aicCoreNum, size_t sysWorkspaceSize,
    bool isArch22, bool isArch92,
    ChunkGatedDeltaRuleBwdFinalizePlan &plan)
{
    if (B <= 0 || HK <= 0 || HV <= 0 || T <= 0 || K != 128 || HV % HK != 0 || aicCoreNum == 0) {
        return false;
    }
    if (!std::isfinite(scale)) {
        return false;
    }
    if (isArch22) {
        if ((V != 128 && V != 256) || (chunkSize != 64 && chunkSize != 128)) {
            return false;
        }
    } else {
        if (V != 128 || chunkSize != 64) {
            return false;
        }
    }
    if (isVariable && (B != 1 || seqNum <= 0 || totalChunkNum <= 0)) {
        return false;
    }

    auto ceilDiv = [](int64_t a, int64_t b) { return a / b + (a % b != 0); };

    plan = {};
    auto &t = plan.tiling;
    t.B = B;
    t.HK = HK;
    t.HV = HV;
    t.T = T;
    t.K = K;
    t.V = V;
    t.chunkSize = chunkSize;
    t.headRatio = HV / HK;
    t.isVariable = isVariable ? 1 : 0;
    t.stateVFirst = stateVFirst ? 1 : 0;
    t.scale = scale;
    t.layout = layout;
    if (isVariable) {
        t.seqNum = seqNum;
        t.chunkNumForT = 0;
        t.totalChunkNum = totalChunkNum;
    } else {
        t.seqNum = B;
        t.chunkNumForT = ceilDiv(T, chunkSize);
        t.totalChunkNum = B * t.chunkNumForT;
    }

    if (isArch22) {
        t.taskGroupSize = 1;
        t.headGroupNum = 1;
        t.taskNum = t.totalChunkNum;
        plan.blockDim = static_cast<uint32_t>(std::max<int64_t>(1, std::min<int64_t>(aicCoreNum, t.taskNum)));
        const GDN::A2FinalizeWorkspaceLayout wsLayout(t, plan.blockDim, gIsFp32);
        if (wsLayout.totalBytes > std::numeric_limits<size_t>::max() - sysWorkspaceSize) {
            return false;
        }
        plan.workspaceSize = sysWorkspaceSize + wsLayout.totalBytes;
        plan.enableMhaOwner = (t.K == 128 && t.chunkSize == 64 && t.V == 128 && t.HK == t.HV);
        return true;
    }

    const int64_t maxHeadsPerTask = isArch92 ? 3 : 4;
    const int64_t totalGvaTaskNum = t.totalChunkNum * t.HK;
    if (t.headRatio > maxHeadsPerTask) {
        t.taskGroupSize = maxHeadsPerTask;
        t.headGroupNum = t.HK;
        t.taskNum = totalGvaTaskNum;
    } else {
        const int64_t maxGvaPerTask = maxHeadsPerTask / t.headRatio;
        int64_t gvaPerTask = std::min(maxGvaPerTask, ceilDiv(totalGvaTaskNum, static_cast<int64_t>(aicCoreNum)));
        while (gvaPerTask > 1 && t.HK % gvaPerTask != 0) {
            --gvaPerTask;
        }
        t.taskGroupSize = gvaPerTask * t.headRatio;
        t.headGroupNum = t.HK / gvaPerTask;
        if (t.totalChunkNum > std::numeric_limits<int64_t>::max() / t.headGroupNum) {
            return false;
        }
        t.taskNum = t.totalChunkNum * t.headGroupNum;
    }
    if (isArch92 && t.headRatio > 1 && t.headRatio <= 4 &&
        totalGvaTaskNum < static_cast<int64_t>(aicCoreNum)) {
        t.taskGroupSize = 1;
        t.headGroupNum = t.HV;
        t.taskNum = totalGvaTaskNum * t.headRatio;
    }

    plan.blockDim = static_cast<uint32_t>(std::max<int64_t>(1, std::min<int64_t>(aicCoreNum, t.taskNum)));
    const bool splitGva = isArch92 && t.headRatio > 1 && t.taskGroupSize == 1;
    const uint64_t selectedCg = isArch92 ? static_cast<uint64_t>(std::min<int64_t>(3, t.taskGroupSize)) : 4ULL;
    const uint64_t vectorBytes = static_cast<uint64_t>(t.chunkSize) * static_cast<uint64_t>(t.K) * sizeof(uint16_t);
    const uint64_t workspaceWindowCount = isArch92 ? 3ULL : 2ULL;
    const uint64_t workspaceBufferCount = workspaceWindowCount * selectedCg;
    constexpr uint64_t workspaceRegionCount = 7ULL;
    const uint64_t privateBytes = t.headRatio > 4
        ? static_cast<uint64_t>(plan.blockDim) * 2ULL * static_cast<uint64_t>(GDN::GVA_ACC_CORE_BYTES) : 0ULL;
    const uint64_t partialBytes = splitGva ? static_cast<uint64_t>(t.taskNum) * 2ULL * vectorBytes : 0ULL;
    const uint64_t userWorkspace =
        static_cast<uint64_t>(plan.blockDim) * workspaceBufferCount * workspaceRegionCount * vectorBytes +
        privateBytes + partialBytes;
    if (userWorkspace > std::numeric_limits<size_t>::max() - sysWorkspaceSize) {
        return false;
    }
    plan.workspaceSize = sysWorkspaceSize + static_cast<size_t>(userWorkspace);
    return true;
}

#endif // !defined(__NPU_ARCH__)

} // namespace optiling

#endif // CHUNK_GATED_DELTA_RULE_BWD_FINALIZE_TILING_PROCESSOR_H
