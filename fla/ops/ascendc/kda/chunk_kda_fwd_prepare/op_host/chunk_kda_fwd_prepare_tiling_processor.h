/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 */

#ifndef CHUNK_KDA_FWD_PREPARE_TILING_PROCESSOR_H
#define CHUNK_KDA_FWD_PREPARE_TILING_PROCESSOR_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include "../op_kernel/arch22/chunk_kda_fwd_prepare_resource.h"
#include "../op_kernel/chunk_kda_fwd_prepare_tiling_fields.h"

namespace optiling {

constexpr uint64_t CHUNK_KDA_FWD_PREPARE_CHUNK_ROWS = 64;
constexpr uint64_t CHUNK_KDA_FWD_PREPARE_ARCH35_SLOT_BYTES = 0x1A400;
constexpr uint64_t CHUNK_KDA_FWD_PREPARE_SLOTS_PER_WORKGROUP = 4;
constexpr uint64_t CHUNK_KDA_FWD_PREPARE_ARCH92_SLOT_BYTES = 0x1A400;
constexpr uint64_t CHUNK_KDA_FWD_PREPARE_ARCH92_SLOTS_PER_WORKGROUP = 3;
constexpr uint64_t CHUNK_KDA_FWD_PREPARE_ARCH35_WORKGROUP_BYTES =
    CHUNK_KDA_FWD_PREPARE_ARCH35_SLOT_BYTES *
    CHUNK_KDA_FWD_PREPARE_SLOTS_PER_WORKGROUP;
constexpr uint64_t CHUNK_KDA_FWD_PREPARE_ARCH92_WORKGROUP_BYTES =
    CHUNK_KDA_FWD_PREPARE_ARCH92_SLOT_BYTES *
    CHUNK_KDA_FWD_PREPARE_ARCH92_SLOTS_PER_WORKGROUP;
constexpr uint64_t CHUNK_KDA_FWD_PREPARE_ARCH22_WORKGROUP_BYTES =
    KdaPrepare::Arch22::GroupBytes;

struct ChunkKdaFwdPrepareScheduleContext {
    uint64_t batch = 0;
    uint64_t qkHeadNum = 0;
    uint64_t valueHeadNum = 0;
    uint64_t chunksPerSequence = 0;
    uint64_t totalVarLenChunks = 0;
    uint64_t aicCoreNum = 0;
    uint64_t libApiWorkspaceBytes = 0;
    bool isVarLen = false;
    bool isArch22 = true;
    bool isArch92 = false;
};

struct ChunkKdaFwdPrepareSchedule {
    uint32_t usedCoreNum = 0;
    uint32_t headsPerPartition = 0;
    uint64_t chunkWorkItems = 0;
    uint64_t totalWorkItems = 0;
    uint64_t workspaceBytes = 0;
};

class ChunkKdaFwdPrepareTilingProcessor {
public:
    explicit ChunkKdaFwdPrepareTilingProcessor(
        const ChunkKdaFwdPrepareScheduleContext &context) : context_(context)
    {}

    bool Process(ChunkKdaFwdPrepareSchedule &schedule) const
    {
        if (context_.batch == 0 || context_.qkHeadNum == 0 ||
            context_.valueHeadNum < context_.qkHeadNum ||
            context_.valueHeadNum % context_.qkHeadNum != 0 ||
            context_.aicCoreNum == 0) {
            return false;
        }

        uint64_t chunkWorkItems = context_.totalVarLenChunks;
        if (!context_.isVarLen) {
            if (!CheckedMultiply(context_.batch, context_.chunksPerSequence,
                                 chunkWorkItems)) {
                return false;
            }
        }
        if (chunkWorkItems == 0) {
            return false;
        }
        if (chunkWorkItems > std::numeric_limits<uint32_t>::max()) {
            return false;
        }

        uint64_t headsPerPartition = context_.valueHeadNum;
        uint64_t partitionCount = 1;
        if (context_.isArch22) {
            // One AIC and two AIV lanes consume the same value-head pair.
            headsPerPartition = 2;
            partitionCount = context_.valueHeadNum / 2 + context_.valueHeadNum % 2;
        } else if (chunkWorkItems < context_.aicCoreNum && context_.qkHeadNum > 1) {
            if (context_.isArch92) {
                const uint64_t needPartitionCount =
                    (context_.aicCoreNum + chunkWorkItems - 1) / chunkWorkItems;
                partitionCount =
                    Arch92PartitionCount(context_.qkHeadNum, needPartitionCount);
                headsPerPartition = context_.valueHeadNum / partitionCount;
            } else {
                // Preserve A5's complete QK-group partition policy.
                headsPerPartition = context_.valueHeadNum / context_.qkHeadNum;
                partitionCount = context_.qkHeadNum;
            }
        }

        uint64_t totalWorkItems = 0;
        if (!CheckedMultiply(chunkWorkItems, partitionCount, totalWorkItems)) {
            return false;
        }
        if (totalWorkItems > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
        const uint64_t usedCoreNum = std::min(context_.aicCoreNum, totalWorkItems);
        const uint64_t workgroupBytes = context_.isArch22
            ? CHUNK_KDA_FWD_PREPARE_ARCH22_WORKGROUP_BYTES
            : (context_.isArch92
                   ? CHUNK_KDA_FWD_PREPARE_ARCH92_WORKGROUP_BYTES
                   : CHUNK_KDA_FWD_PREPARE_ARCH35_WORKGROUP_BYTES);
        uint64_t userWorkspaceBytes = 0;
        if (!CheckedMultiply(usedCoreNum, workgroupBytes,
                             userWorkspaceBytes) ||
            context_.libApiWorkspaceBytes >
                std::numeric_limits<uint64_t>::max() - userWorkspaceBytes ||
            usedCoreNum > std::numeric_limits<uint32_t>::max() ||
            headsPerPartition > std::numeric_limits<uint32_t>::max()) {
            return false;
        }

        schedule.usedCoreNum = static_cast<uint32_t>(usedCoreNum);
        schedule.headsPerPartition = static_cast<uint32_t>(headsPerPartition);
        schedule.chunkWorkItems = chunkWorkItems;
        schedule.totalWorkItems = totalWorkItems;
        schedule.workspaceBytes = context_.libApiWorkspaceBytes + userWorkspaceBytes;
        return true;
    }

private:
    // Smallest qkHeadNum factor covering need, so every partition spans whole
    // QK groups with no head holes.
    static uint64_t Arch92PartitionCount(uint64_t qkHeadNum, uint64_t need)
    {
        for (uint64_t count = need < 2 ? 2 : need; count <= qkHeadNum; ++count) {
            if (qkHeadNum % count == 0) {
                return count;
            }
        }
        return qkHeadNum;
    }

    static bool CheckedMultiply(uint64_t lhs, uint64_t rhs, uint64_t &result)
    {
        if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs) {
            return false;
        }
        result = lhs * rhs;
        return true;
    }

    const ChunkKdaFwdPrepareScheduleContext &context_;
};


struct ChunkKdaFwdPreparePlanInput {
    uint32_t batch = 1;
    uint32_t seqNum = 1;
    uint32_t seqLen = 0;
    uint32_t qkHeadNum = 0;
    uint32_t valueHeadNum = 0;
    uint32_t totalChunks = 0;
    bool isVarLen = false;
    bool inputSequenceMajor = false;
    bool hasDtBias = false;
    float epsilon = 1e-6F;
    float lowerBound = -5.0F;
    float scale = 1.0F;
    uint32_t normMode = 0;
    uint32_t betaMode = 0;
    uint32_t gateMode = 0;
    uint32_t outputMode = 0;
    bool useExp2 = true;
    uint64_t aicCoreNum = 0;
    uint64_t libApiWorkspaceBytes = 0;
    bool isArch22 = false;
    bool isArch92 = false;
};

struct ChunkKdaFwdPreparePlan {
    KdaPrepare::PrepareTilingWire tiling{};
    uint32_t blockDim = 0;
    size_t workspaceBytes = 0;
};

inline bool BuildChunkKdaFwdPreparePlan(
    const ChunkKdaFwdPreparePlanInput &in,
    ChunkKdaFwdPreparePlan &plan)
{
    ChunkKdaFwdPrepareScheduleContext sctx{};
    sctx.batch = in.batch;
    sctx.qkHeadNum = in.qkHeadNum;
    sctx.valueHeadNum = in.valueHeadNum;
    sctx.chunksPerSequence = in.totalChunks;
    sctx.totalVarLenChunks = in.totalChunks;
    sctx.aicCoreNum = in.aicCoreNum;
    sctx.libApiWorkspaceBytes = in.libApiWorkspaceBytes;
    sctx.isVarLen = in.isVarLen;
    sctx.isArch22 = in.isArch22;
    sctx.isArch92 = in.isArch92;
    ChunkKdaFwdPrepareSchedule sched{};
    if (!ChunkKdaFwdPrepareTilingProcessor(sctx).Process(sched)) {
        return false;
    }
    plan = ChunkKdaFwdPreparePlan{};
    plan.tiling.batch = in.batch;
    plan.tiling.seqNum = in.seqNum;
    plan.tiling.seqLen = in.seqLen;
    plan.tiling.qkHeadNum = in.qkHeadNum;
    plan.tiling.valueHeadNum = in.valueHeadNum;
    plan.tiling.totalChunks = in.totalChunks;
    plan.tiling.usedCoreNum = sched.usedCoreNum;
    plan.tiling.headsPerPartition = sched.headsPerPartition;
    plan.tiling.epsilon = in.epsilon;
    plan.tiling.lowerBound = in.lowerBound;
    plan.tiling.scale = in.scale;
    plan.tiling.isVarLen = in.isVarLen;
    plan.tiling.inputSequenceMajor = in.inputSequenceMajor;
    plan.tiling.hasDtBias = in.hasDtBias;
    plan.tiling.normMode = in.normMode;
    plan.tiling.betaMode = in.betaMode;
    plan.tiling.gateMode = in.gateMode;
    plan.tiling.outputMode = in.outputMode;
    plan.tiling.pipelineVariant = 0U;
    plan.tiling.useExp2 = in.useExp2;
    plan.blockDim = sched.usedCoreNum;
    plan.workspaceBytes = static_cast<size_t>(sched.workspaceBytes);
    return true;
}

} // namespace optiling

#endif // CHUNK_KDA_FWD_PREPARE_TILING_PROCESSOR_H
