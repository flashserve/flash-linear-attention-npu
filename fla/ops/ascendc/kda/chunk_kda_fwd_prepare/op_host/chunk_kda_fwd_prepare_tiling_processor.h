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
                // A6 的 AIV 每轮按 kHeadsPerGroup=3 个 head 铺满 3 个计算槽。
                // 按 QK 组全切会让每个 work item 只剩 1 个 head，槽位与流水
                // 深度同时退化为 1，跨核旗失去遮盖。这里取刚好填满 AIC 的
                // 最少 QK 组分份数：份数越少，每组 head 越多、流水越深。
                // 若所有因子都无法填满 AIC（极小 chunkWork），则退回 QK 全切，
                // 优先保住核数，与旧行为一致。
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
    // 返回能覆盖 need 的最小 QK 组分份数：必须是 qkHeadNum 的因子，
    // 保证每个 partition 覆盖整数个 QK 组且 head 范围无空洞。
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

} // namespace optiling

#endif // CHUNK_KDA_FWD_PREPARE_TILING_PROCESSOR_H
