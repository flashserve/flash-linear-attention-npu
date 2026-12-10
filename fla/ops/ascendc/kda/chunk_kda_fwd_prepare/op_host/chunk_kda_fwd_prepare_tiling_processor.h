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
#include "../op_kernel/arch22/chunk_kda_fwd_prepare_sl2_layout.h"
#include "../op_kernel/arch22/chunk_kda_fwd_prepare_small_layout.h"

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
// SL2 keeps two head lanes and two generations per MIX group. This is a
// per-core record budget; it must never be multiplied by the chunk count.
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
    bool isSl2 = false;
    bool isSmall = false;
    bool legacyFixed8 = false;
    uint32_t keyDim = 0;
    uint32_t valueDim = 0;
    bool adaptiveSmall = false;
    uint32_t adaptiveMaxRows = 0;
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
        if (context_.isSmall && (!context_.isArch22 || context_.isSl2 ||
            !KdaPrepare::Arch22::Small::Supported(context_.keyDim,
                                                  context_.valueDim))) {
            return false;
        }

        if(context_.legacyFixed8 && (!context_.isArch22 || context_.isSmall ||
           context_.isSl2 || context_.keyDim!=128 || context_.valueDim!=128))return false;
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
            // Preserve A5's complete QK-group partition policy.
            headsPerPartition = context_.valueHeadNum / context_.qkHeadNum;
            partitionCount = context_.qkHeadNum;
        }

        uint64_t totalWorkItems = 0;
        if (!CheckedMultiply(chunkWorkItems, partitionCount, totalWorkItems)) {
            return false;
        }
        if (totalWorkItems > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
        if(context_.isSl2) {
            if(context_.adaptiveMaxRows==0 || context_.adaptiveMaxRows>64)return false;
            uint64_t plus=0,twice=0,minus=0,lane=0,group=0;
            if(!CheckedAdd(context_.adaptiveMaxRows,1,plus) ||
               !CheckedMultiply(context_.adaptiveMaxRows,plus,twice) ||
               !CheckedMultiply(twice/2,1024,minus) ||
               !CheckedAdd(376*1024,minus<160*1024?160*1024:minus,lane) ||
               !CheckedMultiply(lane,4,group))return false;
            if(lane!=KdaPrepare::Arch22::Sl2::RecordFor(context_.adaptiveMaxRows).bytes)return false;
        }
        const uint64_t usedCoreNum = std::min(context_.aicCoreNum, totalWorkItems);
        const uint64_t workgroupBytes = context_.isArch22
            ? (context_.isSmall
                   ? 4 * KdaPrepare::Arch22::Small::RecordFor(
                         context_.keyDim, context_.valueDim).bytes
                   : context_.isSl2
                   ? 4 * KdaPrepare::Arch22::Sl2::RecordFor(context_.adaptiveMaxRows).bytes
                   : 4ULL*KdaPrepare::Arch22::LegacyRecordFor(context_.legacyFixed8).bytes)
            : (context_.isArch92
                   ? CHUNK_KDA_FWD_PREPARE_ARCH92_WORKGROUP_BYTES
                   : CHUNK_KDA_FWD_PREPARE_ARCH35_WORKGROUP_BYTES);
        uint64_t userWorkspaceBytes = 0;
        if (!CheckedMultiply(usedCoreNum, workgroupBytes,
                             userWorkspaceBytes)) {
            return false;
        }
        if (context_.adaptiveSmall) {
            if (!context_.isSmall || context_.adaptiveMaxRows == 0 ||
                context_.adaptiveMaxRows > 64) return false;
            uint64_t minusRows=0;
            for (uint64_t row=1;row<=context_.adaptiveMaxRows;++row) {
                uint64_t rounded=0;
                if (!CheckedAdd(row,15,rounded)) return false;
                rounded=(rounded/16)*16; // bounded row<=64, checked numerator
                if (!CheckedAdd(minusRows,rounded,minusRows)) return false;
            }
            uint64_t extra=0;
            if (!CheckedMultiply(minusRows,KdaPrepare::Arch22::Small::Pad(context_.keyDim),extra) ||
                !CheckedMultiply(extra,sizeof(float),extra) ||
                !CheckedMultiply(extra,4,extra) ||
                !CheckedMultiply(extra,usedCoreNum,extra) ||
                !CheckedAdd(userWorkspaceBytes,extra,userWorkspaceBytes)) return false;
        }
        if (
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
    static bool CheckedAdd(uint64_t lhs,uint64_t rhs,uint64_t &result) {
        if (rhs>std::numeric_limits<uint64_t>::max()-lhs) return false;
        result=lhs+rhs;return true;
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
