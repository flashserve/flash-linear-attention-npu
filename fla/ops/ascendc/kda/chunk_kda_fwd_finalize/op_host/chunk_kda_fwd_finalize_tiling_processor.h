#ifndef CHUNK_KDA_FWD_FINALIZE_TILING_PROCESSOR_H
#define CHUNK_KDA_FWD_FINALIZE_TILING_PROCESSOR_H

#include <algorithm>
#include <cstdint>
#include <limits>
#include "../op_kernel/chunk_kda_fwd_finalize_struct.h"

namespace optiling {

constexpr uint64_t FINALIZE_CHUNK_ROWS = 64;

struct ChunkKdaFwdFinalizeScheduleContext {
    uint64_t batch = 0;
    uint64_t valueHeadNum = 0;
    uint64_t chunksPerSequence = 0;
    uint64_t totalVarLenChunks = 0;
    uint64_t aicCoreNum = 0;
    uint64_t libApiWorkspaceBytes = 0;
    // 0 retains the A5 chunk-first schedule; A2/A3 use bounded head groups.
    uint64_t headGroupSize = 0;
    bool isVarLen = false;
};

struct ChunkKdaFwdFinalizeSchedule {
    uint32_t usedCoreNum = 0;
    uint32_t headsPerPartition = 0;
    uint64_t chunkWorkItems = 0;
    uint64_t totalWorkItems = 0;
    uint64_t workspaceBytes = 0;
};

class ChunkKdaFwdFinalizeTilingProcessor {
public:
    explicit ChunkKdaFwdFinalizeTilingProcessor(
        const ChunkKdaFwdFinalizeScheduleContext &context) : context_(context)
    {}

    bool Process(ChunkKdaFwdFinalizeSchedule &schedule) const
    {
        if (context_.batch == 0 || context_.valueHeadNum == 0 ||
            context_.aicCoreNum == 0 ||
            context_.headGroupSize > 4 ||
            context_.valueHeadNum > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
        uint64_t chunkItems = context_.totalVarLenChunks;
        if (!context_.isVarLen &&
            !CheckedMultiply(context_.batch, context_.chunksPerSequence,
                             chunkItems)) {
            return false;
        }
        if (chunkItems == 0 ||
            chunkItems > std::numeric_limits<uint32_t>::max()) {
            return false;
        }

        const uint64_t headsPerPartition = context_.headGroupSize != 0
            ? std::min(context_.headGroupSize, context_.valueHeadNum)
            : (chunkItems < context_.aicCoreNum ? 1 : context_.valueHeadNum);
        const uint64_t partitions = context_.valueHeadNum / headsPerPartition +
            (context_.valueHeadNum % headsPerPartition != 0);
        uint64_t workItems = 0;
        if (!CheckedMultiply(chunkItems, partitions, workItems) ||
            workItems > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
        const uint64_t cores = std::min(context_.aicCoreNum, workItems);
        if (cores > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
        schedule.usedCoreNum = static_cast<uint32_t>(cores);
        schedule.headsPerPartition = static_cast<uint32_t>(headsPerPartition);
        schedule.chunkWorkItems = chunkItems;
        schedule.totalWorkItems = workItems;
        schedule.workspaceBytes = context_.libApiWorkspaceBytes;
        return true;
    }

private:
    static bool CheckedMultiply(uint64_t lhs, uint64_t rhs, uint64_t &out)
    {
        if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs) {
            return false;
        }
        out = lhs * rhs;
        return true;
    }

    const ChunkKdaFwdFinalizeScheduleContext &context_;
};


constexpr uint64_t FINALIZE_A2A3_HEAD_GROUP_SIZE_PROC = 4;
constexpr uint64_t FINALIZE_AIV_MOVER_DENSE_MIN_PROC = 2;
constexpr uint64_t FINALIZE_AIV_MOVER_VARLEN_MIN_PROC = 3;

struct ChunkKdaFwdFinalizePlanInput {
    uint32_t batch = 1;
    uint32_t seqNum = 1;
    uint32_t seqLen = 0;
    uint32_t valueHeadNum = 0;
    uint32_t totalChunks = 0;
    bool isVarLen = false;
    bool outputSequenceMajor = false;
    bool stateVFirst = false;
    uint64_t aicCoreNum = 0;
    uint64_t libApiWorkspaceBytes = 0;
    bool isNonArch22 = false;
};

struct ChunkKdaFwdFinalizePlan {
    KdaFinalize::ChunkKdaFwdFinalizeTilingData tiling{};
    uint32_t blockDim = 0;
    size_t workspaceBytes = 0;
    bool useAivInputMover = false;
};

inline bool BuildChunkKdaFwdFinalizePlan(
    const ChunkKdaFwdFinalizePlanInput &in,
    ChunkKdaFwdFinalizePlan &plan)
{
    ChunkKdaFwdFinalizeScheduleContext sctx{};
    sctx.batch = in.batch;
    sctx.valueHeadNum = in.valueHeadNum;
    sctx.chunksPerSequence = in.totalChunks;
    sctx.totalVarLenChunks = in.totalChunks;
    sctx.aicCoreNum = in.aicCoreNum;
    sctx.libApiWorkspaceBytes = in.libApiWorkspaceBytes;
    sctx.headGroupSize = in.isNonArch22 ? 0 : FINALIZE_A2A3_HEAD_GROUP_SIZE_PROC;
    sctx.isVarLen = in.isVarLen;
    ChunkKdaFwdFinalizeSchedule sched{};
    if (!ChunkKdaFwdFinalizeTilingProcessor(sctx).Process(sched)) {
        return false;
    }
    plan = ChunkKdaFwdFinalizePlan{};
    plan.tiling.batch = in.batch;
    plan.tiling.seqNum = in.seqNum;
    plan.tiling.seqLen = in.seqLen;
    plan.tiling.valueHeadNum = in.valueHeadNum;
    plan.tiling.totalChunks = in.totalChunks;
    plan.tiling.usedCoreNum = sched.usedCoreNum;
    plan.tiling.headsPerPartition = sched.headsPerPartition;
    plan.tiling.isVarLen = in.isVarLen;
    plan.tiling.outputSequenceMajor = in.outputSequenceMajor;
    plan.tiling.stateVFirst = in.stateVFirst;
    const uint64_t minChunksPerCore = sched.chunkWorkItems / sched.usedCoreNum;
    const uint64_t moverMin = in.isVarLen ? FINALIZE_AIV_MOVER_VARLEN_MIN_PROC : FINALIZE_AIV_MOVER_DENSE_MIN_PROC;
    plan.useAivInputMover = in.isNonArch22 && sched.headsPerPartition == in.valueHeadNum && minChunksPerCore >= moverMin;
    plan.blockDim = sched.usedCoreNum;
    plan.workspaceBytes = static_cast<size_t>(sched.workspaceBytes);
    return true;
}

} // namespace optiling

#endif // CHUNK_KDA_FWD_FINALIZE_TILING_PROCESSOR_H
