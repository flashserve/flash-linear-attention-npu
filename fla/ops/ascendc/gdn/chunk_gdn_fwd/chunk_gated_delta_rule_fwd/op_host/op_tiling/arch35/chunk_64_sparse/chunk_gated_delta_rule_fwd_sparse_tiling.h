/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#ifndef GDN_CHUNK64_SPARSE_TILING_H
#define GDN_CHUNK64_SPARSE_TILING_H

#include <cstdint>
#include <limits>

namespace optiling {

inline bool CheckedAddU64(uint64_t lhs, uint64_t rhs, uint64_t *result)
{
    if (result == nullptr || rhs > std::numeric_limits<uint64_t>::max() - lhs) {
        return false;
    }
    *result = lhs + rhs;
    return true;
}

inline bool CheckedMulU64(uint64_t lhs, uint64_t rhs, uint64_t *result)
{
    if (result == nullptr || (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs)) {
        return false;
    }
    *result = lhs * rhs;
    return true;
}

inline bool AlignSparseWorkspace(uint64_t value, uint64_t alignment, uint64_t *result)
{
    if (alignment == 0 || result == nullptr) {
        return false;
    }
    const uint64_t remainder = value % alignment;
    return remainder == 0 ? (*result = value, true)
                          : CheckedAddU64(value, alignment - remainder, result);
}

inline bool PlaceSparseWorkspaceRegion(uint64_t size, uint64_t alignment,
                                      uint64_t *cursor, uint64_t *offset)
{
    if (cursor == nullptr || offset == nullptr ||
        !AlignSparseWorkspace(*cursor, alignment, offset)) {
        return false;
    }
    return CheckedAddU64(*offset, size, cursor);
}

// Producer/consumer plan for the fused path. One chain = one (b,hv) pair.
// The launch uses adjacent producer/consumer pairs. If chains outnumber the
// available pairs, the device processes successive chain sets on those pairs.
struct ChunkGatedDeltaRuleFwdPipelinePlan {
    uint32_t chainCount;
    uint32_t maxChunks;
    uint32_t launchGroups;
    uint32_t producerGroups;
    uint32_t consumerGroups;
    uint64_t workspaceOffset;
    uint64_t workspaceBytes;
    uint64_t totalWorkspaceBytes;
};

// Each producer group may spill one 64 KiB intermediate tile; consumer groups
// keep their recurrent state on chip.
inline constexpr uint64_t kChunkGatedDeltaRuleFwdPipelineBytesPerChain = 64 * 1024;
inline constexpr uint64_t kChunkGatedDeltaRuleFwdPipelineMinWorkspace = 1024 * 1024;

inline bool BuildChunkGatedDeltaRuleFwdPipelinePlan(
    uint64_t batch, uint64_t valueHeads, uint64_t tokens,
    uint64_t sequenceCount, uint64_t chunkCount, bool isVarlen,
    uint64_t aicCores, uint64_t alignment,
    ChunkGatedDeltaRuleFwdPipelinePlan *plan)
{
    constexpr uint64_t kChunk = 64;
    if (plan == nullptr || alignment == 0 || valueHeads == 0 || aicCores == 0) {
        return false;
    }
    const uint64_t chainsPerSequence = isVarlen ? sequenceCount : batch;
    uint64_t chains = 0;
    if (chainsPerSequence == 0 || !CheckedMulU64(chainsPerSequence, valueHeads, &chains) ||
        chains > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    const uint64_t pairs = aicCores / 2;
    if (pairs == 0) {
        return false;
    }
    const uint64_t launchChains = chains < pairs ? chains : pairs;
    uint64_t maxChunks = chunkCount;
    if (!isVarlen) {
        if (tokens == 0) {
            return false;
        }
        maxChunks = tokens / kChunk + (tokens % kChunk != 0);
    }
    if (maxChunks == 0 || maxChunks > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    uint64_t scratch = 0;
    if (!CheckedMulU64(chains, kChunkGatedDeltaRuleFwdPipelineBytesPerChain, &scratch)) {
        return false;
    }
    if (scratch < kChunkGatedDeltaRuleFwdPipelineMinWorkspace) {
        scratch = kChunkGatedDeltaRuleFwdPipelineMinWorkspace;
    }
    uint64_t cursor = 0;
    if (!PlaceSparseWorkspaceRegion(scratch, alignment, &cursor, &plan->workspaceOffset)) {
        return false;
    }
    plan->chainCount = static_cast<uint32_t>(chains);
    plan->maxChunks = static_cast<uint32_t>(maxChunks);
    plan->launchGroups = static_cast<uint32_t>(2 * launchChains);
    plan->producerGroups = static_cast<uint32_t>(chains);
    plan->consumerGroups = static_cast<uint32_t>(chains);
    plan->workspaceBytes = scratch;
    plan->totalWorkspaceBytes = cursor;
    return true;
}

} // namespace optiling

#endif // GDN_CHUNK64_SPARSE_TILING_H
