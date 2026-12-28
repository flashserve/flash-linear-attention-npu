#pragma once

#include <cstdint>

// Binary layout must match optiling::ChunkKdaBwdFusedTilingData.
struct ChunkKdaBwdFusedTilingData {
    uint64_t seqLen;
    uint64_t chunkNum;
    uint64_t headNum;
    uint64_t scale;
    uint64_t lowerBound;
    uint64_t taskCount;
    uint64_t blockNum;
};
