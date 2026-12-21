// SPDX-License-Identifier: BSD-3-Clause
#ifndef FLA_CHUNK_GDN2_FWD_TILING_DATA_H
#define FLA_CHUNK_GDN2_FWD_TILING_DATA_H

#include <stdint.h>

namespace Gdn2Forward {

enum class StorageType : uint32_t {
    Float16,
    BFloat16,
    Float32,
};

enum Flag : uint32_t {
    Packed = 1u << 0,
    Normalize = 1u << 1,
    RawGate = 1u << 2,
    BoundedGate = 1u << 3,
    BWSigmoid = 1u << 4,
    NegativeEigenvalue = 1u << 5,
    HasALog = 1u << 6,
    HasDtBias = 1u << 7,
    HasInitialState = 1u << 8,
    FinalState = 1u << 9,
    ChunkStates = 1u << 10,
    StateVFirst = 1u << 11,
};

struct TilingData {
    uint64_t tokensPerBatch;
    uint64_t tokenCapacity;
    uint64_t workCount;
    uint32_t sequenceCount;
    uint32_t heads;
    uint32_t keyWidth;
    uint32_t valueWidth;
    uint32_t chunkSize;
    uint32_t valueTile;
    uint32_t valueTiles;
    uint32_t launchGroups;
    uint32_t flags;
    StorageType dtype;
    StorageType gateDtype;
    float scale;
    float lowerBound;
};

} // namespace Gdn2Forward
#endif
