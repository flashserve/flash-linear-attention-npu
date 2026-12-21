// SPDX-License-Identifier: BSD-3-Clause
#ifndef FLA_CHUNK_GDN2_FWD_TILING_DATA_H
#define FLA_CHUNK_GDN2_FWD_TILING_DATA_H

#include <stdint.h>

namespace Gdn2Forward {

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
    TrainingCache = 1u << 12,
};

} // namespace Gdn2Forward
#endif
