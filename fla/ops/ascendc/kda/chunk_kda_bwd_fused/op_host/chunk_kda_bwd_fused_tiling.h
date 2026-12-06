#pragma once

#include <cstdint>
#include <register/tilingdata_base.h>

namespace optiling {

BEGIN_TILING_DATA_DEF(ChunkKdaBwdFusedTilingData)
TILING_DATA_FIELD_DEF(uint64_t, seqLen);
TILING_DATA_FIELD_DEF(uint64_t, chunkNum);
TILING_DATA_FIELD_DEF(uint64_t, headNum);
TILING_DATA_FIELD_DEF(uint64_t, scale);
TILING_DATA_FIELD_DEF(uint64_t, lowerBound);
TILING_DATA_FIELD_DEF(uint64_t, useBetaSigmoid);
TILING_DATA_FIELD_DEF(uint64_t, useL2Norm);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(ChunkKdaBwdFused, ChunkKdaBwdFusedTilingData)

struct ChunkKdaBwdFusedCompileInfo {};
} // namespace optiling
