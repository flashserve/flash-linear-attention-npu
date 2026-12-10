#pragma once

#include <cstdint>
#include <register/tilingdata_base.h>

namespace optiling {

BEGIN_TILING_DATA_DEF(ChunkKdaFwdTilingData)
#include "chunk_kda_fwd_tiling_fields.def"
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(ChunkKdaFwd, ChunkKdaFwdTilingData)

struct ChunkKdaFwdCompileInfo {};
} // namespace optiling
