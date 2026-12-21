// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <register/tilingdata_base.h>
namespace optiling {
BEGIN_TILING_DATA_DEF(ChunkGdn2FwdTilingData)
TILING_DATA_FIELD_DEF(uint32_t, sequences);
TILING_DATA_FIELD_DEF(uint32_t, length);
TILING_DATA_FIELD_DEF(uint32_t, heads);
TILING_DATA_FIELD_DEF(uint32_t, keyWidth);
TILING_DATA_FIELD_DEF(uint32_t, valueWidth);
TILING_DATA_FIELD_DEF(uint32_t, chunk);
TILING_DATA_FIELD_DEF(uint32_t, groups);
TILING_DATA_FIELD_DEF(uint32_t, flags);
TILING_DATA_FIELD_DEF(float, scale);
TILING_DATA_FIELD_DEF(float, lower);
TILING_DATA_FIELD_DEF(uint32_t, panel);
TILING_DATA_FIELD_DEF(uint32_t, tile);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(ChunkGdn2Fwd, ChunkGdn2FwdTilingData)
struct ChunkGdn2FwdCompileInfo {};
} // namespace optiling
