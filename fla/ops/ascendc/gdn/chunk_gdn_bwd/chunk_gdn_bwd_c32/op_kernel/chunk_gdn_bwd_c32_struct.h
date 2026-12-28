// Copyright (c) 2026 Tianjin University, Ltd.
// Licensed under the BSD 3-Clause License.
#pragma once
#include <cstdint>

struct ChunkGdnBwdC32Tiling {
    uint32_t tasks, group, tokens, cores, chunkSize;
    uint32_t hasInitial, hasDht;
    float scale;
};
constexpr uint32_t GDN_BWD32_TILES = 40;
constexpr uint32_t GDN_BWD32_TILE_BYTES = 32 * 32 * sizeof(float);
