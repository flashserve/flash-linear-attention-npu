// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "metadata.h"
#include "state_channel.h"
#include "prepare/arch22/chunk_kda_fwd_prepare_vector.h"
#include "prepare/arch22/chunk_kda_fwd_prepare_cube.h"

namespace FlashKdaCp {
using namespace AscendC;
using KdaPrepare::Arch22::Gm;

constexpr int K = 128;
constexpr int BT = 64;
constexpr int TILE = BT * K;
constexpr int HALF_H = K * K / 2;
constexpr int HALF_X = TILE / 2;
constexpr int LANE_BYTES = STATE_BYTES / 2 + 2 * LINE_BYTES;


// Cache only the Prepare outputs. All recurrent steps share one state workspace.
template<int Tiles>
struct TileCache {
    uint8_t prepare[KdaPrepare::Arch22::GroupBytes];
    // C0 uses the full Prepare ABI. Batched paths consume only the
    // last valid row of the accumulated gate in each chunk.
#ifdef FLA_CP_OVERLAP_SCAN
    // Full Qg rows use output storage. Reserve the second head prefix in the saved space.
    static constexpr int Capacity = Tiles == 1 ? 1 : Tiles + 32;
    float gk[Tiles == 1 ? TILE : Capacity * K];
    bfloat16_t w[TILE * Capacity], u[TILE * Capacity], kg[TILE * Capacity], qg[TILE], aqk[BT * BT * Capacity];
#else
    float gk[Tiles == 1 ? TILE : Tiles * K];
    bfloat16_t w[TILE * Tiles], u[TILE * Tiles], kg[TILE * Tiles], qg[TILE * Tiles], aqk[BT * BT * Tiles];
#endif
    bfloat16_t shadow[K * K], x[TILE];
    float product[TILE], delta[K * K];
};

using Scratch = TileCache<1>;

template<class T>
__aicore__ inline GM_ADDR Bytes(__gm__ T* p)
{
    return reinterpret_cast<GM_ADDR>(p);
}

#include "communication/fence.inc"

#include "compute/tile.inc"

} // namespace FlashKdaCp
