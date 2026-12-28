// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once
#include "c0.h"

namespace FlashKdaCp {
constexpr int MAX_SEGMENTS = Contract::MaxSegments;
constexpr int ARENA = 4 * LANE_BYTES;
constexpr int STATE_OFFSET = ARENA + 2 * LINE_BYTES;
constexpr int SCRATCH_OFFSET = STATE_OFFSET + 2 * STATE_BYTES;
constexpr int GROUP_BYTES = SCRATCH_OFFSET + sizeof(Scratch);
// Legacy standalone scratch-size assertion only. Session width comes from
// the common Cube/Vector resource limit, independently of this old budget.
constexpr int LegacyScratchBanks = 20;
static_assert(GROUP_BYTES * LegacyScratchBanks < (32 << 20));


#include "communication/state_transfer.inc"

#include "compute/prepare_tile.inc"

} // namespace FlashKdaCp
