// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

// Included within FlashKdaCp after the session cache and signal helpers.
static_assert(sizeof(ScanGroup::pad) >= 21 * LINE_BYTES);
constexpr int MR_BYTES = MultiRootLayout::Lanes * LANE_BYTES;

#include "compute/root_state.inc"

__aicore__ inline const __gm__ int32_t* StripePlan(const __gm__ View& view)
{
    return reinterpret_cast<const __gm__ int32_t*>(reinterpret_cast<const __gm__ uint8_t*>(&view) + sizeof(View) + view.segments * sizeof(Links));
}

#include "communication/root_slots.inc"

#include "compute/root_operand.inc"

#include "schedule/multiroot.inc"
