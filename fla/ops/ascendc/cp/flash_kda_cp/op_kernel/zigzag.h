// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

namespace FlashKdaCp {
#include "communication/root_drain.inc"
#include "compute/state_entry.inc"
#include "communication/directed_wire.inc"
#include "schedule/zigzag_c1.inc"
#include "communication/directed_shift.inc"
#ifdef FLA_CP_PACKED
#include "schedule/packed.inc"
#endif
#include "schedule/zigzag.inc"
} // namespace FlashKdaCp
