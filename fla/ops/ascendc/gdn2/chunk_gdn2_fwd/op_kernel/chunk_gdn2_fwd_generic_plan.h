/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#pragma once
#include <cstdint>

namespace Gdn2Forward {

constexpr uint32_t kGenericStage = 12;
constexpr uint32_t kGenericRows = 64;
constexpr uint32_t kGenericMaxWidth = 256;

constexpr bool ValidWidth(int64_t width)
{
    return width == 32 || width == 48 || width == 64 || width == 128 || width == 256;
}

// X, Qg, Kg, delta and the recurrent state, all in FP32.
#ifdef __CCE_AICORE__
__aicore__
#endif
constexpr uint64_t GenericWorkFloats(uint32_t k, uint32_t v)
{
    return kGenericRows * (3U * k + v) + k * v;
}

} // namespace Gdn2Forward
