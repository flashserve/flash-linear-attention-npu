/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#pragma once
#include <algorithm>
#include <cstdint>
#include "tiling/platform/platform_ascendc.h"
#include "../../../op_kernel/internal/common/gdn_core_budget_policy.h"

namespace optiling {
struct GdnCoreBudget {
    uint32_t cubeNum{0};
    uint32_t vectorNum{0};
    uint32_t mixedCube{0};
    bool valid;
};


inline GdnCoreBudget GetGdnCoreBudget(const platform_ascendc::PlatformAscendC &platform,
                                      uint32_t vectorSubblocks = 0)
{
    if (vectorSubblocks == 0) {
        vectorSubblocks = platform.GetCurNpuArch() == NpuArch::DAV_9201
        ? 1U : GDN::GDN_MIX_VECTOR_SUBBLOCKS;
    }
    const uint32_t cube = platform.GetCoreNumAic();
    const uint32_t vector = platform.GetCoreNumAiv();
    const uint32_t mixed = std::min(cube, vector/vectorSubblocks);
    return {cube, vector, mixed, mixed != 0 };
}

}  // namespace optiling
