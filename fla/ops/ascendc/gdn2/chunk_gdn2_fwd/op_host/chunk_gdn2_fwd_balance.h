/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#pragma once

#include <algorithm>
#include <cstdint>

namespace Gdn2Forward {
// Balance the *serial* state recurrence, not the independent chunk work.
// No extra allocation per sequence or head. A boundary never splits an
// in-sequence head pair (the two Vector workers share the Cube).
inline bool PlanPackedHeads(const int64_t *cu, uint64_t seq, uint32_t heads,
                            uint32_t cores, int64_t *ends)
{
    constexpr uint64_t kPlanningLimit = 1ULL << 18;
    if (!cu || !ends || seq < 2 || heads == 0 || cores < 2 || cores > 32 ||
        seq > kPlanningLimit / heads || seq * ((heads + 1U) / 2U) < cores) return false;
    const uint64_t total = seq * heads;
    const uint64_t uniform = (total + cores - 1U) / cores;
    uint64_t uniformPeak = 0, active = 0, lower = 0, totalWeight = 0;
    for (uint64_t s = 0; s < seq; ++s) {
        if (cu[s] < 0 || cu[s] >= cu[s + 1] || cu[s + 1] > UINT32_MAX) return false;
        const uint64_t weight = (cu[s + 1] - cu[s] + 63) / 64;
        lower = std::max(lower, weight * std::min(2U, heads));
        totalWeight += weight * heads;
        for (uint32_t h = 0; h < heads; ++h) {
            if ((s * heads + h) % uniform == 0) active = 0;
            active += weight;
            uniformPeak = std::max(uniformPeak, active);
        }
    }
    lower = std::max(lower, (totalWeight + cores - 1) / cores);
    if (lower >= uniformPeak) return false;
    const auto partition = [&](uint64_t cap, bool write) {
        uint64_t sum = 0, remaining = seq * ((heads + 1U) / 2U);
        uint32_t count = 1;
        for (uint64_t s = 0; s < seq; ++s) {
            const uint64_t weight = (cu[s + 1] - cu[s] + 63) / 64;
            for (uint32_t h = 0; h < heads; h += 2U, --remaining) {
                const uint64_t pair = weight * std::min(2U, heads - h);
                if (sum + pair > cap || remaining == cores - count) {
                    if (count >= cores) return false;
                    if (write) ends[count - 1] = static_cast<int64_t>(s * heads + h);
                    ++count;
                    sum = 0;
                }
                sum += pair;
            }
        }
        if (write) ends[cores - 1] = static_cast<int64_t>(total);
        return count == cores;
    };
    uint64_t upper = uniformPeak;
    while (lower < upper) {
        const uint64_t mid = lower + (upper - lower) / 2;
        if (partition(mid, false)) upper = mid;
        else lower = mid + 1;
    }
    return lower < uniformPeak && partition(lower, true);
}
} // namespace Gdn2Forward
