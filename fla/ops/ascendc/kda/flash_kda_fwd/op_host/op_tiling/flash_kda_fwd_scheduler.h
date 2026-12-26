/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#pragma once
#include <algorithm>
#include <vector>
#include "../../op_kernel/flash_kda_fwd_struct.h"

namespace FlashKdaFwdArch22 {
struct Sequence {
    uint32_t start;
    uint32_t length;
    uint32_t chunkBase;
};

// Avoid an extra pair on the busiest core when the quotient is even.
inline uint32_t PairBudget(uint32_t streams, uint32_t cores)
{
    if (streams <= cores) {
        return 0;
    }
    if (streams <= 2 * cores) {
        return streams - cores;
    }
    const uint32_t perCore = streams / cores;
    return perCore % 2 == 0 ? perCore / 2 * cores : streams / 2;
}

inline void AppendTasks(const FlashKdaFwdTiling &t, const Sequence &span, uint32_t seq, uint32_t &pairs,
                        std::vector<FlashKdaFwdTask> &tasks)
{
    auto append = [&](uint32_t first, uint32_t second, uint32_t flags) {
        tasks.push_back({seq, span.start, span.length, span.chunkBase, first / t.G, first, second, flags});
    };
    // Pair within a query head first. For odd groups the remaining heads
    // can still share a pipeline, with separate Q/K normalization.
    std::vector<uint32_t> remaining;
    for (uint32_t hk = 0; hk < t.HK; ++hk) {
        const uint32_t end = (hk + 1) * t.G;
        uint32_t hv = hk * t.G;
        while (hv + 1 < end && pairs > 0) {
            append(hv, hv + 1, kTaskFlagDual | kTaskFlagShareQk);
            hv += 2;
            --pairs;
        }
        while (hv < end) {
            remaining.push_back(hv++);
        }
    }
    size_t i = 0;
    while (i + 1 < remaining.size() && pairs > 0) {
        append(remaining[i], remaining[i + 1], kTaskFlagDual);
        i += 2;
        --pairs;
    }
    for (; i < remaining.size(); ++i) {
        append(remaining[i], kInvalidHead, 0U);
    }
}

inline uint64_t TaskWeight(const FlashKdaFwdTask &task)
{
    const auto chunks = (uint64_t(task.seqLen) + kChunk - 1) / kChunk;
    return std::max<uint64_t>(1, chunks) * ((task.flags & kTaskFlagDual) ? 2 : 1);
}

// Longest processing time first. Stable order and a lowest-core tie break
// keep the two vector sub-blocks and the cube on the same task sequence.
inline bool BuildSchedule(FlashKdaFwdTilingData &plan, const std::vector<Sequence> &spans, uint32_t cores)
{
    auto &t = plan.header;
    if (cores == 0 || cores > kMaxCores || spans.empty() || spans.size() * t.HV > 2 * kMaxTasks) {
        return false;
    }
    uint32_t pairs = PairBudget(spans.size() * t.HV, cores);
    std::vector<FlashKdaFwdTask> tasks;
    for (uint32_t seq = 0; seq < spans.size(); ++seq) {
        AppendTasks(t, spans[seq], seq, pairs, tasks);
    }
    if (tasks.size() > kMaxTasks) {
        return false;
    }
    t.blockDim = std::min<uint32_t>(tasks.size(), cores);
    std::stable_sort(tasks.begin(), tasks.end(),
                     [](const auto &a, const auto &b) { return TaskWeight(a) > TaskWeight(b); });
    std::vector<uint64_t> loads(t.blockDim, 0);
    std::vector<std::vector<FlashKdaFwdTask>> perCore(t.blockDim);
    for (const auto &task : tasks) {
        auto lightest = std::min_element(loads.begin(), loads.end());
        perCore[lightest - loads.begin()].push_back(task);
        *lightest += TaskWeight(task);
    }
    auto *cursor = plan.tasks;
    for (uint32_t core = 0; core < t.blockDim; ++core) {
        cursor = std::copy(perCore[core].begin(), perCore[core].end(), cursor);
        plan.coreRanges[core + 1] = cursor - plan.tasks;
    }
    return true;
}
} // namespace FlashKdaFwdArch22
