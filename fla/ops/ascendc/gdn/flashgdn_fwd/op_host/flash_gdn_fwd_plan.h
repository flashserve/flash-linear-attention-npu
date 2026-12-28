// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include "../op_kernel/flashgdn_fwd_tiling_data.h"

namespace optiling::flashgdn_detail {
using FlashGdn::FlashGdnFwdTilingData;

inline uint64_t CeilDiv(uint64_t value, uint64_t divisor)
{
    return value / divisor + (value % divisor != 0);
}

inline bool CheckedMul(uint64_t a, uint64_t b, uint64_t &out)
{
    if (b && a > INT64_MAX / b) return false;
    out = a * b;
    return true;
}

inline bool AppendRegion(uint64_t &end, uint64_t &offset, uint64_t bytes)
{
    if (end > INT64_MAX - 511) return false;
    offset = (end + 511) & ~uint64_t{511};
    if (bytes > INT64_MAX - offset) return false;
    end = offset + bytes;
    return true;
}

inline bool PlanChunks(FlashGdnFwdTilingData &t, const int64_t *counts, int64_t count, uint64_t pairs)
{
    const uint64_t blocks = CeilDiv(t.tokens, FlashGdn::kChunkSize);
    if (!t.isVarlen) {
        t.streamChunks = blocks;
        t.publicChunks = CeilDiv(t.tokens, t.chunkSize);
        return count == 0 && pairs == 0;
    }
    if (!counts || count != static_cast<int64_t>(t.sequenceCount) || pairs < blocks || pairs > t.tokens) return false;
    const uint64_t group = t.chunkSize / FlashGdn::kChunkSize;
    for (int64_t i = 0; i < count; ++i) {
        if (counts[i] < 0 || static_cast<uint64_t>(counts[i]) > pairs - t.streamChunks) return false;
        if (!counts[i]) t.hasEmptySequences = 1;
        t.streamChunks += counts[i];
        t.publicChunks += CeilDiv(counts[i], group);
    }
    return t.streamChunks == pairs;
}

inline bool PlanWorkspace(FlashGdnFwdTilingData &t, uint64_t chains, uint64_t sys)
{
    using namespace FlashGdn::Stream32;
    using namespace FlashGdn::Features;
    // 任务数已限于 uint32。打分槽按物理首行与序列号寻址，GVA 的同源头共享。
    const uint64_t rows = t.batch * t.tokens;
    const uint64_t scores = (rows / FlashGdn::kChunkSize + t.sequenceCount) * t.keyHeads;
    const uint64_t slots = static_cast<uint64_t>(t.stateCores) * DEPTH;
    const uint64_t seedBytes = t.hasInitialState ? chains * kSeedBytes : 0;
    t.streamBytes = scores * (kScoreBytes + LINE) + slots * (RECORD + 3 * LINE) +
                    kSeedBytes + kEyeBytes + seedBytes;
    uint64_t end = t.streamBytes;
    if ((t.features & kNorm) && !(t.features & kKeep)) {
        const uint64_t bytes = rows * t.keyHeads * FlashGdn::kHeadDim * sizeof(uint16_t);
        if (!AppendRegion(end, t.normQOffset, bytes) || !AppendRegion(end, t.normKOffset, bytes)) return false;
    }
    if ((t.features & kGate) && !AppendRegion(end, t.gateOffset, rows * t.valueHeads * sizeof(float))) return false;
    if (t.features & (kVFirst | kBf16State)) {
        const uint64_t bytes = chains * FlashGdn::kHeadDim * FlashGdn::kHeadDim * sizeof(float);
        if (t.hasInitialState && !AppendRegion(end, t.seedKvOffset, bytes)) return false;
        if (!(t.features & kNoFinal) && !AppendRegion(end, t.finalKvOffset, bytes)) return false;
    }
    t.userWorkspaceBytes = end;
    return sys <= std::numeric_limits<std::size_t>::max() && end <= std::numeric_limits<std::size_t>::max() - sys;
}

inline bool BuildPlan(FlashGdnFwdTilingData &t, int64_t b, int64_t tokens, int64_t n,
                      int64_t hk, int64_t hv, bool packed, bool hasInitial, float scale,
                      uint32_t cubes, uint32_t vectors, uint64_t sys, const int64_t *seqChunkCounts,
                      int64_t seqCount, uint64_t totalChunks, uint64_t tokenMajorMask,
                      uint64_t chunkSize, uint64_t features)
{
    using namespace FlashGdn::Features;
    const uint32_t launchCores = std::min(cubes, vectors / 2);
    if (!launchCores || b <= 0 || n <= 0 || tokens <= 0 || tokens > UINT32_MAX - 31 ||
        hk <= 0 || hv <= 0 || hv % hk || (packed ? b != 1 : n != b) || !std::isfinite(scale) ||
        sys > INT64_MAX || tokenMajorMask > 31 || (chunkSize != 32 && chunkSize != 64 && chunkSize != 128) ||
        (features & ~kAll) || ((features & kAllowNeg) && !(features & kSigmoid)) ||
        ((features & kBf16State) && !hasInitial) || ((features & kBias) && !(features & kGate))) return false;
    t = {};
    t.abiVersion = FlashGdn::kAbiVersion;
    t.batch = b;
    t.tokens = tokens;
    t.sequenceCount = n;
    t.keyHeads = hk;
    t.valueHeads = hv;
    t.isVarlen = packed;
    t.hasInitialState = hasInitial;
    t.features = features;
    t.chunkSize = chunkSize;
    t.tokenMajorMask = tokenMajorMask;
    t.scale = scale;
    if (!PlanChunks(t, seqChunkCounts, seqCount, totalChunks)) return false;

    // 32 位游标需留出轮转的余量。这也将 B*T*Hv 限于 32*UINT32_MAX，
    // N*Hv、B*publicChunks*Hv 均不超过 UINT32_MAX，后续字节地址用 uint64。
    uint64_t chains = 0, tasks = 0;
    if (!CheckedMul(n, hv, chains) || !CheckedMul(b, t.streamChunks, tasks) || !CheckedMul(tasks, hv, tasks) ||
        chains > UINT32_MAX - launchCores || tasks > UINT32_MAX - 2ULL * launchCores ||
        static_cast<uint64_t>(hv - 1) > UINT32_MAX / (FlashGdn::kHeadDim * sizeof(uint16_t))) return false;

    // 打分与递推的分核只在 host 决定一次，设备用同一分配划分记录队列。
    t.cubeCores = launchCores;
    t.scoreCores = (launchCores + 4) / 5;
    t.stateCores = launchCores == 1 ? 1 : launchCores - t.scoreCores;
    if (t.scoreCores >= 4 && t.stateCores * 5ULL == launchCores * 4ULL && t.stateCores % 2 == 0 &&
        chains >= t.stateCores + 2 && 2ULL * (hv / hk) * (t.scoreCores - 2) > t.stateCores + 2) {
        t.scoreCores -= 2;
        t.stateCores += 2;
    }
    return PlanWorkspace(t, chains, sys);
}
} // namespace optiling::flashgdn_detail
