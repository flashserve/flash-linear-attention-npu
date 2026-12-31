// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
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
        t.chunks = blocks;
        return count == 0 && pairs == 0;
    }
    if (!counts || count != static_cast<int64_t>(t.sequenceCount) || pairs < blocks || pairs > t.tokens) return false;
    for (int64_t i = 0; i < count; ++i) {
        if (counts[i] < 0 || static_cast<uint64_t>(counts[i]) > pairs - t.chunks) return false;
        if (!counts[i]) t.hasEmptySequences = 1;
        t.chunks += counts[i];
    }
    return t.chunks == pairs;
}

// 不信任图入口给出的下标值。调用前已核实两个张量的秩、dtype 和实际元素数。
inline bool CheckPackedValues(const FlashGdnFwdTilingData &t, const int64_t *cu, const int64_t *indices,
                              const int64_t *counts, std::string &reason)
{
    if (!cu || !indices || !counts) {
        reason = "packed metadata unavailable: expected host-readable boundaries, pairs and counts";
        return false;
    }
    if (cu[0] != 0 || cu[t.sequenceCount] != static_cast<int64_t>(t.tokens)) {
        reason = "actual first,last=" + std::to_string(cu[0]) + "," + std::to_string(cu[t.sequenceCount]) +
                 "; expected 0," + std::to_string(t.tokens);
        return false;
    }
    uint64_t pair = 0;
    for (uint64_t s = 0; s < t.sequenceCount; ++s) {
        const int64_t begin = cu[s], end = cu[s + 1];
        if (end < begin || end > static_cast<int64_t>(t.tokens)) {
            reason = "sequence " + std::to_string(s) + " has invalid interval [" + std::to_string(begin) + "," +
                     std::to_string(end) + "); expected nondecreasing boundaries within T=" + std::to_string(t.tokens);
            return false;
        }
        const uint64_t blocks = CeilDiv(end - begin, FlashGdn::kChunkSize);
        if (static_cast<uint64_t>(counts[s]) != blocks || blocks > t.chunks - pair) {
            reason = "sequence " + std::to_string(s) + " has count=" + std::to_string(counts[s]) +
                     "; expected " + std::to_string(blocks) + " BT32 pairs within the index table";
            return false;
        }
        if ((t.features & FlashGdn::Features::kHistory) && indices[2 * t.chunks + s] != static_cast<int64_t>(pair)) {
            reason = "history base for sequence " + std::to_string(s) + " is " +
                     std::to_string(indices[2 * t.chunks + s]) + "; expected " + std::to_string(pair);
            return false;
        }
        for (uint64_t c = 0; c < blocks; ++c, ++pair) {
            if (indices[2 * pair] != static_cast<int64_t>(s) || indices[2 * pair + 1] != static_cast<int64_t>(c)) {
                reason = "pair " + std::to_string(pair) + " is (" + std::to_string(indices[2 * pair]) + "," +
                         std::to_string(indices[2 * pair + 1]) + "); expected (" + std::to_string(s) + "," +
                         std::to_string(c) + ")";
                return false;
            }
        }
    }
    return true; // PlanChunks 已验证 sum(counts) == t.chunks。
}

inline bool PlanWorkspace(FlashGdnFwdTilingData &t, uint64_t chains, uint64_t sys)
{
    using namespace FlashGdn::Stream32;
    using namespace FlashGdn::Features;
    // 限制可复用的 score、私有 Q/K 及 gate 总预算。至少容纳一个完整块的所有头。
    // 额外保留每段一个打分槽，吸收非对齐起点；队列、状态和公开输出不在此预算内。
    // 一窗留足流水启动和清槽成本的摊销空间，避免刚越界即产生很短的尾窗。
    constexpr uint64_t budget = 448ULL << 20;
    const bool privateNorm = (t.features & kNorm) && !(t.features & kKeep);
    const bool privateGate = (t.features & kGate) && !(t.features & kKeep);
    const uint64_t perRow = (privateNorm ? 2 * t.keyHeads * FlashGdn::kHeadDim * sizeof(uint16_t) : 0) +
                            (privateGate ? t.valueHeads * sizeof(float) : 0);
    const uint64_t perBlock = (kScoreBytes + LINE) * t.keyHeads + FlashGdn::kChunkSize * perRow;
    // 没有私有输入时切分仅节省打分空间，实测跨窗会合和状态交接超出性能预算。
    const uint64_t capacity = perRow ? std::max<uint64_t>(1, budget / perBlock) : t.batch * t.chunks;
    t.windowChunks = std::min(t.batch * t.chunks, capacity);
    if (t.chunks > capacity) {
        // 相同窗数下均分，避免最后只跑少量块，同时降低最大单窗占用。
        t.windowChunks = CeilDiv(t.chunks, CeilDiv(t.chunks, capacity));
    }
    // 短序列按完整 batch 成组。长序列按 32 行块切，不让一个窗口横跨两个不完整 batch。
    if (!t.isVarlen && t.chunks <= capacity) t.windowChunks -= t.windowChunks % t.chunks;
    const uint64_t rows = std::min(t.batch * t.tokens, t.windowChunks * FlashGdn::kChunkSize);
    t.scoreSlots = (rows / FlashGdn::kChunkSize + t.sequenceCount) * t.keyHeads;
    const uint64_t slots = static_cast<uint64_t>(t.stateCores) * DEPTH;
    const uint64_t seedBytes = t.hasInitialState ? chains * kSeedBytes : 0;
    t.streamBytes = t.scoreSlots * (kScoreBytes + LINE) + slots * (RECORD + 3 * LINE) +
                    kSeedBytes + kEyeBytes + seedBytes;
    uint64_t end = t.streamBytes;
    if (privateNorm) {
        const uint64_t bytes = rows * t.keyHeads * FlashGdn::kHeadDim * sizeof(uint16_t);
        if (!AppendRegion(end, t.normQOffset, bytes) || !AppendRegion(end, t.normKOffset, bytes)) return false;
    }
    if (privateGate && !AppendRegion(end, t.gateOffset, rows * t.valueHeads * sizeof(float))) return false;
    // 导出 h 时复用下一块首态；否则按头暂存。packed 窗首和窗尾可能是两条不同的链。
    if (t.windowChunks < t.chunks && !(t.features & kHistory) &&
        !AppendRegion(end, t.carryOffset, (t.isVarlen ? 2 : 1) * t.valueHeads * kSeedBytes)) return false;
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
        sys > INT64_MAX || tokenMajorMask > 31 || chunkSize != FlashGdn::kChunkSize ||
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
    t.tokenMajorMask = tokenMajorMask;
    t.scale = scale;
    if (!PlanChunks(t, seqChunkCounts, seqCount, totalChunks)) return false;

    // 32 位游标需留出轮转的余量。这也将 B*T*Hv 限于 32*UINT32_MAX，
    // N*Hv、B*chunks*Hv 均不超过 UINT32_MAX，后续字节地址用 uint64。
    uint64_t chains = 0, tasks = 0;
    if (!CheckedMul(n, hv, chains) || !CheckedMul(b, t.chunks, tasks) || !CheckedMul(tasks, hv, tasks) ||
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
