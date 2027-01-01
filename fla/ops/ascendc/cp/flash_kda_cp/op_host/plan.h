// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "../op_kernel/metadata.h"
#include "op_api/flash_kda_cp.h"
#include <cstring>
#include <vector>
#include "../op_kernel/scan_layout.h"
#include "../op_kernel/prepare_policy.h"

namespace FlashKdaCp::Host {
using Contract::MaxRanks;
using Contract::HelperCapacity;
using Contract::SlotsPerHelper;
using Contract::MaxSegments;
using Contract::Levels;
using Contract::QkGroupWord;
using Contract::ModeWord;
using Contract::ScaleWord;
using Contract::BoundWord;
using Contract::HeaderWords;
using Contract::Norm;
using Contract::Sigmoid;
using Contract::RawGate;
using Contract::HasAlpha;
using Contract::GateFloat;
using Contract::BetaFloat;
using Contract::WithBias;
using Contract::WithSeed;
using Contract::WithFinal;
using Contract::StateVK;
using Contract::StateMask;
using Contract::ExtendedMask;
using Contract::LegacyMode;
constexpr int MaxWords = Contract::PlanWords;

inline bool SetOptions(int32_t *meta, int group, int mode, float scale, float bound)
{
    if (meta[QkGroupWord] == group && meta[ModeWord] == mode &&
        !std::memcmp(meta + ScaleWord, &scale, sizeof(scale)) &&
        !std::memcmp(meta + BoundWord, &bound, sizeof(bound))) return false;
    meta[QkGroupWord] = group;
    meta[ModeWord] = mode;
    std::memcpy(meta + ScaleWord, &scale, sizeof(scale));
    std::memcpy(meta + BoundWord, &bound, sizeof(bound));
    return true;
}

struct Plan {
    int32_t route;
    int32_t localFirst;
    int32_t longest;
    int32_t words;
    int32_t meta[MaxWords];
    int32_t primary;
    int32_t launch = 0;
    bool ragged = false;
    PrepPolicy split = PrepPolicy::None;

    bool dynamic = false;
    bool sendFirst = false;
    bool tree = false;
    bool UsesMultiRoot() const { return tree; }

    // Upper bound on the private cache request, independent of actual allocation.
    int CacheTokens(int groups) const;

    // Only the suffix can have a successor. Reverse traversal places it first.
    int OutgoingTokens() const
    {
        if (route != FLASH_KDA_CP_SCAN || !meta[2]) return 0;
        const auto *first = meta + 3;
        if (first[3] >= 0) return first[1] - first[0];
        const auto *last = meta + 3 + 5 * (meta[2] - 1);
        return last[3] < 0 ? 0 : last[1] - last[0];
    }
};

// A front count of zero denotes the single directed Contiguous shard.
struct ShardBinding {
    const int32_t *local;
    int length, front, pre[2], post[2];
    bool splitTurn = false;
    Contract::Saves saves = Contract::Saves::None;
    int protocol = 0;
};
using ZigzagBinding = ShardBinding;
bool BuildZigzag(const FlashKdaCpTopology&, const FlashKdaCpShape&, const ZigzagBinding&, Plan&, int);

// Select globally before entering any bounded inline planner. In the dynamic
// case, construct local edges for the C API or verify the ACLNN descriptors.
bool PlanSegments(const FlashKdaCpTopology&, const FlashKdaCpShape&, const ShardBinding*,
                  Plan&, int, std::vector<int32_t>&);

// Stable dependency prefix, followed by independent segments in decreasing cost.
std::vector<Contract::SegmentTask> SegmentOrder(const Plan&, const int32_t*, int&);

// Classify the placement as one, two or three-or-more hosts.
bool ValidTopology(const FlashKdaCpTopology &topology, int &hosts);
bool BuildPlan(const FlashKdaCpTopology &topology, const FlashKdaCpShape &shape, Plan &plan, int groups);
} // namespace FlashKdaCp::Host
