// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "op_api/flash_kda_cp.h"
#include "../op_kernel/scan_layout.h"
#include "../op_kernel/prepare_policy.h"

namespace FlashKdaCp::Host {
constexpr int MaxRanks = 128;
constexpr int HelperCapacity = 8;
constexpr int SlotsPerHelper = 5;
constexpr int MaxSegments = 64;
constexpr int Levels = 7;
// Segment descriptors (and single-segment MR words) keep their offsets.
constexpr int QkGroupWord = 3 + 5 * MaxSegments;
constexpr int ModeWord = QkGroupWord + 1;
constexpr int ScaleWord = ModeWord + 1;
constexpr int BoundWord = ScaleWord + 1;
constexpr int HeaderWords = BoundWord + 1;
constexpr int Norm = 1, Sigmoid = 2, RawGate = 4, HasAlpha = 8;
constexpr int GateFloat = 16, BetaFloat = 32;
constexpr int WithBias = 64;
constexpr int WithSeed = 128;
constexpr int WithFinal = 256, StateVK = 512;
constexpr int StateMask = WithSeed | WithFinal;
constexpr int ExtendedMask = GateFloat | BetaFloat | WithBias | StateMask;
constexpr int LegacyMode = Norm | Sigmoid | RawGate | HasAlpha;
constexpr int MaxWords = HeaderWords + 2 * Levels * MaxSegments + MultiRootLayout::Words;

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

struct ZigzagBinding {
    const int32_t *local;
    int length, front, pre[2], post[2];
    bool splitTurn = false;
};
bool BuildZigzag(const FlashKdaCpTopology&, const FlashKdaCpShape&, const ZigzagBinding&, Plan&, int);

// Classify the placement as one, two or three-or-more hosts.
bool ValidTopology(const FlashKdaCpTopology &topology, int &hosts);
bool BuildPlan(const FlashKdaCpTopology &topology, const FlashKdaCpShape &shape, Plan &plan, int groups);
} // namespace FlashKdaCp::Host
