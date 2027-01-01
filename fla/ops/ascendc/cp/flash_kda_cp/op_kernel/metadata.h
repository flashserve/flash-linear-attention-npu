// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cstddef>
#include <cstdint>
#include "scan_layout.h"

namespace FlashKdaCp {
// Shared GM wire format. These option words are data, not TilingKeys.
namespace Contract {
constexpr int MaxRanks = 128;
// Rank-local token budget for direct causal dots. Separate from C64
// rounding, so changing a replay window never changes the chosen math.
constexpr int ScoreChunk = 64;
constexpr int DirectScoreTokens = 4 * ScoreChunk;
constexpr int HelperCapacity = 8;
constexpr int SlotsPerHelper = 5;
// Inline plan capacity only. Dynamic plans store two shard ranges instead.
constexpr int MaxSegments = 64;
constexpr int TaskListWord = 16;
constexpr int DependentCountWord = 18;
struct SegmentTask {
    int segment;
    int firstChunk;
};
constexpr int LocalEdgesWord = 14; // after two descriptors, aligned GM address
static_assert(LocalEdgesWord % 2 == 0 && LocalEdgesWord >= 3 + 2 * 5);
constexpr int Levels = 7;
// Segment descriptors (and single-segment MR words) keep their offsets.
constexpr int QkGroupWord = 3 + 5 * MaxSegments;
// Indexed plans retain the two shard ranges. At most the first and
// last piece of either shard can participate in the communication DAG.
constexpr int WireCountWord = 20;
constexpr int WireBase = WireCountWord + 1;
constexpr int WireWords = 7; // start, stop, from, to, direction, ordinal, C64 prefix
constexpr int WireLimit = 4;
static_assert(DependentCountWord < WireCountWord && WireBase + WireLimit * WireWords <= QkGroupWord);
constexpr int ModeWord = QkGroupWord + 1;
constexpr int ScaleWord = ModeWord + 1;
constexpr int BoundWord = ScaleWord + 1;
constexpr int HeaderWords = BoundWord + 1;
static_assert(TaskListWord % 2 == 0 && TaskListWord >= LocalEdgesWord + 2 &&
              DependentCountWord >= TaskListWord + 2 && DependentCountWord < QkGroupWord);
constexpr int Norm = 1, Sigmoid = 2, RawGate = 4, HasAlpha = 8;
constexpr int GateFloat = 16, BetaFloat = 32;
constexpr int WithBias = 64;
constexpr int WithSeed = 128;
constexpr int WithFinal = 256, StateVK = 512;
constexpr int WithIO = 1024;
constexpr int WithCheckpoints = 2048;
// Host plan identity, never a TilingKey or part of the public ABI.
enum class Saves : uint8_t { None, Intermediate, Recompute, RecomputeH, Full };
constexpr int StateMask = WithSeed | WithFinal | WithCheckpoints;
constexpr int PlanWords = HeaderWords + 2 * Levels * MaxSegments + MultiRootLayout::Words;
constexpr int IoWord = (PlanWords + 1) & ~1;
struct ForwardIO {
    uint64_t h0, aqk, akk, gk, w, qg, kg, corrected, h, qHat, kHat, qRstd, kRstd, betaEff;
    uint64_t segmented;
    uint64_t stride[5][3];  // Logical H,T,D strides in elements. Beta has no D.
};
static_assert((IoWord * 4) % alignof(ForwardIO) == 0);
constexpr int ExtendedMask = GateFloat | BetaFloat | WithBias | StateMask | WithIO;
constexpr int LegacyMode = Norm | Sigmoid | RawGate | HasAlpha;

constexpr int SegmentBase = 3;
constexpr int SegmentWords = 5;
constexpr int LocalTurn = -2;
constexpr int Boundary = -1;
constexpr int FoldedPart = 2;
constexpr int ColumnLanes = 4;
constexpr int SliceBase = 2 * ColumnLanes;
constexpr int SliceUp = 2;
constexpr int SliceDown = 3;
constexpr int SignalLines = 24;
constexpr int DirectionLanes = 4;
static_assert(SliceBase + 2 * (SliceDown + 1) <= SignalLines);
} // namespace Contract

struct Segment {
    int start;
    int stop;
    int from;
    int to;
    int part;
};
struct View {
    int tokens;
    int heads;
    int segments;
    Segment parts[Contract::MaxSegments];
    int qkGroup;
    int mode;
    float scale;
    float bound;
};

static_assert(sizeof(int) == sizeof(int32_t) && sizeof(float) == sizeof(int32_t));
static_assert(sizeof(Segment) == Contract::SegmentWords * sizeof(int32_t));
static_assert(offsetof(View, parts) == Contract::SegmentBase * sizeof(int32_t));
static_assert(offsetof(View, qkGroup) == Contract::QkGroupWord * sizeof(int32_t));
static_assert(offsetof(View, mode) == Contract::ModeWord * sizeof(int32_t));
static_assert(offsetof(View, scale) == Contract::ScaleWord * sizeof(int32_t));
static_assert(offsetof(View, bound) == Contract::BoundWord * sizeof(int32_t));
static_assert(sizeof(View) == Contract::HeaderWords * sizeof(int32_t));
} // namespace FlashKdaCp
