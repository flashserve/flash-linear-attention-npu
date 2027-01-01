// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once
#include "prepare_policy.h"
#include "prepare/arch22/chunk_kda_fwd_prepare_resource.h"

#ifndef FLA_CP_HOST_DEVICE
#define FLA_CP_HOST_DEVICE
#endif

namespace FlashKdaCp {
// Leave the last two paired windows comparable in size. Their boundary
// must be an even number of chunks so only the final window has padding.
FLA_CP_HOST_DEVICE inline int PairSpan(int remaining, int capacity, int chunk)
{
    if (remaining <= capacity) return remaining;
    if (remaining >= 2 * capacity) return capacity;
    const int unit = 2 * chunk;
    return ((remaining + 2 * unit - 1) / (2 * unit)) * unit;
}

struct PrepSplit {
    int tail;
    int front;
};

enum class PrepUse { Direct, Pair, Columns, Summary, Entry };

// Geometry in chunk-square tiles. A contraction is a chunk-cube product.
// Compare resource counts by their maximum; these are ranks, not cycles.
namespace TileWork {
constexpr int Chunk = 64;
constexpr int Dim = 128;
constexpr int D = Dim / Chunk;
constexpr int H = D * D;
constexpr int State = 2 * H; // FP32 in BF16 tiles
constexpr int Max(int a, int b) { return a > b ? a : b; }
// BF16 tile equivalents: Q,K,V,gate,beta in; FP32 Gk plus W,U,Kg,Qg,Aqk out.
// Include one store and one load of the AIV/AIC exchange lane. Its footprint
// is a proxy for relay traffic, not a measured bandwidth or latency.
constexpr int BytesPerTile = Chunk * Chunk * sizeof(uint16_t);
constexpr int Relay = KdaPrepare::Arch22::LaneBytes / BytesPerTile;
static_assert(KdaPrepare::Arch22::LaneBytes % BytesPerTile == 0);
constexpr int Prepare = Max(4 * D + 1, (4 * D + 1) + (6 * D + 1) + 2 * Relay);
// W,Kg,Qg,Aqk are shared for Columns. U and output are private.
// Each step publishes a BF16 shadow and reads a FP32 delta.
constexpr int Shared = 3 * D + 1;
constexpr int Private = 2 * D + H + State;
constexpr int Products = 3 * H + D;
constexpr int Step = Max(Products, Shared + Private);
constexpr int Update = 3 * H; // cast, scale and add on a full state
constexpr int Direct = Step + Update;
// Independent heads overlap the state update with their partner's step.
constexpr int Pair = 2 * Max(Step, Update);
constexpr int Columns = Max(Max(Products, 2 * Shared + Private), Update);
// Two column owners consume the same W, Kg, Qg and Aqk. Count a single
// distinct read across the pair for the lower bound on external traffic.
constexpr int SharedColumns = Max(Step, Update);
constexpr int Summary = Max(4 * H, 2 * State * 2); // read and write A,B
// A and B plus FP32 W/Kg publication and the FP32 projection and
// its residual relay. Estimate the extra summary work before replay.
constexpr int ScanRelay = Summary + 2 * 2 * D + 2 * D + 2 * D;
constexpr int Compose = Max(2 * H * D, (4 + 2) * State);
} // namespace TileWork

// One job covers a pair of chunks. A helper produces the suffix
// serially for all owners in its fan. The producer loads cross at
// jobs/(fan+1). At a tie release the main group earlier, unless doing
// so would introduce the first handshake for this window.
FLA_CP_HOST_DEVICE inline int BalancedSuffix(int jobs, int fan, PrepPolicy mode)
{
    if (mode == PrepPolicy::None || jobs < 2 || fan <= 0) return 0;
    const int lo = jobs / (fan + 1);
    const int hi = (jobs + fan) / (fan + 1);
    if (mode == PrepPolicy::Floor) return lo;
    if (mode == PrepPolicy::Ceil) return hi;
    const int main = jobs - lo;
    const int helper = hi * fan;
    return helper < main || (helper == main && lo) ? hi : lo;
}

// Count whole two-chunk jobs. A helper serializes its owners. Account for
// one pipeline fill per owner change. Summary reads ahead by one chunk.
// Only the output pass of a prior wave can fund a disjoint prefetch.
FLA_CP_HOST_DEVICE inline PrepSplit PipelineSplit(int jobs, int heads, int workers, int fan, PrepUse use,
                                                 bool bank, int unit, int spareTiles)
{
    const bool pair = use == PrepUse::Pair;
    const bool summary = use == PrepUse::Summary;
    const int prep = (pair ? 2 : 1) * TileWork::Prepare;
    const int finish = pair ? TileWork::Pair : use == PrepUse::Columns ? TileWork::Columns :
                       summary ? TileWork::Summary : use == PrepUse::Entry ? 0 : TileWork::Direct;
    const int fill = (fan - 1) * prep;
    const int budget = 2 * (jobs * (prep + finish) - fill) - (summary ? finish : 0);
    const int demand = 2 * (prep + finish + fan * prep);
    if (budget < demand) return {0, 0};
    int tail = budget / demand;
    int front = 0;
    if (bank && heads > workers && (summary || use == PrepUse::Entry)) {
        const int hidden = jobs * TileWork::Direct / (fan * prep);
        front = hidden < spareTiles / 2 ? hidden : spareTiles / 2;
        if (front > jobs - tail - 1) front = jobs - tail - 1;
        // Once the next prefix is prefetched, less time is available for
        // the next suffix. Do not drop its handshake to get a larger front.
        const int room = (budget - demand) / (2 * prep);
        if (front > room) front = room;
        tail = (budget - 2 * front * prep) / demand;
    }
    return {tail * unit, front * unit};
}

// After a suffix is delivered the helper can work on the next head
// during the remaining summary and the output pass. The first wave
// has no prefetched input. Average its contribution over full waves.
FLA_CP_HOST_DEVICE inline PrepSplit LookaheadSplit(int jobs, int waves, int fan, PrepUse use,
                                                  int unit, int spareTiles)
{
    constexpr int prep = TileWork::Prepare;
    const int merge = use == PrepUse::Summary ? TileWork::ScanRelay : 0;
    const int rate = prep + merge;
    const int budget = 2 * (jobs * rate - (fan - 1) * prep) - merge;
    const int need = 2 * (rate + fan * prep);
    if (budget < need) return {0, 0};
    int suffix = budget / need;
    const int slack = jobs * TileWork::Direct + suffix * merge - fan * prep;
    int front = slack > 0 ? slack / (fan * prep) : 0;
    if (front > spareTiles / 2) front = spareTiles / 2;
    if (front > jobs - suffix - 1) front = jobs - suffix - 1;
    const int charge = 2 * prep * front * (waves - 1);
    suffix = (budget * waves - charge) / (need * waves);
    if (suffix < 1) return {0, 0};
    return {suffix * unit, front * unit};
}

// Work in rows on the busiest AIV. The two halves of a 128-row job run
// concurrently. The residual full chunk and the last 16-row Cube groups
// execute serially. Never issue an empty prefix to a cooperating owner.
FLA_CP_HOST_DEVICE inline int ResidualRows(int len, int chunk)
{
    const int last = len % (2 * chunk);
    return ((last + 15) / 16) * 16;
}

FLA_CP_HOST_DEVICE inline int RaggedSuffix(int len, int fan, int chunk, PrepUse use, PrepPolicy policy)
{
    const int unit = 2 * chunk;
    const int jobs = len / unit;
    if (!jobs || !fan) return 0;
    const int rows = ResidualRows(len, chunk);
    const int prep = (use == PrepUse::Pair ? 2 : 1) * TileWork::Prepare;
    const int step = use == PrepUse::Pair ? TileWork::Pair : TileWork::Columns;
    const int rate = prep + (policy == PrepPolicy::Pipeline ? step : 0);
    const int fill = policy == PrepPolicy::Pipeline ? (fan - 1) * chunk * prep : 0;
    // The maximum of the two affine loads is minimized at their crossing
    // or at the adjacent integer. Keeping all work local needs no join.
    const int cross = (fan * (jobs * chunk + rows) * prep + fill) / ((rate + fan * prep) * chunk);
    int best = jobs * chunk * rate + rows * prep;
    int suffix = 0;
    for (int j = 0; j < 2; ++j) {
        int front = cross + j;
        if (front < 1) front = 1;
        if (front > jobs) front = jobs;
        const int helper = fan * ((jobs - front) * chunk + rows) * prep + fill;
        const int main = front * chunk * rate;
        const int cost = main > helper ? main : helper;
        if (cost < best) {
            best = cost;
            suffix = len - front * unit;
        }
    }
    return suffix;
}

FLA_CP_HOST_DEVICE inline PrepSplit SplitPrepare(int len, int heads, int workers, int helpers, PrepUse use,
                                                bool bank, int chunk, int spareTiles,
                                                PrepPolicy mode = PrepPolicy::Mixed)
{
    const int unit = 2 * chunk;
#if !defined(FLA_CP_DEVICE_SPLIT) || defined(FLA_CP_RAGGED)
    if (len % unit && helpers && workers && (use == PrepUse::Pair || use == PrepUse::Columns)) {
        return {RaggedSuffix(len, workers / helpers, chunk, use, mode), 0};
    }
#endif
    if (len % unit || len < 2 * unit || !helpers || !workers) return {0, 0};
    const int jobs = len / unit;
    // The last partial wave uses the same split as its predecessor.
    // Both producer and consumer must address the same prefetch bank.
    const int fan = (workers + helpers - 1) / helpers;
    if (mode == PrepPolicy::Shared && use == PrepUse::Columns) {
        const int prep = TileWork::Prepare;
        const int rate = prep + TileWork::SharedColumns;
        const int available = jobs * rate - (fan - 1) * prep;
        return {available > 0 ? available / (rate + fan * prep) * unit : 0, 0};
    }
    if (mode == PrepPolicy::Lookahead) {
        if (bank && heads > workers && heads % workers == 0 &&
            (use == PrepUse::Summary || use == PrepUse::Entry)) {
            return LookaheadSplit(jobs, heads / workers, fan, use, unit, spareTiles);
        }
        mode = PrepPolicy::Pipeline;
    }
    if (mode == PrepPolicy::Pipeline) {
        return PipelineSplit(jobs, heads, workers, fan, use, bank, unit, spareTiles);
    }
    const int suffix = BalancedSuffix(jobs, fan, mode);
    int front = 0;
    if (bank && heads > workers && suffix && (use == PrepUse::Summary || use == PrepUse::Entry)) {
        const int spare = jobs - suffix - fan * suffix;
        if (spare > 0) {
            const int capacity = spare / fan;
            front = capacity < spareTiles / 2 ? capacity : spareTiles / 2;
            if (front > jobs - suffix - 1) front = jobs - suffix - 1;
        }
    }
    return {suffix * unit, front * unit};
}
} // namespace FlashKdaCp
#undef FLA_CP_HOST_DEVICE
