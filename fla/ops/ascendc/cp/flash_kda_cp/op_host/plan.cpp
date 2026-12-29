// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include "plan.h"
#include <cstring>
#include "../op_kernel/scan_layout.h"
#include "../op_kernel/prepare_split.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <vector>

namespace FlashKdaCp::Host {
namespace {
// One translation unit keeps the cost model private. Dependencies run top to bottom.
#include "planner/partition.inc"
#include "planner/segments.inc"
#include "planner/direct_cost.inc"
#include "planner/scan_cost.inc"
#include "planner/topology_cost.inc"
#include "planner/selection.inc"
#include "planner/multiroot.inc"
} // namespace

int Plan::CacheTokens(int groups) const
{
    int length = OutgoingTokens();
    const bool single = meta[2] == 1;
    const bool root = UsesMultiRoot();
    if (route == FLASH_KDA_CP_SCAN && meta[2] > 0 && (!root || single || primary == groups)) {
        // DB keeps the incoming end first or last. A rotated MR origin
        // precedes its incoming end. It may lend only an unused bank.
        const auto* entry = meta + 3;
        if (!root && entry[2] < 0) {
            entry += 5 * (meta[2] - 1);
        } else if (root && !single && entry[2] < 0 && entry[3] >= 0 &&
                   entry[1] - entry[0] <= DirectTiles * Chunk) {
            entry += 5;
        }
        // An intermediate rank still needs the state for its own summary.
        // Only full pairs of terminal chunks can use extra capacity.
        if (entry[2] >= 0 && entry[3] < 0) {
            static_assert(ScanTail::PrefetchTokens == 2 * MainTiles * Chunk);
            const int limit = std::min(entry[1] - entry[0], ScanTail::PrefetchTokens);
            const int ready = limit / (2 * Chunk) * (2 * Chunk);
            if (ready > DirectTiles * Chunk) length = std::max(length, ready);
        }
    }
    // Every unassisted team has two free rolling slots. The existing
    // allocator still owns the limit, fallback and lifetime of both tiers.
    if (primary == groups) {
        return std::min(length, ScanTail::MaxBanks * MainTiles * Chunk);
    }
    return length;
}

bool ValidTopology(const FlashKdaCpTopology &t, int &hosts)
{
    if (t.world < 2 || t.world > MaxRanks || t.rank < 0 || t.rank >= t.world ||
        !t.rankToPe || !t.hostByPe) return false;
    bool seen[MaxRanks]{};
    hosts = 1;
    int second = -1;
    for (int i = 0; i < t.world; ++i) {
        int pe = t.rankToPe[i];
        if (pe < 0 || pe >= t.world || seen[pe] || t.hostByPe[pe] < 0) return false;
        seen[pe] = true;
        const int host = t.hostByPe[pe];
        if (host != t.hostByPe[0]) {
            if (hosts == 1) {
                second = host;
                hosts = 2;
            } else if (host != second) {
                hosts = 3;
            }
        }
    }
    return true;
}

static bool BindStripes(const FlashKdaCpTopology &t, int heads, int w, bool folded,
                        bool crossing, Plan &plan)
{
    auto *m = plan.meta;
    // Cross-midpoint dependency is wholly local to the last rank.
    // In the two-request case either direction can start immediately.
    int64_t bounds[] = {0, int64_t(t.world) * w};
    FlashKdaCpShape half{heads, w, 2, bounds};
    Partition partition;
    if (!PartitionSequences(t.world, half, partition)) return false;
    StripeEdges chain{};
    std::fill_n(chain.send.begin(), t.world - 1, true);
    if (plan.words + 2 * MultiRootLayout::Words + 1 > MaxWords) return false;
    m[plan.words++] = folded ? int(crossing) : -1;
    PlanMultiRoot(t, partition, chain, plan);
    if (!folded) return true;
    int32_t mirror[MaxRanks];
    std::reverse_copy(t.rankToPe, t.rankToPe+t.world, mirror);
    FlashKdaCpTopology rev{t.world, t.world-1-t.rank, mirror, t.hostByPe};
    PlanMultiRoot(rev, partition, chain, plan);
    return true;
}

#include "planner/dynamic.inc"

bool BuildPlan(const FlashKdaCpTopology &t, const FlashKdaCpShape &shape, Plan &out, int Groups)
{
    int hosts;
    Partition p;
    if (Groups <= 0 || Groups > MaxRanks) return false;
    if (!ValidTopology(t, hosts) || !PartitionSequences(t.world, shape, p)) return false;
    out = {};
    const Slice slice = SlicePlan(shape, Groups, false);
    const bool simple = shape.heads < Groups || Groups <= HelperCapacity || (Groups & 1) ||
                        shape.heads % MultiRootLayout::Width;
    out.launch = Groups;
    if (simple) {
        if (slice.Width() > 1) {
            out.route = FLASH_KDA_CP_SCAN;
            out.primary = shape.heads;
            out.launch = out.primary;
        } else {
            PlanNarrow(p, shape, hosts, Groups, out);
        }
        Groups = out.launch;
    }
    const bool selected = !simple && Select(Groups, p, shape, t, hosts, out);
    // All ranks evaluate the same order and compare the complete graph.
    // Physical root ownership is applied only after protocol selection.
    bool reverse = false;
    const bool allow = out.route == FLASH_KDA_CP_SCAN &&
        std::any_of(p.parts.begin(), p.parts.end(), [](const Pieces &v) {
            return v.size() > 1 && v.front().first < v.front().last;
        });
    if (allow) {
        // Use the complete partition on every rank. Retain the original
        // order when the forecasts differ by at most one state transfer.
        // Compare the complete owner and helper schedules only for a
        // fixed assisted DB team. Leave every other selection unchanged.
        const bool assistedDB = out.primary < Groups && !selected;
        const auto cost = [&](ScanOrder order) {
            if (assistedDB) {
                const StripeEdges db{};
                return PrefixPath{p, t, db, shape.heads, out.primary, order == ScanOrder::Reverse,
                                  Groups, shape.tokens, out.split}.Score();
            }
            // A full team without a complete root group can still use
            // the same dependency graph for a pure doubling schedule.
            constexpr int width = MultiRootLayout::Width;
            if (out.primary == Groups && (Groups % width || t.world < width)) {
                const StripeEdges db{};
                return PrefixPath{p, t, db, shape.heads, out.primary, order == ScanOrder::Reverse}.Score();
            }
            return Scan(Groups, p, shape.heads, shape.tokens, out.primary, out.split, W::Summary, order);
        };
        reverse = cost(ScanOrder::Reverse) + W::State < cost(ScanOrder::Forward);
    }
    const auto edges = slice.Width() == 1 && out.route == FLASH_KDA_CP_SCAN ?
        PlanEdges(t, p, shape.heads, Groups, out.primary, selected, reverse, allow) : StripeEdges{};
    const int rank = t.rank;
    const int base = rank / MultiRootLayout::Width * MultiRootLayout::Width;
    bool multi = false;
    for (int r = base; r < std::min(t.world, base + MultiRootLayout::Width); ++r) {
        multi |= edges.send[r] || edges.Receives(r);
    }
    reverse &= !multi;
    const auto &parts = p.parts[rank];
    auto *meta = out.meta;
    meta[0] = shape.tokens;
    meta[1] = shape.heads;
    meta[2] = static_cast<int>(parts.size());
    SetOptions(meta, 1, LegacyMode, 0.08838834764831845F, -5.0F);
    out.words = HeaderWords;
    for (int i = 0; i < meta[2]; ++i) {
        // The only outbound piece starts a new sequence at a bridge.
        // Its prefix cannot depend on the terminal piece of the preceding one.
        const bool rotate = multi && (edges.send[rank] ||
                            (edges.Receives(rank) && parts.back().last > rank));
        const int index = rotate ? (i ? i - 1 : meta[2] - 1) : reverse ? meta[2] - 1 - i : i;
        const auto &s = Ordered(parts, rank, index, out.route, out.localFirst);
        out.longest = std::max(out.longest, s.Length());
        auto *desc = Descriptor(meta, i);
        StoreSegment(desc, {s.begin, s.end,
                            rank > s.first ? t.rankToPe[rank - 1] : Contract::Boundary,
                            rank < s.last ? t.rankToPe[rank + 1] : Contract::Boundary, 0});
        // Standard SCAN uses the last word as a scheduling role.
        if (out.route == FLASH_KDA_CP_SCAN) {
            if (multi && edges.Uses(rank, s)) desc[4] = ScanPiece::Stripe;
            for (int dir : {-1, 1}) {
                for (int level = 0; level < Levels; ++level) {
                    const int j = rank + dir * (1 << level);
                    const bool active = rank < s.last && j >= s.first && j < s.last;
                    meta[out.words++] = active ? t.rankToPe[j] : -1;
                }
            }
        } else {
            meta[out.words++] = 0; // direct recurrence, no summary prefix
        }
    }
    if (slice.Width() == 1 && !multi && out.route == FLASH_KDA_CP_SCAN && meta[2] > 1) {
        const auto role = AssignPrivate(parts, rank, reverse, Groups, out.primary, shape.heads);
        for (int i = 0; i < meta[2]; ++i) Descriptor(meta, i)[4] = role[i];
    }
    if (multi) PlanMultiRoot(t, p, edges, out);
    if (slice.Width() > 1) slice.Bind(out);
    return true;
}
} // namespace FlashKdaCp::Host

namespace FlashKdaCp::Host {
// Extra cached rows must amortize the affine summary and the prefix tree.
// Only replicated boundaries, the agreed budget and the requested output set
// enter this decision. A local segment count would diverge across ranks.
static bool CacheRelay(const FlashKdaCpShape &s, Contract::Saves saves, int groups, bool folded)
{
    const int width = s.tokens / (folded ? 2 : 1);
    int64_t chain = 0;
    for (int i = 1; i < s.boundaryCount; ++i) {
        chain = std::max(chain, s.cuSeqlens[i]-s.cuSeqlens[i-1]);
    }
    const int waves = (s.heads + groups - 1) / groups;
    // Charge an extra local pass if a published shard cannot stay resident.
    // A replay of full caches also has to reconstruct every transformed tile.
    const bool replay = width > DirectTiles * Chunk;
    const int replayCost = !replay ? 0 : (saves == Contract::Saves::Full ? 3 : 2);
    // A short prefix can be cheaper to relay than to form an affine summary.
    // Training exports amortize a split at a smaller chain-to-shard ratio.
    const int startup = saves == Contract::Saves::Intermediate ? 2 : 1;
    return chain <= int64_t(waves + startup + replayCost) * s.tokens;
}

// Keep global sequence numbers and logical part numbers distinct. The two
// pieces touching the midpoint are adjacent on the same physical rank.
bool BuildZigzag(const FlashKdaCpTopology &t, const FlashKdaCpShape &s,
                 const ShardBinding &b, Plan &plan, int groups)
{
    int hosts;
    const auto *e = s.cuSeqlens;
    const bool folded = b.front != 0;
    const int parts = folded ? 2 : 1;
    const int n = s.boundaryCount, w = s.tokens / parts;
    if (!ValidTopology(t, hosts) || (groups <= 0 || groups > MaxRanks) || !e || !b.local ||
        s.tokens % parts || w <= 0 || s.tokens > INT32_MAX - 64 || n < 2 || n > t.world * MaxSegments + 1 ||
        s.heads < 1 || s.heads > 128 || e[0] || e[n-1] != int64_t(t.world) * s.tokens ||
        b.length <= parts || b.length > MaxSegments + 1 || b.front < 0 || b.front >= b.length-1 || b.local[0]) return false;
    for (int k = 1; k < n; ++k) if (e[k] <= e[k-1]) return false;
    const int total = parts * t.world;
    auto owner = [&](int j) { return folded ? std::min(j, total - 1 - j) : j; };
    auto pe = [&](int j) { return t.rankToPe[owner(j)]; };
    int counts[MaxRanks]{};
    for (int j = 0; j < total; ++j) {
        auto lo = std::upper_bound(e, e+n, int64_t(j)*w) - 1;
        auto hi = std::lower_bound(lo, e+n, int64_t(j+1)*w);
        if ((counts[owner(j)] += int(hi-lo)) > MaxSegments) return false;
    }
    plan = {};
    plan.route = FLASH_KDA_CP_ZIGZAG;
    const Slice slice = SlicePlan(s, groups, folded);
    groups = std::min(groups, s.heads);
    plan.launch = plan.primary = groups;
    plan.words = HeaderWords;
    auto *m = plan.meta;
    m[0] = s.tokens;
    m[1] = s.heads;
    int pos = 0;
    for (int side = 0; side < parts; ++side) {
        const int j = side ? total-1-t.rank : t.rank;
        const int64_t base = int64_t(j)*w, end = base+w;
        auto first = std::upper_bound(e, e+n, base)-1;
        auto last = std::lower_bound(first, e+n, end);
        if (j - *first/w != b.pre[side] || (*last-1)/w - j != b.post[side]) return false;
        for (auto q = first; q < last; ++q) {
            const int begin = side*w + int(std::max(*q, base)-base);
            const int stop = side*w + int(std::min(q[1], end)-base);
            if (++pos >= b.length || b.local[pos] != stop) return false;
            const int from = *q < base ? pe(j-1) : -1;
            const int to = q[1] > end ? pe(j+1) : -1;
            const bool turn = side && from == pe(j);
            const auto *d = AppendDirected(m, {begin, stop, from, to, side}, turn, b.splitTurn);
            // Each half is a directed chain. A folded piece publishes the
            // first backward prefix only after applying its forward entry.
            const int origin = std::max(side * t.world, int(*q / w));
            const int final = std::min((side+1)*t.world - 1, int((q[1]-1)/w));
            auto *links = m + HeaderWords + (m[2]-1)*2*Levels;
            for (int level = 0; level < Levels; ++level) {
                const int delta = 1 << level;
                links[level] = j < final && j-delta >= origin ? pe(j-delta) : -1;
                links[Levels+level] = j+delta < final ? pe(j+delta) : -1;
            }
            plan.words = HeaderWords + m[2]*2*Levels;
            plan.longest = std::max(plan.longest, stop - d[0]);
        }
        if (folded && !side && pos != b.front) return false;
    }
    if (pos + 1 != b.length) return false;
    // Explicit relay remains distinct from requesting a checkpoint.
    if (b.protocol == FLASH_KDA_CP_RELAY) {
        plan.route = FLASH_KDA_CP_ZIGZAG_C1;
        plan.words = HeaderWords;
        return true;
    }
    if (!b.protocol && slice.Width() > 1) {
        slice.Bind(plan);
        return true;
    }
    // In units of tokens on a single worker, a pipelined recurrence
    // pays for the longest dependency chain and the remaining head waves.
    // A scan pays for local summary and output passes in every wave.
    if (!b.protocol) {
        const bool saved = b.saves != Contract::Saves::None;
        bool relay;
        if (saved) {
            relay = CacheRelay(s, b.saves, groups, folded);
        } else {
            int64_t longestChain = 0;
            for (int i = 1; i < n; ++i) longestChain = std::max(longestChain, e[i]-e[i-1]);
            const int waves = (s.heads + groups - 1) / groups;
            relay = longestChain <= int64_t(waves + 1) * s.tokens;
        }
        if (relay) {
            plan.route = FLASH_KDA_CP_ZIGZAG_C1;
            if (saved) plan.words = HeaderWords;
            return true;
        }
    }
    if (b.protocol == FLASH_KDA_CP_DOUBLING) return true;
    const bool singleChain = n == 2;
    const bool separate = folded && n == 3 && e[1] == int64_t(t.world) * w;
    if (s.heads % MultiRootLayout::Width == 0 && groups % MultiRootLayout::Width == 0 && t.world % MultiRootLayout::Width == 0 &&
        w <= DirectTiles * Chunk && (singleChain || separate)) {
        return BindStripes(t, s.heads, w, folded, singleChain, plan);
    }
    return true;
}
} // namespace FlashKdaCp::Host
