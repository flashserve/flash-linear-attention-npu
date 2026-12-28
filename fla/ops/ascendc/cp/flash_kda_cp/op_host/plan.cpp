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
constexpr int Chunk = 64;
constexpr int MainTiles = 128;
constexpr int SpareTiles = 32;
constexpr int DirectTiles = MainTiles + SpareTiles;
constexpr int BankRows = SpareTiles * (3 * Chunk + Chunk / 2 + 2);

using Work = int64_t;
namespace W = TileWork;
static_assert(Chunk == W::Chunk);
constexpr int BankWork = 3 * W::D + 1 + 1; // W,U,Kg,Aqk,decay (rounded)

int Tiles(int length) { return length / Chunk + (length % Chunk != 0); }

struct Piece {
    int begin;
    int end;
    int first;
    int last;
    int Length() const { return end - begin; }
};
struct Chain {
    int first;
    int last;
    int index; // first piece in the first rank; subsequent pieces start at index zero
};
using Pieces = std::vector<Piece>;
struct Partition {
    std::vector<Pieces> parts;
    std::vector<Chain> chains;
    // Every rank has at most one run of private pieces. Each piece
    // retains its own tile rounding and state charge.
    std::array<Work, MaxRanks> privateScan{};
    bool aligned = true;
};

bool PartitionSequences(int world, const FlashKdaCpShape &shape, Partition &p)
{
    const int n = shape.tokens;
    const auto *edges = shape.cuSeqlens;
    const int count = shape.boundaryCount;
    const int64_t total = int64_t(world) * n;
    if (!edges || n < 1 || count < 2 || count > world * MaxSegments + 1 ||
        (shape.heads < 1 || shape.heads > 128) ||
        edges[0] != 0 || edges[count - 1] != total) {
        return false;
    }
    p.parts.resize(world);
    p.chains.reserve(count - 1);
    for (int i = 1; i < count; ++i) {
        if (edges[i] <= edges[i - 1] || edges[i] > total) return false;
        const int64_t lo = edges[i - 1];
        const int64_t hi = edges[i];
        const int first = static_cast<int>(lo / n);
        const int last = static_cast<int>((hi - 1) / n);
        p.chains.push_back({first, last, static_cast<int>(p.parts[first].size())});
        for (int r = first; r <= last; ++r) {
            if (p.parts[r].size() >= MaxSegments) return false;
            // Narrow only after intersecting with this rank's [base, base + n).
            const int64_t base = int64_t(r) * n;
            const int begin = static_cast<int>(std::max(lo, base) - base);
            const int end = static_cast<int>(std::min(hi, base + n) - base);
            p.parts[r].push_back({begin, end, first, last});
            if (first == last && end - begin < n) {
                p.privateScan[r] += Work(Tiles(end - begin)) * (W::Prepare + W::Direct) + 2 * W::State;
            }
            p.aligned &= (end - begin) % (2 * Chunk) == 0;
        }
    }
    return true;
}

// An independent outgoing piece may run before a terminal receive.
// Use this very same order for prediction and for the device descriptors.
const Piece &Ordered(const Pieces &parts, int rank, int i, int route, bool localFirst)
{
    const int count = static_cast<int>(parts.size());
    if (count > 1 && route != FLASH_KDA_CP_SCAN) {
        if (parts.back().last > rank) {
            i = i == 0 ? count - 1 : i - 1;
        } else if (localFirst && parts.front().first < rank) {
            i = (i + 1) % count;
        }
    }
    return parts[i];
}

struct Progress {
    Work end = 0;
    int cursor = 0;
    bool pending = false;
};

// One wave of a compiled MIX specialization. A helper serves a contiguous
// fan of owners. The last wave may leave part of that fan idle.
struct Wave {
    int primary;
    int heads;
    int first;
    int owners;
    PrepPolicy policy;
    int Groups;
    int Helpers() const { return Groups - primary; }
    int Fan() const { return Helpers() ? std::min(owners, (primary + Helpers() - 1) / Helpers()) : 0; }
    PrepSplit Split(int length, PrepUse use, bool bank = false) const
    {
        return SplitPrepare(length, heads, primary, Helpers(), use, bank, Chunk, SpareTiles, policy);
    }
};

Work HelperReady(const Wave &wave, int tail, int unit)
{
    const int fan = wave.Fan();
    if (!fan || !tail) return 0;
    return (Work(fan) * tail + 2 * (fan - 1)) * unit;
}

// Direct sends an unpaired Prepare window through one AIV. Complete
// chunk pairs in PrepareOwner can instead run on both AIVs. Count the
// serialized work in chunk equivalents, with 16-row Cube granularity.
int UnpairedWork(int span)
{
    if (span % (2 * Chunk) == 0) return 0;
    const int rows = span / (2 * Chunk) * (2 * Chunk) + ResidualRows(span, Chunk);
    // A standalone full chunk already requires one issue. Count only
    // the complete pairs that lose parallelism and the short final job.
    const int extra = span % Chunk ? std::max(0, 2 * rows - Tiles(span) * Chunk) : rows - Chunk;
    return (extra * W::Prepare + Chunk - 1) / Chunk;
}

void DirectPiece(Progress &r, Progress *prev, int length, const Wave &wave, int route, bool refine)
{
    const bool pair = route == FLASH_KDA_CP_PAIRED;
    const bool columns = route == FLASH_KDA_CP_COLUMNS;
    const int width = DirectTiles * Chunk / (pair ? 2 : 1);
    const int lanes = pair ? 2 : 1;
    const int unit = lanes * W::Prepare;
    // Each V half consumes the same W/Kg/Qg/Aqk. Account for the
    // union of the two read sets for the shared reads.
    // Paired alternates two complete contractions and overlaps writes.
    constexpr int pairStep = std::max({W::Products + W::D, W::Shared + W::D + W::H,
                                       W::State + W::D, W::Update});
    const auto use = pair ? PrepUse::Pair : columns ? PrepUse::Columns : PrepUse::Direct;
    // Only the first window waits for the predecessor. Every subsequent
    // full window has the same incremental cost, including the helper join.
    for (int pos = 0; pos < length;) {
        const Work before = r.end;
        const int left = length - pos;
        const int span = pair ? PairSpan(left, width, Chunk) : std::min(width, left);
        // A full run leaves one complete window for balancing with a residual.
        const int reserve = pair && left % width ? 1 : 0;
        const int repeats = pos && span == width ? std::max(1, left / width - reserve) : 1;
        // Lower bound on the reusable set (W, Kg, Qg, Aqk and U).
        // CANN's 24-core A3 platform descriptors report 192 MiB L2.
        // Beyond capacity charge both columns for shared reads and use
        // the full paired traffic. Partial waves count active heads only.
        constexpr int l2Tiles = 192 * 1024 * 1024 / W::BytesPerTile;
        const int live = lanes * wave.owners * Tiles(span) * (W::Shared + W::D);
        constexpr int reads = 2 * W::Shared + W::D + W::H;
        // The first half-width delta must retire before that side can
        // advance again. The other side overlaps its state update.
        constexpr int dependent = reads + W::State / 2;
        const int columnStep = live <= l2Tiles ? std::max(W::SharedColumns, dependent) : W::Columns;
        const int paired = live <= l2Tiles ? 2 * pairStep : W::Pair;
        int finish = columns ? columnStep : pair ? paired : W::Direct;
        const int helpers = wave.Helpers();
        const bool cyclic = pair || (columns && wave.primary != 2 * helpers);
        const int fan = cyclic && helpers ? (wave.owners + helpers - 1) / helpers : wave.Fan();
        const int suffix = cyclic && helpers ?
            SplitPrepare(span, wave.heads, fan * helpers, helpers, use, false, Chunk, SpareTiles, wave.policy).tail :
            wave.Split(span, use).tail;
        const int tail = suffix ? Tiles(suffix) : 0;
        const int prefix = Tiles(span) - tail;
        // State load and final store. Two subblocks on each Columns
        // owner publish readiness and acknowledge reuse of the window.
        r.end += lanes * W::State + (columns ? 2 * 2 : 0);
        // The last job loses the second AIV. Round the live row count
        // to the Cube tile width and charge its actual producer.
        const int rows = ResidualRows(span, Chunk);
        const int cost = (pair || columns) && span % (2 * Chunk)
            ? (2 * rows * unit + Chunk - 1) / Chunk - Tiles(span % (2 * Chunk)) * unit : 0;
        const Work ready = r.end + (tail ? (Work(fan) * tail + 2 * (fan - 1)) * unit + fan * cost : 0);
        r.end += prefix * unit + (tail ? 0 : cost);
        if (refine && route == FLASH_KDA_CP_DIRECT) r.end += UnpairedWork(span);
        if (pos == 0 && prev) {
            // A late incoming pair leaves the suffix producer running
            // independently. For a resident assisted pipeline, the two
            // half-width heads arrive together. Charge the slower of the
            // read stream and the two interleaved contractions, including
            // the identity times U. Keep the helper deadline below.
            if (columns && tail && live <= l2Tiles && prev->end > r.end) {
                finish = std::max(W::Products + W::D, reads);
            }
            r.end = std::max(r.end, prev->end) + lanes * W::State;
            prev->end = r.end;
            prev->pending = false;
        }
        r.end = std::max(r.end + prefix * finish, ready) + tail * finish + lanes * W::State;
        // A Columns team has two owners, each with two Vector lanes.
        // Every lane checks both producer lanes for both heads at the join.
        if (refine && columns && tail) {
            constexpr int lanesPerTeam = 2 * 2;
            r.end += lanesPerTeam * lanesPerTeam;
        }
        // The short Finish falls back from LocalStep to Step. The FP32
        // product and BF16 residual each take one GM round trip.
        if (refine && route == FLASH_KDA_CP_DIRECT && span % Chunk) {
            r.end += 2 * (2 + 1) * W::D;
        }
        r.end += (repeats - 1) * (r.end - before);
        pos += repeats * span;
    }
}

Work Direct(int Groups, const Partition &p, int heads, int route, bool localFirst, int primary, PrepPolicy policy,
            bool refine = false)
{
    const int world = static_cast<int>(p.parts.size());
    const int perOwner = route == FLASH_KDA_CP_PAIRED ? 2 : 1;
    const int stride = perOwner * primary;
    std::vector<Progress> clocks(world);
    for (int h = 0; h < heads; h += stride) {
        const Wave wave{primary, heads, h, std::min(stride, heads - h) / perOwner, policy, Groups};
        int left = 0;
        for (int i = 0; i < world; ++i) {
            clocks[i].cursor = 0;
            left += static_cast<int>(p.parts[i].size());
        }
        // With no predecessor, DirectPiece adds a duration independent
        // of the incoming clock. Reuse only within this wave and route.
        int length = 0;
        Work duration = 0;
        while (left) {
            const int before = left;
            for (int i = 0; i < world; ++i) {
                auto &r = clocks[i];
                if (r.pending || r.cursor == static_cast<int>(p.parts[i].size())) continue;
                const auto &seg = Ordered(p.parts[i], i, r.cursor, route, localFirst);
                auto *prev = i > seg.first ? &clocks[i - 1] : nullptr;
                if (prev && !prev->pending) continue;
                if (prev) {
                    DirectPiece(r, prev, seg.Length(), wave, route, refine);
                } else if (seg.Length() == length) {
                    r.end += duration;
                } else {
                    const Work start = r.end;
                    length = seg.Length();
                    DirectPiece(r, nullptr, length, wave, route, refine);
                    duration = r.end - start;
                }
                // For an unbroken chain an unpaired partial second bank
                // leaves the main bank's Finish exposed before the state
                // handoff. Model one bank of lost overlap per sender.
                const int n = seg.Length();
                if (route == FLASH_KDA_CP_DIRECT && i < seg.last && p.chains.size() == 1 &&
                    n > MainTiles * Chunk && n < DirectTiles * Chunk && n % (2 * Chunk)) {
                    r.end += Work(MainTiles) * W::Direct;
                }
                r.pending = i < seg.last;
                ++r.cursor;
                --left;
            }
            if (before == left) return std::numeric_limits<Work>::max();
        }
    }
    Work end = 0;
    for (const auto &r : clocks) end = std::max(end, r.end);
    return end;
}

// Each round snapshots all issue times. Traverse destinations backwards
// so that this round's receives cannot be used by the same round's sends.
using Times = std::array<Work, MaxRanks>;
void Exchange(Times &end, Times &drain, int first, int last, int step, Work half, Work merge)
{
    for (int i = first; i + step <= last; ++i) end[i] += half;
    for (int i = last - step; i >= first; --i) {
        auto &dst = end[i + step];
        dst = std::max(dst, end[i]) + half + merge;
        drain[i] = std::max(drain[i], dst);
    }
}

// Cost the initial team conservatively. When ordering independent
// sequences on that fixed DB team, the last reader can overlap Finish.
enum class ScanOrder { Estimate, Forward, Reverse };

struct ScanWork {
    Work ready;
    Work replay;
};

// Charge the helper join and spill before sending. Only evicted batches
// need a new Prepare after the exclusive entry becomes available.
ScanWork EstimateStep(const Wave &wave, int tokens, int n, bool single, bool outgoing, int summaryWork,
                      ScanOrder order, bool cold)
{
    const int primary = wave.primary;
    const int blocks = Tiles(n);
    const int summary = outgoing ? blocks : 0;
    // Match KdaCpScan: only a single segment can prefetch.
    // A long segment assists the first full bank, never a replay.
    const int extent = n >= DirectTiles * Chunk ? DirectTiles * Chunk : n;
    const bool bank = n <= MainTiles * Chunk;
    PrepSplit split{};
    if (single && (bank || extent == DirectTiles * Chunk)) {
        split = wave.Split(extent, summary ? PrepUse::Summary : PrepUse::Entry, bank);
    }
    const int tail = split.tail / Chunk;
    const int front = wave.first ? split.front / Chunk : 0;
    // A rank-local allocation failure uses bounded replay. Never
    // use the allocation result to select a collective route.
    const bool retained = summary &&
        ScanTail::ExtraTiles(n, Chunk, DirectTiles, MainTiles) != 0;
    // Without helpers the long stream keeps both final slots,
    // including a partially filled slot. Count only evicted batches.
    constexpr int full = ScanTail::MaxBanks * MainTiles;
    const bool rolling = primary == wave.Groups && summary > full;
    const int saved = rolling ? full - SpareTiles : MainTiles;
    const int evicted = !retained && summary > saved ?
        (blocks - saved - 1) / SpareTiles : 0;
    // The last active owner has the fewest future heads for spill banks.
    const int future = (wave.heads - wave.first - wave.owners) / primary;
    // TransferBank saves replay work only for the first two main
    // windows, with an assisted first window and a later replay.
    const bool canSave = tail && n > extent && n <= 2 * MainTiles * Chunk;
    const int banks = canSave ? std::min(evicted, future * (tokens / BankRows)) : 0;
    // The evicted batches would have been produced immediately
    // before Finish. A retained batch is read much later, after
    // Summary, possibly after all reusable inputs have left L2.
    const Work again = Work(evicted - banks) * SpareTiles * W::Prepare;
    const bool defer = order != ScanOrder::Estimate;
    Work reload = defer ? again : 0;
    if (cold && (retained || rolling)) {
        constexpr int reads = W::Shared + W::D;
        const int bounded = (blocks - MainTiles - 1) / SpareTiles;
        const int transferred = canSave ? std::min(bounded, future * (tokens / BankRows)) : 0;
        const int survive = std::max(0, bounded - transferred - evicted + banks) * SpareTiles;
        reload += Work(survive) * reads;
    }
    const int unit = W::Prepare;
    const Work ready = HelperReady(wave, tail, unit) +
                       (summary && tail ? summaryWork : 0);
    const int prefix = Tiles(extent) - tail;
    const Work work = (prefix - front) * unit + (summary ? prefix * summaryWork : 0);
    const int remaining = blocks - Tiles(extent);
    const Work readyTime = W::State + std::max(work, ready) +
              Work(remaining) * unit +
              (summary ? (Work(remaining) + tail) * summaryWork : 0) + Work(banks) * SpareTiles * BankWork;
    return {readyTime + (defer ? 0 : again), reload};
}

Work Scan(int Groups, const Partition &p, int heads, int tokens, int primary, PrepPolicy policy,
          int summaryWork = W::Summary, ScanOrder order = ScanOrder::Estimate, bool cold = false)
{
    // OutgoingTokens is defined for every scan rank with a successor.
    // Model the optional allocation as successful. A local failure
    // changes only that rank's bounded replay, never the planned collective.
    Times end{};
    for (int h = 0; h < heads; h += primary) {
        const Wave wave{primary, heads, h, std::min(primary, heads - h), policy, Groups};
        // A single piece covers this entire rank. Within one wave
        // its cost can differ only by the presence of a successor.
        ScanWork whole[2]{};
        for (size_t j = 0; j < p.chains.size(); ++j) {
            const auto &chain = p.chains[order == ScanOrder::Reverse ? p.chains.size() - 1 - j : j];
            const int first = chain.first;
            const int last = chain.last;
            // With several pieces on a rank, a private piece has no
            // helper split, predecessor, outgoing summary, or replay.
            // It advances this rank alone. In either direction all such
            // pieces are consecutive between the two possible cuts.
            if (first == last && p.privateScan[first]) {
                const auto &parts = p.parts[first];
                end[first] += p.privateScan[first];
                j += parts.size() - (parts.front().first < first) - (parts.back().last > first) - 1;
                continue;
            }
            Times drain;
            // All entries in [first, last] are assigned below for this chain.
            // Evicted batches are prepared again after the exclusive prefix.
            // The cold projection also accounts for reading the retained tiles.
            Times reload;
            auto count = [&](int r) {
                return p.parts[r][r == first ? chain.index : 0].Length();
            };
            for (int i = first; i <= last; ++i) {
                const int n = count(i);
                const bool single = p.parts[i].size() == 1;
                const bool outgoing = i < last;
                ScanWork work = whole[outgoing];
                if (!single || !work.ready) {
                    work = EstimateStep(wave, tokens, n, single, outgoing, summaryWork, order, cold);
                    if (single) whole[outgoing] = work;
                }
                // Exchange reads only entries in this chain's rank interval.
                drain[i] = 0;
                end[i] += work.ready;
                reload[i] = work.replay;
            }
            // Last rank consumes the exclusive entry only.
            for (int step = 1; step < last - first; step *= 2) {
                Exchange(end, drain, first, last - 1, step, W::State, W::Compose);
            }
            Exchange(end, drain, first, last, 1, W::State / 2, 0);
            for (int i = first; i <= last; ++i) {
                const Work finish = Work(Tiles(count(i))) * W::Direct + reload[i];
                // RetirePrefix follows Finish, so only late credits extend
                // the owner's critical path on an established scan team.
                end[i] = (order == ScanOrder::Estimate ? std::max(end[i], drain[i]) + finish :
                          std::max(end[i] + finish, drain[i])) + W::State;
            }
        }
    }
    return *std::max_element(end.begin(), end.end());
}

// The mixed rule minimizes the largest serialized producer load for
// every window. Collapse it to a uniform template when all non-exact
// divisions require the same rounding. Inspect the global partition so
// every rank chooses the same policy, including ranks without a suffix.
PrepPolicy Rounding(int Groups, const Partition &p, int route, int main)
{
    if (main == Groups) return PrepPolicy::None;
    const int fan = (Groups - 1) / (Groups - main);
    const int width = DirectTiles * Chunk / (route == FLASH_KDA_CP_PAIRED ? 2 : 1);
    bool lower = false, upper = false;
    auto record = [&](int n) {
        if (n % (2 * Chunk) || n < 4 * Chunk) return;
        const int jobs = n / (2 * Chunk);
        if (jobs % (fan + 1) == 0) return;
        const int tail = BalancedSuffix(jobs, fan, PrepPolicy::Mixed);
        if (tail == jobs / (fan + 1)) lower = true;
        else upper = true;
    };
    for (const auto &pieces : p.parts) {
        if (route == FLASH_KDA_CP_SCAN) {
            if (pieces.size() != 1) continue;
            const int n = pieces.front().Length();
            if (n <= MainTiles * Chunk) record(n);
            else if (n >= width) record(width);
        } else {
            for (const auto &piece : pieces) {
                if (piece.Length() >= width) record(width);
                record(piece.Length() % width);
            }
        }
        if (lower && upper) return PrepPolicy::Mixed;
    }
    return upper ? PrepPolicy::Ceil : PrepPolicy::Floor;
}

bool SupportsPrimary(int route, int heads)
{
    if (route == FLASH_KDA_CP_PAIRED) return heads % 2 == 0;
    if (route == FLASH_KDA_CP_COLUMNS) return heads % 2 == 0;
    return true;
}

// Estimate work on the dependency path, not the sum of concurrent
// sends. All values use the same tile units as Scan. A tree consumes
// two operands and produces one result; its separate B worker also
// reads the additive term. A/B products execute on distinct workers.
int Depth(int leaves)
{
    int levels = 0;
    for (int span = 1; span < leaves; span *= 2) ++levels;
    return levels;
}

Work PrefixSaving(const FlashKdaCpTopology &t, const Partition &p, const Chain &c)
{
    constexpr int width = MultiRootLayout::Width;
    const int leaves = c.last - c.first;
    // A physical stripe needs all head roots. A truncated final group
    // can still run ordinary doubling. Virtual leaves require no message.
    if (!leaves || c.last >= t.world / width * width) return 0;
    auto host = [&](int r) { return t.hostByPe[t.rankToPe[r]]; };
    const int left = c.first / width, right = c.last / width;
    int remote = 0;
    for (int step = 1; step < leaves; step *= 2) {
        for (int r = c.first; r + step < c.last; ++r) {
            if (host(r) != host(r + step)) {
                ++remote;
                break;
            }
        }
    }
    const Work db = Depth(leaves) * (W::Compose + 2 * W::State) + remote * 2 * W::State;
    int local = 0, scatter = 0, bridge = 0, relay = 0;
    for (int b = left; b <= right; ++b) {
        const int base = b * width;
        const int lo = std::max(base, c.first), hi = std::min(base + width, c.last);
        for (int r = lo; r < hi; ++r) {
            int levels = 0;
            for (int step = 1; step < width; step *= 2) {
                if ((r & step) && (r & -step) > lo) ++levels;
            }
            local = std::max(local, levels);
            int peers = 0;
            for (int k = 0; k < width; ++k) peers += host(r) != host(base + k);
            scatter = std::max(scatter, peers);
        }
        // A split rank holds a root for every head group. Private
        // fragments cannot leave this root while its readers are live.
        // Round each fragment separately; even a one-row job issues
        // a tile. The terminal and outgoing jobs can overlap one another.
        for (int r = base; r < base + width; ++r) {
            const auto &parts = p.parts[r];
            if (parts.size() > 1) {
                int serial = std::max(Tiles(parts.front().Length()), Tiles(parts.back().Length()));
                for (size_t i = 1; i + 1 < parts.size(); ++i) serial += Tiles(parts[i].Length());
                bridge = std::max(bridge, serial);
            }
        }
    }
    // The first boundary uses a direct summary handoff. Subsequent
    // distances double over stripe roots rather than individual ranks.
    for (int step = 1; step <= right - left; step *= 2) {
        for (int b = left; b + step <= right; ++b) {
            bool crosses = false;
            for (int k = 0; k < width; ++k) {
                crosses |= host(b * width + k) != host((b + step) * width + k);
            }
            if (crosses) {
                ++relay;
                break;
            }
        }
    }
    const int seams = right - left;
    const int combine = local + Depth(seams) + (seams && c.last % width > 1);
    const int messages = 2 + 1 + 2 + (seams ? 2 : 0) + 2 * Depth(seams);
    const Work mr = Work(combine) * 4 * W::State +
                    Work(messages + 2 * relay + 3 * scatter) * W::State + Work(bridge) * W::Direct;
    return db - mr;
}

struct PrefixCosts {
    int longest = 0;
    Work saving = 0;
    Work Delta(int groups, int heads, int main, int blocks) const
    {
        const int waves = 1 + (heads - 1) / main;
        // Charge startup once. Each later wave with helpers must join
        // the next suffix. Only the last wave has inactive head owners.
        // The prefix and its scatter/gather are paid on every wave.
        const int idle = waves * main - heads;
        const Work joins = main < groups ? waves - 1 : 0;
        const Work issue = Work(blocks) * (1 + joins) + Work(blocks) * idle / main;
        // The private bank can carry the next wave only over its own
        // extent. Later windows cannot use that overlap.
        const Work drain = Work(std::max(0, blocks - MainTiles)) * (waves - 1);
        // Both protocols retain the same windows on a full team.
        return issue + drain - Work(waves) * saving;
    }
};

PrefixCosts EstimatePrefixes(const FlashKdaCpTopology &t, const Partition &p)
{
    PrefixCosts costs;
    for (const auto &c : p.chains) {
        const int length = c.last - c.first + 1;
        if (length < costs.longest) continue;
        const Work saving = PrefixSaving(t, p, c);
        costs.saving = length == costs.longest ? std::min(costs.saving, saving) : saving;
        costs.longest = length;
    }
    if (costs.saving <= 0) costs.longest = 0;
    return costs;
}

// A terminal private suffix competes with the incoming state when
// there is no extra relay and the sender finishes no more tiles than
// the receiver. Charge one exposed read stream, once on the critical
// rank. Longer chains already provide a full handoff interval.
Work LocalDrain(const Partition &p)
{
    int exposed = 0;
    for (int i = 1; i < static_cast<int>(p.parts.size()); ++i) {
        const auto &v = p.parts[i];
        const auto &in = v.front();
        if (v.size() == 1 || in.first != i - 1 || v.back().last != i) continue;
        if (Tiles(p.parts[i - 1].back().Length()) <= Tiles(in.Length())) {
            exposed = std::max(exposed, Tiles(v.back().end - in.end));
        }
    }
    return Work(exposed) * W::Step;
}

// A ragged Columns team has two owners with two AIVs each. Every
// lane observes its three peers and, before reusing a window, all
// four consumption receipts. The original cost counts publication;
// this bound counts the missing observations, not polling cycles.
Work ColumnChecks(const Partition &p, int heads, int primary)
{
    constexpr int lanes = 2 * 2;
    Work windows = 0;
    for (const auto &parts : p.parts) {
        Work count = 0;
        for (const auto &part : parts) count += 1 + (part.Length() - 1) / (DirectTiles * Chunk);
        windows = std::max(windows, count);
    }
    windows *= (heads + primary - 1) / primary;
    return lanes * ((lanes - 1) * windows + lanes * (windows - 1));
}

// Count only live dependencies. A cut at a sequence boundary sends
// nothing, even when adjacent logical ranks reside on different hosts.
bool PreferChain(const Partition &p, const FlashKdaCpTopology &t, const FlashKdaCpShape &shape,
                 Work direct, int primary, int route, Work scan, const Plan &team, bool multi, int groups,
                 Work reread)
{
    auto remote = [&](int a, int b) {
        return t.hostByPe[t.rankToPe[a]] != t.hostByPe[t.rankToPe[b]];
    };
    const int heads = shape.heads;
    const int blocks = Tiles(shape.tokens);
    int relays = 0, depth = 0, remoteRounds = 0;
    for (const auto &c : p.chains) {
        int hops = 0, levels = 0;
        for (int r = c.first; r < c.last; ++r) hops += remote(r, r + 1);
        int remoteLevels = 0;
        for (int step = 1; step < c.last - c.first; step *= 2) {
            ++levels;
            // The terminal rank only receives the exclusive shift.
            for (int r = c.first; !multi && r + step < c.last; ++r) {
                if (remote(r, r + step)) {
                    ++remoteLevels;
                    break;
                }
            }
        }
        remoteRounds = std::max(remoteRounds, remoteLevels);
        relays = std::max(relays, hops);
        depth = std::max(depth, levels);
    }
    const int lanes = route == FLASH_KDA_CP_PAIRED ? 2 : 1;
    const int waves = 1 + (heads - 1) / (lanes * primary);
    // The state and receipt gate the next chain step. Price one transfer
    // in each direction per exposed hop, in tile units, not microseconds.
    direct += Work(waves) * relays * (lanes + 1) * W::State;
    // The scan may distribute private pieces across idle helpers. In a
    // recurrence their state restarts remain serial on each active lane.
    int restarts = 0;
    for (const auto &parts : p.parts) {
        restarts = std::max(restarts, static_cast<int>(parts.size()) - 1);
    }
    direct += Work(waves) * restarts * lanes * W::State;
    const int rounds = 1 + (heads - 1) / team.primary;
    // MR already includes stripe handoff in PrefixSaving. A doubling
    // round sends two state matrices, the final shift sends just one.
    const Work links = Work(rounds) * (2 * remoteRounds + (relays != 0)) * W::State;
    if (direct >= scan + links + reread) return false;
    if (!multi) {
        for (auto order : {ScanOrder::Forward, ScanOrder::Reverse}) {
            scan = std::min(scan, Scan(groups, p, heads, shape.tokens,
                                       team.primary, team.split, W::Summary, order));
        }
    }
    // Independent segments need not serialize every bridge. Also compare
    // against a fully overlapped scan wave on the critical rank.
    const Work wave = Work(blocks) * (W::Prepare + W::Summary + W::Direct) +
                      depth * W::Compose;
    return direct < std::min(scan, rounds * wave) + links + reread;
}

struct Slice {
    int time = 1;
    int columns = 1;
    int orderedTree = 0;
    int Width() const { return time * columns; }
    void Bind(Plan &p) const
    {
        p.launch = p.primary = p.meta[1] * Width();
        p.route = FLASH_KDA_CP_SLICE;
        p.meta[p.words++] = columns;
        p.meta[p.words++] = time;
        p.meta[p.words++] = orderedTree;
    }
};

// Each rank can derive the same smallest legal split from the global
// boundaries. Only a folded turn can join two adjacent logical shards.
Slice SlicePlan(const FlashKdaCpShape &s, int groups, bool folded)
{
    const int budget = groups / s.heads;
    if (budget < 2) return {};
    const int width = s.tokens / (folded ? 2 : 1);
    int shortest = width, longest = 0;
    bool aligned = true;
    int64_t a = 0;
    for (int j = 1; j < s.boundaryCount; ++j) {
        const int64_t stop = s.cuSeqlens[j];
        while (a < stop) {
            const int64_t b = std::min(stop, (a/width + 1)*width);
            const int length = static_cast<int>(b-a);
            shortest = std::min(shortest, length);
            longest = std::max(longest, length);
            aligned &= length % (2*Chunk) == 0;
            a = b;
        }
    }
    const int maxRows = folded ? 2*longest : longest;
    const int tiles = Tiles(longest);
    constexpr int pair = 2*Chunk;
    // Each active owner is charged for its slowest slice, two directions
    // of the prefix, and the shared Prepare. Local weights are in tile units.
    const Work fixed = W::Prepare + W::Summary;
    Work best = Work(tiles)*(fixed + W::Direct);
    Slice selected{};
    for (int columns : {1,2,4}) {
        if (columns > budget || (columns > 1 && (!aligned || s.boundaryCount != 2))) continue;
        const int limit = std::min(budget/columns,shortest/(2*pair));
        for (int time = 1; time <= limit; ++time) {
            if (time*columns == 1) continue;
            // The final owner also holds any partial pair.
            const int peak = (maxRows/pair + time-1)/time;
            if (peak*pair + (aligned ? 0 : pair-1) > DirectTiles*Chunk) continue;
            const int rounds = Depth(time);
            const int slow = 2*((longest/pair + time-1)/time) + Tiles(longest%pair);
            const int output = columns == 1 ? W::Direct : W::Shared + (W::Direct-W::Shared)/columns;
            const int joins = columns == 1 ? 0 : columns * W::State;
            Work cost = Work(slow)*(fixed + output) + Work(rounds)*2*W::Compose + joins;
            if (cost < best) {
                best = cost;
                selected = {time,columns,time > 2};
            }
        }
    }
    return selected;
}

// Compare independent sequences, recurrence and scan in the same tile units.
// Communication topology, not the local rank, determines the candidate set.
void PlanNarrow(const Partition &p, const FlashKdaCpShape &s, int hosts, int budget, Plan &out)
{
    const int owners = std::min(s.heads, budget);
    const bool local = std::all_of(p.chains.begin(), p.chains.end(),
        [](const Chain &x) { return x.first == x.last; });
    int pieces = 1;
    for (const auto &v : p.parts) pieces = std::max(pieces, static_cast<int>(v.size()));
    Work best = std::numeric_limits<Work>::max();
    const int spare = std::min(HelperCapacity, budget - owners);
    for (int aux = 0; aux <= spare; aux += 2) {
        if (aux && owners > SlotsPerHelper * aux) continue;
        const int width = owners + aux;
        if (aux > owners && !local) continue;
        for (auto policy : {PrepPolicy::None, PrepPolicy::Mixed, PrepPolicy::Pipeline}) {
            if (bool(aux) != (policy != PrepPolicy::None)) continue;
            auto save = [&](Work cost, int route) {
                if (cost == std::numeric_limits<Work>::max()) return;
                if (aux) cost += W::State + aux;
                if (cost >= best) return;
                best = cost;
                out.primary = owners;
                out.launch = width;
                out.split = policy;
                out.route = route;
            };
            Work scan = Scan(width, p, s.heads, s.tokens, owners, policy);
            if (local && pieces > 1) {
                // LocalTeam assigns the entire flattened (piece, head) list.
                scan = scan * ((pieces * owners + width - 1) / width) / pieces;
            }
            save(scan, FLASH_KDA_CP_SCAN);
            if (hosts <= 2 && aux <= owners)
                save(Direct(width, p, s.heads, FLASH_KDA_CP_DIRECT, false, owners, policy, true),
                     FLASH_KDA_CP_DIRECT);
        }
    }
}

bool Select(int Groups, const Partition &p, const FlashKdaCpShape &shape, const FlashKdaCpTopology &t,
            int hosts, Plan &out)
{
    const int heads = shape.heads;
    const int blocks = Tiles(shape.tokens);
    const auto prefixes = EstimatePrefixes(t, p);
    const int longest = prefixes.longest;
    // At a terminal rank local-first can overlap a complete private piece
    // with the inbound state. Require a real reordering opportunity.
    const bool reorder = std::any_of(p.parts.begin(), p.parts.end(), [](const Pieces &v) {
        return v.size() > 1 && v.front().first < v.front().last && v.back().first == v.back().last;
    });
    const Work localDrain = reorder ? LocalDrain(p) : 0;
    const bool fragmented = std::any_of(p.parts.begin(), p.parts.end(), [](const Pieces &v) {
        return v.size() > 1;
    });
    const bool allSplit = std::none_of(p.parts.begin(), p.parts.end(), [](const Pieces &v) {
        return v.size() == 1;
    });
    const bool resident = shape.tokens <= MainTiles * Chunk && p.aligned && !fragmented &&
        std::any_of(p.chains.begin(), p.chains.end(), [](const Chain &c) { return c.last - c.first >= 7; });
    Work best = std::numeric_limits<Work>::max();
    bool multi = false;
    struct Recurrence {
        Work cost;
        int route;
        int primary;
        bool local;
        PrepPolicy split;
    };
    Recurrence alternative{best, 0, 0, false, PrepPolicy::None};
    Recurrence recurrence = alternative;
    Work unassistedCost = best;
    bool unassistedLocal = false;
    auto offer = [&](int route) {
        const bool scan = route == FLASH_KDA_CP_SCAN;
        const bool ragged = !p.aligned && (route == FLASH_KDA_CP_PAIRED || route == FLASH_KDA_CP_COLUMNS);
        // Two adjacent V halves must stay together. The arena has eight
        // helper banks, each capable of serving at most five primary slots.
        for (int main = Groups - HelperCapacity; main <= Groups; main += 2) {
            const int aux = Groups - main;
            if (aux && main > SlotsPerHelper * aux) continue;
            if (!SupportsPrimary(route, heads)) continue;
            const int waves = (heads + main - 1) / main;
            for (auto policy : {PrepPolicy::Mixed, PrepPolicy::Pipeline, PrepPolicy::Shared, PrepPolicy::Lookahead}) {
                // Only a single-piece rank can use a split in EstimateStep.
                // Without one, all scan policies tie and Mixed is first.
                if ((main == Groups || (scan && allSplit)) && policy != PrepPolicy::Mixed) continue;
                if (policy == PrepPolicy::Shared && (ragged || main != 2 * aux || route != FLASH_KDA_CP_COLUMNS)) continue;
                if (policy == PrepPolicy::Lookahead &&
                    (!scan || main != 2 * aux || heads % main || shape.tokens > MainTiles * Chunk)) continue;
                bool local = false;
                Work cost;
                if (scan) {
                    // Evaluate the serialized relay before choosing the split.
                    // Remove its common traffic to keep the same units as C1.
                    cost = Scan(Groups, p, heads, shape.tokens, main, policy, resident ? W::ScanRelay : W::Summary);
                    if (resident) {
                        cost -= waves * blocks * (W::ScanRelay - W::Summary);
                        if (main < Groups) {
                            // Beyond a stripe the helper join also competes
                            // with the inter-stripe summary relay.
                            const int relay = t.world > MultiRootLayout::Width ? blocks + 2 * W::State : 0;
                            cost += waves * (4 * W::Compose + 4 * W::State + relay);
                        }
                    }
                } else {
                    cost = Direct(Groups, p, heads, route, local, main, policy);
                    if (reorder) {
                        Work early = Direct(Groups, p, heads, route, true, main, policy);
                        if (route == FLASH_KDA_CP_DIRECT && early != std::numeric_limits<Work>::max()) {
                            early += localDrain;
                        }
                        local = early < cost;
                        cost = std::min(cost, early);
                    }
                    if (cost == std::numeric_limits<Work>::max()) continue;
                    if (route == FLASH_KDA_CP_PAIRED) {
                        // Full teams avoid the helper join on a fragmented pair.
                        if (local || (fragmented && main == Groups)) cost -= Work(blocks) * W::Update;
                        // Credit state writes only after two complete windows.
                        const int overlap = std::max(0, blocks - DirectTiles / 2);
                        if ((p.chains.size() == 1 || local) && overlap >= DirectTiles / 2) {
                            const int reuse = std::max(0, heads / (2 * main) - 1);
                            cost -= Work(reuse) * overlap * W::Update;
                        }
                    }
                }
                if (route == FLASH_KDA_CP_COLUMNS && !aux) {
                    unassistedCost = cost;
                    unassistedLocal = local;
                }
                auto consider = [&](Work time, bool tree) {
                    if (time >= best) return;
                    best = time;
                    multi = tree;
                    out.route = route;
                    out.ragged = ragged;
                    out.primary = main;
                    out.localFirst = local;
                    out.split = policy;
                };
                if (!scan && route != FLASH_KDA_CP_DIRECT && cost < alternative.cost) {
                    alternative = {cost, route, main, local, policy};
                }
                consider(cost, false);
                if (scan && longest && main % MultiRootLayout::Width == 0) {
                    consider(cost + prefixes.Delta(Groups, heads, main, blocks), true);
                }
            }
        }
    };
    if (hosts <= 2) {
        offer(FLASH_KDA_CP_DIRECT);
        offer(FLASH_KDA_CP_PAIRED);
        offer(FLASH_KDA_CP_COLUMNS);
        recurrence = {best, out.route, out.primary, bool(out.localFirst), out.split};
    }
    // Compare whole families after selecting the actual scan team.
    if (hosts == 2) best = std::numeric_limits<Work>::max();
    offer(FLASH_KDA_CP_SCAN);
    // C1 streams successive head waves along the chain. Multi-root C3
    // must retire the stripe's readers before reusing its slots. Estimate
    // this inter-wave dependency separately from the within-wave scan.
    if (out.route == FLASH_KDA_CP_SCAN && recurrence.route && (multi || hosts == 2 || blocks > DirectTiles)) {
        int levels = 0;
        for (int step = 1; step < longest - 1; step *= 2) ++levels;
        const int transitions = (heads - 1) / out.primary;
        const Work exposed = std::max<Work>(0, Work(levels) * W::Compose - Work(blocks) * W::Update);
        // Budget two scatter matrices and one returning state at each
        // stripe transition. This estimates reuse latency for the same
        // workers, independent of which rank builds the plan.
        constexpr Work credits = 3 * W::State;
        const Work scan = best + (multi ? transitions * std::max(exposed, credits) : 0);
        // This is a comparison between families with a fixed scan team.
        // A single long local window cannot use the resident relay. Its
        // nominal Scan score is already available before the tree delta.
        Work reread = 0;
        if (blocks > DirectTiles) {
            const Work nominal = best - (multi ? prefixes.Delta(Groups, heads, out.primary, blocks) : 0);
            const Work delayed = Scan(Groups, p, heads, shape.tokens, out.primary, out.split,
                                      W::Summary, ScanOrder::Estimate, true);
            reread = std::max<Work>(0, delayed - nominal);
        }
        const bool prefer = hosts == 2 ?
            PreferChain(p, t, shape, recurrence.cost, recurrence.primary,
                        recurrence.route, scan, out, multi, Groups, reread) : recurrence.cost < scan + reread;
        if (prefer) {
            multi = false;
            out.route = recurrence.route;
            out.primary = recurrence.primary;
            out.localFirst = recurrence.local;
            out.split = recurrence.split;
            out.ragged = !p.aligned && out.route != FLASH_KDA_CP_DIRECT;
        }
    }
    // Correct the intra-C1 comparison without changing the choice
    // between a recurrence and a scan. Reuse the best non-Direct plan.
    if (out.route == FLASH_KDA_CP_DIRECT && !p.aligned && alternative.route) {
        Work revised = Direct(Groups, p, heads, out.route, out.localFirst, out.primary, out.split, true);
        if (out.localFirst) revised += localDrain;
        if (alternative.route == FLASH_KDA_CP_COLUMNS) {
            alternative.cost += ColumnChecks(p, heads, alternative.primary);
        }
        if (alternative.cost < revised) {
            out.route = alternative.route;
            out.primary = alternative.primary;
            out.localFirst = alternative.local;
            out.split = alternative.split;
            out.ragged = true;
        }
    }
    // Balanced suffixes minimize producer load without pricing the join.
    // Recheck the choice if they cost another wave. Pipeline already
    // budgets the fill and overlaps the suffix with prefix consumption.
    if (out.route == FLASH_KDA_CP_COLUMNS && out.split == PrepPolicy::Mixed &&
        (heads - 1) / out.primary > (heads - 1) / Groups) {
        const Work revised = Direct(Groups, p, heads, out.route, out.localFirst, out.primary,
                                    out.split, true);
        if (unassistedCost < revised) {
            out.primary = Groups;
            out.localFirst = unassistedLocal;
        }
    }
    if (out.primary == Groups) out.split = PrepPolicy::None;
    else if (!out.ragged && out.split == PrepPolicy::Mixed) {
        // Rounding assumes constant fanout and uniform full windows.
        const bool variable = out.route == FLASH_KDA_CP_PAIRED &&
            (heads % (2 * out.primary) || shape.tokens > DirectTiles * Chunk / 2);
        const bool partialColumns = out.route == FLASH_KDA_CP_COLUMNS && out.primary != 2 * (Groups - out.primary) && heads % out.primary;
        if (!variable && !partialColumns) out.split = Rounding(Groups, p, out.route, out.primary);
    }
    return multi;
}

// Shared protocol graph. Each rank can be the last consumer of one
// sequence and the first producer of another. Only adjacent live edges
// participate in the stripe transpose.
struct StripeEdges {
    std::array<bool, MaxRanks> send{};
    bool Receives(int r) const { return r && send[r - 1]; }
    bool Uses(int r, const Piece &s) const
    {
        return (r > s.first && Receives(r)) || (r < s.last && send[r]);
    }
};

// Evaluate one complete head stripe at a time. Whole stripes in a wave
// have the same dependency graph. All times are TileWork units, never clocks.
using PrivateRoles = std::array<int8_t, MaxSegments>;

// Roles use descriptor order. In particular, ties between equal private
// pieces have the same precedence during pricing and descriptor emission.
PrivateRoles AssignPrivate(const Pieces &parts, int rank, bool reverse, int groups, int primary, int heads)
{
    PrivateRoles role{};
    const int helpers = groups - primary;
    const int size = static_cast<int>(parts.size());
    if (size == 1) return role;
    if (parts.front().first == rank && parts.back().last == rank) {
        std::fill_n(role.begin(), size, ScanPiece::LocalTeam);
    } else if (helpers) {
        // A private piece owns no mailbox. List-schedule whole pieces
        // while the slowest helper can finish within the owner wave.
        const int ownerWaves = (heads + primary - 1) / primary;
        const int helperWaves = (heads + helpers - 1) / helpers;
        std::array<int, MaxSegments> candidates{};
        std::array<Work, MaxSegments> costs{};
        Work busy = 0, assigned = 0;
        int count = 0;
        for (int i = 0; i < size; ++i) {
            const auto &piece = parts[reverse ? size - i - 1 : i];
            const int tiles = Tiles(piece.Length());
            costs[i] = Work(tiles) * (W::Prepare + W::Direct) + W::State;
            busy += costs[i] + (piece.last > rank ? Work(tiles) * W::Summary : 0);
            if (piece.first == rank && piece.last == rank) candidates[count++] = i;
        }
        std::sort(candidates.begin(), candidates.begin() + count,
            [&](int i, int j) { return costs[i] == costs[j] ? i < j : costs[i] > costs[j]; });
        for (int j = 0; j < count; ++j) {
            const int i = candidates[j];
            if ((assigned + costs[i]) * helperWaves > (busy - costs[i]) * ownerWaves) continue;
            role[i] = ScanPiece::Auxiliary;
            assigned += costs[i];
            busy -= costs[i];
        }
    }
    return role;
}

struct PrefixPath {
    static constexpr int Width = MultiRootLayout::Width;
    static constexpr int DistanceCount = MultiRootLayout::Levels;
    using Stripe = std::array<Work, Width>;
    struct Lane {
        Work before = 0;
        Work readers = 0;
        Work entry = 0;
        Work retire = 0;
        Work shift = 0;
        Work handoff = 0;
        std::array<Work, DistanceCount> relay{};
        std::array<Work, Levels> doubling{};
    };
    const Partition &p;
    const FlashKdaCpTopology &t;
    const StripeEdges &edges;
    int heads;
    int primary;
    bool reverse;
    int workers = 0;
    int tokens = 0;
    PrepPolicy split = PrepPolicy::None;
    std::array<Lane, MaxRanks> lane{};
    std::array<bool, MaxRanks / Width> roots{};
    Times done{};

    Work Wire(int a, int b, int matrices) const
    {
        const bool remote = t.hostByPe[t.rankToPe[a]] != t.hostByPe[t.rankToPe[b]];
        return Work(matrices) * W::State * (1 + int(remote));
    }

    // No rank can be an intermediate sender in two different chains.
    // Doubling always goes right, independently of the local piece order.
    Work AdvanceDoubling(int r, const Piece &s, Work ready)
    {
        if (r < s.last) {
            const int span = r - s.first;
            for (int d = 0; d < Levels; ++d) {
                const int step = 1 << d;
                if (r + step < s.last) {
                    ready += Wire(r, r + step, 1 + int(span >= step));
                    lane[r].doubling[d] = ready;
                }
                if (span < step) continue;
                auto &src = lane[r - step];
                ready = std::max(ready, src.doubling[d]);
                ready += span < 2 * step ? 4 * W::State : W::Compose;
                src.retire = std::max(src.retire, ready);
            }
            ready += Wire(r, r + 1, 1);
            lane[r].shift = ready;
        }
        if (r > s.first) {
            auto &src = lane[r - 1];
            ready = std::max(ready, src.shift) + W::State;
            src.retire = std::max(src.retire, ready);
        }
        return ready;
    }

    // At a root the two products have independent workers. Closed
    // prefixes consume only B as the left operand of their parent.
    void Root(int r, int base)
    {
        Stripe owner{}, a{}, b{};
        for (int k = 0; k < Width; ++k) {
            const int peer = base + k;
            owner[k] = lane[r].before + (edges.send[r] ? Wire(r, peer, 2) : 0);
            if (edges.send[peer]) a[k] = b[k] = lane[peer].before + Wire(peer, r, 2);
        }
        for (int step = 1; step < Width; step *= 2) {
            for (int k = step; k < Width; ++k) {
                if (!(k & step) || !edges.send[base + k]) continue;
                const int start = p.parts[base + k].back().first - base;
                const int mid = (k & -step) - 1;
                if (start > mid) continue;
                const int buddy = k - step;
                b[k] = owner[buddy] = std::max({owner[buddy], a[k], b[k], b[mid]}) + 4 * W::State;
                if (start < (k & (-2 * step))) {
                    a[k] = owner[k] = std::max({owner[k], a[k], a[mid]}) + 3 * W::State;
                }
            }
        }
        for (int k = 0; k < Width; ++k) owner[k] = std::max(owner[k], b[k]);
        constexpr int last = Width - 1;
        if (edges.send[base + last]) {
            const bool open = p.parts[base + last].back().first < base;
            owner[last] += Wire(r, r + Width, 1 + int(open));
            lane[r].handoff = owner[last];
        }
        if (edges.Receives(base)) {
            const int previous = p.parts[base - 1].back().first;
            Work &linear = owner[last - 1];
            Work &state = owner[last];
            state = std::max(state, lane[r - Width].handoff);
            if (base - Width > previous) linear = std::max(linear, lane[r - Width].handoff);
            for (int d = 0; d < DistanceCount; ++d) {
                const int distance = Width << d;
                const int target = base + distance;
                if (target < t.world && edges.Receives(target) && p.parts[target].front().first < base) {
                    state += Wire(r, r + distance, 1);
                    if (base - distance > previous) linear += Wire(r, r + distance, 1);
                    lane[r].relay[d] = base - distance > previous ? std::max(linear, state) : state;
                }
                if (base - distance <= previous) continue;
                const Work peer = lane[r - distance].relay[d];
                state = std::max({state, linear, peer}) + 4 * W::State;
                if (base - 2 * distance > previous) linear = std::max(linear, peer) + 3 * W::State;
            }
        }
        for (int k = 0; k < Width; ++k) {
            const int dest = base + (k + 1) % Width;
            if (!edges.Receives(dest)) continue;
            if (k < last && p.parts[base + k].back().first < base) {
                owner[k] = std::max(owner[k], owner[last]) + 4 * W::State;
            }
            owner[k] += Wire(r, dest, 1);
            lane[dest].entry = std::max(lane[dest].entry, owner[k]);
        }
        lane[r].readers = *std::max_element(owner.begin(), owner.end()) + W::State;
    }

    bool Rotate(int r) const
    {
        return edges.send[r] || (edges.Receives(r) && p.parts[r].back().last > r);
    }

    Work Prepare(int r, const Piece &s, int start) const
    {
        const int n = s.Length(), count = Tiles(n);
        // Credit only full pairs in the estimate. An incomplete pair
        // also runs correctly, but its overlap depends on tail sharing.
        const bool look = roots[r / Width] && p.parts[r].size() == 1 &&
                          n >= 4 * Chunk && n <= MainTiles * Chunk && n % (2 * Chunk) == 0;
        const int covered = look && start ? 2 : 0;
        return W::State + Work(count - covered) * W::Prepare +
               (r < s.last ? Work(count) * W::Summary : 0);
    }

    Work Complete(int r, const Piece &s) const
    {
        const int blocks = Tiles(s.Length());
        constexpr int capacity = ScanTail::MaxBanks * MainTiles;
        int replay = 0;
        if (r < s.last && blocks > capacity) {
            const int resident = capacity - SpareTiles;
            replay = (blocks - resident - 1) / SpareTiles * SpareTiles;
        }
        return Work(blocks) * W::Direct + Work(replay) * W::Prepare;
    }

    // Helpers consume a flattened (piece, head) list in parallel with
    // the owner's scan. They cannot send credits or stall another rank.
    Work PrivateLoad(int r, const PrivateRoles &role) const
    {
        const auto &parts = p.parts[r];
        std::array<Work, MaxRanks> time{};
        const int team = role[0] == ScanPiece::LocalTeam ? workers : workers - primary;
        int offset = 0;
        const int count = static_cast<int>(parts.size());
        for (int i = 0; i < count; ++i) {
            if (role[i] == ScanPiece::Owner) continue;
            const auto &piece = parts[reverse ? count - 1 - i : i];
            const Work cost = Work(Tiles(piece.Length())) * (W::Prepare + W::Direct) + W::State;
            for (int j = 0; j < team; ++j) {
                const int full = heads / team, extra = (j < heads % team);
                time[(offset + j) % team] += cost * (full + extra);
            }
            offset = (offset + heads) % team;
        }
        return *std::max_element(time.begin(), time.begin() + team);
    }

    Work Score()
    {
        for (int r = 0; r < t.world; ++r) roots[r / Width] |= edges.send[r] || edges.Receives(r);
        Work helpers = 0;
        std::array<PrivateRoles, MaxRanks> roles;
        if (workers > primary) {
            for (int r = 0; r < t.world; ++r) {
                roles[r] = AssignPrivate(p.parts[r], r, reverse, workers, primary, heads);
                helpers = std::max(helpers, PrivateLoad(r, roles[r]));
            }
        }
        for (int start = 0; start < heads; start += primary) {
            // A stripe transposes the locally prepared first piece. A
            // separate DB origin can issue before the transposition.
            for (int r = 0; r < t.world; ++r) {
                auto &z = lane[r];
                z.entry = z.retire = 0;
                if (!roots[r / Width]) continue;
                const auto &first = Rotate(r) ? p.parts[r].back() : p.parts[r].front();
                z.before = done[r] + Prepare(r, first, start);
                if (!edges.send[r] && first.first == r && first.last > r) {
                    z.before += Wire(r, r + 1, 1);
                    for (int step = 1; r + step < first.last; step *= 2) z.before += Wire(r, r + step, 1);
                }
            }
            for (int r = 0; r < t.world; ++r) {
                if (roots[r / Width]) Root(r, r / Width * Width);
            }
            for (int r = 0; r < t.world; ++r) {
                const auto &pieces = p.parts[r];
                const int count = static_cast<int>(pieces.size());
                const bool mr = roots[r / Width];
                const bool rotate = mr && Rotate(r);
                Work time = done[r];
                for (int j = 0; j < count; ++j) {
                    if (workers > primary && roles[r][j] != ScanPiece::Owner) continue;
                    const int pos = rotate ? (j ? j - 1 : count - 1) :
                                    !mr && reverse ? count - 1 - j : j;
                    const auto &s = pieces[pos];
                    const bool stripe = edges.Uses(r, s);
                    const bool early = mr && !j && !stripe && r == s.first && r < s.last;
                    const bool assisted = workers > primary;
                    ScanWork work{};
                    if (assisted) {
                        const Wave wave{primary, heads, start, std::min(primary, heads - start), split, workers};
                        work = EstimateStep(wave, tokens, s.Length(), count == 1, r < s.last, W::Summary,
                                            reverse ? ScanOrder::Reverse : ScanOrder::Forward, false);
                    }
                    time += assisted ? work.ready : Prepare(r, s, start);
                    if (early) time = AdvanceDoubling(r, s, time);
                    if (mr && !j) {
                        time = std::max({time, lane[r].readers, lane[r].entry});
                        if (edges.Receives(r)) time += W::State;
                    }
                    if (!early && !stripe) time = AdvanceDoubling(r, s, time);
                    time += assisted ? Work(Tiles(s.Length())) * W::Direct + work.replay : Complete(r, s);
                }
                done[r] = time;
            }
            // Sender slots remain live until their last consumer. Join
            // transposed credits across all eight roots, including holes.
            for (int base = 0; base < t.world; base += Width) {
                if (!roots[base / Width]) continue;
                Work readers = 0, entry = 0;
                for (int r = base; r < base + Width; ++r) {
                    readers = std::max(readers, lane[r].readers);
                    if (edges.Receives(r)) entry = std::max(entry, lane[r].entry + W::State);
                }
                for (int r = base; r < base + Width; ++r) {
                    auto &retire = lane[r].retire;
                    retire = std::max(retire, edges.send[r] ? std::max(readers, entry) : entry);
                    for (int step = Width; base + step < t.world; step *= 2) {
                        const int target = base + step;
                        if (!edges.Receives(target)) continue;
                        if (step == Width || p.parts[target].front().first < base) {
                            retire = std::max(retire, lane[r + step].readers);
                        }
                    }
                }
            }
            for (int r = 0; r < t.world; ++r) done[r] = std::max(done[r], lane[r].retire);
        }
        return std::max(helpers, *std::max_element(done.begin(), done.begin() + t.world));
    }
};

StripeEdges PlanEdges(const FlashKdaCpTopology &t, const Partition &p, int heads, int groups, int owner,
                      bool selected, bool &reverse, bool allow)
{
    StripeEdges local{}, all{};
    if (heads % MultiRootLayout::Width || owner % MultiRootLayout::Width) return {};
    constexpr int width = MultiRootLayout::Width;
    for (const auto &c : p.chains) {
        if (c.first == c.last || c.last >= t.world / width * width) continue;
        const bool prefer = PrefixSaving(t, p, c) > 0;
        for (int r = c.first; r < c.last; ++r) {
            local.send[r] = prefer;
            all.send[r] = true;
        }
    }
    StripeEdges best = selected ? local : StripeEdges{};
    if (owner != groups || owner % width || t.world < width) return best;
    auto score = [&](const StripeEdges &e) {
        return PrefixPath{p, t, e, heads, owner, reverse}.Score();
    };
    const StripeEdges none{};
    Work cost = score(best);
    auto offer = [&](const StripeEdges &offer) {
        if (offer.send == best.send) return;
        const Work next = score(offer);
        if (next < cost) {
            cost = next;
            best = offer;
        }
    };
    offer(selected ? none : local);
    if (all.send != local.send) offer(all);
    if (allow) {
        // Compare only schedules of the selected edges. A tie within
        // one state movement keeps the original order and every route.
        const bool previous = reverse;
        reverse = !previous;
        if (score(best) + W::State >= cost) reverse = previous;
    }
    return best;
}

void PlanMultiRoot(const FlashKdaCpTopology &t, const Partition &p, const StripeEdges &edges, Plan &out)
{
    namespace M = MultiRootLayout;
    auto *m = out.meta + out.words;
    const int base = t.rank / M::Width * M::Width;
    m[M::Rank] = t.rank;
    m[M::Stripes] = t.world / M::Width;
    for (int j = 0; j < M::Width; ++j) {
        const int r = base + j;
        m[M::Pe + j] = t.rankToPe[r];
        m[M::First + j] = p.parts[r].back().first - base;
        if (edges.send[r]) m[M::Active] |= 1 << j;
    }
    m[M::Previous] = base ? p.parts[base - 1].back().first : 0;
    m[M::Carry] = edges.Receives(base);
    m[M::Receive] = edges.Receives(t.rank);
    for (int d = 0; d < M::Levels; ++d) {
        const int target = base + (M::Width << d);
        const int dist = M::Width << d;
        if (base >= dist) m[M::Before + d] = t.rankToPe[t.rank - dist];
        if (t.rank + dist < t.world) m[M::After + d] = t.rankToPe[t.rank + dist];
        m[M::Forward + d] = base && target < t.world && edges.Receives(target) &&
                            p.parts[target].front().first < base;
    }
    out.tree = true;
    out.words += M::Words;
}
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
    out.meta[QkGroupWord] = 1;
    out.meta[ModeWord] = LegacyMode;
    float scale = 0.08838834764831845F, bound = -5.0F;
    std::memcpy(meta + ScaleWord, &scale, sizeof(float));
    std::memcpy(meta + BoundWord, &bound, sizeof(float));
    out.words = HeaderWords;
    for (int i = 0; i < meta[2]; ++i) {
        // The only outbound piece starts a new sequence at a bridge.
        // Its prefix cannot depend on the terminal piece of the preceding one.
        const bool rotate = multi && (edges.send[rank] ||
                            (edges.Receives(rank) && parts.back().last > rank));
        const int index = rotate ? (i ? i - 1 : meta[2] - 1) : reverse ? meta[2] - 1 - i : i;
        const auto &s = Ordered(parts, rank, index, out.route, out.localFirst);
        out.longest = std::max(out.longest, s.Length());
        auto *desc = meta + 3 + 5 * i;
        desc[0] = s.begin;
        desc[1] = s.end;
        desc[2] = rank > s.first ? t.rankToPe[rank - 1] : -1;
        desc[3] = rank < s.last ? t.rankToPe[rank + 1] : -1;
        // Contiguous partitions use the front half only.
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
        for (int i = 0; i < meta[2]; ++i) meta[7 + 5 * i] = role[i];
    }
    if (multi) PlanMultiRoot(t, p, edges, out);
    if (slice.Width() > 1) slice.Bind(out);
    return true;
}
} // namespace FlashKdaCp::Host

namespace FlashKdaCp::Host {
// Keep global sequence numbers and logical part numbers distinct. The two
// pieces touching the midpoint are adjacent on the same physical rank.
bool BuildZigzag(const FlashKdaCpTopology &t, const FlashKdaCpShape &s,
                 const ZigzagBinding &b, Plan &plan, int groups)
{
    int hosts;
    const auto *e = s.cuSeqlens;
    const int n = s.boundaryCount, w = s.tokens / 2;
    if (!ValidTopology(t, hosts) || (groups <= 0 || groups > MaxRanks) || !e || !b.local ||
        s.tokens % 2 || w <= 0 || s.tokens > INT32_MAX - 64 || n < 2 || n > t.world * MaxSegments + 1 ||
        s.heads < 1 || s.heads > 128 || e[0] || e[n-1] != int64_t(t.world) * s.tokens ||
        b.length < 3 || b.length > MaxSegments + 1 || b.front < 1 || b.front >= b.length-1 || b.local[0]) return false;
    for (int k = 1; k < n; ++k) if (e[k] <= e[k-1]) return false;
    const int total = 2 * t.world;
    auto owner = [&](int j) { return std::min(j, total - 1 - j); };
    auto pe = [&](int j) { return t.rankToPe[owner(j)]; };
    int counts[MaxRanks]{};
    for (int j = 0; j < total; ++j) {
        auto lo = std::upper_bound(e, e+n, int64_t(j)*w) - 1;
        auto hi = std::lower_bound(lo, e+n, int64_t(j+1)*w);
        if ((counts[owner(j)] += int(hi-lo)) > MaxSegments) return false;
    }
    plan = {};
    plan.route = FLASH_KDA_CP_ZIGZAG;
    const Slice slice = SlicePlan(s, groups, true);
    groups = std::min(groups, s.heads);
    plan.launch = plan.primary = groups;
    plan.words = HeaderWords;
    auto *m = plan.meta;
    m[0] = s.tokens;
    m[1] = s.heads;
    int pos = 0;
    for (int side : {0, 1}) {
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
            if (!turn) ++m[2];
            auto d = m + 3 + 5*(m[2]-1);
            if (!turn) {
                d[0] = begin;
                d[2] = from;
            }
            d[1] = stop;
            d[3] = to;
            d[4] = turn ? 2 : side;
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
        if (!side && pos != b.front) return false;
    }
    if (pos + 1 != b.length) return false;
    if (slice.Width() > 1) {
        slice.Bind(plan);
        return true;
    }
    // In units of tokens on a single worker, a pipelined recurrence
    // pays for the longest dependency chain and the remaining head waves.
    // A scan pays for local summary and output passes in every wave.
    int64_t longestChain = 0;
    for (int i = 1; i < n; ++i) longestChain = std::max(longestChain, e[i]-e[i-1]);
    const int waves = (s.heads + groups - 1) / groups;
    if (longestChain <= int64_t(waves + 1) * s.tokens) {
        plan.route = FLASH_KDA_CP_ZIGZAG_C1;
        return true;
    }
    const bool singleChain = n == 2;
    const bool separate = n == 3 && e[1] == int64_t(t.world) * w;
    if (s.heads % MultiRootLayout::Width == 0 && groups % MultiRootLayout::Width == 0 && t.world % MultiRootLayout::Width == 0 &&
        w <= DirectTiles * Chunk && (singleChain || separate)) {
        // Cross-midpoint dependency is wholly local to the last rank.
        // In the two-request case either direction can start immediately.
        int64_t bounds[] = {0, int64_t(t.world) * w};
        FlashKdaCpShape half{s.heads, w, 2, bounds};
        Partition partition;
        if (!PartitionSequences(t.world, half, partition)) return false;
        StripeEdges chain{};
        std::fill_n(chain.send.begin(), t.world - 1, true);
        if (plan.words + 2 * MultiRootLayout::Words + 1 > MaxWords) return false;
        m[plan.words++] = singleChain;
        PlanMultiRoot(t, partition, chain, plan);
        int32_t mirror[MaxRanks];
        std::reverse_copy(t.rankToPe, t.rankToPe+t.world, mirror);
        FlashKdaCpTopology rev{t.world, t.world-1-t.rank, mirror, t.hostByPe};
        PlanMultiRoot(rev, partition, chain, plan);
    }
    return true;
}
} // namespace FlashKdaCp::Host
