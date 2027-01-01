// SPDX-License-Identifier: BSD-3-Clause
// Included inside FlashKdaCp::Host by plan.cpp.
// Select the communication protocol independently of task storage.
// Never inspect rank-local lengths, local allocation results or PE numbers
// here. Every peer computes the same width, stripe count and ticket order.
static bool RoutePacked(const FlashKdaCpTopology &t, const FlashKdaCpShape &s, const ShardBinding *b,
                        int groups, int hosts, int longestPath, Plan &plan)
{
    const int protocol = b ? b->protocol : 0;
    const bool folded = b && b->front;
    const int w = s.tokens / (folded ? 2 : 1);
    if (protocol == FLASH_KDA_CP_RELAY) return true;
    Slice slice{};
    if (!protocol) {
        if (longestPath < 2) return true;
        slice = SlicePlan(s, groups, folded, true);
        const auto saves = b ? b->saves : Contract::Saves::None;
        const int waves = (s.heads + groups - 1) / groups;
        const int startup = saves == Contract::Saves::Intermediate ? 2 : 1;
        const int replay = w <= DirectTiles*Chunk ? 0 : saves == Contract::Saves::Full ? 3 : 2;
        // A local relay tolerates one extra hop. A time slice
        // can amortize its prefix with intra-rank work even for short chains.
        if (slice.Width() == 1 && longestPath <= waves + startup + replay + (hosts == 1)) return true;
    }
    plan.words += plan.meta[Contract::WireCountWord] * 2 * Levels;
    if (slice.Width() > 1) {
        slice.Bind(plan);
        return true;
    }
    plan.route = FLASH_KDA_CP_ZIGZAG;
    plan.primary = plan.launch = std::min(groups, s.heads);
    constexpr int stripe = MultiRootLayout::Width;
    if (protocol == FLASH_KDA_CP_DOUBLING || s.heads % stripe || plan.primary % stripe ||
        t.world % stripe || w > DirectTiles*Chunk) return true;
    // A stripe represents one chain across the entire direction. Short
    // private fragments at its ends do not participate in the prefix.
    auto *e = s.cuSeqlens;
    const int64_t mid = int64_t(t.world)*w;
    bool crossing = false;
    for (int side = 0; side <= int(folded); ++side) {
        const int64_t base = side*mid;
        auto last = std::lower_bound(e, e+s.boundaryCount, base+w);
        if (*last <= base+mid-w) return true;
        if (!side && folded) {
            crossing = *last > mid;
            // A separate turn touching only the final rank needs DB.
            if (!crossing && !std::binary_search(last, e+s.boundaryCount, mid)) return true;
        }
        if (side && crossing && *(last-1) >= mid) return true;
    }
    return BindStripes(t, s.heads, w, folded, crossing, plan);
}

bool PlanSegments(const FlashKdaCpTopology &t, const FlashKdaCpShape &s, const ShardBinding *b,
                  Plan &plan, int groups, std::vector<int32_t> &owned)
{
    const auto *edges = s.cuSeqlens;
    const int n = s.boundaryCount;
    const bool folded = b && b->front;
    const int parts = folded ? 2 : 1;
    int hosts;
    if (!ValidTopology(t, hosts) || groups <= 0 || groups > MaxRanks ||
        s.heads < 1 || s.heads > 128 || !edges || n < 2 || s.tokens < 1 ||
        s.tokens > INT32_MAX - 64 || s.tokens % parts ||
        n > int64_t(t.world)*s.tokens + 1 || edges[0] || edges[n-1] != int64_t(t.world)*s.tokens) return false;
    const int total = t.world * parts, w = s.tokens / parts;
    auto owner = [&](int j) { return folded ? std::min(j, total-1-j) : j; };
    // No rank-local decision, even when just one remote shard overflows.
    // Inline storage capacity and independent work are different properties.
    // Count private pieces globally. A single piece may touch both edges.
    bool overflow = false, packed = false, hasPrivate = false;
    int longestPath = 1, multiHop = 0;
    bool residentTurn = false, shortPrivate = false;
    const int64_t middle = int64_t(t.world)*w;
    constexpr int MinPrivate = 8;
    if (n > 2) {
        for (int i = 1; i < n; ++i) {
            if (edges[i] <= edges[i-1] || edges[i] > edges[n-1]) return false;
            const int span = 1 + int((edges[i]-1)/w - edges[i-1]/w);
            longestPath = std::max(longestPath, span);
            // A private piece of at least four chunks can participate in the
            // original two-way time split. Do not serialize such pieces by
            // moving lightly fragmented plain scans to a whole-piece task.
            shortPrivate |= span == 1 && edges[i]-edges[i-1] < 4*Chunk;
            if (span > 2) {
                ++multiHop;
                residentTurn |= folded && s.tokens <= DirectTiles*Chunk &&
                                edges[i-1] <= middle-w && edges[i] >= middle+w;
            }
        }
        int counts[MaxRanks]{}, independent[MaxRanks]{};
        for (int j = 0; j < total; ++j) {
            const int64_t a = int64_t(j)*w, z = a+w;
            auto begin = std::upper_bound(edges, edges+n, a)-1;
            auto end = std::lower_bound(begin, edges+n, z);
            const int r = owner(j), count = int(end-begin);
            overflow |= (counts[r] += count) > MaxSegments;
            const int linked = std::min(count, int(*begin < a) + int(*end > z));
            hasPrivate |= count > linked;
            packed |= (independent[r] += count-linked) >= MinPrivate;
        }
    }
    // Keep the established inline paths for dense and lightly fragmented
    // requests. A short fringe must not veto a time split on a long chain.
    const bool spare = s.heads < groups;
    const bool fringe = hasPrivate && longestPath >= 2 && w >= 8*Chunk && spare && (b || shortPrivate);
    // The inline plain scan already distributes private pieces. It avoids
    // the indexed view for a one-tile shard or fully populated head waves.
    const bool inlineScan = !b && (!spare || (longestPath == 1 && w <= Chunk));
    // A single resident through-chain can prepare both halves in one
    // pass when the head waves fill the device. Preserve the fused turn
    // only when no caller-visible state or checkpoint needs the split.
    const bool fusedTurn = residentTurn && multiHop == 1 && !spare && b && !b->protocol &&
                           !b->splitTurn && b->saves == Contract::Saves::None;
    if (!overflow && ((!packed && !fringe) || inlineScan || fusedTurn))
        return b ? BuildZigzag(t, s, *b, plan, groups) : BuildPlan(t, s, plan, groups);
    if (b && (!b->local || b->length <= parts || b->length > s.tokens+1 ||
              b->local[0] || b->front < 0 || b->front >= b->length-1)) return false;

    plan = {};
    plan.dynamic = true;
    plan.sendFirst = t.rank % 2;
    plan.route = FLASH_KDA_CP_ZIGZAG_C1;
    // Wire owners depend only on the negotiated budget, even on ranks with
    // no private work or when optional scheduling storage is unavailable.
    plan.primary = plan.launch = groups;
    plan.words = HeaderWords;
    auto *m = plan.meta;
    m[0] = s.tokens;
    m[1] = s.heads;
    if (!b) owned.push_back(0);
    auto peer = [&](int j) {
        return owner(j) == t.rank ? Contract::LocalTurn : t.rankToPe[owner(j)];
    };
    int pos = 0, prev = 0, chunks = 0;
    for (int side = 0; side < parts; ++side) {
        const int j = side ? total-1-t.rank : t.rank;
        const int64_t base = int64_t(j)*w, stop = base+w;
        auto first = std::upper_bound(edges, edges+n, base)-1;
        auto last = std::lower_bound(first, edges+n, stop);
        if (b && (j-*first/w != b->pre[side] || (*last-1)/w-j != b->post[side])) return false;
        // Descriptor start/stop index the local segment list, not token rows.
        auto *d = m + Contract::SegmentBase + side * Contract::SegmentWords;
        d[0] = pos;
        d[2] = *first < base ? peer(j-1) : Contract::Boundary;
        d[3] = *last > stop ? peer(j+1) : Contract::Boundary;
        d[4] = side;
        for (auto q = first; q < last; ++q) {
            const int end = side*w + int(std::min(q[1],stop)-base);
            const int from = q == first ? d[2] : Contract::Boundary;
            const int to = q+1 == last ? d[3] : Contract::Boundary;
            if (from != Contract::Boundary || to != Contract::Boundary) {
                int slot = m[Contract::WireCountWord]++;
                if (slot >= Contract::WireLimit) return false;
                auto *p = m + Contract::WireBase + slot*Contract::WireWords;
                p[0] = prev;
                p[1] = end;
                p[2] = from;
                p[3] = to;
                p[4] = from == Contract::LocalTurn ? Contract::FoldedPart : side;
                p[5] = pos;
                p[6] = chunks;
                const int origin = std::max(side*t.world, int(*q/w));
                const int final = std::min((side+1)*t.world-1, int((q[1]-1)/w));
                auto *links = m + HeaderWords + slot*2*Levels;
                for (int level = 0; level < Levels; ++level) {
                    const int delta = 1 << level;
                    links[level] = j < final && j-delta >= origin ? peer(j-delta) : -1;
                    links[Levels+level] = j+delta < final ? peer(j+delta) : -1;
                }
            }
            chunks += (end-prev+Chunk-1)/Chunk;
            ++pos;
            if (b && (pos >= b->length || b->local[pos] != end)) return false;
            if (!b) owned.push_back(end);
            plan.longest = std::max(plan.longest, end-prev);
            prev = end;
        }
        d[1] = pos;
        if (folded && !side && pos != b->front) return false;
    }
    m[2] = pos;
    if (b && pos != b->length-1) return false;
    return RoutePacked(t, s, b, groups, hosts, longestPath, plan);
}

std::vector<Contract::SegmentTask> SegmentOrder(const Plan &plan, const int32_t *local, int &dependent)
{
    const auto *m = plan.meta;
    const int count = m[2];
    std::vector<Contract::SegmentTask> order(count);
    int chunks = 0, end = count;
    dependent = 0;
    for (int i = 0; i < count; ++i) {
        auto *d = m + Contract::SegmentBase;
        if (i >= d[1]) d += Contract::SegmentWords;
        const bool linked = (i == d[0] && d[2] != Contract::Boundary) ||
                            (i+1 == d[1] && d[3] != Contract::Boundary);
        order[linked ? dependent++ : --end] = {i, chunks};
        chunks += (local[i+1]-local[i]+63)/64;
    }
    // Match disjoint remote edges first. On the reverse shard physical
    // parity also alternates. Never separate a local turn or move an
    // outbound piece with its own inbound dependency.
    if (plan.sendFirst) {
        for (int i = 1; i < dependent; ++i) {
            const auto *d = m + Contract::SegmentBase;
            if (order[i].segment >= d[1]) d += Contract::SegmentWords;
            if (d[2] >= 0 && d[3] >= 0 && order[i-1].segment == d[0] && order[i].segment == d[1]-1)
                std::swap(order[i-1], order[i]);
        }
    }
    // C64 cost dominates. Break ties by useful rows, then by natural index.
    auto length = [&](int i) { return local[i+1] - local[i]; };
    std::sort(order.begin()+dependent, order.end(), [&](auto a, auto b) {
        const int x = length(a.segment), y = length(b.segment);
        return x != y ? x > y : a.segment < b.segment;
    });
    return order;
}
