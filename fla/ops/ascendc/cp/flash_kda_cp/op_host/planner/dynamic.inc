// SPDX-License-Identifier: BSD-3-Clause
// Included inside FlashKdaCp::Host by plan.cpp.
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
    bool overflow = false, packed = false;
    constexpr int MinPrivate = 8;
    if (n > MinPrivate) {
        for (int i = 1; i < n; ++i) if (edges[i] <= edges[i-1]) return false;
        int counts[MaxRanks]{}, independent[MaxRanks]{};
        for (int j = 0; j < total; ++j) {
            const int64_t a = int64_t(j)*w, z = a+w;
            auto begin = std::upper_bound(edges, edges+n, a)-1;
            auto end = std::lower_bound(begin, edges+n, z);
            const int r = owner(j), count = int(end-begin);
            overflow |= (counts[r] += count) > MaxSegments;
            const int linked = std::min(count, int(*begin < a) + int(*end > z));
            packed |= (independent[r] += count-linked) >= MinPrivate;
        }
    }
    if (!overflow && (!packed || (b && b->protocol))) return b ? BuildZigzag(t, s, *b, plan, groups) : BuildPlan(t, s, plan, groups);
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
    int pos = 0, prev = 0;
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
    return !b || pos == b->length-1;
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
