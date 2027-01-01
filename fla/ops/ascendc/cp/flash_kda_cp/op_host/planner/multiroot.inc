// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Stripe pricing, private owners and multi-root fan-in.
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
