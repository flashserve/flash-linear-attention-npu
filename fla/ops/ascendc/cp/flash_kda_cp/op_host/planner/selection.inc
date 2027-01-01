// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Rank-independent resource selection and small-head time slicing.
struct Slice {
    int time = 1;
    int Width() const { return time; }
    void Bind(Plan &p) const
    {
        p.launch = p.primary = p.meta[1] * Width();
        p.route = FLASH_KDA_CP_SLICE;
        p.meta[p.words++] = time;
    }
};

// Each rank can derive the same smallest legal split from the global
// boundaries. Only a folded turn can join two adjacent logical shards.
Slice SlicePlan(const FlashKdaCpShape &s, int groups, bool folded, bool linkedOnly = false)
{
    const int budget = groups / s.heads;
    if (budget < 2) return {};
    const int width = s.tokens / (folded ? 2 : 1);
    int shortest = width, longest = 0;
    bool aligned = true;
    int64_t a = 0;
    for (int j = 1; j < s.boundaryCount; ++j) {
        const int64_t stop = s.cuSeqlens[j];
        if (linkedOnly && a/width == (stop-1)/width) {
            a = stop;
            continue;
        }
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
    // Four complete chunks amortize local summary publication. Partial
    // pairs belong to the last worker and must fit its Prepare cache too.
    const int limit = std::min(budget, shortest / (2 * pair));
    for (int time = 2; time <= limit; ++time) {
        const int peak = (maxRows / pair + time - 1) / time;
        if (int64_t(peak) * pair + (aligned ? 0 : pair - 1) > DirectTiles * Chunk) continue;
        const int slow = 2 * ((longest / pair + time - 1) / time) + Tiles(longest % pair);
        const Work cost = Work(slow) * (fixed + W::Direct) + Work(Depth(time)) * 2 * W::Compose;
        if (cost < best) {
            best = cost;
            selected.time = time;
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
