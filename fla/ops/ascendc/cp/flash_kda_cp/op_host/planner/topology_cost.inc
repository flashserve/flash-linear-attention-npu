// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Topology and prefix cost, drain and chain preference.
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
