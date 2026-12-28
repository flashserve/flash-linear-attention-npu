// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Prefix exchange, replay and Prepare rounding in tile work units.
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
