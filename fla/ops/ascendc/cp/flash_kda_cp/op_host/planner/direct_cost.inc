// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Head waves, worker load and Direct critical path.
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
