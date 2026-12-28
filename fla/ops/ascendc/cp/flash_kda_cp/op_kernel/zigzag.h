// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

namespace FlashKdaCp {
// An origin or an interior rank publishes its inclusive B and receives
// its predecessor's B. The turn keeps its original entry for Finish.
__aicore__ inline void ZigzagShift(__gm__ ScanGroup& g, GM_ADDR channels, GM_ADDR zero,
                                  int from, int to, int side, int ticket, bool keep = false)
{
    if ASCEND_IS_AIV {
        const int lane = GetSubBlockIdx(), off = lane * STATE_BYTES / 2;
        auto slot = channels + (side * 2 + lane) * LANE_BYTES;
        auto entry = Bytes(g.left.b) + off;
        Exchange(slot, Bytes(g.right.b) + off, entry, from, to, side ? -ticket : ticket,
                 g.error[lane], SessionFailure(g));
        if (from < 0 && !keep) CopyHalf(entry, zero + off);
    }
}

template<uint32_t Gate, bool Roots>
__global__ __mix__(1, 2) void KdaCpZigzag(uint64_t ffts, GM_ADDR arena, GM_ADDR q, GM_ADDR k, GM_ADDR v,
    GM_ADDR gate, GM_ADDR beta, GM_ADDR aLog, GM_ADDR output, GM_ADDR meta, int epoch, int groups, GM_ADDR wire, int levels)
{
    util_set_ffts_config(ffts);
    const auto& view = *reinterpret_cast<__gm__ View*>(meta);
    int worker = GetBlockIdx();
    if ASCEND_IS_AIV {
        worker /= GetSubBlockNum();
    }
    auto* workers = reinterpret_cast<__gm__ ScanGroup*>(arena);
    auto& seed = *reinterpret_cast<__gm__ Summary*>(workers + ArenaGroups);
    auto& g = workers[worker];
    Inputs inputs{q, k, v, gate, beta, aLog, output, view.tokens, view.heads, view.qkGroup,
                  view.mode, view.scale, view.bound};
    auto channels = wire + worker * (1 + levels) * 4 * LANE_BYTES;
    const auto* links = reinterpret_cast<__gm__ Links*>(meta + sizeof(View));
    for (int h = worker; h < view.heads; h += groups) {
        const int ticket = (epoch - 1) * 128 + h + 1;
        if constexpr (Roots) {
            namespace M = MultiRootLayout;
            const auto* spec = StripePlan(view);
            const bool crossing = *spec != 0;
            const int width = view.tokens / 2;
            auto* mirror = reinterpret_cast<__gm__ ScanGroup*>(
                wire + ArenaGroups * (1+levels) * 4 * LANE_BYTES);
            // All eight workers in a stripe use one order. For independent
            // sequences adjacent stripes start on opposite chains.
            const int first = crossing ? 0 : (worker / M::Width) & 1;
            for (int stage = 0; stage < 2; ++stage) {
                const int side = first ^ stage;
                const auto* m = spec + 1 + side * M::Words;
                auto* team = side ? mirror : workers;
                auto& bank = team[worker];
                const bool root = !m[M::Rank];
                const bool last = m[M::Rank] + 1 == m[M::Stripes] * M::Width;
                const bool turn = crossing && side && root;
                const int begin = side * width;
                const int tiles = (width + BT - 1) / BT;
                PrepareBatch<Gate>(bank, inputs, h, begin, width);
                if (!last) {
                    AdvanceSummary(bank, seed, 0, tiles, width);
                    if (turn) Combine<true, true>(bank, bank.right, g.left);
                }
                MultiRoot<Gate>(team, worker, Bytes(seed.b), view, ticket, inputs, h, groups,
                                0, nullptr, 0, m);
                if ASCEND_IS_AIV {
                    if (turn) {
                        const int off = GetSubBlockIdx() * STATE_BYTES / 2;
                        CopyHalf(Bytes(bank.left.b) + off, Bytes(g.left.b) + off);
                    }
                }
                Finish(bank, output + RowBytes(begin, view.heads, h), view.heads * K, width,
                       tiles, crossing && !side && last);
                if ASCEND_IS_AIV {
                    DrainRoot(team, worker, ticket, m);
                }
            }
            continue;
        }
        for (int i = 0; i < view.segments; ++i) {
            const auto& d = view.parts[i];
            Segment s{d.start, d.stop, d.from, d.to, d.part};
            const bool turn = s.part == 2;
            const int side = s.part != 0;
            const bool publish = s.to >= 0;
            const bool resident = s.stop - s.start <= DIRECT_TOKENS;
            // Prepare depends only on the local tokens. Reuse the first
            // pass directly when it fits in the permanent bank.
            for (int pass = publish ? 0 : 1; pass < 2; ++pass) {
                for (int pos = s.start, span = 0; pos < s.stop; pos += span) {
                    span = s.stop - pos < DIRECT_TOKENS ? s.stop - pos : DIRECT_TOKENS;
                    const int tiles = (span + BT - 1) / BT;
                    if (!pass || !publish || !resident) PrepareBatch<Gate>(g, inputs, h, pos, span);
                    if (!pass) {
                        AdvanceSummary(g, seed, pos - s.start, tiles, span);
                        continue;
                    }
                    if (pos == s.start) {
                        if (turn) {
                            ZigzagShift(g, channels, Bytes(seed.b), s.from, -1, 0, ticket);
                            if (publish) Combine<true, true>(g, g.right, g.left);
                        }
                        if (publish) {
                            auto mail = side ? channels + 4 * LANE_BYTES : Bytes(g.cache.slots);
                            MatrixPrefix<true>(g, Bytes(seed.b), links[i], s, side ? -ticket : ticket, mail);
                        }
                        if (!turn || publish) {
                            ZigzagShift(g, channels, Bytes(seed.b), turn ? -1 : s.from, s.to, side, ticket, turn);
                        }
                    }
                    Finish(g, output + RowBytes(pos, view.heads, h), view.heads * K, span,
                           tiles, pos + span < s.stop);
                }
            }
        }
    }
}
} // namespace FlashKdaCp
