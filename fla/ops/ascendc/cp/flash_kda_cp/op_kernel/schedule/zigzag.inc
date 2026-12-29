// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by zigzag.h. Keep declaration order.
#ifdef FLA_CP_EXTENDED
template<uint32_t Gate, bool Roots, unsigned Extended>
#else
template<uint32_t Gate, bool Roots>
#endif
__global__ __mix__(1, 2) void KdaCpZigzag(uint64_t ffts, GM_ADDR arena, GM_ADDR q, GM_ADDR k, GM_ADDR v,
    GM_ADDR gate, GM_ADDR beta, GM_ADDR aLog, GM_ADDR output, GM_ADDR meta, int epoch, int groups, GM_ADDR wire, int levels
#ifdef FLA_CP_EXTENDED
    , GM_ADDR bias, GM_ADDR initial, GM_ADDR final
#endif
    )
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
#ifdef FLA_CP_EXTENDED
    inputs.bias = bias;
#ifdef FLA_CP_IO
#ifdef FLA_CP_PACKED
    if (view.mode & Contract::WithIO)
#endif
    inputs.io = reinterpret_cast<const __gm__ Contract::ForwardIO*>(meta + Contract::IoWord * 4);
#endif
#endif
    auto channels = wire + worker * (1 + levels) * Contract::DirectionLanes * LANE_BYTES;
    const auto* links = reinterpret_cast<__gm__ Links*>(meta + sizeof(View));
    for (int h = worker; h < view.heads; h += groups) {
        const int ticket = (epoch - 1) * 128 + h + 1;
        if constexpr (Roots) {
            namespace M = MultiRootLayout;
#ifdef FLA_CP_PACKED
            const auto* spec = reinterpret_cast<const __gm__ int32_t*>(links + WireCount(meta));
#else
            const auto* spec = StripePlan(view);
#endif
#ifdef FLA_CP_EXTENDED
            const int directions = *spec < 0 ? 1 : 2;
            const bool crossing = *spec > 0;
#ifndef FLA_CP_PACKED
            const int width = view.tokens / directions;
#endif
#else
            constexpr int directions = 2;
            const bool crossing = *spec != 0;
            const int width = view.tokens / 2;
#endif
            auto* mirror = reinterpret_cast<__gm__ ScanGroup*>(
                wire + ArenaGroups * (1+levels) * Contract::DirectionLanes * LANE_BYTES);
            // All eight workers in a stripe use one order. For independent
            // sequences adjacent stripes start on opposite chains.
            const int first = (directions == 1 || crossing) ? 0 : (worker / M::Width) & 1;
            for (int stage = 0; stage < directions; ++stage) {
                const int side = first ^ stage;
                const auto* m = spec + 1 + side * M::Words;
                auto* team = side ? mirror : workers;
                auto& bank = team[worker];
                const bool root = !m[M::Rank];
                const bool last = m[M::Rank] + 1 == m[M::Stripes] * M::Width;
                const bool turn = crossing && side && root;
#ifdef FLA_CP_PACKED
                const auto* piece = WirePiece(meta,side);
                const int begin = piece[0], width = piece[1]-begin;
                const int ordinal = piece[5];
                const uint64_t chunk = piece[6];
#else
                const int begin = side * width;
                const int ordinal = side;
#endif
                const int tiles = (width + BT - 1) / BT;
                auto origin = Bytes(seed.b);
                PrepareBatch<Gate>(bank, inputs, h, begin, width);
                if (!last) {
                    AdvanceSummary(bank, seed, 0, tiles, width);
                    if (turn) Combine<true, true>(bank, bank.right, g.left);
#ifdef FLA_CP_EXTENDED
                    else if (initial && root) {
                        origin = StateEntry(bank,StateRow(initial,ordinal,view.heads,h),view.mode & Contract::StateVK);
                        CloseOrigin(bank,origin);
                    }
#endif
                }
                MultiRoot<Gate>(team, worker, origin, view, ticket, inputs, h, groups,
                                0, nullptr, 0, m);
                if ASCEND_IS_AIV {
                    if (turn) {
                        const int off = GetSubBlockIdx() * STATE_BYTES / 2;
                        CopyHalf(Bytes(bank.left.b) + off, Bytes(g.left.b) + off);
                    }
                }
#ifdef FLA_CP_EXTENDED
                FinishExtended(bank,output+RowBytes(begin,view.heads,h),view.heads*K,width,tiles,
                               crossing && !side && last,StateRow(final,ordinal,view.heads,h),view.mode & Contract::StateVK
#ifdef FLA_CP_IO
                               // MR has one logical piece per side, including a split turn.
                               // The stripe traversal order need not match the tensor order.
#ifdef FLA_CP_PACKED
                               , inputs.io, chunk*view.heads+h,
                               uint64_t(h)*view.tokens+begin,
                               !ordinal || (inputs.io && inputs.io->segmented) ? int64_t(ordinal)*view.heads+h : -1
#else
                               , inputs.io, uint64_t(side)*tiles*view.heads+h,
                               uint64_t(h)*view.tokens+begin, int64_t(side)*view.heads+h
#endif
#endif
                               );
#else
                Finish(bank, output + RowBytes(begin, view.heads, h), view.heads * K, width,
                       tiles, crossing && !side && last);
#endif
                if ASCEND_IS_AIV {
                    DrainRoot(team, worker, ticket, m);
                }
            }
            continue;
        }
#ifdef FLA_CP_IO
        uint64_t firstChunk = 0;
#endif
#ifdef FLA_CP_PACKED
        for (int slot = 0; slot < WireCount(meta); ++slot) {
            const auto* piece = WirePiece(meta,slot);
            const int i = piece[5];
            firstChunk = piece[6];
            Segment s{piece[0],piece[1],piece[2],piece[3],piece[4]};
#else
        for (int i = 0; i < view.segments; ++i) {
            const int slot = i;
            const auto& d = view.parts[i];
            Segment s{d.start, d.stop, d.from, d.to, d.part};
#endif
            const bool turn = s.part == 2;
            const int side = s.part != 0;
            const bool publish = s.to >= 0;
            const bool resident = s.stop - s.start <= DIRECT_TOKENS;
            // Prepare depends only on the local tokens. Reuse the first
            // pass directly when it fits in the permanent bank.
            for (int pass = publish ? 0 : 1; pass < 2; ++pass) {
#if defined(FLA_CP_IO) && !defined(FLA_CP_SEGMENTS)
                // Summary reuses resident Prepare. Long windows are replayed,
                // so only the second pass may export their cache tensors.
                inputs.savePrepare = resident || pass;
#endif
                for (int pos = s.start, span = 0; pos < s.stop; pos += span) {
                    span = s.stop - pos < DIRECT_TOKENS ? s.stop - pos : DIRECT_TOKENS;
                    const int tiles = (span + BT - 1) / BT;
                    if (!pass || !publish || !resident) PrepareBatch<Gate>(g, inputs, h, pos, span);
                    if (!pass) {
                        AdvanceSummary(g, seed, pos - s.start, tiles, span);
                        continue;
                    }
                    if (pos == s.start) {
                        auto origin = Bytes(seed.b);
#ifdef FLA_CP_EXTENDED
                        if (initial && s.from == -1) {
                            origin = StateEntry(g,StateRow(initial,i,view.heads,h),view.mode & Contract::StateVK);
                            if (publish) CloseOrigin(g, origin);
                        }
#endif
                        if (turn) {
#ifdef FLA_CP_EXTENDED
                            if (s.from != -2) ZigzagShift(g, channels, Bytes(seed.b), s.from, -1, 0, ticket);
#else
                            ZigzagShift(g, channels, Bytes(seed.b), s.from, -1, 0, ticket);
#endif
                            if (publish) Combine<true, true>(g, g.right, g.left);
                        }
                        if (publish) {
                            auto mail = side ? channels + 4 * LANE_BYTES : Bytes(g.cache.slots);
                            MatrixPrefix<true>(g, Bytes(seed.b), links[slot], s, side ? -ticket : ticket, mail);
                        }
                        if (!turn || publish) {
                            ZigzagShift(g, channels, origin, turn ? -1 : s.from, s.to, side, ticket, turn);
                        }
                    }
#ifdef FLA_CP_EXTENDED
                    FinishExtended(g,output+RowBytes(pos,view.heads,h),view.heads*K,span,tiles,
                                   pos+span < s.stop || s.to == -2,
                                   pos+span == s.stop ? StateRow(final,i,view.heads,h) : nullptr,view.mode & Contract::StateVK
#ifdef FLA_CP_IO
                                   , inputs.io, firstChunk * view.heads + h, uint64_t(h) * view.tokens + pos,
#ifdef FLA_CP_PACKED
                                   pos == s.start && (!i || (inputs.io && inputs.io->segmented)) ? int64_t(i)*view.heads+h : -1
#else
                                   pos == s.start && (inputs.io->segmented || !i) ? int64_t(i)*view.heads+h : -1
#endif
#endif
                                   );
#ifdef FLA_CP_IO
                    firstChunk += tiles; // Output pass only, rounded afresh per segment.
#endif
#else
                    Finish(g, output + RowBytes(pos, view.heads, h), view.heads * K, span,
                           tiles, pos + span < s.stop);
#endif
                }
            }
        }
    }
#ifdef FLA_CP_PACKED
    PackedPrivate<Gate>(g,seed,inputs,worker,groups,meta,initial,final,output);
#endif
}
