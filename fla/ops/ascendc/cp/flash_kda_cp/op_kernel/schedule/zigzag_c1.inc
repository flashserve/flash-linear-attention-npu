// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by zigzag.h. Keep declaration order.
#ifdef FLA_CP_EXTENDED
template<uint32_t Gate, unsigned Extended>
#else
template<uint32_t Gate>
#endif
__global__ __mix__(1, 2) void KdaCpZigzagC1(uint64_t ffts, GM_ADDR arena, GM_ADDR q, GM_ADDR k, GM_ADDR v,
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
    if (Extended != 3 || (view.mode & Contract::WithIO)) {
        inputs.io = reinterpret_cast<const __gm__ Contract::ForwardIO*>(meta + Contract::IoWord * 4);
    }
#endif
#endif
    auto channels = wire + worker * (1 + levels) * Contract::DirectionLanes * LANE_BYTES;
    for (int h = worker; h < view.heads; h += groups) {
        uint64_t chunk = 0;
        const int ticket = (epoch - 1) * 128 + h + 1;
        for (int i = 0; i < view.segments; ++i) {
#ifdef FLA_CP_SEGMENTS
            const auto edges = *reinterpret_cast<__gm__ uint64_t*>(meta + Contract::LocalEdgesWord * 4);
            const auto* local = reinterpret_cast<const __gm__ int32_t*>(edges);
            const auto& d = view.parts[i >= view.parts[0].stop];
            Segment s{local[i], local[i+1], i == d.start ? d.from : Contract::Boundary,
                      i+1 == d.stop ? d.to : Contract::Boundary, d.part};
#else
            const auto& d = view.parts[i];
            Segment s{d.start, d.stop, d.from, d.to, d.part};
#endif
            for (int pos = s.start, span = 0; pos < s.stop; pos += span) {
                span = s.stop - pos < DIRECT_TOKENS ? s.stop - pos : DIRECT_TOKENS;
                PrepareBatch<Gate>(g, inputs, h, pos, span);
#ifdef FLA_CP_EXTENDED
                if (pos == s.start && s.from != -2) {
                    auto entry = initial && s.from < 0 ? StateEntry(g,StateRow(initial,i,view.heads,h),view.mode & Contract::StateVK) : Bytes(seed.b);
                    ZigzagWire(g, channels, entry, s, ticket, true);
                }
#else
                if (pos == s.start) ZigzagWire(g, channels, Bytes(seed.b), s, ticket, true);
#endif
#ifdef FLA_CP_EXTENDED
                const bool carry = pos + span < s.stop || s.to != -1;
#else
                const bool carry = pos + span < s.stop || s.to >= 0;
#endif
#ifdef FLA_CP_EXTENDED
                FinishExtended(g, output + RowBytes(pos, view.heads, h), view.heads*K, span,
                               (span+BT-1)/BT, carry,
                               pos+span == s.stop ? StateRow(final,i,view.heads,h) : nullptr, view.mode & Contract::StateVK,
                               inputs.io, chunk * view.heads + h, uint64_t(h) * view.tokens + pos,
                               pos == s.start && (initial || i == 0 || (inputs.io && inputs.io->segmented))
                                   ? int64_t(i) * view.heads + h : -1);
                chunk += (span+BT-1)/BT;
#else
                Finish(g, output + RowBytes(pos, view.heads, h), view.heads * K, span,
                       (span + BT - 1) / BT, carry);
#endif
            }
            if (s.to >= 0) ZigzagWire(g, channels, Bytes(seed.b), s, ticket, false);
        }
    }
}
