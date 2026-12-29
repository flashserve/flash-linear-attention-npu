// SPDX-License-Identifier: BSD-3-Clause
// Included inside FlashKdaCp by slice.h. Keep declaration order.
#ifdef FLA_CP_EXTENDED
template<uint32_t Gate, unsigned Extended>
#else
template<uint32_t Gate>
#endif
__global__ __mix__(1,2) void KdaCpSlice(uint64_t ffts, GM_ADDR arena, GM_ADDR q, GM_ADDR k, GM_ADDR v,
    GM_ADDR gate, GM_ADDR beta, GM_ADDR aLog, GM_ADDR output, GM_ADDR meta, int epoch,
    int groups, GM_ADDR wire, int levels
#ifdef FLA_CP_EXTENDED
    , GM_ADDR bias, GM_ADDR initial, GM_ADDR final
#endif
    )
{
    util_set_ffts_config(ffts);
    const auto& view = *reinterpret_cast<__gm__ View*>(meta);
    const auto* links = reinterpret_cast<__gm__ Links*>(meta + sizeof(View));
#ifdef FLA_CP_PACKED
    const int count = WireCount(meta);
    const auto* policy = reinterpret_cast<const __gm__ int32_t*>(links + count);
#else
    const auto* policy = reinterpret_cast<const __gm__ int32_t*>(links + view.segments);
#endif
    const int pt = policy[0];
    int worker = GetBlockIdx();
    if ASCEND_IS_AIV { worker /= GetSubBlockNum(); }
    auto* banks = reinterpret_cast<__gm__ ScanGroup*>(arena);
    auto& seed = *reinterpret_cast<__gm__ Summary*>(banks + ArenaGroups);
    Inputs inputs{q,k,v,gate,beta,aLog,output,view.tokens,view.heads,view.qkGroup,
                  view.mode,view.scale,view.bound};
#ifdef FLA_CP_EXTENDED
    inputs.bias = bias;
#ifdef FLA_CP_IO
#ifdef FLA_CP_PACKED
    if (view.mode & Contract::WithIO)
#endif
    inputs.io = reinterpret_cast<const __gm__ Contract::ForwardIO*>(meta + Contract::IoWord * 4);
#endif
#endif
    const int h = worker / pt;
    const int sub = worker % pt;
    auto& g = banks[worker];
    const int ticket = (epoch-1)*128 + h+1;
    auto channels = wire + worker * (1 + levels) * Contract::DirectionLanes * LANE_BYTES;
#ifdef FLA_CP_IO
    uint64_t firstChunk = 0;
#endif
#ifdef FLA_CP_PACKED
    for (int slot=0; slot<count; ++slot) {
        const auto* piece = WirePiece(meta,slot);
        const int i = piece[5];
        firstChunk = piece[6];
        Segment s{piece[0],piece[1],piece[2],piece[3],piece[4]};
#else
    for (int i=0; i<view.segments; ++i) {
        const int slot = i;
        const auto& d = view.parts[i];
        Segment s{d.start,d.stop,d.from,d.to,d.part};
#endif
        const int stamp = (slot & 1) ? -ticket : ticket;
        const int pairs = (s.stop-s.start)/(2*BT);
        const int begin = s.start + (pairs*sub/pt)*2*BT;
        const int end = sub+1 == pt ? s.stop : s.start + (pairs*(sub+1)/pt)*2*BT;
        const int span = end-begin, tiles = (span+BT-1)/BT;
        GM_ADDR dst = output + RowBytes(begin,view.heads,h);
        PrepareBatch<Gate>(g,inputs,h,begin,span,0,nullptr,nullptr,nullptr);
        if (s.to >= 0 || sub+1 < pt) AdvanceSummary(g,seed,0,tiles,span);
        SlicePrefix(banks+h*pt, sub, pt, seed, links[slot], s, channels, ticket, stamp
#ifdef FLA_CP_EXTENDED
            , StateRow(initial,i,view.heads,h),view.mode & Contract::StateVK
#endif
            );
#ifdef FLA_CP_EXTENDED
        FinishExtended(g,dst,view.heads*K,span,tiles,s.to == -2 && sub+1 == pt,
                       sub+1 == pt ? StateRow(final,i,view.heads,h) : nullptr,view.mode & Contract::StateVK
#ifdef FLA_CP_IO
                       , inputs.io, (firstChunk + (begin-s.start)/BT)*view.heads+h,
                       uint64_t(h)*view.tokens+begin,
#ifdef FLA_CP_PACKED
                       !sub && (!i || (inputs.io && inputs.io->segmented)) ? int64_t(i)*view.heads+h : -1
#else
                       !sub && (inputs.io->segmented || !i) ? int64_t(i)*view.heads+h : -1
#endif
#endif
                       );
#ifdef FLA_CP_IO
        // All internal cuts are aligned to two C64 tiles.
        firstChunk += (s.stop-s.start+BT-1)/BT;
#endif
#else
        Finish(g,dst,view.heads*K,span,tiles,false);
#endif
    }
#ifdef FLA_CP_PACKED
    PackedPrivate<Gate>(g,seed,inputs,worker,groups,meta,initial,final,output);
#endif
}
