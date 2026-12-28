// SPDX-License-Identifier: BSD-3-Clause
#pragma once

namespace FlashKdaCp {
// Both vector lanes publish before another group can consume a summary.
// Alternate the stamp between successive segments in the same epoch.
__aicore__ inline __gm__ int32_t* SliceLine(__gm__ ScanGroup& g, int phase, int lane)
{
    return reinterpret_cast<__gm__ int32_t*>(g.localSignals) + (Contract::SliceBase + 2*phase + lane)*(LINE_BYTES/4);
}

__aicore__ inline void PublishSlice(__gm__ ScanGroup& target, int phase, int ticket)
{
    if ASCEND_IS_AIV {
        LocalSignal(SliceLine(target, phase, GetSubBlockIdx()), ticket);
    }
}

__aicore__ inline void AwaitSlice(__gm__ ScanGroup& owner, __gm__ ScanGroup& source, int phase, int ticket)
{
    if ASCEND_IS_AIV {
        for (int j=0; j<2; ++j) LocalWait(SliceLine(source, phase, j), ticket, owner);
        CrossCoreSetFlag<2, PIPE_MTE3>(6);
    }
    if ASCEND_IS_AIC {
        CrossCoreWaitFlag<2, PIPE_MTE2>(6);
    }
}

__aicore__ inline void SliceEntry(__gm__ ScanGroup& g, __gm__ Summary& seed,
    const __gm__ Links& links, Segment s, GM_ADDR channels, int ticket
#ifdef FLA_CP_EXTENDED
    , GM_ADDR initial, bool vk
#endif
    )
{
    const bool turn = s.part == 2;
    const int side = s.part != 0;
    auto origin = Bytes(seed.b);
#ifdef FLA_CP_EXTENDED
    if (initial && s.from == -1) {
        origin = StateEntry(g,initial,vk);
        if (s.to >= 0) CloseOrigin(g,origin);
    }
#endif
    if (turn) {
#ifdef FLA_CP_EXTENDED
        if (s.from != -2) ZigzagShift(g, channels, Bytes(seed.b), s.from, -1, 0, ticket);
#else
        ZigzagShift(g, channels, Bytes(seed.b), s.from, -1, 0, ticket);
#endif
        if (s.to >= 0) Combine<true, true>(g, g.right, g.left);
    }
    if (s.to >= 0) {
        auto mail = side ? channels + 4 * LANE_BYTES : Bytes(g.cache.slots);
        MatrixPrefix<true>(g, Bytes(seed.b), links, s, side ? -ticket : ticket, mail);
    }
    if (!turn || s.to >= 0)
        ZigzagShift(g, channels, origin, turn ? -1 : s.from, s.to, side, ticket, turn);
}


// Each internal node is represented by the last group of its right child.
// Its left child retains the affine summary for the down pass. A left
// endpoint publishes exactly once and cannot reuse the bank until release.
__aicore__ inline void SlicePrefix(__gm__ ScanGroup* team, int sub, int pt,
    __gm__ Summary& seed, const __gm__ Links& links,
    Segment s, GM_ADDR channels, int ticket, int stamp
#ifdef FLA_CP_EXTENDED
    , GM_ADDR initial, bool vk
#endif
    )
{
    auto& g = team[sub];
    int level = 1;
    for (; level < pt; level = 2*level) {
        const int base = sub/(2*level)*(2*level);
        const int mid = base + level;
        const int stop = base+2*level < pt ? base+2*level : pt;
        if (mid >= stop) continue;
        if (sub == mid-1) {
            PublishSlice(g,Contract::SliceUp,stamp);
            AwaitSlice(g,g,Contract::SliceDown,stamp);
            break;
        }
        if (sub == stop-1) {
            auto& child = team[mid-1];
            AwaitSlice(g,child,Contract::SliceUp,stamp);
            if (s.to >= 0 || sub+1 < pt) Combine<false>(g,g.right,child.right);
        }
    }
    if (sub+1 == pt) SliceEntry(g,seed,links,s,channels,ticket
#ifdef FLA_CP_EXTENDED
        ,initial,vk
#endif
        );
    for (level = level/2; level > 0; level = level/2) {
        const int base = sub/(2*level)*(2*level);
        const int mid = base + level;
        const int stop = base+2*level < pt ? base+2*level : pt;
        if (mid >= stop || sub != stop-1) continue;
        auto& child = team[mid-1];
        // The left child inherits this entry. The right child's entry
        // is obtained by applying the left transform to the same state.
        if ASCEND_IS_AIV {
            const int off = GetSubBlockIdx() * STATE_BYTES/2;
            CopyHalf(Bytes(child.left.b)+off, Bytes(g.left.b)+off);
        }
        Combine<true>(g,child.right,g.left);
        PublishSlice(child,Contract::SliceDown,stamp);
    }
}

#ifdef FLA_CP_EXTENDED
template<uint32_t Gate, bool Extended>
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
    const auto* policy = reinterpret_cast<const __gm__ int32_t*>(links + view.segments);
    const int pt = policy[0];
    int worker = GetBlockIdx();
    if ASCEND_IS_AIV { worker /= GetSubBlockNum(); }
    auto* banks = reinterpret_cast<__gm__ ScanGroup*>(arena);
    auto& seed = *reinterpret_cast<__gm__ Summary*>(banks + ArenaGroups);
    Inputs inputs{q,k,v,gate,beta,aLog,output,view.tokens,view.heads,view.qkGroup,
                  view.mode,view.scale,view.bound};
#ifdef FLA_CP_EXTENDED
    inputs.bias = bias;
#endif
    const int h = worker / pt;
    const int sub = worker % pt;
    auto& g = banks[worker];
    const int ticket = (epoch-1)*128 + h+1;
    auto channels = wire + worker * (1 + levels) * Contract::DirectionLanes * LANE_BYTES;
    for (int i=0; i<view.segments; ++i) {
        const auto& d = view.parts[i];
        Segment s{d.start,d.stop,d.from,d.to,d.part};
        const int stamp = (i & 1) ? -ticket : ticket;
        const int pairs = (s.stop-s.start)/(2*BT);
        const int begin = s.start + (pairs*sub/pt)*2*BT;
        const int end = sub+1 == pt ? s.stop : s.start + (pairs*(sub+1)/pt)*2*BT;
        const int span = end-begin, tiles = (span+BT-1)/BT;
        GM_ADDR dst = output + RowBytes(begin,view.heads,h);
        PrepareBatch<Gate>(g,inputs,h,begin,span,0,nullptr,nullptr,nullptr);
        if (s.to >= 0 || sub+1 < pt) AdvanceSummary(g,seed,0,tiles,span);
        SlicePrefix(banks+h*pt, sub, pt, seed, links[i], s, channels, ticket, stamp
#ifdef FLA_CP_EXTENDED
            , StateRow(initial,i,view.heads,h),view.mode & Contract::StateVK
#endif
            );
#ifdef FLA_CP_EXTENDED
        FinishExtended(g,dst,view.heads*K,span,tiles,s.to == -2 && sub+1 == pt,
                       sub+1 == pt ? StateRow(final,i,view.heads,h) : nullptr,view.mode & Contract::StateVK);
#else
        Finish(g,dst,view.heads*K,span,tiles,false);
#endif
    }
}
} // namespace FlashKdaCp
