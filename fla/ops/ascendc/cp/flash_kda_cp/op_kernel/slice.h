// SPDX-License-Identifier: BSD-3-Clause
#pragma once

namespace FlashKdaCp {
// One producer owns the full Prepare and communication state of a time range.
// Siblings use private shadows and deltas and disjoint output columns.
__aicore__ inline __gm__ int32_t* SliceLine(__gm__ ScanGroup& g, int phase, int lane)
{
    return reinterpret_cast<__gm__ int32_t*>(g.cutPadding) + (8 + 2*phase + lane)*(LINE_BYTES/4);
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

template<int Width>
__aicore__ inline void SliceOutput(__gm__ ScanGroup& bank, __gm__ ScanGroup& mine,
    GM_ADDR dst, int stride, int tiles, int column, GM_ADDR query)
{
    constexpr int half = (K/2)*Width;
    TPipe pipe;
    if ASCEND_IS_AIC {
        OutputCube core;
        core.PrepareI(bank.cache);
        for (int t=0; t<tiles; ++t) {
            core.LocalStep<false, Width>(pipe, bank.cache, t,
                dst + (t * BT * stride + column) * 2, stride, nullptr, &mine, column, BT, query);
        }
    }
    if ASCEND_IS_AIV {
        const int lane = GetSubBlockIdx(), row = lane * half;
        LocalTensor<float> state(TPosition::VECCALC, 0, half);
        LocalTensor<bfloat16_t> tmp(TPosition::VECCALC, 65536, half);
        DataCopyParams load{K/2, Width/8, (K-Width)/8, 0};
        DataCopy(state, Gm<float>(Bytes(bank.left.b))[lane*HALF_H+column], load);
        Fence<HardEvent::MTE2_V>(pipe);
        for (int t=0; t<tiles; ++t) {
            PutShadow<0, Width>(pipe, mine, state, tmp, row);
            AdvanceOne<0, Width>(pipe, mine, state, t, lane, row, bank);
        }
    }
}

// A folded segment has two independent sets of communication credits.
__aicore__ inline void SliceEntry(__gm__ ScanGroup& g, __gm__ Summary& seed,
    const __gm__ Links& links, Segment s, GM_ADDR channels, int ticket)
{
    const bool turn = s.part == 2;
    const int side = s.part != 0;
    if (turn) {
        ZigzagShift(g, channels, Bytes(seed.b), s.from, -1, 0, ticket);
        if (s.to >= 0) Combine<true, true>(g, g.right, g.left);
    }
    if (s.to >= 0) {
        auto mail = side ? channels + 4 * LANE_BYTES : Bytes(g.cache.slots);
        MatrixPrefix<true>(g, Bytes(seed.b), links, s, side ? -ticket : ticket, mail);
    }
    if (!turn || s.to >= 0)
        ZigzagShift(g, channels, Bytes(seed.b), turn ? -1 : s.from, s.to, side, ticket, turn);
}


// Each internal node is represented by the last group of its right child.
// Its left child retains the affine summary for the down pass. A left
// endpoint publishes exactly once and cannot reuse the bank until release.
__aicore__ inline void SlicePrefix(__gm__ ScanGroup* team, int sub, int pt, int pv,
    bool tree, __gm__ Summary& seed, const __gm__ Links& links,
    Segment s, GM_ADDR channels, int ticket, int stamp)
{
    auto& g = team[sub*pv];
    int level = 1;
    for (; level < pt; level = tree ? 2*level : level+1) {
        const int base = tree ? sub/(2*level)*(2*level) : 0;
        const int mid = base + level;
        const int stop = tree ? (base+2*level < pt ? base+2*level : pt) : level+1;
        if (mid >= stop) continue;
        if (sub == mid-1) {
            PublishSlice(g,2,stamp);
            AwaitSlice(g,g,3,stamp);
            break;
        }
        if (sub == stop-1) {
            auto& child = team[(mid-1)*pv];
            AwaitSlice(g,child,2,stamp);
            if (s.to >= 0 || sub+1 < pt) Combine<false>(g,g.right,child.right);
        }
    }
    if (sub+1 == pt) SliceEntry(g,seed,links,s,channels,ticket);
    for (level = tree ? level/2 : level-1; level > 0; level = tree ? level/2 : level-1) {
        const int base = tree ? sub/(2*level)*(2*level) : 0;
        const int mid = base + level;
        const int stop = tree ? (base+2*level < pt ? base+2*level : pt) : level+1;
        if (mid >= stop || sub != stop-1) continue;
        auto& child = team[(mid-1)*pv];
        // The left child inherits this entry. The right child's entry
        // is obtained by applying the left transform to the same state.
        if ASCEND_IS_AIV {
            const int off = GetSubBlockIdx() * STATE_BYTES/2;
            CopyHalf(Bytes(child.left.b)+off, Bytes(g.left.b)+off);
        }
        Combine<true>(g,child.right,g.left);
        PublishSlice(child,3,stamp);
    }
}

template<uint32_t Gate>
__global__ __mix__(1,2) void KdaCpSlice(uint64_t ffts, GM_ADDR arena, GM_ADDR q, GM_ADDR k, GM_ADDR v,
    GM_ADDR gate, GM_ADDR beta, GM_ADDR aLog, GM_ADDR output, GM_ADDR meta, int epoch,
    int groups, GM_ADDR wire, int levels)
{
    util_set_ffts_config(ffts);
    const auto& view = *reinterpret_cast<__gm__ View*>(meta);
    const auto* links = reinterpret_cast<__gm__ Links*>(meta + sizeof(View));
    const auto* policy = reinterpret_cast<const __gm__ int32_t*>(links + view.segments);
    const int pv = policy[0], pt = policy[1];
    int worker = GetBlockIdx();
    if ASCEND_IS_AIV { worker /= GetSubBlockNum(); }
    auto* banks = reinterpret_cast<__gm__ ScanGroup*>(arena);
    auto& seed = *reinterpret_cast<__gm__ Summary*>(banks + ArenaGroups);
    Inputs inputs{q,k,v,gate,beta,aLog,output,view.tokens,view.heads,view.qkGroup,
                  view.mode,view.scale,view.bound};
    const int h = worker / (pt*pv);
    const int lane = worker % pv, sub = (worker / pv) % pt;
    const int first = worker - lane;
    auto& g = banks[first];
    auto& mine = banks[worker];
    const int ticket = (epoch-1)*128 + h+1;
    auto channels = wire + first * (1 + levels) * 4 * LANE_BYTES;
    for (int i=0; i<view.segments; ++i) {
        const auto& d = view.parts[i];
        Segment s{d.start,d.stop,d.from,d.to,d.part};
        const int stamp = (i & 1) ? -ticket : ticket;
        const int pairs = (s.stop-s.start)/(2*BT);
        const int begin = s.start + (pairs*sub/pt)*2*BT;
        const int end = sub+1 == pt ? s.stop : s.start + (pairs*(sub+1)/pt)*2*BT;
        const int span = end-begin, tiles = (span+BT-1)/BT;
        GM_ADDR dst = output + RowBytes(begin,view.heads,h);
        GM_ADDR query = pv > 1 ? Bytes(banks[first+1].cache.u) : nullptr;
        if (lane == 0) {
            if (i) {
                for (int j=1; j<pv; ++j) AwaitSlice(g,banks[first+j],1,-stamp);
            }
            PrepareBatch<Gate>(g,inputs,h,begin,span,0,nullptr,nullptr,query);
            if (s.to >= 0 || sub+1 < pt) AdvanceSummary(g,seed,0,tiles,span);
            SlicePrefix(banks+h*pt*pv, sub, pt, pv, policy[2]!=0, seed, links[i],
                        s, channels, ticket, stamp);
            if (pv > 1) {
                if ASCEND_IS_AIC { CrossCoreSetFlag<2, PIPE_FIX>(7); }
                if ASCEND_IS_AIV { CrossCoreWaitFlag<2, PIPE_MTE3>(7); }
                PublishSlice(g,0,stamp);
            }
        } else {
            AwaitSlice(mine,g,0,stamp);
        }
        if (pv == 1) {
            Finish(g,dst,view.heads*K,span,tiles,false);
        } else if (pv == 2) {
            SliceOutput<K/2>(g,mine,dst,view.heads*K,tiles,lane*(K/2),query);
        } else {
            SliceOutput<K/4>(g,mine,dst,view.heads*K,tiles,lane*(K/4),query);
        }
        if (lane && i+1<view.segments) {
            if ASCEND_IS_AIC { CrossCoreSetFlag<2, PIPE_FIX>(7); }
            if ASCEND_IS_AIV { CrossCoreWaitFlag<2, PIPE_MTE3>(7); }
            PublishSlice(mine,1,stamp);
        }
    }
}
} // namespace FlashKdaCp
