// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

namespace FlashKdaCp {
__aicore__ inline void DrainRoot(__gm__ ScanGroup* workers, int worker, int ticket, const __gm__ int32_t* m)
{
    namespace M = MultiRootLayout;
    const int k = worker % 8, lane = GetSubBlockIdx(), token = ticket - k;
    const int dst = (k + 1) % 8, nodes = m[M::Stripes], base = m[M::Rank] / 8 * 8;
    const int previous = m[M::Previous], first = m[M::First + k];
    auto* stripe = workers + worker - k;
    auto& g = stripe[k];
    auto& last = stripe[7];
    const bool active = m[M::Active] & (1 << k), carry = m[M::Carry] != 0;
    const bool publish = k == 7 ? carry : active;
    const bool send = m[M::Active] & (1 << (m[M::Rank] % 8));
    if (publish) {
        StateChannel credit(MrShift(stripe[dst], lane), STATE_BYTES / 2);
        LocalWait(credit.ack, token, g);
    }
    if ((k == 7 && !lane) || (k == 6 && lane)) {
        if (carry) {
            for (int d = 0; (1 << d) < nodes - 1; ++d) {
                if (m[M::Forward + d] && (!lane || base - (8 << d) > previous)) LocalWait(MrWire(MrSlot(stripe[d], 3)).ack, token, g);
            }
        }
    }
    if (k == 7) {
        // Only the first shift still uses both lanes of k7.
        if (active && (!lane || first < 0)) LocalWait(MrWire(MrSlot(last, 3)).ack, token, g);
    }
    if (send) LocalWait(MrWire(MrSlot(g, 0)).ack, token, g);
}

#ifdef FLA_CP_EXTENDED
__aicore__ inline GM_ADDR StateRow(GM_ADDR base, int segment, int heads, int head)
{
    return base ? base + (uint64_t(segment) * heads + head) * STATE_BYTES : nullptr;
}

// Only a true origin enters this function. The summary has finished,
 // so its private temporary left.a is available until the entry is copied.
__aicore__ inline GM_ADDR StateEntry(__gm__ ScanGroup& g, GM_ADDR src, bool vk)
{
    if (!vk) return src;
    if ASCEND_IS_AIV {
        TPipe pipe;
        const int lane = GetSubBlockIdx();
        LocalTensor<float> tile(TPosition::VECCALC,0,HALF_H);
        LocalTensor<float> dest(TPosition::VECCALC,32768,HALF_H);
        DataCopy(tile,Gm<float>(src)[lane*K/2],DataCopyParams{K,K/16,K/16,0});
        Fence<HardEvent::MTE2_V>(pipe);
        TransposeState<true>(pipe,tile,dest);
        DataCopy(Gm<float>(Bytes(g.left.a))[lane*HALF_H],dest,HALF_H);
        Fence<HardEvent::MTE3_MTE2>(pipe);
        Fence<HardEvent::MTE3_V>(pipe);
    }
    return Bytes(g.left.a);
}

// Collapse the first leaf to a state before the first B-only transmission.
// A continuation never observes an external seed, including a local turn.
__aicore__ inline void CloseOrigin(__gm__ ScanGroup& g, GM_ADDR entry)
{
    if ASCEND_IS_AIV {
        const auto off = GetSubBlockIdx() * (STATE_BYTES/2);
        CopyHalf(Bytes(g.left.b) + off, entry + off);
    }
    Combine<true, true>(g, g.right, g.left);
}
#endif

// Side zero is increasing logical rank; side one is decreasing logical rank.
// Each worker and vector lane owns an independent inbox and credit per side.
// The folded middle segment receives on side zero and transmits on side one.
__aicore__ inline void ZigzagWire(__gm__ ScanGroup& g, GM_ADDR channels, GM_ADDR zero,
                                  Segment s, int ticket, bool receive)
{
    if ASCEND_IS_AIV {
        const int lane = GetSubBlockIdx();
        const int side = receive ? s.part == 1 : s.part != 0;
        auto state = Bytes(g.left.b) + lane * (STATE_BYTES / 2);
        if (receive && s.from < 0) {
            CopyHalf(state, zero + lane * (STATE_BYTES / 2));
        } else if (receive || s.to >= 0) {
            auto slot = channels + (2 * side + lane) * LANE_BYTES;
            Exchange(slot, state, state, receive ? s.from : -1, receive ? -1 : s.to,
                     side ? -ticket : ticket, g.error[lane], SessionFailure(g));
        }
    }
}

#ifdef FLA_CP_EXTENDED
template<uint32_t Gate, bool Extended>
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
#endif
    auto channels = wire + worker * (1 + levels) * Contract::DirectionLanes * LANE_BYTES;
    for (int h = worker; h < view.heads; h += groups) {
        const int ticket = (epoch - 1) * 128 + h + 1;
        for (int i = 0; i < view.segments; ++i) {
            const auto& d = view.parts[i];
            Segment s{d.start, d.stop, d.from, d.to, d.part};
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
                               pos+span == s.stop ? StateRow(final,i,view.heads,h) : nullptr, view.mode & Contract::StateVK);
#else
                Finish(g, output + RowBytes(pos, view.heads, h), view.heads * K, span,
                       (span + BT - 1) / BT, carry);
#endif
            }
            if (s.to >= 0) ZigzagWire(g, channels, Bytes(seed.b), s, ticket, false);
        }
    }
}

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

#ifdef FLA_CP_EXTENDED
template<uint32_t Gate, bool Roots, bool Extended>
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
#endif
    auto channels = wire + worker * (1 + levels) * Contract::DirectionLanes * LANE_BYTES;
    const auto* links = reinterpret_cast<__gm__ Links*>(meta + sizeof(View));
    for (int h = worker; h < view.heads; h += groups) {
        const int ticket = (epoch - 1) * 128 + h + 1;
        if constexpr (Roots) {
            namespace M = MultiRootLayout;
            const auto* spec = StripePlan(view);
#ifdef FLA_CP_EXTENDED
            const int directions = *spec < 0 ? 1 : 2;
            const bool crossing = *spec > 0;
            const int width = view.tokens / directions;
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
                const int begin = side * width;
                const int tiles = (width + BT - 1) / BT;
                auto origin = Bytes(seed.b);
                PrepareBatch<Gate>(bank, inputs, h, begin, width);
                if (!last) {
                    AdvanceSummary(bank, seed, 0, tiles, width);
                    if (turn) Combine<true, true>(bank, bank.right, g.left);
#ifdef FLA_CP_EXTENDED
                    else if (initial && root) {
                        origin = StateEntry(bank,StateRow(initial,side,view.heads,h),view.mode & Contract::StateVK);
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
                               crossing && !side && last,StateRow(final,side,view.heads,h),view.mode & Contract::StateVK);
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
                            MatrixPrefix<true>(g, Bytes(seed.b), links[i], s, side ? -ticket : ticket, mail);
                        }
                        if (!turn || publish) {
                            ZigzagShift(g, channels, origin, turn ? -1 : s.from, s.to, side, ticket, turn);
                        }
                    }
#ifdef FLA_CP_EXTENDED
                    FinishExtended(g,output+RowBytes(pos,view.heads,h),view.heads*K,span,tiles,
                                   pos+span < s.stop || s.to == -2,
                                   pos+span == s.stop ? StateRow(final,i,view.heads,h) : nullptr,view.mode & Contract::StateVK);
#else
                    Finish(g, output + RowBytes(pos, view.heads, h), view.heads * K, span,
                           tiles, pos + span < s.stop);
#endif
                }
            }
        }
    }
}
} // namespace FlashKdaCp
