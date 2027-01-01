// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by c3.h. Keep declaration order.
#ifdef FLA_CP_COLUMNS
// Each Prepare worker owns one head. Both consumers need both
// producer lanes before reading the suffix of either head.
struct ColumnJoin {
    bool Cyclic;
    int headStep;
    __gm__ PrepHelper* helper;
    int slot;
    int ticket;
    int tile;

    __aicore__ inline void Wait(__gm__ ScanGroup& group) const
    {
        if ASCEND_IS_AIV {
            for (int side = 0; side < 2; ++side) {
                int ack = ticket + side * (ticket > 0 ? headStep : -headStep);
                for (int lane = 0; lane < 2; ++lane) {
                    // Interleaving a pair assigns adjacent helpers at the same slot.
                    LocalWait(helper[Cyclic ? side : 0].done[slot + (Cyclic ? 0 : side)][lane], ack, group);
                }
            }
            CrossCoreSetFlag<2, PIPE_MTE3>(6);
        }
        if ASCEND_IS_AIC {
            CrossCoreWaitFlag<2, PIPE_MTE2>(6);
        }
    }
};

template<uint32_t Gate, bool assisted, bool Ragged = false>
__global__ __mix__(1, 2) void KdaCpColumns(uint64_t ffts, GM_ADDR arena, GM_ADDR q, GM_ADDR k,
                                          GM_ADDR v, GM_ADDR gate, GM_ADDR beta, GM_ADDR aLog,
                                          GM_ADDR output, GM_ADDR meta, int epoch, int Primary, int Helpers, int splitMode)
{
    util_set_ffts_config(ffts);
    const auto& view = *reinterpret_cast<__gm__ View*>(meta);
    auto groups = reinterpret_cast<__gm__ ScanGroup*>(arena);
    auto seed = reinterpret_cast<__gm__ Summary*>(groups + ArenaGroups);
    auto eye = Bytes(seed + 1) + FLA_CP_HELPER_BANKS * sizeof(PrepHelper)
#ifndef FLA_CP_DYNAMIC
               + FLA_CP_BASE_BANKS * sizeof(TreeScratch)
#endif
               ;
    const Inputs src{q, k, v, gate, beta, aLog, output, view.tokens, view.heads, view.qkGroup,
                     view.mode, view.scale, view.bound};
    constexpr int width = K / 2, window = DIRECT_TOKENS / BT;
    static_assert(2 * (K / 2) * width * sizeof(float) == STATE_BYTES / 2);
    static_assert(window == 160 && (FANOUT == 4 || FANOUT == 2));
    static_assert(FLA_CP_BASE_BANKS == 16 && LOCAL_X && OVERLAP_SCAN);
    int worker = GetBlockIdx();
    if ASCEND_IS_AIV {
        worker /= GetSubBlockNum();
    }
    const auto Policy = static_cast<PrepPolicy>(splitMode);
    const int aux = assisted ? Helpers : 1;
    const bool cyclic = assisted && Primary != 2 * aux;
    const int stride = cyclic ? aux : 1;
    const int fan = assisted ? (Primary + aux - 1) / aux : 1;
    const bool assist = assisted && worker >= Primary;
    // For an odd fan, distribute consecutive owners across helpers so
    // both halves of a team share the same slot but use adjacent helpers.
    const int first = assist ? (worker - Primary) * (cyclic ? 1 : fan) : worker;
    const int index = cyclic ? first % aux : (assisted ? first / fan : 0);
    auto* pool = reinterpret_cast<__gm__ PrepHelper*>(seed + 1);
    auto& helper = pool[index];
    auto& owner = groups[first];
    const int heads = view.heads;
    int seq = 0;
    for (int wave = 0; wave < heads; wave += Primary) {
        // A final partial wave pairs only the remaining heads. Both
        // V halves of an inactive team exit together.
        const int active = heads - wave < Primary ? heads - wave : Primary;
        // For a complete pair of primary owners, the first two slots
        // can still have readers on the last full wave. Do not reassign
        // them. When each remaining Head fits on a helper, use a third
        // slot. It is only used with an even helper count, once per team.
        constexpr int finalSlot = HelperSlots > 2 ? 2 : 0;
        const bool solo = assisted && !cyclic && finalSlot && !(aux % 2) && active <= aux;
        const int startOwner = assist && solo ? index : first;
        if (startOwner >= active) return;
        const int stepHeads = active / 2;
        int sign = 1;
        for (int i = 0; i < view.segments; ++i) {
            auto& vpart = view.parts[i];
            Segment part{vpart.start, vpart.stop, vpart.from, vpart.to, vpart.part};
            for (int pos = part.start, live = 0; pos < part.stop; pos += live, ++seq) {
                live = part.stop - pos < window * BT ? part.stop - pos : window * BT;
                const int producers = ((active + aux - 1) / aux) * aux;
                const int tail = cyclic || solo ? PlanPrepare(live, heads, producers, aux, PrepUse::Columns, false, Policy).tail :
                                 assisted ? LocalTail(live, true, heads, Primary, aux, Policy, PrepUse::Columns) : 0;
                const int front = live - tail;
                if (assist) {
                    if (!tail) continue;
                    for (int j = 0; j < (solo ? 1 : fan) && startOwner + j * stride < active; ++j) {
                        const int ownerId = startOwner + j * stride;
                        const int slot = solo ? finalSlot : j;
                        const int team = ownerId / 2;
                        const int side = ownerId % 2;
                        const int head = wave + team + stepHeads * side;
                        const int ticket = sign * ((epoch - 1) * 128 + head + 1);
                        auto& bank = groups[team * 2 + side];
                        if ASCEND_IS_AIV {
                            LocalWait(helper.ready[slot][GetSubBlockIdx()], ticket, bank);
                            CrossCoreSetFlag<2, PIPE_MTE3>(0);
                        }
                        if ASCEND_IS_AIC {
                            CrossCoreWaitFlag<2, PIPE_MTE2>(0);
                        }
                        auto qg = Bytes(bank.cache.u);
                        PrepareOwner<Gate, Ragged>(bank, src, head, pos + front, tail,
                                           front/BT, Bytes(helper.prepare),
                                           qg + front * K * 2);
                        if ASCEND_IS_AIV {
                            LocalSignal(helper.done[slot][GetSubBlockIdx()], ticket);
                        }
                    }
                } else {
                    const int team = first / 2, side = first % 2;
                    const int tag = (epoch - 1) * 128 + wave + team + 1;
                    const int head = wave + team + stepHeads * side;
                    const int stamp = seq%2 ? -epoch : epoch;
                    auto& bank = groups[2*team];
                    auto& query = groups[2*team+1];
                    PairEntry entry;
                    auto words = reinterpret_cast<__gm__ int32_t*>(bank.localSignals);
                    constexpr int step = LINE_BYTES/sizeof(int32_t);
                    int line = 2*side;
                    if ASCEND_IS_AIV { line += GetSubBlockIdx(); }
                    if ASCEND_IS_AIV {
                        if (seq) {
                            for (int l = Contract::ColumnLanes; l < Contract::SliceBase; ++l) LocalWait(words+l*step,-stamp,owner);
                        }
                        if (tail) {
                            auto& sender = solo ? pool[first] : helper;
                            const int slot = solo ? finalSlot : (cyclic ? first / aux : first % fan);
                            LocalSignal(sender.ready[slot][GetSubBlockIdx()], sign * (tag + stepHeads * side));
                        }
                        CrossCoreSetFlag<2, PIPE_MTE3>(0);
                    }
                    if ASCEND_IS_AIC {
                        CrossCoreWaitFlag<2, PIPE_MTE2>(0);
                    }
                    auto qg = Bytes(owner.cache.u);
                    PrepareOwner<Gate, Ragged>(owner, src, head, pos, front, 0,
                                       Bytes(owner.cache.prepare), qg);
                    if ASCEND_IS_AIV {
                        LocalSignal(words+line*step,stamp);
                        if (pos == part.start) {
#if defined(FLA_CP_SESSION) && defined(FLA_CP_FAMILY)
                            entry = AcquireEntry(owner, Bytes(seed->b), part, tag);
#else
                            CutTransfer(owner, Bytes(seed->b), part, tag, true, true);
#endif
                        }
                        for (int l = 0; l < 4; ++l) {
                            // The publishing lane has already finished its own Prepare.
                            if (!Ragged || l != line) LocalWait(words+l*step,stamp,owner);
                        }
                        CrossCoreSetFlag<2, PIPE_MTE3>(6);
                    }
                    if ASCEND_IS_AIC {
                        CrossCoreWaitFlag<2, PIPE_MTE2>(6);
                    }
                    auto dst = output + RowBytes(pos, heads, wave + team);
                    const bool last = pos + live == part.stop;
                    ColumnJoin join{cyclic || solo, stepHeads,
                                    solo ? pool + 2 * team : (cyclic ? pool + (2 * team) % aux : &helper),
                                    solo ? finalSlot : (cyclic ? first / aux : (team * 2) % fan),
                                    sign * tag, front / BT};
                    const int tiles = Ragged ? (live + BT - 1) / BT : live / BT;
                    FinishPair<width, Ragged>(bank, owner, dst, heads, tiles, !last || part.to >= 0,
                                      0, tail ? &join : nullptr, eye, side * width, &query, stepHeads,
                                      live - (tiles - 1) * BT, entry);
                    if ASCEND_IS_AIC {
                        CrossCoreSetFlag<2, PIPE_FIX>(7);
                    }
                    if ASCEND_IS_AIV {
                        CrossCoreWaitFlag<2, PIPE_MTE3>(7);
                        LocalSignal(words+(line+Contract::ColumnLanes)*step,stamp);
                        if (last) {
                            CutTransfer(owner, Bytes(seed->b), part, tag, false, true);
                        }
                    }
                }
                if (tail) sign = -sign;
            }
        }
    }
}
#endif
