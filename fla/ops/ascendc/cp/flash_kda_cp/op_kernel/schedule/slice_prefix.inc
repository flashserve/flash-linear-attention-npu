// SPDX-License-Identifier: BSD-3-Clause
// Included inside FlashKdaCp by slice.h. Keep declaration order.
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
