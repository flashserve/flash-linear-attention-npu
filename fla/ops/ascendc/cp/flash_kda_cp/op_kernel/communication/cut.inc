// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by c3.h. Keep declaration order.
// Cut mode never performs a doubling exchange. Reuse its unused symmetric
// slots for the return half of Zigzag and for the local turn, respectively.
// The saved turn must outlive prefix replay and the next segment's summary.
__aicore__ inline void CutTransfer(__gm__ ScanGroup& group, GM_ADDR zero, Segment seg,
                                     int ticket, bool receive, bool completed = false, int bytes = STATE_BYTES / 2)
{
    const int lane = GetSubBlockIdx();
    const int peer = receive ? seg.from : seg.to;
    const int offset = lane * bytes;
    auto state = (completed ? Bytes(group.right.b) : Bytes(group.left.b)) + offset;
    if (peer < 0) {
        if (receive) {
            CopyState(state, zero + offset, bytes);
        }
    } else if (peer == aclshmem_my_pe()) {
#ifdef FLA_CP_FAMILY
        auto local = Channels(group).turn + offset;
#else
        auto local = Channels(group).slots[1][lane][0];
#endif
        CopyState(receive ? state : local, receive ? local : state, bytes);
    } else {
#ifdef FLA_CP_FAMILY
#ifdef FLA_CP_SESSION
        // A contiguous session has one direction. Direct and Columns use
        // the first half of the same payload and the same two control lines.
        auto channel = Bytes(Channels(group).cutChannel[lane]);
        constexpr int control = STATE_BYTES;
#else
        auto channel = Channels(group).cutChannel[seg.part ? 1 : 0][lane];
        constexpr int control = STATE_BYTES / 2;
#endif
#else
        auto channel = seg.part ? Channels(group).slots[0][lane][0] : Channels(group).shift[lane];
        constexpr int control = STATE_BYTES / 2;
#endif
        Exchange(channel, state, state, receive ? peer : -1, receive ? -1 : peer,
                 ticket, group.error[lane], SessionFailure(group), control, bytes);
    }
}

// Contiguous sessions have one predecessor and at most one successor
// per rank. Both half-heads share a single payload, ticket and credit.
// Each lane occupies two consecutive half channels, including controls.
__aicore__ inline void SendPair(__gm__ ScanGroup& group, GM_ADDR zero, Segment seg, int ticket, int step)
{
#if defined(FLA_CP_SESSION) && defined(FLA_CP_FAMILY)
    static_assert(STATE_BYTES + 2 * LINE_BYTES <= 2 * LANE_BYTES);
    const int lane = GetSubBlockIdx();
    if (seg.to < 0) return;
    auto state = lane ? Bytes(group.left.a) : Bytes(group.left.b);
    auto channel = Bytes(Channels(group).cutChannel[lane]);
    Exchange(channel, state, state, -1, seg.to, ticket, group.error[lane],
             SessionFailure(group), STATE_BYTES, STATE_BYTES);
#else
    CutTransfer(group, zero, seg, ticket, false, true);
    CutTransfer(group, zero, seg, ticket + step, false);
#endif
}

// A zero cut never replays the prefix. Its batches can therefore use
// the full physical cache, including the normally reserved prefix bank.
#ifdef FLA_CP_FAMILY
constexpr int DIRECT_TOKENS = TileCache<CACHE_TILES>::Capacity * BT;
#else
constexpr int DIRECT_TOKENS = CACHE_TILES * BT;
#endif
