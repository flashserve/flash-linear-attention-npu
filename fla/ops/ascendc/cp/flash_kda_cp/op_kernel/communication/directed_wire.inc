// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by zigzag.h. Keep declaration order.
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
