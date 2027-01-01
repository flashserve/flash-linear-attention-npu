// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by zigzag.h. Keep declaration order.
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
