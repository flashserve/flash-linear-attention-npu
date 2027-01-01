// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by zigzag.h. Keep declaration order.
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
