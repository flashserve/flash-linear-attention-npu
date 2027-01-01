// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by flash_kda_cp.h. Keep declaration order.
__aicore__ inline void CopyState(GM_ADDR dst, GM_ADDR src, int bytes)
{
    aclshmem_putmem_nbi(dst, src, bytes, aclshmem_my_pe());
    aclshmem_quiet();
}

__aicore__ inline void CopyHalf(GM_ADDR dst, GM_ADDR src)
{
    CopyState(dst, src, STATE_BYTES / 2);
}

__aicore__ inline void Transfer(GM_ADDR arena, GM_ADDR state, Segment seg, int ticket, bool receive)
{
    const int peer = receive ? seg.from : seg.to;
    if (peer < 0) {
        return;
    }
    const int lane = GetSubBlockIdx();
    auto* half = state + lane * (STATE_BYTES / 2);
    if (peer == aclshmem_my_pe()) {
        // Two adjacent Zigzag parts reuse this group's resident state.
        return;
    }
    StateChannel channel(arena + (2 * seg.part + lane) * LANE_BYTES, STATE_BYTES / 2);
    auto* error = reinterpret_cast<__gm__ int32_t*>(arena + ARENA + lane * LINE_BYTES);
    if (receive) {
        if (!channel.Wait(channel.ready, ticket)) {
            aclshmemx_signal_op(error, 1, ACLSHMEM_SIGNAL_SET, aclshmem_my_pe());
            return;
        }
        CopyHalf(half, channel.data);
        channel.Release(peer, ticket);
    } else {
        channel.Send(half, STATE_BYTES / 2, peer, ticket);
        if (!channel.Wait(channel.ack, ticket)) {
            aclshmemx_signal_op(error, 2, ACLSHMEM_SIGNAL_SET, aclshmem_my_pe());
        }
    }
}
