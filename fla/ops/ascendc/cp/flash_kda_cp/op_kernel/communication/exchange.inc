// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by c3.h. Keep declaration order.
// Send before waiting, including the final exclusive shift. Copy the incoming
// half out of its symmetric slot before releasing the producer. No receiver
// waits for its own outgoing acknowledgement while still owing one upstream.
__aicore__ inline __gm__ int32_t* SessionFailure(__gm__ ScanGroup& group)
{
#ifdef FLA_CP_SESSION
    return group.cache.poison;
#else
    return nullptr;
#endif
}

__aicore__ inline void Exchange(GM_ADDR slot, GM_ADDR src, GM_ADDR dst, int left, int right,
                                int ticket, __gm__ int32_t* error, __gm__ int32_t* poison, int controlOffset = STATE_BYTES / 2, int bytes = STATE_BYTES / 2,
                                bool defer = false)
{
    StateChannel link(slot, controlOffset);
    if (right >= 0) {
        link.Send(src, bytes, right, ticket);
    }
    if (left >= 0) {
        if (link.Wait(link.ready, ticket, poison)) {
            CopyState(dst, link.data, bytes);
            link.Release(left, ticket);
        } else {
            aclshmemx_signal_op(error, 3, ACLSHMEM_SIGNAL_SET, aclshmem_my_pe());
        }
    }
    if (!defer && right >= 0 && !link.Wait(link.ack, ticket, poison)) {
        aclshmemx_signal_op(error, 4, ACLSHMEM_SIGNAL_SET, aclshmem_my_pe());
    }
}
