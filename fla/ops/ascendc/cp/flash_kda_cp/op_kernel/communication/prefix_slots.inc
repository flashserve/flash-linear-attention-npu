// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by c3.h. Keep declaration order.
constexpr int LOCAL_LEVELS = 4;
struct TreeLinks {
    Links peers;
    int root;
    int previous;
    int next;
};

struct TreeScratch {
    Summary saved[LOCAL_LEVELS];
    uint8_t down[LOCAL_LEVELS][2][LANE_BYTES];
};


// A local parent is the rightmost leaf of the interval. Only that PE
// consumes the incoming left subtree. Keep it through the root scan.
__aicore__ inline void MergeLevel(__gm__ ScanGroup& group, __gm__ Summary& incoming,
                                   int d, int left, int right, int ticket)
{
    if (left < 0 && right < 0) {
        return;
    }
    if ASCEND_IS_AIV {
        const int lane = GetSubBlockIdx();
        int offset = lane * STATE_BYTES / 2;
        auto* error = group.error[lane];
        if constexpr (PREFETCH_SCAN) {
            // Keep the same payload and control regions when a session switches
            // from C2 to C3. A float in a payload must never alias a new ticket.
            auto slot = Bytes(Channels(group).slots[d]);
            const int control = sizeof(Summary) + lane * 2 * LINE_BYTES;
            Exchange(slot + offset, Bytes(group.right.b) + offset, Bytes(incoming.b) + offset,
                     left, right, ticket, error, SessionFailure(group), control - offset);
            Exchange(slot + STATE_BYTES + offset, Bytes(group.right.a) + offset, Bytes(incoming.a) + offset,
                     left, right, ticket, error, SessionFailure(group), control + 4 * LINE_BYTES - STATE_BYTES - offset);
        } else {
            Exchange(Channels(group).slots[d][lane][0], Bytes(group.right.b) + offset, Bytes(incoming.b) + offset,
                     left, right, ticket, error, SessionFailure(group));
            Exchange(Channels(group).slots[d][lane][1], Bytes(group.right.a) + offset, Bytes(incoming.a) + offset,
                     left, right, ticket, error, SessionFailure(group));
        }
    }
    if (left >= 0) {
        Combine<false>(group, group.right, incoming);
    }
}

__aicore__ inline void Shift(__gm__ ScanGroup& group, GM_ADDR zero, int previous, int next, int ticket,
                             bool defer = false)
{
    if ASCEND_IS_AIV {
        const int lane = GetSubBlockIdx();
        int offset = lane * STATE_BYTES / 2;
        Exchange(Channels(group).shift[lane], Bytes(group.right.b) + offset, Bytes(group.left.b) + offset,
                 previous, next, ticket, group.error[lane], SessionFailure(group),
                 STATE_BYTES / 2, STATE_BYTES / 2, defer);
        if (previous < 0) {
            CopyHalf(Bytes(group.left.b) + offset, zero + offset);
        }
    }
}

#ifdef FLA_CP_SCAN_VARIANT
constexpr bool PipelineScan = true;
#else
constexpr bool PipelineScan = false;
#endif

// Finish reads the private entry. Never recycle an outgoing slot
// until the destination has copied or consumed it, including on exit.
__aicore__ inline void RetirePrefix(__gm__ ScanGroup& group, const __gm__ Links& links,
                                    Segment seg, int ticket)
{
    // No other distance or shift uses this slot. Require every consumer
    // to finish before the next head can issue a put to the same distance.
    if ASCEND_IS_AIV {
        const int lane = GetSubBlockIdx();
        if (PipelineScan && seg.to >= 0) {
            StateChannel state(Channels(group).shift[lane], STATE_BYTES / 2);
            if (!state.Wait(state.ack, ticket, SessionFailure(group))) {
                aclshmemx_signal_op(group.error[lane], 4, ACLSHMEM_SIGNAL_SET, aclshmem_my_pe());
            }
        }
        for (int d = 0; d < LEVELS; ++d) {
            if (links.right[d] >= 0 && (!PipelineScan || links.left[d] >= 0 || lane == 0)) {
                StateChannel channel(Bytes(Channels(group).slots[d]), sizeof(Summary) + lane * 2 * LINE_BYTES);
                if (!channel.Wait(channel.ack, ticket, SessionFailure(group))) {
                    aclshmemx_signal_op(group.error[lane], 4, ACLSHMEM_SIGNAL_SET, aclshmem_my_pe());
                }
            }
        }
    }
}

// Each distance owns a contiguous [B,A] payload followed by per-lane
// control lines. Both halves become visible before the Cube reads them.
// C2 uses all four control pairs, C3 uses two. C1 in the shared build has independent channels.
static_assert(4 * LANE_BYTES == sizeof(Summary) + 8 * LINE_BYTES);
