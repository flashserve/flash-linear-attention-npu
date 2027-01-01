// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by c3.h. Keep declaration order.
template<bool Folded = false>
__aicore__ inline void MatrixPrefix(__gm__ ScanGroup& group, GM_ADDR zero, const __gm__ Links& links,
                                   Segment seg, int ticket, GM_ADDR mail = nullptr)
{
    for (int d = 0; d < LEVELS; ++d) {
        const int left = links.left[d], right = links.right[d];
        if (left < 0 && right < 0) {
            continue;
        }
        // Before round d, a prefix covering the chain origin has no
        // remaining consumer of A. Sender offset < 2^d is equivalent to
        // receiver offset < 2^(d+1). Lane zero owns that entire B message.
        const bool sendState = PipelineScan && left < 0;
        const bool readState = PipelineScan && (d + 1 == LEVELS || links.left[d + 1] < 0);
        auto slot = Folded ? mail + d * 4 * LANE_BYTES : Bytes(Channels(group).slots[d]);
        auto& incoming = *reinterpret_cast<__gm__ Summary*>(slot);
        const int lane = GetSubBlockIdx();
        StateChannel channel(slot, sizeof(Summary) + lane * 2 * LINE_BYTES);
        // Join both final stores before lane zero reads the other half of B.
        if (right >= 0) {
            if ASCEND_IS_AIV {
                CrossCoreSetFlag<2, PIPE_MTE3>(6);
                CrossCoreWaitFlag<2, PIPE_MTE2>(7);
                if (!sendState || lane == 0) {
                    const int off = lane * STATE_BYTES;
                    aclshmem_putmem_signal(slot + off, Bytes(&group.right) + off, STATE_BYTES,
                                           channel.ready, ticket, ACLSHMEM_SIGNAL_SET, right);
                }
            }
            if ASCEND_IS_AIC {
                CrossCoreWaitFlag<2, PIPE_MTE2>(6);
                CrossCoreSetFlag<2, PIPE_MTE2>(7);
            }
        }
        if ASCEND_IS_AIV {
            if (left >= 0 && (!readState || lane == 0) &&
                !channel.Wait(channel.ready, ticket, SessionFailure(group))) {
                aclshmemx_signal_op(group.error[lane], 3, ACLSHMEM_SIGNAL_SET, aclshmem_my_pe());
            }
        }
        if (left >= 0) {
            // Combine joins both AIVs before the first GM read and waits
            // for the last Fixpipe before either lane acknowledges the slot.
            if (readState) {
                Combine<true, true>(group, group.right, incoming);
            } else {
                Combine<false>(group, group.right, incoming);
            }
            if ASCEND_IS_AIV {
                if (!readState || lane == 0) channel.Release(left, ticket);
            }
        }
        if constexpr (Folded) {
            // Each directional level has exactly one source. Drain after
            // the receiver's last matrix read, before issuing another head.
            if ASCEND_IS_AIV {
                if (right >= 0 && (!sendState || lane == 0) &&
                    !channel.Wait(channel.ack, ticket, SessionFailure(group))) {
                    aclshmemx_signal_op(group.error[lane], 4, ACLSHMEM_SIGNAL_SET, aclshmem_my_pe());
                }
            }
        }
    }
    if constexpr (Folded) return; // separate directed shift below the fold
    Shift(group, zero, seg.from, seg.to, ticket, PipelineScan);
    if constexpr (!PipelineScan) RetirePrefix(group, links, seg, ticket);
}

__aicore__ inline void Prefix(__gm__ ScanGroup& group, GM_ADDR zero, const __gm__ Links& links, Segment seg, int ticket)
{
    if constexpr (PREFETCH_SCAN) {
        MatrixPrefix(group, zero, links, seg, ticket);
        return;
    }
    for (int d = 0; d < LEVELS; ++d) {
        MergeLevel(group, group.left, d, links.left[d], links.right[d], ticket);
    }
    Shift(group, zero, seg.from, seg.to, ticket);
}

__aicore__ inline void TreePrefix(__gm__ ScanGroup& group, GM_ADDR zero, __gm__ TreeScratch& tree,
                                  const __gm__ TreeLinks& links, int ticket)
{
    for (int d = 0; d < LOCAL_LEVELS; ++d) {
        MergeLevel(group, tree.saved[d], d, links.peers.left[d], links.peers.right[d], ticket);
    }
    if (links.root) {
        for (int d = LOCAL_LEVELS; d < LEVELS; ++d) {
            MergeLevel(group, group.left, d, links.peers.left[d], links.peers.right[d], ticket);
        }
        Shift(group, zero, links.previous, links.next, ticket);
    }
    // Reverse each local edge. The left child inherits the parent entry.
    // The right child takes F_left(entry), with no further A multiplication.
    for (int d = LOCAL_LEVELS - 1; d >= 0; --d) {
        const int child = links.peers.left[d];
        const int parent = links.peers.right[d];
        if (parent < 0 && child < 0) {
            continue;
        }
        if ASCEND_IS_AIV {
            const int lane = GetSubBlockIdx();
            auto entry = Bytes(group.left.b) + lane * STATE_BYTES / 2;
            Exchange(tree.down[d][lane], entry, entry, parent, child, ticket, group.error[lane], SessionFailure(group));
        }
        if (child >= 0) {
            Combine<true>(group, tree.saved[d], group.left);
        }
    }
}
