// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by c3.h. Keep declaration order.
// Each helper prepares one suffix for each of FANOUT workers in head order.
// Ready and done have a single writer per AIV and per cache generation.
constexpr int FANOUT = FLA_CP_HELPER_BANKS == 8 ? 2 : 4;
struct PrepHelper {
#ifdef FLA_CP_DYNAMIC
    GM_ADDR prepare;
    uint8_t alignment[LINE_BYTES - sizeof(GM_ADDR)];
#else
    uint8_t prepare[KdaPrepare::Arch22::GroupBytes];
#endif
    int32_t ready[HelperSlots][2][LINE_BYTES / sizeof(int32_t)];
    int32_t done[HelperSlots][2][LINE_BYTES / sizeof(int32_t)];
    int32_t early[HelperSlots][2][LINE_BYTES / sizeof(int32_t)];
    int32_t prepared[HelperSlots][2][LINE_BYTES / sizeof(int32_t)];
#ifdef FLA_CP_DYNAMIC
    uint8_t padding[4096 - (8 * HelperSlots + 1) * LINE_BYTES];
#else
    uint8_t padding[4096 - 8 * HelperSlots * LINE_BYTES];
#endif
};
static_assert(sizeof(PrepHelper) % 4096 == 0);

__aicore__ inline void LocalSignal(__gm__ int32_t* word, int ticket)
{
    aclshmemx_signal_op(word, ticket, ACLSHMEM_SIGNAL_SET, aclshmem_my_pe());
    aclshmem_quiet();
}

__aicore__ inline void LocalWait(__gm__ int32_t* word, int ticket, __gm__ ScanGroup& group)
{
    // Even on failure execute the matching MIX flag sequence. Returning
    // from just one AIV could strand the Cube or the other lane.
    if (!WaitTicket(word, ticket, SessionFailure(group))) {
        LocalSignal(group.error[GetSubBlockIdx()], 4);
    }
}

struct PrepareJoin {
    __gm__ PrepHelper* helper;
    int slot;
    int ticket;
    int tile;

    __aicore__ inline void Release() const
    {
        if ASCEND_IS_AIC {
            CrossCoreSetFlag<2, PIPE_FIX>(7);
        }
        if ASCEND_IS_AIV {
            CrossCoreWaitFlag<2, PIPE_MTE3>(7);
            LocalSignal(helper->early[slot][GetSubBlockIdx()], ticket);
        }
    }

    __aicore__ inline void Wait(__gm__ ScanGroup& group) const
    {
        if ASCEND_IS_AIV {
            LocalWait(helper->done[slot][GetSubBlockIdx()], ticket, group);
            CrossCoreSetFlag<2, PIPE_MTE3>((FLA_CP_CUT_PARTS || PREFETCH_SCAN) ? 6 : 0);
        }
        if ASCEND_IS_AIC {
            CrossCoreWaitFlag<2, PIPE_MTE2>((FLA_CP_CUT_PARTS || PREFETCH_SCAN) ? 6 : 0);
        }
    }
};
