// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "kernel_operator.h"
#include "shmem.h"

namespace FlashKdaCp {
constexpr uint32_t STATE_BYTES = 128 * 128 * sizeof(float);
constexpr uint32_t LINE_BYTES = 64;
constexpr uint64_t WAIT_CYCLES = 8000000000ULL;

// For the formal session this points to a dedicated, initially-zero
// symmetric cache line. It is never reset during the session. Regular
// tickets (including negative local tickets) keep their exact semantics.
__aicore__ inline bool WaitTicket(__gm__ int32_t* word, int32_t ticket, __gm__ int32_t* poison)
{
#if defined(FLA_CP_SESSION) && defined(FLA_CP_GROUP_POLL)
    // Each MIX group polls several local and remote tickets. All of
    // them share one sticky error line. Bound aggregate probe traffic to
    // one check per group rotation after checking the first miss.
    unsigned remaining = 0;
#endif
    const auto start = AscendC::GetSystemCycle();
    while (!aclshmem_int32_test(word, ACLSHMEM_CMP_EQ, ticket)) {
#ifdef FLA_CP_SESSION
#ifdef FLA_CP_GROUP_POLL
        if (!remaining) {
            if (poison && !aclshmem_int32_test(poison, ACLSHMEM_CMP_EQ, 0)) return false;
            remaining = FLA_CP_BASE_BANKS + FLA_CP_HELPER_BANKS;
        }
        --remaining;
#else
        if (poison && !aclshmem_int32_test(poison, ACLSHMEM_CMP_EQ, 0)) return false;
#endif
#endif
        if (AscendC::GetSystemCycle() - start <= WAIT_CYCLES) continue;
#ifdef FLA_CP_SESSION
        // Only the timeout path fans out. Concurrent timeouts publish the
        // same value. No receiver or missing launch owes a reply.
        if (poison) {
            const int me = aclshmem_my_pe();
            aclshmemx_signal_op(poison, 1, ACLSHMEM_SIGNAL_SET, me);
            for (int pe = 0; pe < aclshmem_n_pes(); ++pe) {
                if (pe != me) aclshmemx_signal_op(poison, 1, ACLSHMEM_SIGNAL_SET, pe);
            }
            aclshmem_quiet();
        }
#endif
        return false;
    }
    return true;
}

// One writer per slot. The two signals live on different cache lines.
// allocate zeroed symmetric memory once, before the first kernel.
struct StateChannel {
    GM_ADDR data;
    __gm__ int32_t* ready;
    __gm__ int32_t* ack;

    __aicore__ inline StateChannel(GM_ADDR slot, uint32_t bytes)
        : data(slot), ready(reinterpret_cast<__gm__ int32_t*>(slot + bytes)),
          ack(reinterpret_cast<__gm__ int32_t*>(slot + bytes + LINE_BYTES)) {}

    __aicore__ inline bool Wait(__gm__ int32_t* word, int32_t ticket, __gm__ int32_t* poison = nullptr) const
    {
        return WaitTicket(word, ticket, poison);
    }

    // MTE put_signal completes the payload before publishing ready.
    __aicore__ inline void Send(GM_ADDR src, uint32_t bytes, int peer, int32_t ticket) const
    {
        aclshmem_putmem_signal(data, src, bytes, ready, ticket, ACLSHMEM_SIGNAL_SET, peer);
    }

    __aicore__ inline void Release(int peer, int32_t ticket) const
    {
        aclshmemx_signal_op(ack, ticket, ACLSHMEM_SIGNAL_SET, peer);
        aclshmem_quiet();
    }
};
} // namespace FlashKdaCp
