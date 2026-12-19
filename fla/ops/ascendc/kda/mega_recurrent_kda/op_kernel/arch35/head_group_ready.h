#pragma once

#include "catlass/catlass.hpp"

namespace kda {
// Flags 0..6 collect writers of each group on each core type. Flags 7 and 8 relay the two directions.
// A producer contributes once per group, including an early arrival for unrelated groups.
struct HeadGroupReady {
    static constexpr uint32_t kPairReady = 7;
    static constexpr uint32_t kGatedReady = 8;
    uint32_t heads, groupWidth, count;

    CATLASS_DEVICE explicit HeadGroupReady(uint32_t firstHeads) : heads(firstHeads)
    {
        groupWidth = 4 * (heads ? (heads + 31) / 32 : 1);
        count = (heads + groupWidth - 1) / groupWidth;
        if (count > kPairReady) {
            count = kPairReady;
        }
    }

    CATLASS_DEVICE uint32_t Group(uint32_t head) const
    {
        const uint32_t g = head / groupWidth;
        return g < count ? g : count - 1;
    }

    CATLASS_DEVICE uint32_t End(uint32_t g) const
    {
        return g + 1 == count ? heads : (g + 1) * groupWidth;
    }

    // Half-open columns in one projection, clipped to the heads this wave will consume.
    CATLASS_DEVICE uint32_t Columns(uint64_t first, uint64_t stop, uint32_t perHead) const
    {
        const uint64_t limit = uint64_t(heads) * perHead;
        if (stop > limit) {
            stop = limit;
        }
        if (first >= stop) {
            return 0;
        }
        const uint32_t lo = Group(first / perHead), hi = Group((stop - 1) / perHead);
        return ((2u << hi) - 1) & ~((1u << lo) - 1);
    }

    CATLASS_DEVICE void Publish(uint32_t &unsent, uint32_t pending, int32_t previousRelay = -1) const
    {
        uint32_t ready = unsent & ~pending;
        unsent &= pending;
        while (ready) {
            const uint32_t g = __builtin_ctz(ready);
            // Before reusing the flag, retire this core's first-wave credit exactly once.
            if (previousRelay >= 0 && g != static_cast<uint32_t>(previousRelay)) {
                AscendC::CrossCoreWaitFlag<0, PIPE_FIX>(g);
            }
            AscendC::CrossCoreSetFlag<0, PIPE_FIX>(g);
            ready &= ready - 1;
        }
    }

    CATLASS_DEVICE uint32_t LiveReaders(uint32_t pair, uint32_t batch) const
    {
        const uint32_t g = pair % count;
        const uint64_t tasks = uint64_t(batch) * (End(g) - g * groupWidth);
        const uint32_t firstWorker = 2 * (pair / count);
        return firstWorker >= tasks ? 0 : (firstWorker + 1 == tasks ? 1 : 2);
    }

    CATLASS_DEVICE uint32_t Relay(uint32_t core, uint32_t readers) const
    {
        if (!readers) {
            return count;  // This core still owns a collect credit, retired at reuse or exit.
        }
        const uint32_t g = core % count;
        AscendC::CrossCoreWaitFlag<0, PIPE_FIX>(g);
        if (readers == 1) {
            AscendC::CrossCoreSetFlag<4, PIPE_FIX>(kPairReady);
        } else {
            AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kPairReady);
        }
        return g;
    }

    CATLASS_DEVICE void ArriveOtherGatedGroups(uint32_t own) const
    {
        for (uint32_t g = 0; g < count; ++g) {
            if (g != own) {
                AscendC::CrossCoreSetFlag<0, PIPE_MTE3>(g);
            }
        }
    }

    CATLASS_DEVICE void RelayGatedGroups(uint32_t own, bool relay) const
    {
        AscendC::CrossCoreSetFlag<0, PIPE_MTE3>(own);
        for (uint32_t g = 0; g < count; ++g) {
            AscendC::CrossCoreWaitFlag<0, PIPE_MTE3>(g);
            // Every Vector has arrived for this group. One relay per Cube is sufficient.
            if (relay) {
                AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(kGatedReady);
            }
        }
    }

    // A group can begin in the middle of a K tile when the first wave has an odd head count.
    CATLASS_DEVICE void WaitGatedTile(uint32_t firstK, uint32_t loadK, uint32_t half) const
    {
        for (uint32_t k = firstK; k < firstK + loadK; k += 128) {
            const uint32_t head = k / 128;
            const uint32_t local = head < half ? head : head - half;
            if (local % groupWidth == 0 && local / groupWidth < count) {
                AscendC::CrossCoreWaitFlag<4, PIPE_MTE2>(kGatedReady);
            }
        }
    }

    CATLASS_DEVICE void Drain(uint32_t relayedGroup) const
    {
        // Each collect leaves one credit per Cube core. Consume the other groups after wave two.
        for (uint32_t g = 0; g < count; ++g) {
            if (g != relayedGroup) {
                AscendC::CrossCoreWaitFlag<0, PIPE_FIX>(g);
            }
        }
    }
};
}  // namespace kda
