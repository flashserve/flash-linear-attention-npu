// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "kernel_operator.h"
#include "flashgdn_fwd_tiling_data.h"

namespace FlashGdn::Features {
// 只用于阶段内部立即配对的事件；不占用 Stream32 跨迭代的在途事件。
template <AscendC::HardEvent Event>
__aicore__ inline void Fence()
{
    AscendC::SetFlag<Event>(EVENT_ID0);
    AscendC::WaitFlag<Event>(EVENT_ID0);
}

// 已关闭的输出不允许解引用。Q/K 归一化在未导出时使用私有区。
struct Buffers {
    using Address = __gm__ uint8_t *;
    Address q, k, g, beta, cu, indices, aLog, dtBias;
    Address gCumsum, a, betaEff, h, qHat, kHat, qRstd, kRstd;
    Address gEff;
};

// Whole batches, one dense subsequence, or a run of complete packed BT32 tiles.
// Only the first/last sequence can have a continuation. Original head pitches
// stay unchanged, even when the private token-major buffers cover fewer rows.
struct Window {
    uint64_t first, sequences, batches, start, rows, skip;
    bool spill, odd;

    __aicore__ inline uint64_t Select(const __gm__ FlashGdnFwdTilingData &t, const Buffers &x, uint64_t pos)
    {
        first = start = skip = 0;
        spill = odd = false;
        batches = t.batch;
        sequences = t.sequenceCount;
        rows = t.tokens;
        const uint64_t capacity = t.windowChunks;
        if (capacity == t.batch * t.chunks) return capacity;
        if (!t.isVarlen) {
            first = pos / t.chunks;
            if (capacity >= t.chunks) {
                batches = capacity / t.chunks;
                if (batches > t.batch - first) batches = t.batch - first;
                sequences = batches;
                return batches * t.chunks;
            }
            batches = sequences = 1;
            skip = pos % t.chunks;
            start = skip * kChunkSize;
            spill = skip + capacity < t.chunks;
            rows = spill ? capacity * kChunkSize : t.tokens - start;
            return spill ? capacity : t.chunks - skip;
        }
        AscendC::GlobalTensor<int64_t> cu, indices;
        odd = (pos / capacity) & 1U;
        cu.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(x.cu));
        indices.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(x.indices));
        const uint64_t end = pos + capacity < t.chunks ? pos + capacity : t.chunks;
        first = indices.GetValue(2 * pos);
        skip = indices.GetValue(2 * pos + 1);
        start = cu.GetValue(first) + skip * kChunkSize;
        const uint64_t last = indices.GetValue(2 * (end - 1));
        sequences = last - first + 1;
        spill = end < t.chunks && static_cast<uint64_t>(indices.GetValue(2 * end)) == last;
        const uint64_t stop = spill ? cu.GetValue(last) + indices.GetValue(2 * end + 1) * kChunkSize :
                                      cu.GetValue(last + 1);
        rows = stop - start;
        return end - pos;
    }

    __aicore__ inline GM_ADDR Slice(GM_ADDR ptr, const __gm__ FlashGdnFwdTilingData &t,
                                   uint64_t heads, uint32_t bit, uint32_t bytes) const
    {
        const uint64_t batch = t.isVarlen ? 0 : first;
        return ptr + (batch * t.tokens * heads + start * ((t.tokenMajorMask & bit) ? heads : 1)) * bytes;
    }
};
} // namespace FlashGdn::Features
