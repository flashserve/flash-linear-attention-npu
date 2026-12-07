#pragma once

#include "kernel_operator.h"

namespace KdaRecoverssm
{
__aicore__ inline void ExpandBf16(AscendC::LocalTensor<float> destination, uint32_t count,
                                  AscendC::LocalTensor<bfloat16_t> low)
{
    using namespace AscendC;
    auto packed = destination.ReinterpretCast<bfloat16_t>();
    // Expand high addresses first. Each Cast reads and writes disjoint ranges.
    while (count > 64) {
        const uint32_t first = ((count + 63) / 64) * 32;
        Cast(destination[first], packed[first], RoundMode::CAST_NONE, count - first);
        PipeBarrier<PIPE_V>();
        count = first;
    }
    DataCopy(low, packed, count);
    PipeBarrier<PIPE_V>();
    Cast(destination, low, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
}
} // namespace KdaRecoverssm
