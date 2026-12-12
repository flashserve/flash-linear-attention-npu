#pragma once

#include <type_traits>
#include "kernel_operator.h"
#include "kda_recoverssm_commit_compact_fused_tiling.h"

namespace KdaRecoverssm
{
template <typename T>
__aicore__ inline AscendC::LocalTensor<T> InputView(AscendC::LocalTensor<float> slot, uint32_t count)
{
    using namespace AscendC;
    auto input = slot.ReinterpretCast<T>();
    if constexpr (std::is_same_v<T, bfloat16_t>) {
        constexpr uint32_t guardElements = CastGuardBytes / sizeof(T);
        return input[count + guardElements];
    } else {
        return input;
    }
}

// All callers load whole rows (64 or 128 elements). The guard after the FP32
// slot leaves one BF16 block beyond the output even on the last Cast.
__aicore__ inline void ExpandBf16(AscendC::LocalTensor<float> output, uint32_t count)
{
    using namespace AscendC;
    constexpr uint32_t block = CastGuardBytes / sizeof(bfloat16_t);
    auto input = InputView<bfloat16_t>(output, count);
    uint32_t done = 0;
    while (done < count) {
        const uint32_t remaining = count - done;
        // 4*(done+n) <= 2*(count+block+done). Keep the next source aligned.
        const uint32_t disjoint = ((remaining + block) / (2 * block)) * block;
        const uint32_t n = remaining < disjoint ? remaining : disjoint;
        Cast(output[done], input[done], RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        done += n;
    }
}
} // namespace KdaRecoverssm
