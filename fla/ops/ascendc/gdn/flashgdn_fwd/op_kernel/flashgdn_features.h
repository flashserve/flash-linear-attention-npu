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
} // namespace FlashGdn::Features
