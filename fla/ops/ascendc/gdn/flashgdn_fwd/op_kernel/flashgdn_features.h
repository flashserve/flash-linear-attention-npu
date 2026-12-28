// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "kernel_operator.h"
#include "flashgdn_fwd_tiling_data.h"

namespace FlashGdn::Features {
// 已关闭的输出不允许解引用。Q/K 归一化在未导出时使用私有区。
struct Buffers {
    using Address = __gm__ uint8_t *;
    Address q, k, g, beta, cu, indices, aLog, dtBias;
    Address gCumsum, a, betaEff, h, qHat, kHat, qRstd, kRstd;
    Address gEff;
};
} // namespace FlashGdn::Features
