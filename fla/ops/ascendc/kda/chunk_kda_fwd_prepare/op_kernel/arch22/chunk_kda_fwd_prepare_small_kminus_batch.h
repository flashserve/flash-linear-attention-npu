// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "kernel_operator.h"

namespace KdaPrepare::Arch22::Small::KminusBatch {
using namespace AscendC;
// Component-first helper, not yet called by the registered operator.
// dst owns the retired DMA first32KiB; anchor/G/Khat are disjoint live banks.
// 1<=end<=64, end<=paddedRows<=64, kp=64/128. All counts are FP32 elements.
__aicore__ inline void Compute(LocalTensor<float> dst,LocalTensor<float> anchor,
    LocalTensor<float> g,LocalTensor<float> kh,uint32_t end,
    uint32_t paddedRows,uint32_t kp,bool exp2) {
    if(end==0)return;
    BinaryRepeatParams broadcast{1,1,1,static_cast<uint8_t>(kp/8),0,
                                 static_cast<uint8_t>(kp/8)};
    Sub(dst,anchor,g,static_cast<uint64_t>(64),
        static_cast<uint8_t>(end),broadcast);
    if(kp==128)Sub(dst[64],anchor[64],g[64],static_cast<uint64_t>(64),
        static_cast<uint8_t>(end),broadcast);
    PipeBarrier<PIPE_V>();
    const uint32_t real=end*kp;
    if(exp2){Muls(dst,dst,0.6931471805599453F,real);PipeBarrier<PIPE_V>();}
    Exp(dst,dst,real);PipeBarrier<PIPE_V>();
    Mul(dst,kh,dst,real);PipeBarrier<PIPE_V>();
    // Never evaluate Exp/Mul for a fake padded G/Khat row (which may be NaN).
    if(paddedRows>end){Duplicate(dst[real],0.0F,(paddedRows-end)*kp);PipeBarrier<PIPE_V>();}
}
}
