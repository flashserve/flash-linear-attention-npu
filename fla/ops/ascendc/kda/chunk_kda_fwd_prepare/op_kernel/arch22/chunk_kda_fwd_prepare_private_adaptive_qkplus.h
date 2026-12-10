// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "kernel_operator.h"

namespace KdaPrepare::Arch22::Small::AdaptiveQKPlusBatch {
using namespace AscendC;
// Component-shared helper. Caller: exact private BF128, an accepted group,
// count in1/2/4/8/16 and local+count<=16; all sources disjoint except q==qdst.
// Anchor's last Vector/Scalar consumer has retired. DMA owns >=8KiB.
__aicore__ inline void Compute(LocalTensor<float> q,LocalTensor<float> v,
    LocalTensor<float> g,LocalTensor<float> kh,LocalTensor<float> anchor,
    LocalTensor<float> dma,uint32_t count,bool exp2) {
    if(!count)return;
    // All block strides1 preserve64 distinct features. Only anchor's
    // repeat stride is0; dst/G advance128 floats (16 blocks) per row.
    BinaryRepeatParams rows{1,1,1,16,16,0};
    Sub(dma,g,anchor,uint64_t(64),static_cast<uint8_t>(count),rows);
    Sub(dma[64],g[64],anchor[64],uint64_t(64),static_cast<uint8_t>(count),rows);
    PipeBarrier<PIPE_V>();
    const uint32_t real=count*128;
    if(exp2){Muls(dma,dma,0.6931471805599453F,real);PipeBarrier<PIPE_V>();}
    Exp(dma,dma,real);PipeBarrier<PIPE_V>();
    Mul(q,q,dma,real);PipeBarrier<PIPE_V>();
    Mul(v,kh,dma,real);PipeBarrier<PIPE_V>();
    // Both DMA factor reads retire before the existing Kminus overwrite.
}
} // namespace KdaPrepare::Arch22::Small::AdaptiveQKPlusBatch
