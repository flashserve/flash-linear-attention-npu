// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "kernel_operator.h"

namespace KdaPrepare::Arch22::Small::AbsoluteQGBatch {
using namespace AscendC;

// Nonregistered helper. Caller qualification is exactly private BF128 norm.
// Only real rows: q/v/factor each reserve 16*128 FP32 values; G is disjoint.
// Existing prefix CopyBand and qHat source retirement precede this call.
// small_[0:128] old final-row Exp is dead scratch, intentionally not written.
__aicore__ inline void Compute(LocalTensor<float> v,LocalTensor<float> factor,
                              LocalTensor<float> q,LocalTensor<float> g,
                              uint32_t valid,uint32_t kp,bool exp2,float scale,
                              bool safeSplit=false) {
    if(!valid)return;
    const uint32_t count=valid*kp;
    Adds(factor,g,0.0F,count);PipeBarrier<PIPE_V>();
    if(exp2) {
        Muls(factor,factor,0.6931471805599453F,count);PipeBarrier<PIPE_V>();
    }
    if(!safeSplit) {
        Exp(factor,factor,count);PipeBarrier<PIPE_V>();
        Mul(v,q,factor,count);PipeBarrier<PIPE_V>();
    } else {
        Mins(factor,factor,320.0F,count);PipeBarrier<PIPE_V>();
        Maxs(factor,factor,-320.0F,count);PipeBarrier<PIPE_V>();
        Muls(factor,factor,0.25F,count);PipeBarrier<PIPE_V>();
        Exp(factor,factor,count);PipeBarrier<PIPE_V>();
        Mul(v,q,factor,count);PipeBarrier<PIPE_V>();
        Mul(v,v,factor,count);PipeBarrier<PIPE_V>();
        Mul(v,v,factor,count);PipeBarrier<PIPE_V>();
        Mul(v,v,factor,count);PipeBarrier<PIPE_V>();
    }
    // Mul's factor read retires before the same bank becomes scaled QG.
    Muls(factor,v,scale,count);PipeBarrier<PIPE_V>();
}
} // namespace KdaPrepare::Arch22::Small::AbsoluteQGBatch
