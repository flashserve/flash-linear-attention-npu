// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "chunk_kda_fwd_prepare_private_raw_norm_bounds.h"
namespace KdaPrepare::Arch22::RawNormBounds {
// Whole-work borrower, before current G/K residency begins. Values and
// squares are independent 32KiB banks. Only real rows enter arithmetic.
__aicore__ inline bool WholeTile(LocalTensor<float> values,LocalTensor<float> squares,
    LocalTensor<float> factor,LocalTensor<float> small,uint32_t rows,TEventID vs,float &maximum) {
    const uint32_t count=rows*128;
    Mul(squares,values,values,count);PipeBarrier<PIPE_V>();
    auto lo=small[2048],hi=small;
    Duplicate(lo,0.0F,64);PipeBarrier<PIPE_V>();
    WholeReduceSum(lo,squares,64,rows,1,1,16);PipeBarrier<PIPE_V>();
    WholeReduceSum(hi,squares[64],64,rows,1,1,16);PipeBarrier<PIPE_V>();
    Add(lo,lo,hi,rows);PipeBarrier<PIPE_V>();
    // hi is retired after Add; All may now borrow small[0:2].
    auto words=factor.ReinterpretCast<uint32_t>();
    Duplicate(words,uint32_t(0),128);PipeBarrier<PIPE_V>();
    Compares(words.ReinterpretCast<uint8_t>(),lo,
        3.4028234663852886e38F,CMPMODE::LE,64);PipeBarrier<PIPE_V>();
    if(!Prefix::MaskWords::All(factor,small,2,vs))return false;
    ReduceMax(small[128],lo,factor,64);
    SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
    maximum=small.GetValue(128);
    return maximum<=1152921504606846976.0F;
}
}
