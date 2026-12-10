// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "chunk_kda_fwd_prepare_private_mask_words.h"
namespace KdaPrepare::Arch22::RawNormBounds {
using namespace AscendC;
struct Limits { bool qualified=false; float upper=0,recovery=0,span=0; };
__aicore__ inline Limits Classify(float maxSq) {
    const float upperSq=maxSq*1.0009765625F;
    float threshold=4.0F,f=1.0F;
    for(uint32_t p=1;p<=30;++p) {
        if(upperSq<=threshold) {
            return {true,86.0F-f<80.0F?86.0F-f:80.0F,86.0F-2*f,86.0F-2*f};
        }
        threshold*=4.0F;
        f+=1.0F;
    }
    return {};
}
__aicore__ inline bool Tile(LocalTensor<float> values,LocalTensor<float> squares,
    LocalTensor<float> factor,LocalTensor<float> small,uint32_t rows,TEventID vs,float &maximum) {
    const uint32_t count=rows*128;
    Abs(squares,values,count);PipeBarrier<PIPE_V>();
    auto words=factor.ReinterpretCast<uint32_t>();
    Duplicate(words,uint32_t(0),128);PipeBarrier<PIPE_V>();
    Compares(words.ReinterpretCast<uint8_t>(),squares,3.4028234663852886e38F,CMPMODE::LE,count);
    PipeBarrier<PIPE_V>();
    if(!Prefix::MaskWords::All(factor,small,count/32,vs))return false;
    Mul(squares,values,values,count);PipeBarrier<PIPE_V>();
    auto lo=small[2048],hi=small;
    Duplicate(lo,0.0F,64);PipeBarrier<PIPE_V>();
    WholeReduceSum(lo,squares,64,rows,1,1,16);PipeBarrier<PIPE_V>();
    WholeReduceSum(hi,squares[64],64,rows,1,1,16);PipeBarrier<PIPE_V>();
    Add(lo,lo,hi,rows);PipeBarrier<PIPE_V>();
    ReduceMax(small[128],lo,factor,64);
    SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
    maximum=small.GetValue(128);
    return maximum<=1152921504606846976.0F; // 4^30; NaN/Inf also fail.
}
}
