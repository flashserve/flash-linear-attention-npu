// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "kernel_operator.h"

namespace KdaPrepare::Arch22::Bf128Norm {
using namespace AscendC;
// Exact legacy BF128 normalization arithmetic, with FP32 resident output.
// squares is a retired >=32KiB DMA bank; broadcast has >=512 floats.
// Caller initialized its rstd tail to1 and owns only real rows here.
__aicore__ inline void Normalize(LocalTensor<float> values,LocalTensor<float> rstd,
    LocalTensor<float> squares,LocalTensor<float> broadcast,uint32_t rows,
    uint8_t broadcastRepeats,float epsilon) {
    if(rows==0)return;
    const uint32_t count=rows*128;
    Mul(squares,values,values,count);PipeBarrier<PIPE_V>();
    BinaryRepeatParams halves{1,1,1,16,16,16};
    Add(squares,squares,squares[64],64,rows,halves);PipeBarrier<PIPE_V>();
    WholeReduceSum(rstd,squares,64,rows,1,1,16);PipeBarrier<PIPE_V>();
    Adds(rstd,rstd,epsilon,rows);PipeBarrier<PIPE_V>();
    Sqrt(rstd,rstd,rows);PipeBarrier<PIPE_V>();
    // WholeReduceSum has retired before its square storage is reused.
    auto denominator=squares.ReinterpretCast<bfloat16_t>();
    Cast(denominator,rstd,RoundMode::CAST_RINT,rows);PipeBarrier<PIPE_V>();
    Cast(rstd,denominator,RoundMode::CAST_NONE,rows);PipeBarrier<PIPE_V>();
    auto ones=squares[64];Duplicate(ones,1.0F,64);PipeBarrier<PIPE_V>();
    Div(rstd,ones,rstd,rows);PipeBarrier<PIPE_V>();
    Brcb(broadcast,rstd,broadcastRepeats,{1,8});PipeBarrier<PIPE_V>();
    BinaryRepeatParams scale{1,1,0,16,16,1};
    Mul(values,values,broadcast,64,rows,scale);
    Mul(values[64],values[64],broadcast,64,rows,scale);PipeBarrier<PIPE_V>();
    // Preserve legacy normalized BF bits, then promote exactly for FP32 Cube.
    auto rounded=squares.ReinterpretCast<bfloat16_t>();
    Cast(rounded,values,RoundMode::CAST_RINT,count);PipeBarrier<PIPE_V>();
    Cast(values,rounded,RoundMode::CAST_NONE,count);PipeBarrier<PIPE_V>();
}
}
