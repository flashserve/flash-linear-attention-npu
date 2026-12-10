// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "kernel_operator.h"
namespace KdaPrepare::Arch22::Small::RhsBatch128 {
using namespace AscendC;
// Only after complete Prepare/PIPE_ALL. kh is already normalized (or raw
// norm-off BF promoted exactly). Small800:816 and640:768 anchors are dead;
// beta384, rstd256/Q1024 and real Header1280 remain live and unmodified.
__aicore__ inline void RowScale(LocalTensor<float> dst,LocalTensor<float> src,
 LocalTensor<float> coefficients,uint32_t valid) {
 for(uint32_t c=0;c<2;++c)
  Mul(dst[c*64],src[c*64],coefficients,uint64_t(64),uint8_t(valid),{1,1,0,16,16,1});
 PipeBarrier<PIPE_V>();
}
__aicore__ inline void Exponent(LocalTensor<float> x,uint32_t count,bool exp2) {
 if(exp2){Muls(x,x,0.6931471805599453F,count);PipeBarrier<PIPE_V>();}
 Exp(x,x,count);PipeBarrier<PIPE_V>();
}
__aicore__ inline void Compute(LocalTensor<float> q,LocalTensor<float> kg,
 LocalTensor<float> rhsV,LocalTensor<float> rawV,LocalTensor<float> kh,
 LocalTensor<float> g,LocalTensor<float> small,uint32_t begin,uint32_t valid,
 uint32_t rows,bool exp2) {
 if(!valid)return;
 auto staging=small[800],coefficients=small[640];
 Duplicate(staging,0.0F,16);PipeBarrier<PIPE_V>();
 Copy(staging.ReinterpretCast<uint32_t>(),small[384+begin].ReinterpretCast<uint32_t>(),
      uint64_t(valid),1,{1,1,8,8});PipeBarrier<PIPE_V>();
 Brcb(coefficients,staging,2,{1,8});PipeBarrier<PIPE_V>();
 Adds(q,g[begin*128],0.0F,valid*128);PipeBarrier<PIPE_V>();
 Exponent(q,valid*128,exp2);
 Mul(q,kh[begin*128],q,valid*128);PipeBarrier<PIPE_V>();
 RowScale(q,q,coefficients,valid);
 // Exactly lastG - currentG, feature block strides all1; anchor repeat0.
 for(uint32_t c=0;c<2;++c)
  Sub(kg[c*64],g[(rows-1)*128+c*64],g[begin*128+c*64],
      uint64_t(64),uint8_t(valid),{1,1,1,16,0,16});
 PipeBarrier<PIPE_V>();Exponent(kg,valid*128,exp2);
 Mul(kg,kh[begin*128],kg,valid*128);PipeBarrier<PIPE_V>();
 RowScale(rhsV,rawV,coefficients,valid);
}
}
