// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "kernel_operator.h"
namespace KdaPrepare::Arch22::Small::RhsBatch128 {
using namespace AscendC;
// Only after complete Prepare/PIPE_ALL. kh is already normalized (or raw
// norm-off BF promoted exactly). Small800:816 and640:768 anchors are dead;
// beta384, rstd256/Q1024 and real Header1280 remain live and unmodified.
__aicore__ inline void RowScale(LocalTensor<float> dst,LocalTensor<float> src,
 LocalTensor<float> coefficients,uint32_t valid,uint32_t width) {
 const uint8_t step=static_cast<uint8_t>(width/8);
 const uint64_t mask=width<64?width:64;
 Mul(dst,src,coefficients,mask,uint8_t(valid),{1,1,0,step,step,1});
 if(width==128)Mul(dst[64],src[64],coefficients,uint64_t(64),uint8_t(valid),{1,1,0,step,step,1});
 PipeBarrier<PIPE_V>();
}
__aicore__ inline void MulExpSafe(LocalTensor<float> dst,LocalTensor<float> x,
 LocalTensor<float> d,uint32_t count,bool exp2,bool safeSplit) {
 if(exp2){Muls(d,d,0.6931471805599453F,count);PipeBarrier<PIPE_V>();}
 if(!safeSplit) {
  Exp(d,d,count);PipeBarrier<PIPE_V>();
  Mul(dst,x,d,count);PipeBarrier<PIPE_V>();
  return;
 }
 // Exact IEEE-754 FP32 range-safe evaluation of dst = x * exp(d):
 // For any finite float x and finite float d, d > 320 forces |x|*exp(d) > FLT_MAX
 // (or 0 if x==0) and d < -320 forces |x|*exp(d) < FLT_TRUE_MIN (0). Splitting
 // clamp(d, -320, 320) by exact power-of-two 0.25 puts d_step in [-80, 80] so
 // e = exp(d_step) is strictly finite and normal, avoiding premature overflow,
 // premature underflow, and 0 * inf = NaN. Requires dst disjoint from d.
 Mins(d,d,320.0F,count);PipeBarrier<PIPE_V>();
 Maxs(d,d,-320.0F,count);PipeBarrier<PIPE_V>();
 Muls(d,d,0.25F,count);PipeBarrier<PIPE_V>();
 Exp(d,d,count);PipeBarrier<PIPE_V>();
 Mul(dst,x,d,count);PipeBarrier<PIPE_V>();
 Mul(dst,dst,d,count);PipeBarrier<PIPE_V>();
 Mul(dst,dst,d,count);PipeBarrier<PIPE_V>();
 Mul(dst,dst,d,count);PipeBarrier<PIPE_V>();
}
__aicore__ inline void Compute(LocalTensor<float> q,LocalTensor<float> kg,
 LocalTensor<float> rhsV,LocalTensor<float> rawV,LocalTensor<float> kh,
 LocalTensor<float> g,LocalTensor<float> small,LocalTensor<float> tmp,
 uint32_t begin,uint32_t valid,uint32_t rows,uint32_t kp,uint32_t vp,
 bool exp2,bool safeSplit) {
 if(!valid)return;
 auto staging=small[800],coefficients=small[640];
 Duplicate(staging,0.0F,16);PipeBarrier<PIPE_V>();
 Copy(staging.ReinterpretCast<uint32_t>(),small[384+begin].ReinterpretCast<uint32_t>(),
      uint64_t(valid),1,{1,1,8,8});PipeBarrier<PIPE_V>();
 Brcb(coefficients,staging,2,{1,8});PipeBarrier<PIPE_V>();
 const uint32_t kCount=valid*kp;
 Adds(tmp,g[begin*kp],0.0F,kCount);PipeBarrier<PIPE_V>();
 MulExpSafe(q,kh[begin*kp],tmp,kCount,exp2,safeSplit);
 RowScale(q,q,coefficients,valid,kp);
 // Exactly lastG - currentG, feature block strides all1; anchor repeat0.
 const uint8_t kStep=static_cast<uint8_t>(kp/8);
 Sub(tmp,g[(rows-1)*kp],g[begin*kp],uint64_t(64),uint8_t(valid),{1,1,1,kStep,0,kStep});
 if(kp==128)Sub(tmp[64],g[(rows-1)*kp+64],g[begin*kp+64],uint64_t(64),uint8_t(valid),{1,1,1,kStep,0,kStep});
 PipeBarrier<PIPE_V>();
 MulExpSafe(kg,kh[begin*kp],tmp,kCount,exp2,safeSplit);
 RowScale(rhsV,rawV,coefficients,valid,vp);
}
}
