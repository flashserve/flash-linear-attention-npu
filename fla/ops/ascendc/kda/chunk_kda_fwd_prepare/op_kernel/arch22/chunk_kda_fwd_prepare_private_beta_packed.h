// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "kernel_operator.h"
namespace KdaPrepare::Arch22::Small::BetaPacked {
using namespace AscendC;
// Component-only. Matches Small Gm<T>: SetGlobalBuffer/default cache, no policy change.
__aicore__ inline void GatherFloat(LocalTensor<float> effective,LocalTensor<float> packed,
 LocalTensor<uint32_t> offsets,GM_ADDR beta,uint64_t base,uint32_t rows,uint32_t stride,
 TEventID m2v,TEventID vm2,TEventID vs,TEventID sv) {
 SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
 for(uint32_t i=0;i<64;++i)offsets.SetValue(i,i<rows?i*32:0);
 SetFlag<HardEvent::S_V>(sv);WaitFlag<HardEvent::S_V>(sv);
 if(rows){
  GlobalTensor<float> gm;gm.SetGlobalBuffer((__gm__ float*)beta);
  DataCopyExtParams cp{static_cast<uint16_t>(rows),4,static_cast<uint32_t>((stride-1)*4),0,0};
  DataCopyPadExtParams<float> pad{false,0,0,0};
  SetFlag<HardEvent::V_MTE2>(vm2);WaitFlag<HardEvent::V_MTE2>(vm2);
  DataCopyPad(packed,gm[base],cp,pad);
  SetFlag<HardEvent::MTE2_V>(m2v);WaitFlag<HardEvent::MTE2_V>(m2v);
  Gather(effective,packed,offsets,uint32_t(0),rows);PipeBarrier<PIPE_V>();
  // Original BF-input Read<float> adds +0 before returning scalar raw beta.
  Adds(effective,effective,0.0F,rows);PipeBarrier<PIPE_V>();
 }
 SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
}
}
