// Empty-sequence state transfer only: preserve every FP32 bit, including -0
// and subnormals. No arithmetic, Cast, snapshot or cross-core transaction.
#pragma once
#include "kernel_operator.h"
namespace GDN::Arch22::EmptyState {
template<uint32_t Pitch>
__aicore__ inline void Copy(AscendC::TPipe &pipe,
    AscendC::TQue<AscendC::TPosition::VECIN,2> &queue,
    GM_ADDR initial,GM_ADDR finalState,uint32_t k,uint32_t v,uint32_t validN) {
    using namespace AscendC;
    if(finalState==nullptr)return;
    const auto ready=pipe.AllocEventID<HardEvent::V_MTE3>();
    const auto free=pipe.AllocEventID<HardEvent::MTE3_MTE2>();
    const uint32_t bytes=validN*4,rounded=(bytes+31U)&~31U;
    const uint32_t gap=(Pitch*4-rounded)/32;
    for(uint32_t row=0;row<k;row+=16) {
        const uint32_t rows=k-row<16?k-row:16;
        auto tmp=queue.template AllocTensor<float>();
        if(initial!=nullptr) {
            GlobalTensor<float> src;
            src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(initial)+uint64_t(row)*v);
            DataCopyExtParams cp{static_cast<uint16_t>(rows),bytes,(v-validN)*4,gap,0};
            DataCopyPadExtParams<float> pad{false,0,0,0};
            DataCopyPad(tmp,src,cp,pad);
        }
        queue.EnQue(tmp);tmp=queue.template DeQue<float>();
        if(initial==nullptr)Duplicate(tmp,0.0F,rows*Pitch);
        // Queue DeQue waits MTE2→V; V→MTE3 gives a transitive raw-copy edge.
        SetFlag<HardEvent::V_MTE3>(ready);WaitFlag<HardEvent::V_MTE3>(ready);
        GlobalTensor<float> dst;
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(finalState)+uint64_t(row)*v);
        DataCopyExtParams cp{static_cast<uint16_t>(rows),bytes,gap,(v-validN)*4,0};
        DataCopyPad(dst,tmp,cp);
        SetFlag<HardEvent::MTE3_MTE2>(free);WaitFlag<HardEvent::MTE3_MTE2>(free);
        queue.FreeTensor(tmp); // DMA consumer retired before queue reuse.
    }
    pipe.ReleaseEventID<HardEvent::V_MTE3>(ready);
    pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(free);
}
}
