#pragma once
#include "prepare.h"
namespace KDA::Arch22::Fused32::BackwardPipeline {
// Full-width FP32 rows. Reuse the Q buffer only after its last Vector read,
// allowing larger batches without holding Q and W simultaneously in UB.
class WideStateMerge {
    using F=AscendC::LocalTensor<float>;
    F s_;
    __aicore__ inline void Read(F dst,Matrix src,uint32_t row,uint32_t col,uint32_t nr,uint32_t n,uint32_t pitch) {
        using namespace AscendC;
        GlobalTensor<float> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(src.address));
        gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopyExtParams cp{uint16_t(nr),n*4,(src.rowStride-n)*4,(pitch-MatrixEngine::Pad8(n))/8,0};
        DataCopyPadExtParams<float> pad{true,0,uint8_t(MatrixEngine::Pad8(n)-n),0.f};
        DataCopyPad(dst,gm[uint64_t(row)*src.rowStride+col],cp,pad);
    }
public:
    static constexpr uint32_t BYTES=17664*4;
    __aicore__ inline void Init(F s){s_=s;}
    template<bool Subtract>
    __aicore__ inline void Run(Matrix old,Matrix term,Matrix weight,Matrix out,Matrix gate,
        uint32_t rows,uint32_t k,uint32_t v,bool vFirst,bool exp2,float scale) {
        using namespace AscendC;
        const uint32_t height=vFirst?v:k,width=vFirst?k:v,pitch=MatrixEngine::Pad8(width);
        auto state=s_,q=s_[8192],decay=s_[16384],bc=s_[16640];
        const uint32_t capacity=8192/pitch,half=(height+1)/2;
        const uint32_t batch=capacity<half?capacity:half;
        GlobalTensor<float> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out.address));
        gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        for(uint32_t row=GetSubBlockIdx()*batch;row<height;row+=2*batch) {
            const uint32_t nr=height-row<batch?height-row:batch;
            Read(state,old,row,0,nr,width,pitch);Read(q,term,row,0,nr,width,pitch);
            const uint32_t ng=vFirst?width:nr;
            Read(decay,gate,rows-1,vFirst?0:row,1,ng,256);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if(exp2){Muls(decay,decay,.6931471805599453f,MatrixEngine::Pad8(ng));PipeBarrier<PIPE_V>();}
            Exp(decay,decay,MatrixEngine::Pad8(ng));PipeBarrier<PIPE_V>();
            if(!vFirst){Brcb(bc,decay,uint8_t((nr+7)/8),{1,8});PipeBarrier<PIPE_V>();}
            for(uint32_t col=0;col<width;col+=64) {
                const uint32_t n=width-col<64?width-col:64;
                if(vFirst)Mul(state[col],state[col],decay[col],uint64_t(n),uint8_t(nr),
                    {1,1,1,uint8_t(pitch/8),uint8_t(pitch/8),0});
                else Mul(state[col],state[col],bc,uint64_t(n),uint8_t(nr),
                    {1,1,0,uint8_t(pitch/8),uint8_t(pitch/8),1});
            }
            if constexpr(Subtract){Muls(q,q,scale,nr*pitch);}
            PipeBarrier<PIPE_V>();Add(state,state,q,nr*pitch);PipeBarrier<PIPE_V>();
            if constexpr(Subtract){
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                Read(q,weight,row,0,nr,width,pitch);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Sub(state,state,q,nr*pitch);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyExtParams cp{uint16_t(nr),width*4,0,(out.rowStride-width)*4,0};
            DataCopyPad(gm[uint64_t(row)*out.rowStride],state,cp);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
};
} // namespace KDA::Arch22::Fused32::BackwardPipeline
