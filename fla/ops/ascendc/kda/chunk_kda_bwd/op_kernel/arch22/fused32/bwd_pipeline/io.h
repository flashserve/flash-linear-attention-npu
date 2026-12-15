// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "prepare.h"
namespace KDA::Arch22::Fused32::BackwardPipeline {
// Uses the matrix engine's operand arena only when it has no outstanding DMA
// reads. It never owns result buffers or performs a cross-core wait.
class IO {
    using F=AscendC::LocalTensor<float>;
    F scratch_;
public:
    __aicore__ inline void Init(F scratch) {scratch_=scratch;}
    template<class T>
    __aicore__ inline void Copy(Matrix dst,Matrix src,uint32_t rows,uint32_t width,bool zero=false) {
        using namespace AscendC;
        const uint32_t lane=GetSubBlockIdx();
        auto x=scratch_;
        auto raw=scratch_[2048].ReinterpretCast<T>();
        GlobalTensor<float> output;output.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dst.address));
        output.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        if(zero && dst.rowStride==width && dst.colStride==1) {
            const uint64_t total=uint64_t(rows)*width;
            const uint64_t half=((total+1)/2+7)/8*8;
            const uint64_t begin=uint64_t(lane)*half;
            const uint64_t count=total>begin?(total-begin<half?total-begin:half):0;
            // Borrow 32 KiB of the idle 65 KiB operand arena. Lane ranges
            // begin on 32-byte boundaries; the final GM write is exact-size.
            for(uint64_t offset=0;offset<count;offset+=8192) {
                const uint32_t n=count-offset<8192?uint32_t(count-offset):8192;
                Duplicate(x,0.f,n);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopyExtParams cp{1,n*4,0,0,0};DataCopyPad(output[begin+offset],x,cp);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
            return;
        }
        GlobalTensor<T> input;
        if(!zero){input.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(src.address));input.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);}
        if constexpr(sizeof(T)==4) {
            if(!zero && src.colStride==1 && dst.colStride==1 &&
               src.rowStride==width && dst.rowStride==width) {
                const uint64_t total=uint64_t(rows)*width;
                const uint64_t half=((total+1)/2+7)/8*8;
                const uint64_t begin=uint64_t(lane)*half;
                const uint64_t count=total>begin?(total-begin<half?total-begin:half):0;
                // Exact FP32 snapshot: no arithmetic or conversion. Both lanes
                // own disjoint 32-byte-aligned ranges of the idle operand arena.
                for(uint64_t offset=0;offset<count;offset+=8192) {
                    const uint32_t n=count-offset<8192?uint32_t(count-offset):8192;
                    DataCopyExtParams cp{1,n*4,0,0,0};
                    DataCopyPadExtParams<T> pad{true,0,0,T(0)};
                    DataCopyPad(x.ReinterpretCast<T>(),input[begin+offset],cp,pad);
                    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                    DataCopyPad(output[begin+offset],x,cp);
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                }
                // Subsequent users may execute Vector instructions in this arena.
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                return;
            }
        }
        for(uint32_t row=0;row<rows;row+=32) {
            const uint32_t nr=rows-row<32?rows-row:32;
            for(uint32_t col=lane*32;col<width;col+=64) {
                const uint32_t n=width-col<32?width-col:32;
                if(zero)Duplicate(x,0.f,nr*32);
                else {
                    constexpr uint32_t block=32/sizeof(T);
                    const uint32_t aligned=(n+block-1)/block*block;
                    DataCopyExtParams cp{uint16_t(nr),uint32_t(n*sizeof(T)),
                        uint32_t((src.rowStride-n)*sizeof(T)),(32-aligned)/block,0};
                    DataCopyPadExtParams<T> pad{true,0,uint8_t(aligned-n),T(0)};
                    DataCopyPad(raw,input[uint64_t(row)*src.rowStride+col],cp,pad);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    if constexpr(sizeof(T)==4)Adds(x,scratch_[2048],0.f,nr*32);
                    else Cast(x,raw,RoundMode::CAST_NONE,nr*32);
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopyExtParams wr{uint16_t(nr),n*4,(32-MatrixEngine::Pad8(n))/8,(dst.rowStride-n)*4,0};
                DataCopyPad(output[uint64_t(row)*dst.rowStride+col],x,wr);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    }
    template<class T>
    __aicore__ inline void ZeroOut(uint64_t dstAddr,uint32_t rows,uint32_t width,uint32_t rowStride) {
        using namespace AscendC;
        if(!rows || !width)return;
        const uint32_t lane=GetSubBlockIdx();
        GlobalTensor<T> out;out.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dstAddr));
        out.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        auto z=scratch_.ReinterpretCast<T>();
        for(uint32_t row=0;row<rows;row+=32) {
            const uint32_t nr=rows-row<32?rows-row:32;
            for(uint32_t col=lane*32;col<width;col+=64) {
                const uint32_t n=width-col<32?width-col:32;
                Duplicate(scratch_,0.f,1024);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopyExtParams wr{uint16_t(nr),uint32_t(n*sizeof(T)),
                    0,uint32_t((rowStride-n)*sizeof(T)),0};
                DataCopyPad(out[uint64_t(row)*rowStride+col],z,wr);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    }
    __aicore__ inline void Accumulate(uint64_t dst,uint64_t src,uint32_t width) {
        using namespace AscendC;
        GlobalTensor<float> a,b;a.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dst));b.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(src));
        a.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);b.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        for(uint32_t col=GetSubBlockIdx()*32;col<width;col+=64) {
            const uint32_t n=width-col<32?width-col:32;
            DataCopyExtParams cp{1,n*4,0,0,0};DataCopyPadExtParams<float> pad{true,0,0,0.f};
            DataCopyPad(scratch_,a[col],cp,pad);DataCopyPad(scratch_[256],b[col],cp,pad);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Add(scratch_,scratch_,scratch_[256],n);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(a[col],scratch_,cp);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
};
} // namespace KDA::Arch22::Fused32::BackwardPipeline
