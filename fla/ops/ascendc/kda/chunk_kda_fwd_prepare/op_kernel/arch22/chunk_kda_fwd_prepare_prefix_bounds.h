// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "chunk_kda_fwd_prepare_common.h"
namespace KdaPrepare::Arch22::Prefix {
// Isolated, norm-on FP32-cache qualification. All scratch belongs to the
// caller's retired conversion bank; only Eligible's bool survives later DMA.
class Bounds {
    LocalTensor<float> g_,dma_,small_,factor_;
    uint32_t kp_,cell_;bool exp2_;TEventID vs_;
    __aicore__ inline void V(){PipeBarrier<PIPE_V>();}
    __aicore__ inline void Ready(){SetFlag<HardEvent::V_S>(vs_);WaitFlag<HardEvent::V_S>(vs_);}
    __aicore__ inline void CopyBits(LocalTensor<float> dst,LocalTensor<float> src){
        AscendC::Copy(dst.ReinterpretCast<uint32_t>(),src.ReinterpretCast<uint32_t>(),
                     static_cast<uint64_t>(64),kp_/64,{1,1,8,8});V();
    }
    __aicore__ inline float MaxValue(LocalTensor<float> src){
        ReduceMax(small_[cell_],src,factor_,kp_);Ready();return small_.GetValue(cell_);
    }
    __aicore__ inline bool All(LocalTensor<float> src,float bound,CMPMODE mode){
        for(uint32_t b=0;b<kp_/64;++b){
            auto mask=factor_.ReinterpretCast<uint8_t>();
            Duplicate(factor_.ReinterpretCast<uint32_t>(),uint32_t(0),8);V();
            Compares(mask,src[b*64],bound,mode,64);Ready();
            auto bits=mask.ReinterpretCast<uint32_t>();
            if(bits.GetValue(0)!=0xffffffffU || bits.GetValue(1)!=0xffffffffU)return false;
        }
        return true;
    }
public:
    __aicore__ inline Bounds(LocalTensor<float> g,LocalTensor<float> dma,
        LocalTensor<float> small,LocalTensor<float> factor,uint32_t kp,bool exp2,TEventID vs)
        :g_(g),dma_(dma),small_(small),factor_(factor),kp_(kp),
         cell_(kp==256?1536:128),exp2_(exp2),vs_(vs){}
    __aicore__ inline bool Eligible(uint32_t rows){
        auto prefix=dma_,free=dma_[kp_],span=dma_[2*kp_];CopyBits(prefix,g_);
        bool eligible=true;
        for(uint32_t row=0;row<rows;++row){
            if(row){Min(free,prefix,g_[row*kp_],kp_);V();auto old=prefix;prefix=free;free=old;}
            Muls(span,g_[row*kp_],exp2_?0.6931471805599453F:1.0F,kp_);V();
            const bool lower=All(span,-4096.0F,CMPMODE::GE);
            const bool upper=All(span,80.0F,CMPMODE::LE);
            eligible=eligible&&lower&&upper;
            Sub(span,g_[row*kp_],prefix,kp_);V();
            if(exp2_){Muls(span,span,0.6931471805599453F,kp_);V();}
            if(!(MaxValue(span)<=84.0F))eligible=false;
        }
        Sub(span,g_[(rows-1)*kp_],prefix,kp_);V();
        if(exp2_){Muls(span,span,0.6931471805599453F,kp_);V();}
        const bool kgSafe=MaxValue(span)<=84.0F;V();
        return eligible&&kgSafe;
    }
    __aicore__ inline float Anchor(uint32_t begin,uint32_t count){
        auto prefix=dma_,free=dma_[kp_],third=dma_[2*kp_];CopyBits(prefix,g_);
        const uint32_t end=begin+count;
        for(uint32_t row=1;row<end;++row){Min(free,prefix,g_[row*kp_],kp_);V();auto old=prefix;prefix=free;free=old;}
        auto query=free,temporary=third;CopyBits(query,g_[begin*kp_]);
        for(uint32_t row=begin+1;row<end;++row){Max(temporary,query,g_[row*kp_],kp_);V();auto old=query;query=temporary;temporary=old;}
        Sub(temporary,query,prefix,kp_);V();
        if(exp2_){Muls(temporary,temporary,0.6931471805599453F,kp_);V();}
        const float span=MaxValue(temporary);
        Muls(small_[512],query,0.5F,kp_);V();
        Muls(temporary,prefix,0.5F,kp_);V();
        Add(small_[512],small_[512],temporary,kp_);V();
        // Last extrema read retires before NormalizedK/Read reuses dma_.
        return span;
    }
};
}
