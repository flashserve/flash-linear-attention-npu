// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "chunk_kda_fwd_prepare_common.h"
#include "chunk_kda_fwd_prepare_private_mask_words.h"

namespace KdaPrepare::Arch22::Prefix {
using namespace AscendC;

// Private BF128 only. The caller owns v_[64,128] until its band is copied
// to raw_[16,128] BEFORE absolute QG overwrites the first 16 rows of v_.
// GateScan must have fully retired before constructing this resident table.
class Resident128Bounds {
    static constexpr uint32_t K = 128;
    static constexpr uint32_t Tile = 4096;
    LocalTensor<float> g_,cache_,dma_,small_,factor_;
    bool exp2_;
    TEventID vs_;

    __aicore__ inline void V() { PipeBarrier<PIPE_V>(); }
    __aicore__ inline void Ready() {
        SetFlag<HardEvent::V_S>(vs_);
        WaitFlag<HardEvent::V_S>(vs_);
    }
    __aicore__ inline void CopyBits(LocalTensor<float> dst,
                                    LocalTensor<float> src,uint32_t count) {
        Copy(dst.ReinterpretCast<uint32_t>(),src.ReinterpretCast<uint32_t>(),
             static_cast<uint64_t>(64),static_cast<uint8_t>(count/64),{1,1,8,8});
        V();
    }
    __aicore__ inline bool AllNaturalRange(uint32_t total,float upper) {
        const uint32_t first=total<Tile?total:Tile;
        auto lo=factor_.ReinterpretCast<uint32_t>();
        auto hi=factor_[128].ReinterpretCast<uint32_t>();
        Duplicate(lo,uint32_t(0),256);V();
        Compares(lo.ReinterpretCast<uint8_t>(),dma_,-4096.0F,CMPMODE::GE,first);
        Compares(hi.ReinterpretCast<uint8_t>(),dma_,upper,CMPMODE::LE,first);V();
        And(lo.ReinterpretCast<uint16_t>(),lo.ReinterpretCast<uint16_t>(),
            hi.ReinterpretCast<uint16_t>(),int32_t(first/16));V();
        if(total>Tile) {
            const uint32_t rem=total-Tile;
            auto lo1=factor_[256].ReinterpretCast<uint32_t>();
            auto hi1=factor_[384].ReinterpretCast<uint32_t>();
            Duplicate(lo1,uint32_t(0),256);V();
            Compares(lo1.ReinterpretCast<uint8_t>(),dma_[Tile],-4096.0F,CMPMODE::GE,rem);
            Compares(hi1.ReinterpretCast<uint8_t>(),dma_[Tile],upper,CMPMODE::LE,rem);V();
            And(lo1.ReinterpretCast<uint16_t>(),lo1.ReinterpretCast<uint16_t>(),
                hi1.ReinterpretCast<uint16_t>(),int32_t(rem/16));V();
            And(lo.ReinterpretCast<uint16_t>(),lo.ReinterpretCast<uint16_t>(),
                lo1.ReinterpretCast<uint16_t>(),int32_t(rem/16));V();
        }
        return MaskWords::All(factor_,small_,first/32,vs_);
    }
    __aicore__ inline float MaxValue(LocalTensor<float> src,uint32_t count) {
        ReduceMax(small_[128],src,factor_,count);
        Ready();return small_.GetValue(128);
    }

public:
    __aicore__ inline Resident128Bounds(LocalTensor<float> g,
        LocalTensor<float> cache,LocalTensor<float> dma,LocalTensor<float> small,
        LocalTensor<float> factor,bool exp2,TEventID vs)
        :g_(g),cache_(cache),dma_(dma),small_(small),factor_(factor),
         exp2_(exp2),vs_(vs) {}

    __aicore__ inline void BuildPrefix(uint32_t rows) {
        if(rows==0)return;
        if(rows==64) {
            CopyBits(cache_,g_,64*K);
            BinaryRepeatParams local{1,1,1,128,128,128};
            for(uint32_t r=1;r<8;++r) {
                Min(cache_[r*K],cache_[r*K],cache_[(r-1)*K],64,8,local);
                Min(cache_[r*K+64],cache_[r*K+64],cache_[(r-1)*K+64],64,8,local);
                V();
            }
            for(uint32_t b=1;b<8;++b) {
                const uint32_t last=(b+1)*8-1,prev=b*8-1;
                Min(cache_[last*K],cache_[last*K],cache_[prev*K],K);V();
            }
            BinaryRepeatParams carry{1,1,1,16,16,0};
            for(uint32_t b=1;b<8;++b) {
                const uint32_t first=b*8,prev=first-1;
                Min(cache_[first*K],cache_[first*K],cache_[prev*K],64,7,carry);
                Min(cache_[first*K+64],cache_[first*K+64],cache_[prev*K+64],64,7,carry);
                V();
            }
        } else {
            CopyBits(cache_,g_,K);
            for(uint32_t row=1;row<rows;++row) {
                Min(cache_[row*K],cache_[(row-1)*K],g_[row*K],K);V();
            }
        }
    }

    // Precondition: one real work with 1..64 rows and the exact private
    // BF128 metadata predicate. Only a successful result makes cache live.
    __aicore__ inline bool Eligible(uint32_t rows,float upper=80.0F,float recovery=84.0F) {
        const uint32_t total=rows*K;
        Muls(dma_,g_,exp2_?0.6931471805599453F:1.0F,total);V();
        if(!AllNaturalRange(total,upper))return false;
        BuildPrefix(rows);
        Sub(dma_,g_,cache_,total);V();
        if(exp2_) { Muls(dma_,dma_,0.6931471805599453F,total);V(); }
        const uint32_t blocks=total/64;
        WholeReduceMax(small_,dma_,64,blocks,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);V();
        if(!(MaxValue(small_,blocks)<=recovery))return false;
        V();return true;
    }

    __aicore__ inline void CopyBand(LocalTensor<float> raw,
                                     uint32_t bandBegin,uint32_t valid) {
        if(valid)CopyBits(raw,cache_[bandBegin*K],valid*K);
    }

    // raw contains only this band's prefixMin rows. Do not use an absolute
    // end index here: later bands deliberately reuse the same 8 KiB bank.
    __aicore__ inline float Anchor(LocalTensor<float> raw,uint32_t bandBegin,
                                    uint32_t begin,uint32_t count) {
        const uint32_t end=begin+count;
        auto prefix=raw[(end-1-bandBegin)*K];
        LocalTensor<float> query=g_[begin*K];
        if(count>1) {
            uint32_t half=count>>1;
            Max(dma_,g_[begin*K],g_[(begin+half)*K],half*K);V();
            for(half>>=1;half>=1;half>>=1) {
                Max(dma_,dma_,dma_[half*K],half*K);V();
            }
            query=dma_;
        }
        auto temporary=dma_[K];
        Sub(temporary,query,prefix,K);V();
        if(exp2_) { Muls(temporary,temporary,0.6931471805599453F,K);V(); }
        const float span=MaxValue(temporary,K);
        Muls(small_[512],query,0.5F,K);
        Muls(temporary,prefix,0.5F,K);V();
        Add(small_[512],small_[512],temporary,K);V();
        // The prefix-band read has retired before Kminus's DMA reuse and
        // the later original Tail/RHS path may replace raw_.
        return span;
    }
};
}
