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
        for(uint32_t start=0;start<total;start+=Tile) {
            const uint32_t count=total-start<Tile?total-start:Tile;
            auto lo=factor_.ReinterpretCast<uint32_t>();
            auto hi=factor_[128].ReinterpretCast<uint32_t>();
            Duplicate(lo,uint32_t(0),Tile/32);
            Duplicate(hi,uint32_t(0),Tile/32);V();
            Compares(lo.ReinterpretCast<uint8_t>(),dma_[start],-4096.0F,CMPMODE::GE,count);V();
            Compares(hi.ReinterpretCast<uint8_t>(),dma_[start],upper,CMPMODE::LE,count);V();
            // c220 count-form And is intrinsically int16; use uint16 so
            // count is exactly two halfwords for each valid mask word.
            And(lo.ReinterpretCast<uint16_t>(),lo.ReinterpretCast<uint16_t>(),
                hi.ReinterpretCast<uint16_t>(),int32_t(count/16));V();
            // Upper's last AND read has retired. All retires lower's Cast
            // before factor becomes ReduceMax scratch. Stop at this tile
            // when either bound is false; never process a later tile.
            if(!MaskWords::All(factor_,small_,count/32,vs_))return false;
        }
        return true;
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

    // Precondition: one real work with 1..64 rows and the exact private
    // BF128 metadata predicate. Only a successful result makes cache live.
    __aicore__ inline bool Eligible(uint32_t rows,float upper=80.0F,float recovery=84.0F) {
        const uint32_t total=rows*K;
        Muls(dma_,g_,exp2_?0.6931471805599453F:1.0F,total);V();
        if(!AllNaturalRange(total,upper))return false;

        CopyBits(cache_,g_,K);
        for(uint32_t row=1;row<rows;++row) {
            // Same left-to-right Min operands and FP32 ordering as Bounds.
            Min(cache_[row*K],cache_[(row-1)*K],g_[row*K],K);V();
        }
        Sub(dma_,g_,cache_,total);V();
        if(exp2_) { Muls(dma_,dma_,0.6931471805599453F,total);V(); }
        for(uint32_t start=0;start<total;start+=Tile) {
            const uint32_t count=total-start<Tile?total-start:Tile;
            if(!(MaxValue(dma_[start],count)<=recovery))return false;
        }
        // The last real row is included above, with exactly the same
        // Sub/Muls values as the original separate kgSafe check.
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
        auto query=dma_,temporary=dma_[K];
        CopyBits(query,g_[begin*K],K);
        for(uint32_t row=begin+1;row<end;++row) {
            Max(temporary,query,g_[row*K],K);V();
            auto old=query;query=temporary;temporary=old;
        }
        Sub(temporary,query,prefix,K);V();
        if(exp2_) { Muls(temporary,temporary,0.6931471805599453F,K);V(); }
        const float span=MaxValue(temporary,K);
        Muls(small_[512],query,0.5F,K);V();
        Muls(temporary,prefix,0.5F,K);V();
        Add(small_[512],small_[512],temporary,K);V();
        // The prefix-band read has retired before Kminus's DMA reuse and
        // the later original Tail/RHS path may replace raw_.
        return span;
    }
};
}
