// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "chunk_kda_fwd_prepare_common.h"
#include "chunk_kda_fwd_prepare_small_layout.h"
#include "chunk_kda_fwd_prepare_small_adaptive.h"

namespace KdaPrepare::Arch22::Small {
using namespace AscendC;

class CubeStage {
    const PrepareKernelArgs &a_;
    TPipe &pipe_;
    const uint32_t key_,value_,kp_,vp_;
    const RecordLayout record_;
    const L1Layout l1Layout_;
    TBuf<TPosition::A1> l1_;
    TBuf<TPosition::A2> la_;
    TBuf<TPosition::B2> lb_;
    TBuf<TPosition::CO1> lc_;
    TEventID copyReady_[2],loadReady_,matrixReady_,cFree_,abFree_[2],adaptiveL1Free_;
    __aicore__ inline uint64_t Base(uint32_t slot,uint32_t lane) {
        return Small::RecordBase(GetBlockIdx(),slot,lane,record_);
    }
    __aicore__ inline LocalTensor<float> L1(uint32_t lane,uint32_t bytes) {
        return l1_.Get<uint8_t>()[lane*l1Layout_.bytes+bytes].ReinterpretCast<float>();
    }
    __aicore__ inline void CopiesReady(uint32_t bank) {
        SetFlag<HardEvent::MTE2_MTE1>(copyReady_[bank]);
        WaitFlag<HardEvent::MTE2_MTE1>(copyReady_[bank]);
    }
    __aicore__ inline void LoadsReady() {
        SetFlag<HardEvent::MTE1_M>(loadReady_);WaitFlag<HardEvent::MTE1_M>(loadReady_);
    }
    __aicore__ inline void MatrixReady() {
        SetFlag<HardEvent::M_FIX>(matrixReady_);WaitFlag<HardEvent::M_FIX>(matrixReady_);
    }
    __aicore__ inline void CopyNz(LocalTensor<float> dst,GlobalTensor<float> src,
                                  uint32_t rows,uint32_t cols,uint32_t sourcePitch) {
        Nd2NzParams p{};p.ndNum=1;p.nValue=rows;p.dValue=cols;
        p.srcDValue=sourcePitch;p.dstNzNStride=1;p.dstNzC0Stride=rows;
        DataCopy(dst,src,p);
    }
    __aicore__ inline void LoadA64(LocalTensor<float> dst,LocalTensor<float> src) {
        LoadData2DParams p{};p.repeatTimes=8;p.srcStride=4;
        for(uint32_t block=0;block<4;++block)
            LoadData(dst[block*1024],src[block*128],p);
    }
    __aicore__ inline void LoadWuB(LocalTensor<float> dst,LocalTensor<float> src,
                                   uint32_t columns) {
        LoadData3DParamsV2<float> p{};
        p.l1H=1;p.l1W=64;p.channelSize=columns;
        p.kExtension=columns;p.mExtension=64;
        p.kStartPt=0;p.mStartPt=0;
        p.strideW=1;p.strideH=1;p.filterW=1;p.filterH=1;
        p.dilationFilterW=1;p.dilationFilterH=1;p.enTranspose=true;
        LoadData(dst,src,p);
    }
    __aicore__ inline void LoadB64(LocalTensor<float> dst,LocalTensor<float> src) {
        LoadData3DParamsV2<float> p{};
        p.l1H=1;p.l1W=64;p.channelSize=64;
        p.kExtension=64;p.mExtension=64;p.kStartPt=0;p.mStartPt=0;
        p.strideW=1;p.strideH=1;p.filterW=1;p.filterH=1;
        p.dilationFilterW=1;p.dilationFilterH=1;p.enTranspose=true;
        LoadData(dst,src,p);
    }
    __aicore__ inline void ProductPair(const Work &work,uint32_t slot,
                                        uint32_t left,uint32_t right,
                                        uint64_t relay,bool finalUpdate,
                                        bool addIdentity) {
        WaitFlag<HardEvent::FIX_M>(cFree_);
        for(uint32_t lane=0;lane<2;++lane) {
            if(!work.active[lane])continue;
            WaitFlag<HardEvent::M_MTE1>(abFree_[lane]);
            auto A=la_.Get<float>()[lane*4096];
            auto B=lb_.Get<float>()[lane*8192];
            LoadA64(A,L1(lane,left));
            LoadB64(B,L1(lane,right));
            LoadsReady();
            MmadParams mm{};mm.m=64;mm.n=64;mm.k=64;
            mm.cmatrixInitVal=true;
            Mmad(lc_.Get<float>()[lane*4096],A,B,mm);
            if(addIdentity) {
                // Accumulate X*I in the same FP32 L0C. Reusing B requires
                // retiring the first MMAD's final B consumer first.
                SetFlag<HardEvent::M_MTE1>(abFree_[lane]);
                WaitFlag<HardEvent::M_MTE1>(abFree_[lane]);
                LoadB64(B,L1(lane,l1Layout_.identity));
                LoadsReady();
                mm.cmatrixInitVal=false;
                Mmad(lc_.Get<float>()[lane*4096],A,B,mm);
            }
            SetFlag<HardEvent::M_MTE1>(abFree_[lane]);
        }
        MatrixReady();
        for(uint32_t lane=0;lane<2;++lane) {
            if(!work.active[lane])continue;
            auto C=lc_.Get<float>()[lane*4096];
            auto fp=FixpipeParamsV220(64,64,64,64,false);
            fp.quantPre=QuantMode_t::NoQuant;
            Fixpipe<float,float,CFG_ROW_MAJOR>(
                Gm<float>(a_.workspace+Base(slot,lane)+relay),C,fp);
            if(finalUpdate) {
                Fixpipe<float,float,CFG_ROW_MAJOR>(
                    Gm<float>(a_.workspace+Base(slot,lane)+record_.x),C,fp);
                if(a_.tiling.outputMode!=0 && a_.akk!=nullptr) {
                    auto publicFp=FixpipeParamsV220(64,work.rows,64,64,false);
                    publicFp.quantPre=QuantMode_t::NoQuant;
                    auto dst=Gm<float>(a_.akk,Out(a_.tiling,work,work.head[lane],
                                                  a_.tiling.valueHeadNum,64));
                    Fixpipe<float,float,CFG_ROW_MAJOR>(dst,C,publicFp);
                }
            }
        }
        SetFlag<HardEvent::FIX_M>(cFree_);
        // A2/A3 FP32 C cannot be relayed directly to L1. This fence is the
        // explicit producer/consumer boundary before the next ND2NZ MTE2.
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void AdaptiveScores(uint32_t lane,uint32_t slot,uint64_t mask) {
        const auto &t=a_.tiling;
        const uint64_t base=Base(slot,lane);
        const uint64_t arena=AdaptiveBase(GetBlockIdx(),slot,lane,t.usedCoreNum,
            t.smallAdaptiveRows,key_,value_);
        auto q=Gm<float>(a_.workspace+base+record_.qPlus);
        auto k=Gm<float>(a_.workspace+base+record_.kPlus);
        auto zero=Gm<float>(a_.workspace+base+record_.kMinus);
        auto l1a=L1(lane,l1Layout_.scoreA),l1b=L1(lane,l1Layout_.scoreB);
        uint32_t begin=0;uint64_t minusRows=0;
        for(uint32_t last=0;last<64;++last) {
            if(!(mask&(uint64_t{1}<<last)))continue;
            const uint32_t end=last+1,len=end-begin,n=((end+15)/16)*16;
            WaitFlag<HardEvent::MTE1_MTE2>(adaptiveL1Free_);
            // Target9.2 probe verified tail rows and both Q/K physical halves.
            CopyNz(l1a,zero,32,kp_,kp_);PipeBarrier<PIPE_MTE2>();
            Nd2NzParams pack{};pack.ndNum=1;pack.nValue=len;pack.dValue=kp_;
            pack.srcDValue=kp_;pack.dstNzNStride=1;pack.dstNzC0Stride=32;
            const uint64_t src=static_cast<uint64_t>(begin)*kp_;
            DataCopy(l1a,q[src],pack);
            DataCopy(l1a[128],k[src],pack);
            CopyNz(l1b,Gm<float>(a_.workspace+arena+minusRows*kp_*4),n,kp_,kp_);
            CopiesReady(0);
            WaitFlag<HardEvent::FIX_M>(cFree_);
            WaitFlag<HardEvent::M_MTE1>(abFree_[0]);
            LoadData2DParams ap{};ap.repeatTimes=kp_/8;ap.srcStride=2;
            auto A=la_.Get<float>();auto B=lb_.Get<float>();auto C=lc_.Get<float>();
            LoadData(A,l1a,ap);LoadData(A[16*kp_],l1a[128],ap);
            LoadData2DParams bp{};bp.repeatTimes=n*kp_/128;bp.srcStride=1;
            LoadData(B,l1b,bp);
            // L1 is a source of MTE1, independent of the MMAD L0 operand
            // lifetime. The next group's zero/partial MTE2 writes must wait
            // for these reads, including when scalar dispatch runs ahead.
            SetFlag<HardEvent::MTE1_MTE2>(adaptiveL1Free_);
            LoadsReady();
            MmadParams mm{};mm.m=32;mm.n=n;mm.k=kp_;mm.cmatrixInitVal=true;
            Mmad(C,A,B,mm);
            SetFlag<HardEvent::M_MTE1>(abFree_[0]);MatrixReady();
            const uint64_t raw=base+record_.raw+RawBand(begin/16)+
                static_cast<uint64_t>(begin%16)*64*4;
            auto fp=FixpipeParamsV220(n,len,32,64,false);fp.quantPre=QuantMode_t::NoQuant;
            Fixpipe<float,float,CFG_ROW_MAJOR>(Gm<float>(a_.workspace+raw),C,fp);
            Fixpipe<float,float,CFG_ROW_MAJOR>(Gm<float>(a_.workspace+raw+16*64*4),C[256],fp);
            SetFlag<HardEvent::FIX_M>(cFree_);
            minusRows+=n;begin=end;
        }
    }
public:
    __aicore__ inline CubeStage(const PrepareKernelArgs &a,TPipe &pipe)
        :a_(a),pipe_(pipe),key_(a.tiling.keyDim),value_(a.tiling.valueDim),
         kp_(Pad(key_)),vp_(PadValue(value_)),
         record_(RecordFor(key_,value_)),l1Layout_(L1For(key_,value_)) {}
    __aicore__ inline void Init() {
        SetHF32Mode(HF32Mode::DISABLE);
        pipe_.InitBuffer(l1_,static_cast<uint32_t>(2*l1Layout_.bytes));
        pipe_.InitBuffer(la_,32*KiB);
        pipe_.InitBuffer(lb_,64*KiB);
        pipe_.InitBuffer(lc_,64*KiB);
        for(uint32_t i=0;i<2;++i) {
            copyReady_[i]=pipe_.AllocEventID<HardEvent::MTE2_MTE1>();
            abFree_[i]=pipe_.AllocEventID<HardEvent::M_MTE1>();
            SetFlag<HardEvent::M_MTE1>(abFree_[i]);
        }
        loadReady_=pipe_.AllocEventID<HardEvent::MTE1_M>();
        adaptiveL1Free_=pipe_.AllocEventID<HardEvent::MTE1_MTE2>();
        SetFlag<HardEvent::MTE1_MTE2>(adaptiveL1Free_);
        matrixReady_=pipe_.AllocEventID<HardEvent::M_FIX>();
        cFree_=pipe_.AllocEventID<HardEvent::FIX_M>();
        SetFlag<HardEvent::FIX_M>(cFree_);
    }
    __aicore__ inline void Scores(const Work &work,uint32_t lane,uint32_t slot) {
        const uint64_t base=Base(slot,lane);
        if(a_.tiling.smallAdaptiveMode) {
            // Prototype-only control exception: exactly 8B/head/work after
            // payload-ready. No GM matrix values use scalar reads.
            auto control=Gm<uint32_t>(a_.workspace+base+record_.control);
            DataCacheCleanAndInvalid<uint32_t,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(control);
            const uint32_t lo=control.GetValue(0),hi=control.GetValue(1);
            const uint64_t mask=(static_cast<uint64_t>(hi)<<32)|lo;
            if(mask) { AdaptiveScores(lane,slot,mask);return; }
        }
        PublishCache(Gm<uint8_t>(a_.workspace+base));
        auto q=Gm<float>(a_.workspace+base+record_.qPlus);
        auto k=Gm<float>(a_.workspace+base+record_.kPlus);
        auto l1a=L1(lane,l1Layout_.scoreA);
        auto l1b=L1(lane,l1Layout_.scoreB);
        for(uint32_t band=0;band<4;++band) {
            const uint32_t n=16*(band+1);
            // The complete Kp reduction remains in one L0C product. Only
            // valid K features have nonzero factors; K60/K100 padding is
            // written as zero by Vector before this payload is published.
            // L1 source lifetime is independent of L0AB/MMAD ownership.
            WaitFlag<HardEvent::MTE1_MTE2>(adaptiveL1Free_);
            Nd2NzParams pack{};
            pack.ndNum=1;pack.nValue=16;pack.dValue=kp_;
            pack.srcDValue=kp_;pack.dstNzNStride=1;pack.dstNzC0Stride=32;
            const uint64_t src=static_cast<uint64_t>(band)*16*kp_;
            DataCopy(l1a,q[src],pack);
            DataCopy(l1a[128],k[src],pack);
            const uint64_t minus=record_.kMinus+KMinusBand(band,kp_);
            CopyNz(l1b,Gm<float>(a_.workspace+base+minus),n,kp_,kp_);
            CopiesReady(0);
            WaitFlag<HardEvent::FIX_M>(cFree_);
            WaitFlag<HardEvent::M_MTE1>(abFree_[0]);
            LoadData2DParams aPack{};
            aPack.repeatTimes=kp_/8;aPack.srcStride=2;
            auto A=la_.Get<float>();
            LoadData(A,l1a,aPack);
            LoadData(A[16*kp_],l1a[128],aPack);
            LoadData2DParams bPack{};
            bPack.repeatTimes=n*kp_/128;bPack.srcStride=1;
            auto B=lb_.Get<float>();
            LoadData(B,l1b,bPack);
            SetFlag<HardEvent::MTE1_MTE2>(adaptiveL1Free_);
            LoadsReady();
            MmadParams mm{};mm.m=32;mm.n=n;mm.k=kp_;
            mm.cmatrixInitVal=true;
            auto C=lc_.Get<float>();
            Mmad(C,A,B,mm);
            SetFlag<HardEvent::M_MTE1>(abFree_[0]);
            MatrixReady();
            auto fp=FixpipeParamsV220(n,32,32,64,false);
            fp.quantPre=QuantMode_t::NoQuant;
            auto raw=Gm<float>(a_.workspace+base+record_.raw+RawBand(band));
            Fixpipe<float,float,CFG_ROW_MAJOR>(raw,C,fp);
            SetFlag<HardEvent::FIX_M>(cFree_);
        }
        (void)work;
    }
    __aicore__ inline void InputFree() { PipeBarrier<PIPE_ALL>(); }
    __aicore__ inline void PreloadRhs(const Work &work,uint32_t slot) {
        for(uint32_t lane=0;lane<2;++lane) {
            if(!work.active[lane])continue;
            const uint64_t base=Base(slot,lane);
            CopyNz(L1(lane,l1Layout_.rk),
                   Gm<float>(a_.workspace+base+record_.rhsK),64,kp_,kp_);
            CopyNz(L1(lane,l1Layout_.rv),
                   Gm<float>(a_.workspace+base+record_.rhsV),64,vp_,vp_);
        }
    }
    __aicore__ inline void Inverse(const Work &work,uint32_t slot) {
        for(uint32_t lane=0;lane<2;++lane) {
            if(!work.active[lane])continue;
            const uint64_t base=Base(slot,lane);
            auto p=Gm<float>(a_.workspace+base+record_.p);
            auto x=Gm<float>(a_.workspace+base+record_.x);
            CopyNz(L1(lane,l1Layout_.identity),
                   Gm<float>(a_.workspace+base+record_.identity),64,64,64);
            CopyNz(L1(lane,l1Layout_.p),p,64,64,64);
            CopyNz(L1(lane,l1Layout_.x),x,64,64,64);
        }
        CopiesReady(0);
        // Full 64x64 polynomial establishes the complete normal-path inverse
        // before W/U. Packed 16-leaf/32-64 merge reduction is the next
        // performance change; it must preserve this FP32 result.
        // A full 64-row strict lower triangle has P^64=0. Five squarings
        // (P^2..P^32) are required; the three-round leaf schedule is only
        // sufficient after isolating independent 16-row diagonal leaves.
        uint32_t power=static_cast<uint32_t>(l1Layout_.p);
        for(uint32_t round=0;round<5;++round) {
            ProductPair(work,slot,power,power,record_.relay0,false,false);
            const uint32_t nextPower=power==l1Layout_.p?
                static_cast<uint32_t>(l1Layout_.pNext):
                static_cast<uint32_t>(l1Layout_.p);
            for(uint32_t lane=0;lane<2;++lane) {
                if(!work.active[lane])continue;
                auto squared=Gm<float>(a_.workspace+Base(slot,lane)+record_.relay0);
                CopyNz(L1(lane,nextPower),squared,64,64,64);
            }
            CopiesReady(0);
            ProductPair(work,slot,l1Layout_.x,nextPower,
                        record_.relay1,round==4,true);
            for(uint32_t lane=0;lane<2;++lane) {
                if(!work.active[lane])continue;
                CopyNz(L1(lane,l1Layout_.x),
                    Gm<float>(a_.workspace+Base(slot,lane)+record_.relay1),64,64,64);
            }
            CopiesReady(0);
            power=nextPower;
        }
    }
    __aicore__ inline void Wu(const Work &work,uint32_t slot) {
        // X remains resident in L1 across both K and V products. Each has
        // one complete K=64 Cube reduction and one Fixpipe result.
        for(uint32_t lane=0;lane<2;++lane) {
            if(!work.active[lane])continue;
            WaitFlag<HardEvent::M_MTE1>(abFree_[lane]);
            LoadA64(la_.Get<float>()[lane*4096],L1(lane,l1Layout_.x));
            SetFlag<HardEvent::M_MTE1>(abFree_[lane]);
        }
        LoadsReady();
        for(uint32_t product=0;product<2;++product) {
            const bool value=product!=0;
            const uint32_t columns=value?vp_:kp_;
            const uint32_t logical=value?value_:key_;
            WaitFlag<HardEvent::FIX_M>(cFree_);
            for(uint32_t lane=0;lane<2;++lane) {
                if(!work.active[lane])continue;
                WaitFlag<HardEvent::M_MTE1>(abFree_[lane]);
                auto B=lb_.Get<float>()[lane*8192];
                LoadWuB(B,L1(lane,value?l1Layout_.rv:l1Layout_.rk),columns);
                LoadsReady();
                MmadParams mm{};mm.m=64;mm.n=columns;mm.k=64;
                mm.cmatrixInitVal=true;
                Mmad(lc_.Get<float>()[lane*8192],
                     la_.Get<float>()[lane*4096],B,mm);
                SetFlag<HardEvent::M_MTE1>(abFree_[lane]);
            }
            MatrixReady();
            for(uint32_t lane=0;lane<2;++lane) {
                if(!work.active[lane])continue;
                const bool tail=logical!=columns;
                const uint32_t pitch=tail?columns:logical;
                auto fp=FixpipeParamsV220(columns,work.rows,64,pitch,false);
                fp.quantPre=QuantMode_t::NoQuant;
                const uint64_t base=Base(slot,lane);
                GM_ADDR dst=tail?
                    a_.workspace+base+(value?record_.kPlus:record_.qPlus):
                    (value?a_.u:a_.w);
                const uint64_t off=tail?0:
                    Out(a_.tiling,work,work.head[lane],
                        a_.tiling.valueHeadNum,logical);
                Fixpipe<float,float,CFG_ROW_MAJOR>(Gm<float>(dst,off),
                    lc_.Get<float>()[lane*8192],fp);
            }
            SetFlag<HardEvent::FIX_M>(cFree_);
        }
    }
    __aicore__ inline void ResultReady() { PipeBarrier<PIPE_ALL>(); }
    __aicore__ inline void RetireRecord() { PipeBarrier<PIPE_ALL>(); }
    __aicore__ inline void Drain() {
        WaitFlag<HardEvent::FIX_M>(cFree_);
        WaitFlag<HardEvent::MTE1_MTE2>(adaptiveL1Free_);
        pipe_.ReleaseEventID<HardEvent::MTE1_MTE2>(adaptiveL1Free_);
        for(uint32_t i=0;i<2;++i) {
            WaitFlag<HardEvent::M_MTE1>(abFree_[i]);
            pipe_.ReleaseEventID<HardEvent::MTE2_MTE1>(copyReady_[i]);
            pipe_.ReleaseEventID<HardEvent::M_MTE1>(abFree_[i]);
        }
        pipe_.ReleaseEventID<HardEvent::MTE1_M>(loadReady_);
        pipe_.ReleaseEventID<HardEvent::M_FIX>(matrixReady_);
        pipe_.ReleaseEventID<HardEvent::FIX_M>(cFree_);
    }
};
} // namespace KdaPrepare::Arch22::Small
