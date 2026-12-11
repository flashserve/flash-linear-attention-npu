// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "chunk_kda_fwd_prepare_common.h"
#include "chunk_kda_fwd_prepare_sl2_layout.h"

namespace KdaPrepare::Arch22::Sl2 {
using namespace AscendC;

class CubeStage {
    const PrepareKernelArgs &a_;
    TPipe &pipe_;
    const RecordLayout record_;
    TBuf<TPosition::A1> l1_;
    TBuf<TPosition::A2> la_;
    TBuf<TPosition::B2> lb_;
    TBuf<TPosition::CO1> lc_;
    TEventID copyReady_[2],loadReady_,matrixReady_,cFree_,abFree_[2],adaptiveL1Free_;
    __aicore__ inline uint64_t Base(uint32_t slot,uint32_t lane) {
        return static_cast<uint64_t>(GetBlockIdx())*(4*record_.bytes)+
               static_cast<uint64_t>(2*slot+lane)*record_.bytes;
    }
    __aicore__ inline LocalTensor<float> L1(uint32_t lane,uint32_t bytes) {
        return l1_.Get<uint8_t>()[lane*192*KiB+bytes].ReinterpretCast<float>();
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
                                   uint32_t column) {
        LoadData3DParamsV2<float> p{};
        p.l1H=1;p.l1W=64;p.channelSize=256;
        p.kExtension=128;p.mExtension=64;
        p.kStartPt=column;p.mStartPt=0;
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
                // Accumulate record_.x*I in the same FP32 L0C. Reusing B requires
                // retiring the first MMAD's final B consumer first.
                SetFlag<HardEvent::M_MTE1>(abFree_[lane]);
                WaitFlag<HardEvent::M_MTE1>(abFree_[lane]);
                LoadB64(B,L1(lane,144*KiB));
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
        const uint64_t base=Base(slot,lane);
        auto q=Gm<float>(a_.workspace+base+record_.qPlus);
        auto k=Gm<float>(a_.workspace+base+record_.kPlus);
        auto zero=Gm<float>(a_.workspace+base+record_.p);
        auto l1a=L1(lane,0),l1b=L1(lane,32*KiB);
        uint32_t begin=0;uint64_t minusRows=0;
        for(uint32_t last=0;last<64;++last) {
            if(!(mask&(uint64_t{1}<<last)))continue;
            const uint32_t end=last+1,len=end-begin,n=((end+15)/16)*16;
            WaitFlag<HardEvent::MTE1_MTE2>(adaptiveL1Free_);
            CopyNz(l1a,zero,32,256,256);CopyNz(l1b,zero,n,256,256);
            PipeBarrier<PIPE_MTE2>();
            // Physical A32 NZ layout is independent of the true row count.
            Nd2NzParams pack{};pack.ndNum=1;pack.nValue=len;pack.dValue=256;
            pack.srcDValue=256;pack.dstNzNStride=1;pack.dstNzC0Stride=32;
            const uint64_t src=static_cast<uint64_t>(begin)*256;
            DataCopy(l1a,q[src],pack);
            DataCopy(l1a[128],k[src],pack);
            // True GM prefix uses the padded N stride in L1, as in the component.
            Nd2NzParams prefix{};prefix.ndNum=1;prefix.nValue=end;prefix.dValue=256;
            prefix.srcDValue=256;prefix.dstNzNStride=1;prefix.dstNzC0Stride=n;
            DataCopy(l1b,Gm<float>(a_.workspace+base+record_.kMinus+minusRows*1024),prefix);
            CopiesReady(0);
            WaitFlag<HardEvent::FIX_M>(cFree_);
            WaitFlag<HardEvent::M_MTE1>(abFree_[0]);
            auto A=la_.Get<float>(),B=lb_.Get<float>(),C=lc_.Get<float>();
            LoadData2DParams ap{};ap.repeatTimes=32;ap.srcStride=2;
            LoadData(A,l1a,ap);LoadData(A[4096],l1a[128],ap);
            LoadData2DParams bp{};bp.repeatTimes=2*n;bp.srcStride=1;LoadData(B,l1b,bp);
            SetFlag<HardEvent::MTE1_MTE2>(adaptiveL1Free_);LoadsReady();
            MmadParams mm{};mm.m=32;mm.n=n;mm.k=256;mm.cmatrixInitVal=true;
            Mmad(C,A,B,mm);SetFlag<HardEvent::M_MTE1>(abFree_[0]);MatrixReady();
            const uint64_t raw=base+record_.raw+RawBand(begin/16)+uint64_t(begin%16)*64*4;
            auto fp=FixpipeParamsV220(n,len,32,64,false);fp.quantPre=QuantMode_t::NoQuant;
            Fixpipe<float,float,CFG_ROW_MAJOR>(Gm<float>(a_.workspace+raw),C,fp);
            Fixpipe<float,float,CFG_ROW_MAJOR>(Gm<float>(a_.workspace+raw+16*64*4),C[256],fp);
            SetFlag<HardEvent::FIX_M>(cFree_);minusRows+=end;begin=end;
        }
    }
public:
    __aicore__ inline CubeStage(const PrepareKernelArgs &a,TPipe &pipe)
        :a_(a),pipe_(pipe),record_(RecordFor(a.tiling.seqLen)) {}
    __aicore__ inline void Init() {
        SetHF32Mode(HF32Mode::DISABLE);
        pipe_.InitBuffer(l1_,384*KiB);
        pipe_.InitBuffer(la_,32*KiB);
        pipe_.InitBuffer(lb_,64*KiB);
        pipe_.InitBuffer(lc_,64*KiB);
        for(uint32_t i=0;i<2;++i) {
            copyReady_[i]=pipe_.AllocEventID<HardEvent::MTE2_MTE1>();
            abFree_[i]=pipe_.AllocEventID<HardEvent::M_MTE1>();
            SetFlag<HardEvent::M_MTE1>(abFree_[i]);
        }
        adaptiveL1Free_=pipe_.AllocEventID<HardEvent::MTE1_MTE2>();
        SetFlag<HardEvent::MTE1_MTE2>(adaptiveL1Free_);
        loadReady_=pipe_.AllocEventID<HardEvent::MTE1_M>();
        matrixReady_=pipe_.AllocEventID<HardEvent::M_FIX>();
        cFree_=pipe_.AllocEventID<HardEvent::FIX_M>();
        SetFlag<HardEvent::FIX_M>(cFree_);
    }
    __aicore__ inline void Scores(const Work &work,uint32_t lane,uint32_t slot) {
        const uint64_t base=Base(slot,lane);
        // Isolated control exception: exactly two uint32/8B per active head/work.
        // The64B cache line contains no additional scalar-readable fields.
        auto control=Gm<uint32_t>(a_.workspace+base+record_.control);
        DataCacheCleanAndInvalid<uint32_t,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(control);
        const uint32_t lo=control.GetValue(0),hi=control.GetValue(1);
        const uint64_t mask=(static_cast<uint64_t>(hi)<<32)|lo;
        if(mask){AdaptiveScores(lane,slot,mask);return;}
        PublishCache(Gm<uint8_t>(a_.workspace+base));
        auto q=Gm<float>(a_.workspace+base+record_.qPlus);
        auto k=Gm<float>(a_.workspace+base+record_.kPlus);
        auto l1a=L1(lane,0);
        auto l1b=L1(lane,32*KiB);
        for(uint32_t band=0;band<4;++band) {
            const uint32_t n=16*(band+1);
            // Mainline K128's one-MMAD-per-band score extends to K256:
            // A is 32x256 (32 KiB), B is N64x256 (at most 64 KiB).
            // Both sources fit the existing L0 banks, and full K accumulates
            // in L0C without an extra partial-sum relay or bank reuse.
            // Physical A32 NZ layout is independent of the true row count.
            Nd2NzParams pack{};pack.ndNum=1;pack.nValue=16;pack.dValue=256;
            pack.srcDValue=256;pack.dstNzNStride=1;pack.dstNzC0Stride=32;
            const uint64_t src=static_cast<uint64_t>(band)*16*256;
            WaitFlag<HardEvent::MTE1_MTE2>(adaptiveL1Free_);
            DataCopy(l1a,q[src],pack);
            DataCopy(l1a[128],k[src],pack);
            const uint64_t minus=record_.kMinus+
                4ULL*16*(band*(band+1)/2)*256;
            CopyNz(l1b,Gm<float>(a_.workspace+base+minus),n,256,256);
            CopiesReady(0);
            WaitFlag<HardEvent::FIX_M>(cFree_);
            WaitFlag<HardEvent::M_MTE1>(abFree_[0]);
            LoadData2DParams aPack{};
            aPack.repeatTimes=32;aPack.srcStride=2;
            auto A=la_.Get<float>();
            LoadData(A,l1a,aPack);
            LoadData(A[4096],l1a[128],aPack);
            LoadData2DParams bPack{};
            bPack.repeatTimes=2*n;bPack.srcStride=1;
            auto B=lb_.Get<float>();
            LoadData(B,l1b,bPack);
            SetFlag<HardEvent::MTE1_MTE2>(adaptiveL1Free_);
            LoadsReady();
            MmadParams mm{};mm.m=32;mm.n=n;mm.k=256;
            mm.cmatrixInitVal=true;
            auto C=lc_.Get<float>();
            Mmad(C,A,B,mm);
            SetFlag<HardEvent::M_MTE1>(abFree_[0]);
            MatrixReady();
            auto fp=FixpipeParamsV220(n,32,32,64,false);
            fp.quantPre=QuantMode_t::NoQuant;
            auto raw=Gm<float>(a_.workspace+base+record_.raw+band*8*KiB);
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
            CopyNz(L1(lane,0),Gm<float>(a_.workspace+base+record_.rhsK),64,256,256);
            CopyNz(L1(lane,64*KiB),Gm<float>(a_.workspace+base+record_.rhsV),64,256,256);
        }
    }
    __aicore__ inline void Inverse(const Work &work,uint32_t slot) {
        for(uint32_t lane=0;lane<2;++lane) {
            if(!work.active[lane])continue;
            const uint64_t base=Base(slot,lane);
            auto p=Gm<float>(a_.workspace+base+record_.p);
            auto x=Gm<float>(a_.workspace+base+record_.x);
            CopyNz(L1(lane,144*KiB),
                   Gm<float>(a_.workspace+base+record_.identity),64,64,64);
            CopyNz(L1(lane,160*KiB),p,64,64,64);
            CopyNz(L1(lane,128*KiB),x,64,64,64);
        }
        CopiesReady(0);
        // Full 64x64 polynomial establishes the complete normal-path inverse
        // before W/U. Packed 16-leaf/32-64 merge reduction is the next
        // performance change; it must preserve this FP32 result.
        // A full 64-row strict lower triangle has record_.p^64=0. Five squarings
        // (record_.p^2..record_.p^32) are required; the three-round leaf schedule is only
        // sufficient after isolating independent 16-row diagonal leaves.
        uint32_t power=160*KiB;
        for(uint32_t round=0;round<5;++round) {
            ProductPair(work,slot,power,power,record_.relay0,false,false);
            const uint32_t nextPower=power==160*KiB?176*KiB:160*KiB;
            for(uint32_t lane=0;lane<2;++lane) {
                if(!work.active[lane])continue;
                auto squared=Gm<float>(a_.workspace+Base(slot,lane)+record_.relay0);
                CopyNz(L1(lane,nextPower),squared,64,64,64);
            }
            CopiesReady(0);
            ProductPair(work,slot,128*KiB,nextPower,record_.relay1,round==4,true);
            for(uint32_t lane=0;lane<2;++lane) {
                if(!work.active[lane])continue;
                CopyNz(L1(lane,128*KiB),
                    Gm<float>(a_.workspace+Base(slot,lane)+record_.relay1),64,64,64);
            }
            CopiesReady(0);
            power=nextPower;
        }
    }
    __aicore__ inline void Wu(const Work &work,uint32_t slot) {
        // record_.x is resident in L1 across all four N128 panels. The caller's
        // Inverse stage must publish complete FP32 record_.x here first.
        for(uint32_t lane=0;lane<2;++lane) {
            if(!work.active[lane])continue;
            WaitFlag<HardEvent::M_MTE1>(abFree_[lane]);
            LoadA64(la_.Get<float>()[lane*4096],L1(lane,128*KiB));
            SetFlag<HardEvent::M_MTE1>(abFree_[lane]);
        }
        LoadsReady();
        const uint64_t outputRows=work.rows;
        for(uint32_t panel=0;panel<4;++panel) {
            const uint32_t column=(panel&1)*128;
            const bool value=panel>=2;
            WaitFlag<HardEvent::FIX_M>(cFree_);
            for(uint32_t lane=0;lane<2;++lane) {
                if(!work.active[lane])continue;
                WaitFlag<HardEvent::M_MTE1>(abFree_[lane]);
                auto B=lb_.Get<float>()[lane*8192];
                LoadWuB(B,L1(lane,value?64*KiB:0),column);
                LoadsReady();
                MmadParams mm{};mm.m=64;mm.n=128;mm.k=64;
                mm.cmatrixInitVal=true;
                Mmad(lc_.Get<float>()[lane*8192],
                     la_.Get<float>()[lane*4096],B,mm);
                SetFlag<HardEvent::M_MTE1>(abFree_[lane]);
            }
            MatrixReady();
            for(uint32_t lane=0;lane<2;++lane) {
                if(!work.active[lane])continue;
                auto fp=FixpipeParamsV220(128,outputRows,64,256,false);
                fp.quantPre=QuantMode_t::NoQuant;
                const uint64_t off=Out(a_.tiling,work,work.head[lane],
                                       a_.tiling.valueHeadNum,256)+column;
                auto dst=Gm<float>(value?a_.u:a_.w,off);
                Fixpipe<float,float,CFG_ROW_MAJOR>(dst,
                    lc_.Get<float>()[lane*8192],fp);
            }
            SetFlag<HardEvent::FIX_M>(cFree_);
        }
        (void)slot;
    }
    __aicore__ inline void RetireRecord() { PipeBarrier<PIPE_ALL>(); }
    __aicore__ inline void Drain() {
        WaitFlag<HardEvent::MTE1_MTE2>(adaptiveL1Free_);
        pipe_.ReleaseEventID<HardEvent::MTE1_MTE2>(adaptiveL1Free_);
        WaitFlag<HardEvent::FIX_M>(cFree_);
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
} // namespace KdaPrepare::Arch22::Sl2
