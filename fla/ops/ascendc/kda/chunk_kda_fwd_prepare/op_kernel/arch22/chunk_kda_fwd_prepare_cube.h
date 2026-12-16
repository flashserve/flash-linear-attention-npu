// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "chunk_kda_fwd_prepare_common.h"

// KV256 Cube stages and the existing two-lane dispatch.
// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause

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
    TEventID copyReady_[2],l1Free_[2],loadReady_,matrixReady_[2],cFree_[2],abFree_[2];

    __aicore__ inline uint64_t Base(uint32_t slot,uint32_t lane) {
        return static_cast<uint64_t>(GetBlockIdx())*(4*record_.bytes)+
               static_cast<uint64_t>(2*slot+lane)*record_.bytes;
    }
    __aicore__ inline LocalTensor<float> L1(uint32_t lane,uint32_t bytes) {
        return l1_.Get<uint8_t>()[lane*192*KiB+bytes].ReinterpretCast<float>();
    }
    __aicore__ inline LocalTensor<float> ScoreL1A(uint32_t bank) {
        return l1_.Get<uint8_t>()[bank*96*KiB].ReinterpretCast<float>();
    }
    __aicore__ inline LocalTensor<float> ScoreL1B(uint32_t bank) {
        return l1_.Get<uint8_t>()[bank*96*KiB+32*KiB].ReinterpretCast<float>();
    }
    __aicore__ inline void CopiesReady(uint32_t bank) {
        SetFlag<HardEvent::MTE2_MTE1>(copyReady_[bank]);
        WaitFlag<HardEvent::MTE2_MTE1>(copyReady_[bank]);
    }
    __aicore__ inline void LoadsReady() {
        SetFlag<HardEvent::MTE1_M>(loadReady_);WaitFlag<HardEvent::MTE1_M>(loadReady_);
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
    __aicore__ inline void LoadScoreBand(uint64_t base,uint32_t band,uint32_t bank) {
        auto q=Gm<float>(a_.workspace+base+record_.qPlus);
        auto k=Gm<float>(a_.workspace+base+record_.kPlus);
        auto l1a=ScoreL1A(bank);
        auto l1b=ScoreL1B(bank);
        const uint32_t n=16*(band+1);
        Nd2NzParams pack{};pack.ndNum=1;pack.nValue=16;pack.dValue=256;
        pack.srcDValue=256;pack.dstNzNStride=1;pack.dstNzC0Stride=32;
        const uint64_t src=static_cast<uint64_t>(band)*16*256;
        WaitFlag<HardEvent::MTE1_MTE2>(l1Free_[bank]);
        DataCopy(l1a,q[src],pack);
        DataCopy(l1a[128],k[src],pack);
        const uint64_t minus=record_.kMinus+4ULL*16*(band*(band+1)/2)*256;
        CopyNz(l1b,Gm<float>(a_.workspace+base+minus),n,256,256);
        SetFlag<HardEvent::MTE2_MTE1>(copyReady_[bank]);
    }
    __aicore__ inline void LoadAdaptiveTile(uint64_t base,uint32_t begin,uint32_t end,
                                            uint64_t minusRows,uint32_t bank) {
        auto q=Gm<float>(a_.workspace+base+record_.qPlus);
        auto k=Gm<float>(a_.workspace+base+record_.kPlus);
        auto l1a=ScoreL1A(bank);
        auto l1b=ScoreL1B(bank);
        const uint32_t len=end-begin,n=((end+15)/16)*16;
        WaitFlag<HardEvent::MTE1_MTE2>(l1Free_[bank]);
        if(len<16 || end<n) {
            if(len<16) {
                InitConstValueParams<float> z(1,1024,0,0.0F);
                InitConstValue(l1a,z);
            }
            if(end<n) {
                InitConstValueParams<float> z(1,static_cast<uint16_t>(n*32),0,0.0F);
                InitConstValue(l1b,z);
            }
            PipeBarrier<PIPE_MTE2>();
        }
        Nd2NzParams pack{};pack.ndNum=1;pack.nValue=len;pack.dValue=256;
        pack.srcDValue=256;pack.dstNzNStride=1;pack.dstNzC0Stride=32;
        const uint64_t src=static_cast<uint64_t>(begin)*256;
        DataCopy(l1a,q[src],pack);
        DataCopy(l1a[128],k[src],pack);
        Nd2NzParams prefix{};prefix.ndNum=1;prefix.nValue=end;prefix.dValue=256;
        prefix.srcDValue=256;prefix.dstNzNStride=1;prefix.dstNzC0Stride=n;
        DataCopy(l1b,Gm<float>(a_.workspace+base+record_.kMinus+minusRows*1024),prefix);
        SetFlag<HardEvent::MTE2_MTE1>(copyReady_[bank]);
    }
    __aicore__ inline void AdaptiveScores(uint32_t lane,uint32_t slot,uint64_t mask) {
        const uint64_t base=Base(slot,lane);
        uint32_t begins[64],ends[64];
        uint64_t mrows[64];
        uint32_t count=0,curBegin=0;uint64_t curMinus=0;
        for(uint32_t last=0;last<64;++last) {
            if(!(mask&(uint64_t{1}<<last)))continue;
            begins[count]=curBegin;
            ends[count]=last+1;
            mrows[count]=curMinus;
            curMinus+=last+1;
            curBegin=last+1;
            ++count;
        }
        if(count==0)return;
        LoadAdaptiveTile(base,begins[0],ends[0],mrows[0],0);
        for(uint32_t idx=0;idx<count;++idx) {
            const uint32_t bank=idx&1,cSlot=idx&1;
            if(idx+1<count) {
                LoadAdaptiveTile(base,begins[idx+1],ends[idx+1],mrows[idx+1],(idx+1)&1);
            }
            const uint32_t begin=begins[idx],end=ends[idx],len=end-begin,n=((end+15)/16)*16;
            WaitFlag<HardEvent::MTE2_MTE1>(copyReady_[bank]);
            WaitFlag<HardEvent::FIX_M>(cFree_[cSlot]);
            WaitFlag<HardEvent::M_MTE1>(abFree_[0]);
            WaitFlag<HardEvent::M_MTE1>(abFree_[1]);
            auto l1a=ScoreL1A(bank),l1b=ScoreL1B(bank);
            auto A=la_.Get<float>(),B=lb_.Get<float>(),C=lc_.Get<float>()[cSlot*4096];
            LoadData2DParams ap{};ap.repeatTimes=32;ap.srcStride=2;
            LoadData(A,l1a,ap);LoadData(A[4096],l1a[128],ap);
            LoadData2DParams bp{};bp.repeatTimes=2*n;bp.srcStride=1;LoadData(B,l1b,bp);
            SetFlag<HardEvent::MTE1_MTE2>(l1Free_[bank]);
            LoadsReady();
            MmadParams mm{};mm.m=32;mm.n=n;mm.k=256;mm.cmatrixInitVal=true;
            Mmad(C,A,B,mm);
            SetFlag<HardEvent::M_MTE1>(abFree_[0]);
            SetFlag<HardEvent::M_MTE1>(abFree_[1]);
            SetFlag<HardEvent::M_FIX>(matrixReady_[cSlot]);
            WaitFlag<HardEvent::M_FIX>(matrixReady_[cSlot]);
            const uint64_t raw=base+record_.raw+RawBand(begin/16)+uint64_t(begin%16)*64*4;
            auto fp=FixpipeParamsV220(n,len,32,64,false);fp.quantPre=QuantMode_t::NoQuant;
            Fixpipe<float,float,CFG_ROW_MAJOR>(Gm<float>(a_.workspace+raw),C,fp);
            Fixpipe<float,float,CFG_ROW_MAJOR>(Gm<float>(a_.workspace+raw+16*64*4),C[256],fp);
            SetFlag<HardEvent::FIX_M>(cFree_[cSlot]);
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
            l1Free_[i]=pipe_.AllocEventID<HardEvent::MTE1_MTE2>();
            abFree_[i]=pipe_.AllocEventID<HardEvent::M_MTE1>();
            matrixReady_[i]=pipe_.AllocEventID<HardEvent::M_FIX>();
            cFree_[i]=pipe_.AllocEventID<HardEvent::FIX_M>();
            SetFlag<HardEvent::MTE1_MTE2>(l1Free_[i]);
            SetFlag<HardEvent::M_MTE1>(abFree_[i]);
            SetFlag<HardEvent::FIX_M>(cFree_[i]);
        }
        loadReady_=pipe_.AllocEventID<HardEvent::MTE1_M>();
    }
    __aicore__ inline void Scores(uint32_t lane,uint32_t slot) {
        const uint64_t base=Base(slot,lane);
        auto control=Gm<uint32_t>(a_.workspace+base+record_.control);
        DataCacheCleanAndInvalid<uint32_t,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(control);
        const uint32_t lo=control.GetValue(0),hi=control.GetValue(1);
        const uint64_t mask=(static_cast<uint64_t>(hi)<<32)|lo;
        if(mask){AdaptiveScores(lane,slot,mask);return;}
        LoadScoreBand(base,0,0);
        const uint32_t maxBands=(a_.tiling.chunkSize?a_.tiling.chunkSize:64U)/16U;
        for(uint32_t band=0;band<maxBands;++band) {
            const uint32_t bank=band&1,cSlot=band&1;
            if(band+1<maxBands)LoadScoreBand(base,band+1,(band+1)&1);
            const uint32_t n=16*(band+1);
            WaitFlag<HardEvent::MTE2_MTE1>(copyReady_[bank]);
            WaitFlag<HardEvent::FIX_M>(cFree_[cSlot]);
            WaitFlag<HardEvent::M_MTE1>(abFree_[0]);
            WaitFlag<HardEvent::M_MTE1>(abFree_[1]);
            auto l1a=ScoreL1A(bank),l1b=ScoreL1B(bank);
            LoadData2DParams aPack{};aPack.repeatTimes=32;aPack.srcStride=2;
            auto A=la_.Get<float>();
            LoadData(A,l1a,aPack);
            LoadData(A[4096],l1a[128],aPack);
            LoadData2DParams bPack{};bPack.repeatTimes=2*n;bPack.srcStride=1;
            auto B=lb_.Get<float>();
            LoadData(B,l1b,bPack);
            SetFlag<HardEvent::MTE1_MTE2>(l1Free_[bank]);
            LoadsReady();
            MmadParams mm{};mm.m=32;mm.n=n;mm.k=256;mm.cmatrixInitVal=true;
            auto C=lc_.Get<float>()[cSlot*4096];
            Mmad(C,A,B,mm);
            SetFlag<HardEvent::M_MTE1>(abFree_[0]);
            SetFlag<HardEvent::M_MTE1>(abFree_[1]);
            SetFlag<HardEvent::M_FIX>(matrixReady_[cSlot]);
            WaitFlag<HardEvent::M_FIX>(matrixReady_[cSlot]);
            auto fp=FixpipeParamsV220(n,32,32,64,false);
            fp.quantPre=QuantMode_t::NoQuant;
            auto raw=Gm<float>(a_.workspace+base+record_.raw+band*8*KiB);
            Fixpipe<float,float,CFG_ROW_MAJOR>(raw,C,fp);
            SetFlag<HardEvent::FIX_M>(cFree_[cSlot]);
        }
    }
    __aicore__ inline void InputFree() {
        // Retire both Score L1 banks before PreloadRhs reuses L1.
        WaitFlag<HardEvent::MTE1_MTE2>(l1Free_[0]);
        WaitFlag<HardEvent::MTE1_MTE2>(l1Free_[1]);
    }
    __aicore__ inline void PreloadRhs(const Work &work,uint32_t slot) {
        for(uint32_t lane=0;lane<2;++lane) {
            if(!work.active[lane])continue;
            const uint64_t base=Base(slot,lane);
            CopyNz(L1(lane,0),Gm<float>(a_.workspace+base+record_.rhsK),64,256,256);
            CopyNz(L1(lane,64*KiB),Gm<float>(a_.workspace+base+record_.rhsV),64,256,256);
        }
    }
    __aicore__ inline void LoadInverse(const Work &work,uint32_t slot) {
        // Exact FP32 inverse (I - P)^{-1} is solved in UB by Vector::Lower.
        // Only load record_.x into L1 alongside the in-flight PreloadRhs copies.
        for(uint32_t lane=0;lane<2;++lane) {
            if(!work.active[lane])continue;
            CopyNz(L1(lane,128*KiB),Gm<float>(a_.workspace+Base(slot,lane)+record_.x),64,64,64);
        }
        CopiesReady(0);
    }
    __aicore__ inline void Wu(const Work &work) {
        // Retire both L0C banks from Scores before Wu uses the full 64 KiB L0C (2x32 KiB).
        WaitFlag<HardEvent::FIX_M>(cFree_[0]);
        WaitFlag<HardEvent::FIX_M>(cFree_[1]);
        for(uint32_t lane=0;lane<2;++lane) {
            if(!work.active[lane])continue;
            WaitFlag<HardEvent::M_MTE1>(abFree_[lane]);
            LoadA64(la_.Get<float>()[lane*4096],L1(lane,128*KiB));
        }
        PipeBarrier<PIPE_MTE1>();
        const uint64_t outputRows=work.rows;
        for(uint32_t panel=0;panel<4;++panel) {
            const uint32_t column=(panel&1)*128;
            const bool value=panel>=2;
            for(uint32_t lane=0;lane<2;++lane) {
                if(!work.active[lane])continue;
                if(panel>0) {
                    WaitFlag<HardEvent::FIX_M>(cFree_[lane]);
                    WaitFlag<HardEvent::M_MTE1>(abFree_[lane]);
                }
                auto B=lb_.Get<float>()[lane*8192];
                LoadWuB(B,L1(lane,value?64*KiB:0),column);
                LoadsReady();
                MmadParams mm{};mm.m=64;mm.n=128;mm.k=64;
                mm.cmatrixInitVal=true;
                Mmad(lc_.Get<float>()[lane*8192],
                     la_.Get<float>()[lane*4096],B,mm);
                SetFlag<HardEvent::M_MTE1>(abFree_[lane]);
                SetFlag<HardEvent::M_FIX>(matrixReady_[lane]);
                WaitFlag<HardEvent::M_FIX>(matrixReady_[lane]);
                auto fp=FixpipeParamsV220(128,outputRows,64,256,false);
                fp.quantPre=QuantMode_t::NoQuant;
                const uint64_t off=Out(a_.tiling,work,work.head[lane],
                                       a_.tiling.valueHeadNum,256)+column;
                auto dst=Gm<float>(value?a_.u:a_.w,off);
                Fixpipe<float,float,CFG_ROW_MAJOR>(dst,
                    lc_.Get<float>()[lane*8192],fp);
                SetFlag<HardEvent::FIX_M>(cFree_[lane]);
            }
        }
        // Re-arm cFree_ for any inactive lane (strictly ordered M -> FIX after entry WaitFlag).
        for(uint32_t lane=0;lane<2;++lane) {
            if(work.active[lane])continue;
            SetFlag<HardEvent::M_FIX>(matrixReady_[lane]);
            WaitFlag<HardEvent::M_FIX>(matrixReady_[lane]);
            SetFlag<HardEvent::FIX_M>(cFree_[lane]);
        }
        SetFlag<HardEvent::MTE1_MTE2>(l1Free_[0]);
        SetFlag<HardEvent::MTE1_MTE2>(l1Free_[1]);
    }
    __aicore__ inline void ReleaseEmptyWork() {
        SetFlag<HardEvent::MTE1_MTE2>(l1Free_[0]);
        SetFlag<HardEvent::MTE1_MTE2>(l1Free_[1]);
    }
    __aicore__ inline void Drain() {
        for(uint32_t i=0;i<2;++i) {
            WaitFlag<HardEvent::MTE1_MTE2>(l1Free_[i]);
            WaitFlag<HardEvent::FIX_M>(cFree_[i]);
            WaitFlag<HardEvent::M_MTE1>(abFree_[i]);
            pipe_.ReleaseEventID<HardEvent::MTE2_MTE1>(copyReady_[i]);
            pipe_.ReleaseEventID<HardEvent::MTE1_MTE2>(l1Free_[i]);
            pipe_.ReleaseEventID<HardEvent::M_MTE1>(abFree_[i]);
            pipe_.ReleaseEventID<HardEvent::M_FIX>(matrixReady_[i]);
            pipe_.ReleaseEventID<HardEvent::FIX_M>(cFree_[i]);
        }
        pipe_.ReleaseEventID<HardEvent::MTE1_M>(loadReady_);
    }
};
} // namespace KdaPrepare::Arch22::Sl2

namespace KdaPrepare::Arch22::Sl2 {
using namespace AscendC;
template<class VectorStage,class CubeStage>
class Pipeline {
    const PrepareKernelArgs &args_;
    const RecordLayout record_;
    uint32_t core_;
    VectorStage &vector_;
    CubeStage &cube_;
public:
    __aicore__ inline Pipeline(const PrepareKernelArgs &args,
                               VectorStage &vector,CubeStage &cube)
        :args_(args),record_(RecordFor(args.tiling.seqLen)),core_(GetBlockIdx()),vector_(vector),cube_(cube) {}

    __aicore__ inline void RunVector() {
        core_=GetBlockIdx()/GetSubBlockNum();
        if(core_>=args_.tiling.usedCoreNum)return;
        const uint32_t lane=GetSubBlockIdx();
        uint32_t generation=0;
        for(uint64_t job=core_;job<WorkCount(args_.tiling);
            job+=args_.tiling.usedCoreNum,++generation) {
            const uint32_t slot=generation&1;
            const Work work=Describe(args_,job);
            CrossCoreWaitFlag<0x2,PIPE_MTE3>(6+slot); // record credit
            if(work.rows && work.active[lane])vector_.Prepare(work,lane,slot);
            if(work.rows && work.active[lane])
                PublishCache(Gm<uint8_t>(args_.workspace+
                    static_cast<uint64_t>(core_)*(4*record_.bytes)+
                    static_cast<uint64_t>(2*slot+lane)*record_.bytes));
            CrossCoreSetFlag<0x2,PIPE_MTE3>(slot); // both AIV payloads join
            if(work.rows && work.active[lane])vector_.Rhs(work,lane,slot);
            CrossCoreSetFlag<0x2,PIPE_MTE3>(8+slot);
            CrossCoreWaitFlag<0x2,PIPE_MTE2>(2+slot); // score raw ready
            if(work.rows && work.active[lane])vector_.Lower(work,lane,slot);
            if(work.rows && work.active[lane])
                PublishCache(Gm<uint8_t>(args_.workspace+
                    static_cast<uint64_t>(core_)*(4*record_.bytes)+
                    static_cast<uint64_t>(2*slot+lane)*record_.bytes));
            CrossCoreSetFlag<0x2,PIPE_MTE3>(4+slot); // raw result free
        }
        CrossCoreWaitFlag<0x2,PIPE_MTE3>(6);
        CrossCoreWaitFlag<0x2,PIPE_MTE3>(7);
        vector_.Drain();
    }

    __aicore__ inline void RunCube() {
        if(core_>=args_.tiling.usedCoreNum)return;
        CrossCoreSetFlag<0x2,PIPE_FIX>(6);
        CrossCoreSetFlag<0x2,PIPE_FIX>(7);
        uint32_t generation=0;
        for(uint64_t job=core_;job<WorkCount(args_.tiling);
            job+=args_.tiling.usedCoreNum,++generation) {
            const uint32_t slot=generation&1;
            const Work work=Describe(args_,job);
            CrossCoreWaitFlag<0x2,PIPE_MTE2>(slot);
            if(work.rows) {
                if(work.active[0])cube_.Scores(0,slot);
                if(work.active[1])cube_.Scores(1,slot);
            }
            cube_.InputFree();
            CrossCoreSetFlag<0x2,PIPE_FIX>(2+slot);
            CrossCoreWaitFlag<0x2,PIPE_MTE2>(8+slot);
            if(work.rows)cube_.PreloadRhs(work,slot);
            CrossCoreWaitFlag<0x2,PIPE_MTE2>(4+slot);
            if(work.rows) {
                cube_.LoadInverse(work,slot);
                cube_.Wu(work);
            } else {
                cube_.ReleaseEmptyWork();
            }
            CrossCoreSetFlag<0x2,PIPE_FIX>(6+slot);
        }
        cube_.Drain();
    }
};
} // namespace KdaPrepare::Arch22::Sl2

namespace KdaPrepare::Arch22::Sl2 {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && !defined(ASCENDC_CPU_DEBUG)
// Share code across keys, but keep AIC and AIV symbols distinct at link time.
template <class InputT, class GateT, class BetaT, int32_t CoreType = g_coreType>
__aicore__ __attribute__((noinline))
#else
template <class InputT, class GateT, class BetaT>
__aicore__ inline
#endif
void Run(const PrepareKernelArgs &args) {
    AscendC::TPipe pipe;
    VectorStage<InputT,GateT,BetaT> vector(args,pipe);
    CubeStage cube(args,pipe);
    Pipeline<VectorStage<InputT,GateT,BetaT>,CubeStage> pipeline(args,vector,cube);
    if ASCEND_IS_AIV {
        vector.Init();
        pipeline.RunVector();
    } else {
        cube.Init();
        pipeline.RunCube();
    }
}
} // namespace KdaPrepare::Arch22::Sl2

namespace KdaPrepare::Arch22 {
constexpr FixpipeConfig NzOutput={CO2Layout::NZ,false};
template<uint32_t Norm,uint32_t Gate> class Cube {
    const PrepareKernelArgs &a_;const LegacyRecord record_;TPipe *pipe_;uint32_t core_,slot_;bool identityReady_[2],leafFast_[2];Work w_;
    TBuf<TPosition::A1> l1_;TBuf<TPosition::A2> la_;
    TBuf<TPosition::B2> lb_;TBuf<TPosition::CO1> lc_;
    TEventID copyReady_,loadReady_,abFree_[2],matrixReady_,cFree_,l1Ready_,laneFree_[2],scoreReleased_;
    __aicore__ inline LocalTensor<bfloat16_t> L1(uint32_t lane,uint32_t bytes=0) {
        return l1_.Get<uint8_t>()[lane*L1LaneBytes+bytes].ReinterpretCast<bfloat16_t>();
    }
    __aicore__ inline void CopyNz(LocalTensor<bfloat16_t> dst,GlobalTensor<bfloat16_t> src,
        uint32_t rows,uint32_t columns,uint32_t pitch=64) {
        Nd2NzParams p{};p.ndNum=1;p.nValue=rows;p.dValue=columns;p.srcDValue=columns;
        p.dstNzNStride=1;p.dstNzC0Stride=pitch;DataCopy(dst,src,p);
    }
    __aicore__ inline void CopiesReady() {
        SetFlag<HardEvent::MTE2_MTE1>(copyReady_);WaitFlag<HardEvent::MTE2_MTE1>(copyReady_);
    }
    __aicore__ inline void LoadsReady() {
        SetFlag<HardEvent::MTE1_M>(loadReady_);WaitFlag<HardEvent::MTE1_M>(loadReady_);
    }
    __aicore__ inline void MatrixReady() {
        SetFlag<HardEvent::M_FIX>(matrixReady_);WaitFlag<HardEvent::M_FIX>(matrixReady_);
    }
    __aicore__ inline void LoadA(LocalTensor<bfloat16_t> dst,LocalTensor<bfloat16_t> src,
        uint32_t rows,uint32_t depth,uint32_t row=0,uint32_t column=0) {
        LoadData2DParams p{};p.repeatTimes=depth/16;p.srcStride=4;
        for(uint32_t r=0;r<rows/16;++r)
            LoadData(dst[r*(depth/16)*256],src[column*64+(row+16*r)*16],p);
    }
    __aicore__ inline void LoadB(LocalTensor<bfloat16_t> dst,LocalTensor<bfloat16_t> src,
        uint32_t columns,uint32_t depth,uint32_t sourceWidth,
        uint32_t row=0,uint32_t column=0) {
        LoadData3DParamsV2<bfloat16_t> p{};
        p.l1H=1;p.l1W=64;p.channelSize=sourceWidth;
        p.kExtension=columns;p.mExtension=depth;p.kStartPt=column;p.mStartPt=row;
        p.strideW=1;p.strideH=1;p.filterW=1;p.filterH=1;
        p.dilationFilterW=1;p.dilationFilterH=1;p.enTranspose=true;
        LoadData(dst,src,p);
    }
    __aicore__ inline void FixedScores(uint32_t lane,uint64_t base) {
        auto payload=Gm<bfloat16_t>(a_.workspace+base);
        auto zero=Gm<bfloat16_t>(a_.workspace+base+record_.zero);
        auto A=la_.Get<bfloat16_t>(),B=lb_.Get<bfloat16_t>();auto C=lc_.Get<float>();
        uint32_t minusRows=0;
        for(uint32_t begin=0;begin<w_.rows;begin+=8) {
            const uint32_t end=w_.rows-begin<8?w_.rows:begin+8,len=end-begin,n=((end+15)/16)*16;
            CopyNz(L1(lane),zero,16,128,16);
            CopyNz(L1(lane,0x1000),zero,16,128,16);
            CopyNz(L1(lane,0x2000),zero,n,128,n);PipeBarrier<PIPE_MTE2>();
            CopyNz(L1(lane),payload[begin*128],len,128,16);
            CopyNz(L1(lane,0x1000),payload[8192+begin*128],len,128,16);
            CopyNz(L1(lane,0x2000),payload[16384+minusRows*128],end,128,n);
            CopiesReady();WaitFlag<HardEvent::M_MTE1>(abFree_[0]);
            LoadData2DParams qa{};qa.repeatTimes=8;qa.srcStride=1;
            LoadData(A,L1(lane),qa);LoadData(A[2048],L1(lane,0x1000),qa);
            LoadData2DParams kb{};kb.repeatTimes=n/2;kb.srcStride=1;
            LoadData(B,L1(lane,0x2000),kb);
            // Local unseeded pair: retire the last L1 reader before a later
            // group covers these bytes. Original final pair stays in Process.
            SetFlag<HardEvent::MTE1_MTE2>(scoreReleased_);
            WaitFlag<HardEvent::MTE1_MTE2>(scoreReleased_);LoadsReady();
            WaitFlag<HardEvent::FIX_M>(cFree_);
            MmadParams mm{};mm.m=32;mm.n=n;mm.k=128;mm.cmatrixInitVal=true;
            Mmad(C,A,B,mm);SetFlag<HardEvent::M_MTE1>(abFree_[0]);MatrixReady();
            const uint32_t writeRows=end==w_.rows && w_.rows%16?16-begin%16:len;
            const uint64_t raw=base+record_.raw+uint64_t(begin/16)*8192+uint64_t(begin%16)*64*4;
            auto fp=FixpipeParamsV220(n,writeRows,32,64,false);fp.quantPre=QuantMode_t::NoQuant;
            Fixpipe<float,float,CFG_ROW_MAJOR>(Gm<float>(a_.workspace+raw),C,fp);
            Fixpipe<float,float,CFG_ROW_MAJOR>(Gm<float>(a_.workspace+raw+16*64*4),C[256],fp);
            SetFlag<HardEvent::FIX_M>(cFree_);minusRows+=end;
        }
    }
    __aicore__ inline void Scores(uint32_t lane) {
        WaitFlag<HardEvent::MTE1_MTE2>(laneFree_[lane]);
        uint64_t base=GmLane(core_,slot_,lane,record_);auto payload=Gm<bfloat16_t>(a_.workspace+base);
        if(record_.extended) {
            // Isolated control-only exception: exactly2uint32, never matrix
            // payload scalarization. PAYLOAD has already acquired producer DMA.
            auto control=Gm<uint32_t>(a_.workspace+base+record_.control);
            DataCacheCleanAndInvalid<uint32_t,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(control);
            const uint32_t mode=control.GetValue(0),reserved=control.GetValue(1);
            if(mode==1U && reserved==0U){FixedScores(lane,base);return;}
        }
        PublishCache(payload);uint32_t bands=(w_.rows+15)/16,padded=bands*16;
        CopyNz(L1(lane),payload,padded,128);
        CopyNz(L1(lane,0x4000),payload[8192],padded,128);
        for(uint32_t s=0;s<bands;++s)
            CopyNz(L1(lane,MinusOffset(s)),payload[MinusOffset(s)/2],16*(s+1),128,16*(s+1));
        CopiesReady();auto A=la_.Get<bfloat16_t>(),B=lb_.Get<bfloat16_t>();auto C=lc_.Get<float>();
        for(uint32_t s=0;s<bands;++s) {
            WaitFlag<HardEvent::M_MTE1>(abFree_[0]);
            LoadData2DParams q{};q.repeatTimes=8;q.srcStride=4;
            LoadData(A,L1(lane)[s*256],q);LoadData(A[2048],L1(lane,0x4000)[s*256],q);
            LoadData2DParams k{};k.repeatTimes=8*(s+1);k.srcStride=1;
            LoadData(B,L1(lane,MinusOffset(s)),k);LoadsReady();
            WaitFlag<HardEvent::FIX_M>(cFree_);
            MmadParams mm{};mm.m=32;mm.n=16*(s+1);mm.k=128;mm.cmatrixInitVal=true;
            Mmad(C,A,B,mm);SetFlag<HardEvent::M_MTE1>(abFree_[0]);MatrixReady();
            auto p=FixpipeParamsV220(16*(s+1),32,32,64,false);p.quantPre=QuantMode_t::NoQuant;
            Fixpipe<float,float,CFG_ROW_MAJOR>(Gm<float>(a_.workspace+base+record_.raw,s*2048),C,p);
            SetFlag<HardEvent::FIX_M>(cFree_);
        }
    }
    template<uint32_t Block,bool FastOnly=false> __aicore__ inline void GemmPair(
        uint32_t left,uint32_t right,uint32_t dst,
        uint32_t ar,uint32_t ac,uint32_t br,uint32_t bc,uint32_t cr,uint32_t cc,bool publish) {
        WaitFlag<HardEvent::FIX_M>(cFree_);
        for(uint32_t lane=0;lane<2;++lane) {
            if(!w_.active[lane])continue;
            if constexpr(FastOnly)if(!leafFast_[lane])continue;
            auto A=la_.Get<bfloat16_t>()[lane*8192],B=lb_.Get<bfloat16_t>()[lane*16384];
            auto C=lc_.Get<float>()[lane*4096];
            WaitFlag<HardEvent::M_MTE1>(abFree_[lane]);
            LoadA(A,L1(lane,left),Block,Block,ar,ac);
            LoadB(B,L1(lane,right),Block,Block,64,br,bc);LoadsReady();
            MmadParams mm{};mm.m=Block;mm.n=Block;mm.k=Block;mm.cmatrixInitVal=true;
            Mmad(C,A,B,mm);SetFlag<HardEvent::M_MTE1>(abFree_[lane]);
        }
        MatrixReady();
        for(uint32_t lane=0;lane<2;++lane) {
            if(!w_.active[lane])continue;
            if constexpr(FastOnly)if(!leafFast_[lane])continue;
            auto C=lc_.Get<float>()[lane*4096];
            auto f=FixpipeParamsV220(Block,Block,Block,64,false);f.quantPre=QuantMode_t::F322BF16;
            Fixpipe<bfloat16_t,float,NzOutput>(L1(lane,dst)[cc*64+cr*16],C,f);
            if(publish&&a_.tiling.outputMode!=0&&cr<w_.rows) {
                uint32_t rows=w_.rows-cr<Block?w_.rows-cr:Block;
                auto g=FixpipeParamsV220(Block,rows,Block,64,false);g.quantPre=QuantMode_t::F322BF16;
                uint64_t off=Out(a_.tiling,w_,w_.head[lane],a_.tiling.valueHeadNum,64)+cr*64+cc;
                Fixpipe<bfloat16_t,float,CFG_ROW_MAJOR>(Gm<bfloat16_t>(a_.akk,off),C,g);
            }
        }
        SetFlag<HardEvent::FIX_M>(cFree_);
        SetFlag<HardEvent::FIX_MTE1>(l1Ready_);WaitFlag<HardEvent::FIX_MTE1>(l1Ready_);
    }
    __aicore__ inline void LoadLeafB(LocalTensor<bfloat16_t> dst,LocalTensor<bfloat16_t> src) {
        LoadData2DParams p{};p.repeatTimes=1;p.srcStride=1;p.ifTranspose=true;
        LoadData(dst,src,p);
    }
    __aicore__ inline void PackedLeavesPair(bool square,bool publish) {
        uint32_t depth=square?16:32;
        WaitFlag<HardEvent::FIX_M>(cFree_);
        for(uint32_t lane=0;lane<2;++lane) {
            if(!w_.active[lane] || !leafFast_[lane])continue;
            auto A=la_.Get<bfloat16_t>()[lane*8192],B=lb_.Get<bfloat16_t>()[lane*16384];
            auto C=lc_.Get<float>()[lane*4096];
            WaitFlag<HardEvent::M_MTE1>(abFree_[lane]);
            for(uint32_t leaf=0;leaf<4;++leaf) {
                uint32_t b=leaf*16;
                LoadData2DParams copy{};copy.repeatTimes=square?1:2;copy.srcStride=0;
                LoadData(A[leaf*depth*16],L1(lane,square?Power:X)[b*80],copy);
                if(square)LoadLeafB(B[leaf*256],L1(lane,Power)[b*80]);
                else {
                    LoadLeafB(B[leaf*256],L1(lane,I)[b*80]);
                    LoadLeafB(B[1024+leaf*256],L1(lane,Power)[b*80]);
                }
            }
            LoadsReady();
            MmadParams mm{};mm.m=64;mm.n=64;mm.k=depth;mm.cmatrixInitVal=true;
            Mmad(C,A,B,mm);SetFlag<HardEvent::M_MTE1>(abFree_[lane]);
        }
        // A/B load for lane1 overlaps lane0 MAC; both C banks retire before reuse.
        MatrixReady();
        for(uint32_t lane=0;lane<2;++lane) {
            if(!w_.active[lane] || !leafFast_[lane])continue;
            auto C=lc_.Get<float>()[lane*4096];
            for(uint32_t leaf=0;leaf<4;++leaf) {
                uint32_t b=leaf*16;
                auto f=FixpipeParamsV220(16,16,64,64,false);f.quantPre=QuantMode_t::F322BF16;
                Fixpipe<bfloat16_t,float,NzOutput>(L1(lane,square?Power:X)[b*80],C[b*80],f);
                if(publish&&a_.tiling.outputMode!=0&&b<w_.rows) {
                    uint32_t rows=w_.rows-b<16?w_.rows-b:16;
                    auto g=FixpipeParamsV220(16,rows,64,64,false);g.quantPre=QuantMode_t::F322BF16;
                    uint64_t off=Out(a_.tiling,w_,w_.head[lane],a_.tiling.valueHeadNum,64)+b*65;
                    Fixpipe<bfloat16_t,float,CFG_ROW_MAJOR>(Gm<bfloat16_t>(a_.akk,off),C[b*80],g);
                }
            }
        }
        SetFlag<HardEvent::FIX_M>(cFree_);
        SetFlag<HardEvent::FIX_MTE1>(l1Ready_);WaitFlag<HardEvent::FIX_MTE1>(l1Ready_);
    }
    template<uint32_t Block,bool FastOnly=false> __aicore__ inline void MergePair(uint32_t base) {
        uint32_t lower=base+Block;
        GemmPair<Block,FastOnly>(X,P,Tmp,lower,lower,lower,base,lower,base,false);
        GemmPair<Block,FastOnly>(Tmp,X,X,lower,base,base,base,lower,base,true);
    }
    __aicore__ inline LocalTensor<float> L1Fp32(uint32_t lane,uint32_t offset) {
        return L1(lane,offset).template ReinterpretCast<float>();
    }
    __aicore__ inline void CopySquareFp32(uint32_t lane,uint32_t offset,GlobalTensor<float> src) {
        // Each 16x32 slice is four consecutive 16x8 FP32 fractals, exactly
        // the same Zz order as the former four separate 16x16 squares.
        Nd2NzParams p{};p.ndNum=2;p.nValue=16;p.dValue=32;p.srcDValue=32;
        p.srcNdMatrixStride=512;p.dstNzMatrixStride=512;
        p.dstNzNStride=1;p.dstNzC0Stride=16;
        DataCopy(L1Fp32(lane,offset),src,p);
    }
    __aicore__ inline void LoadSquareAFp32(LocalTensor<float> dst,LocalTensor<float> src) {
        LoadData2DParams p{};p.repeatTimes=8;p.srcStride=1;LoadData(dst,src,p);
    }
    __aicore__ inline void LoadSquareBFp32(LocalTensor<float> dst,LocalTensor<float> src) {
        LoadData2dTransposeParams p{};p.repeatTimes=1;p.srcStride=1;p.dstFracGap=1;
        for(uint32_t row=0;row<2;++row)
            for(uint32_t col=0;col<2;++col)
                LoadDataWithTranspose(dst[row*512+col*128],src[(row*2+col)*256],p);
    }
    template<bool Leaves> __aicore__ inline void MergeFp32Pair() {
        // Each lane keeps distinct A/B/C, L1 and GM banks. Only phase boundaries
        // are shared; the two products and FP32 relays within a head are unchanged.
        MmadParams mm{};mm.m=Leaves?16:32;mm.n=32;mm.k=32;mm.cmatrixInitVal=true;
        WaitFlag<HardEvent::FIX_M>(cFree_);
        for(uint32_t lane=0;lane<2;++lane) {
            if(!w_.active[lane] || leafFast_[lane])continue;
            auto A=la_.Get<float>()[lane*4096],B=lb_.Get<float>()[lane*8192];
            auto C=lc_.Get<float>()[lane*4096];
            WaitFlag<HardEvent::M_MTE1>(abFree_[lane]);
            if constexpr(Leaves) {
                LoadData2DParams p{};p.repeatTimes=2;p.srcStride=1;
                LoadData(A,L1Fp32(lane,FpX0)[768],p);
                LoadData(A[256],L1Fp32(lane,FpX1)[768],p);
            } else LoadSquareAFp32(A,L1Fp32(lane,FpX1));
            LoadSquareBFp32(B,L1Fp32(lane,Leaves?FpP:FpFinalP));LoadsReady();
            Mmad(C,A,B,mm);SetFlag<HardEvent::M_MTE1>(abFree_[lane]);
        }
        MatrixReady();
        for(uint32_t lane=0;lane<2;++lane) {
            if(!w_.active[lane] || leafFast_[lane])continue;
            auto C=lc_.Get<float>()[lane*4096];
            auto f=FixpipeParamsV220(32,Leaves?16:32,Leaves?16:32,32,false);
            f.quantPre=QuantMode_t::NoQuant;
            auto relay=Gm<float>(a_.workspace+GmLane(core_,slot_,lane,record_)+MergeFp32);
            Fixpipe<float,float,CFG_ROW_MAJOR>(relay,C,f);
        }
        // Both FP32 GM producers retire before either DMA consumer. A2/A3
        // cannot directly relay FP32 L0C to L1; do not quantize this boundary.
        PipeBarrier<PIPE_ALL>();
        for(uint32_t lane=0;lane<2;++lane) {
            if(!w_.active[lane] || leafFast_[lane])continue;
            auto relay=Gm<float>(a_.workspace+GmLane(core_,slot_,lane,record_)+MergeFp32);
            if constexpr(Leaves) {
                Nd2NzParams p{};p.ndNum=1;p.nValue=16;p.dValue=32;p.srcDValue=32;
                p.dstNzNStride=1;p.dstNzC0Stride=16;
                DataCopy(L1Fp32(lane,FpT),relay,p);
            } else CopySquareFp32(lane,FpT,relay);
        }
        CopiesReady();
        for(uint32_t lane=0;lane<2;++lane) {
            if(!w_.active[lane] || leafFast_[lane])continue;
            auto A=la_.Get<float>()[lane*4096],B=lb_.Get<float>()[lane*8192];
            auto C=lc_.Get<float>()[lane*4096];
            WaitFlag<HardEvent::M_MTE1>(abFree_[lane]);
            if constexpr(Leaves) {
                LoadData2DParams p{};p.repeatTimes=4;p.srcStride=1;
                LoadData(A,L1Fp32(lane,FpT),p);
                LoadData2dTransposeParams t{};t.repeatTimes=1;t.srcStride=1;t.dstFracGap=1;
                LoadDataWithTranspose(B,L1Fp32(lane,FpX0),t);
                LoadDataWithTranspose(B[128],L1Fp32(lane,FpX0)[256],t);
                LoadDataWithTranspose(B[512],L1Fp32(lane,FpX0)[256],t);
                LoadDataWithTranspose(B[640],L1Fp32(lane,FpX1),t);
            } else {
                LoadSquareAFp32(A,L1Fp32(lane,FpT));
                LoadSquareBFp32(B,L1Fp32(lane,FpX0));
            }
            LoadsReady();Mmad(C,A,B,mm);SetFlag<HardEvent::M_MTE1>(abFree_[lane]);
        }
        MatrixReady();
        for(uint32_t lane=0;lane<2;++lane) {
            if(!w_.active[lane] || leafFast_[lane])continue;
            auto C=lc_.Get<float>()[lane*4096];
            if constexpr(Leaves) {
                auto leaves=Gm<float>(a_.workspace+GmLane(core_,slot_,lane,record_)+DiagFp32);
                for(uint32_t pair=0;pair<2;++pair) {
                    const uint32_t row=pair*32+16,col=pair*32;
                    auto fp=FixpipeParamsV220(16,16,16,16,false);fp.quantPre=QuantMode_t::NoQuant;
                    Fixpipe<float,float,CFG_ROW_MAJOR>(leaves[pair*1024+512],C[pair*256],fp);
                    auto bf=FixpipeParamsV220(16,16,16,64,false);bf.quantPre=QuantMode_t::F322BF16;
                    Fixpipe<bfloat16_t,float,NzOutput>(L1(lane,X)[col*64+row*16],C[pair*256],bf);
                    if(a_.tiling.outputMode!=0 && row<w_.rows) {
                        const uint32_t rows=w_.rows-row<16?w_.rows-row:16;
                        auto g=FixpipeParamsV220(16,rows,16,64,false);g.quantPre=QuantMode_t::F322BF16;
                        const uint64_t off=Out(a_.tiling,w_,w_.head[lane],a_.tiling.valueHeadNum,64)+row*64+col;
                        Fixpipe<bfloat16_t,float,CFG_ROW_MAJOR>(Gm<bfloat16_t>(a_.akk,off),C[pair*256],g);
                    }
                }
            } else {
                auto bf=FixpipeParamsV220(32,32,32,64,false);bf.quantPre=QuantMode_t::F322BF16;
                Fixpipe<bfloat16_t,float,NzOutput>(L1(lane,X)[32*16],C,bf);
                if(a_.tiling.outputMode!=0) {
                    auto g=FixpipeParamsV220(32,w_.rows-32,32,64,false);g.quantPre=QuantMode_t::F322BF16;
                    const uint64_t off=Out(a_.tiling,w_,w_.head[lane],a_.tiling.valueHeadNum,64)+32*64;
                    Fixpipe<bfloat16_t,float,CFG_ROW_MAJOR>(Gm<bfloat16_t>(a_.akk,off),C,g);
                }
            }
        }
        if constexpr(Leaves) {
            PipeBarrier<PIPE_ALL>();
            if(w_.rows>32) {
                for(uint32_t lane=0;lane<2;++lane) {
                    if(!w_.active[lane] || leafFast_[lane])continue;
                    const uint64_t base=GmLane(core_,slot_,lane,record_);
                    auto leaves=Gm<float>(a_.workspace+base+DiagFp32);
                    Nd2NzParams cross{};cross.ndNum=2;cross.nValue=16;cross.dValue=16;cross.srcDValue=16;
                    cross.srcNdMatrixStride=1024;cross.dstNzMatrixStride=1024;
                    cross.dstNzNStride=1;cross.dstNzC0Stride=16;
                    DataCopy(L1Fp32(lane,FpX0)[512],leaves[512],cross);
                }
                CopiesReady();
            }
        }
        SetFlag<HardEvent::FIX_M>(cFree_);
        SetFlag<HardEvent::FIX_MTE1>(l1Ready_);WaitFlag<HardEvent::FIX_MTE1>(l1Ready_);
    }
    __aicore__ inline void PreloadRhs() {
        WaitFlag<HardEvent::MTE1_MTE2>(scoreReleased_);
        // The explicit score-release event retires the final L1 reader. RHS targets overlap old
        // score payload, never resident identity or live inverse matrices.
        for(uint32_t lane=0;lane<2;++lane) {
            if(!w_.active[lane])continue;
            auto source=Gm<bfloat16_t>(a_.workspace+GmLane(core_,slot_,lane,record_));
            CopyNz(L1(lane,L1RhsK),source[record_.rhsK/2],64,128);
            CopyNz(L1(lane,L1RhsV),source[record_.rhsV/2],64,128);
        }
        // MTE2 is ordered. InversePair's CopiesReady covers these copies too;
        // issue them before waiting for Vector's Lower/Aqk publication.
    }
    __aicore__ inline void InversePair() {
        if constexpr(Norm==0 || Gate==0) {
            for(uint32_t lane=0;lane<2;++lane) {
                if(!w_.active[lane])continue;
                auto source=Gm<bfloat16_t>(a_.workspace+GmLane(core_,slot_,lane,record_));
                if constexpr(Gate!=0)CopyNz(L1(lane,P),source[record_.lower/2],64,64);
                CopyNz(L1(lane,X),source[Payload/2],64,64);
            }
            CopiesReady();
        } else {
            // Arch22 CrossCoreWaitFlag blocks all subsequent instructions.
            // Lower-ready already acquires the producer's drained choice store;
            // reading that flag does not require retiring independent RHS DMA.
            for(uint32_t lane=0;lane<2;++lane) {
                leafFast_[lane]=false;
                if(!w_.active[lane])continue;
                const uint64_t base=GmLane(core_,slot_,lane,record_);
                auto choice=Gm<float>(a_.workspace+base+InverseChoice);
                DataCacheCleanAndInvalid<float,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(choice);
                leafFast_[lane]=choice.GetValue(0)==0.0F;
                auto source=Gm<bfloat16_t>(a_.workspace+base);
                if(leafFast_[lane]) {
                    CopyNz(L1(lane,X),source[record_.eye/2],64,64);
                    CopyNz(L1(lane,P),source[record_.lower/2],64,64);
                    CopyNz(L1(lane,Power),source[record_.lower/2],64,64);
                    if(!identityReady_[lane]) {
                        CopyNz(L1(lane,I),source[record_.eye/2],64,64);identityReady_[lane]=true;
                    }
                }
            }
            CopiesReady();
            if(leafFast_[0] || leafFast_[1]) {
                for(uint32_t iteration=0;iteration<4;++iteration) {
                    PackedLeavesPair(false,iteration==3);
                    if(iteration!=3)PackedLeavesPair(true,false);
                }
                if(w_.rows>16)MergePair<16,true>(0);
                if(w_.rows>48)MergePair<16,true>(32);
            }
        }
        if constexpr(Gate!=0)if(w_.rows>32) {
            if constexpr(Norm!=0) {
                if(leafFast_[0] || leafFast_[1])MergePair<32,true>(0);
            } else MergePair<32>(0);
        }
        if constexpr(Norm!=0 && Gate!=0) {
            // Consume the final publication even for an all-fast pair so flags
            // cannot leak across slot generations. Risk relays are read only now.
            CrossCoreWaitFlag<0x2,PIPE_MTE2>(4+slot_);
            bool risk=false;
            for(uint32_t lane=0;lane<2;++lane) {
                if(!w_.active[lane] || leafFast_[lane])continue;
                risk=true;
                const uint64_t base=GmLane(core_,slot_,lane,record_);
                CopyNz(L1(lane,X),Gm<bfloat16_t>(a_.workspace+base+Payload),64,64);
                if(w_.rows>16) {
                    auto squares=Gm<float>(a_.workspace+base+DiagFp32);
                    Nd2NzParams p{};p.ndNum=w_.rows>32?16:12;p.nValue=16;p.dValue=16;p.srcDValue=16;
                    p.srcNdMatrixStride=256;p.dstNzMatrixStride=256;
                    p.dstNzNStride=1;p.dstNzC0Stride=16;
                    DataCopy(L1Fp32(lane,FpX0),squares,p);
                }
            }
            if(risk)CopiesReady();
            if(risk && w_.rows>16)MergeFp32Pair<true>();
            if(risk && w_.rows>32)MergeFp32Pair<false>();
        }
    }
    __aicore__ inline void PreloadWu(uint32_t lane) {
        uint32_t m=((w_.rows+15)/16)*16;
        auto A=la_.Get<bfloat16_t>()[lane*8192];
        auto B=lb_.Get<bfloat16_t>()[lane*16384];
        WaitFlag<HardEvent::M_MTE1>(abFree_[lane]);
        LoadA(A,L1(lane,X),m,m);
        LoadB(B,L1(lane,L1RhsK),128,m,128);
        LoadB(B[8192],L1(lane,L1RhsV),128,m,128);
        SetFlag<HardEvent::MTE1_MTE2>(laneFree_[lane]);
        LoadsReady();
    }
    __aicore__ inline void Wu() {
        uint32_t m=((w_.rows+15)/16)*16;PreloadWu(0);
        for(uint32_t lane=0;lane<2;++lane) {
            if(!w_.active[lane])continue;
            auto A=la_.Get<bfloat16_t>()[lane*8192];
            auto B=lb_.Get<bfloat16_t>()[lane*16384];auto C=lc_.Get<float>();
            WaitFlag<HardEvent::FIX_M>(cFree_);
            MmadParams mm{};mm.m=m;mm.n=128;mm.k=m;mm.cmatrixInitVal=true;
            Mmad(C,A,B,mm);Mmad(C[8192],A,B[8192],mm);
            SetFlag<HardEvent::M_MTE1>(abFree_[lane]);
            // Next head uses distinct A/B banks while this head's MAC is active.
            if(lane==0&&w_.active[1])PreloadWu(1);
            MatrixReady();auto p=FixpipeParamsV220(128,w_.rows,m,128,false);p.quantPre=QuantMode_t::F322BF16;
            uint64_t off=Out(a_.tiling,w_,w_.head[lane],a_.tiling.valueHeadNum,128);
            Fixpipe<bfloat16_t,float,CFG_ROW_MAJOR>(Gm<bfloat16_t>(a_.w,off),C,p);
            Fixpipe<bfloat16_t,float,CFG_ROW_MAJOR>(Gm<bfloat16_t>(a_.u,off),C[8192],p);
            SetFlag<HardEvent::FIX_M>(cFree_);
        }
    }
public:
    __aicore__ inline Cube(const PrepareKernelArgs &a):a_(a),record_(LegacyRecordFor(a.tiling.normMode==1 && a.tiling.gateMode==0)) {}
    __aicore__ inline void Init(const PrepareKernelArgs &a,TPipe *pipe) {
        pipe_=pipe;core_=GetBlockIdx();
        if constexpr(Norm!=0 && Gate!=0)SetHF32Mode(HF32Mode::DISABLE);
        pipe_->InitBuffer(l1_,L1Bytes);pipe_->InitBuffer(la_,0x10000);
        pipe_->InitBuffer(lb_,0x10000);pipe_->InitBuffer(lc_,0x10000);
        copyReady_=pipe_->AllocEventID<HardEvent::MTE2_MTE1>();
        loadReady_=pipe_->AllocEventID<HardEvent::MTE1_M>();
        matrixReady_=pipe_->AllocEventID<HardEvent::M_FIX>();
        cFree_=pipe_->AllocEventID<HardEvent::FIX_M>();
        l1Ready_=pipe_->AllocEventID<HardEvent::FIX_MTE1>();
        scoreReleased_=pipe_->AllocEventID<HardEvent::MTE1_MTE2>();
        for(uint32_t i=0;i<2;++i) {
            identityReady_[i]=false;
            abFree_[i]=pipe_->AllocEventID<HardEvent::M_MTE1>();
            laneFree_[i]=pipe_->AllocEventID<HardEvent::MTE1_MTE2>();
            SetFlag<HardEvent::M_MTE1>(abFree_[i]);SetFlag<HardEvent::MTE1_MTE2>(laneFree_[i]);
        }
        SetFlag<HardEvent::FIX_M>(cFree_);
    }
    __aicore__ inline void Process() {
        if(core_>=a_.tiling.usedCoreNum)return;
        CrossCoreSetFlag<0x2,PIPE_FIX>(6);CrossCoreSetFlag<0x2,PIPE_FIX>(7);
        uint32_t generation=0;
        for(uint64_t job=core_;job<WorkCount(a_.tiling);job+=a_.tiling.usedCoreNum,++generation) {
            uint64_t workJob=job;
            if constexpr(Norm!=0 && Gate!=0)workJob=RotateWork(a_.tiling,job,core_,generation);
            slot_=generation&1;w_=Describe(a_,workJob);
            CrossCoreWaitFlag<0x2,PIPE_MTE2>(slot_);
            if(w_.rows) {
                for(uint32_t lane=0;lane<2;++lane)if(w_.active[lane])Scores(lane);
                // Both lane score leases end before RHS reuses their L1 bytes.
                SetFlag<HardEvent::MTE1_MTE2>(scoreReleased_);
            }
            CrossCoreSetFlag<0x2,PIPE_FIX>(2+slot_);
            CrossCoreWaitFlag<0x2,PIPE_MTE2>(RhsReadyBase+slot_);
            if(w_.rows)PreloadRhs();
            if constexpr(Norm!=0 && Gate!=0)
                CrossCoreWaitFlag<0x2,PIPE_MTE2>(LowerChoiceReadyBase+slot_);
            else CrossCoreWaitFlag<0x2,PIPE_MTE2>(4+slot_);
            if(w_.rows)InversePair();
            else if constexpr(Norm!=0 && Gate!=0)CrossCoreWaitFlag<0x2,PIPE_MTE2>(4+slot_);
            if(w_.rows)Wu();
            CrossCoreSetFlag<0x2,PIPE_FIX>(6+slot_);
        }
        WaitFlag<HardEvent::FIX_M>(cFree_);
        for(uint32_t i=0;i<2;++i) {
            WaitFlag<HardEvent::M_MTE1>(abFree_[i]);WaitFlag<HardEvent::MTE1_MTE2>(laneFree_[i]);
            pipe_->ReleaseEventID<HardEvent::M_MTE1>(abFree_[i]);
            pipe_->ReleaseEventID<HardEvent::MTE1_MTE2>(laneFree_[i]);
        }
        pipe_->ReleaseEventID<HardEvent::MTE2_MTE1>(copyReady_);
        pipe_->ReleaseEventID<HardEvent::MTE1_M>(loadReady_);
        pipe_->ReleaseEventID<HardEvent::M_FIX>(matrixReady_);
        pipe_->ReleaseEventID<HardEvent::FIX_M>(cFree_);
        pipe_->ReleaseEventID<HardEvent::FIX_MTE1>(l1Ready_);
        pipe_->ReleaseEventID<HardEvent::MTE1_MTE2>(scoreReleased_);
    }
};
template<uint32_t Norm,uint32_t Gate,class GateT,class BetaT> __aicore__ inline void Run(const PrepareKernelArgs &a) {
    TPipe pipe;
    if ASCEND_IS_AIV {Vector<Norm,Gate,GateT,BetaT> v(a);v.Init(a,&pipe);v.Process();}
    if ASCEND_IS_AIC {Cube<Norm,Gate> c(a);c.Init(a,&pipe);c.Process();}
}
}
