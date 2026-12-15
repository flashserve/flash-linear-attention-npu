// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "chunk_kda_fwd_prepare_common.h"

// KV256 prefix, gate scan and Vector stages.
// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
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
         cell_(kp==256?1920:128),exp2_(exp2),vs_(vs){}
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

// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause

namespace KdaPrepare::Arch22::Sl2 {
using namespace AscendC;

// G is a full 64x256 FP32 UB matrix of *steps*. For exp2 the caller must
// multiply each step by log2(e) before calling Run.
class GateScan {
    LocalTensor<float> hi_, lo_, sum_, virtualB_, error_;

    __aicore__ inline void Barrier() { PipeBarrier<PIPE_V>(); }

    __aicore__ inline void Pair(uint32_t dst, uint32_t lhs, uint32_t rhs) {
        Add(sum_,hi_[lhs],hi_[rhs],64);Barrier();
        Sub(virtualB_,sum_,hi_[lhs],64);Barrier();
        Sub(error_,sum_,virtualB_,64);Barrier();
        Sub(error_,hi_[lhs],error_,64);Barrier();
        Sub(virtualB_,hi_[rhs],virtualB_,64);Barrier();
        Add(error_,error_,virtualB_,64);Barrier();
        Add(lo_[dst],lo_[lhs],lo_[rhs],64);Barrier();
        Add(lo_[dst],lo_[dst],error_,64);Barrier();
        Adds(hi_[dst],sum_,0.0F,64);Barrier();
    }

    __aicore__ inline void FastInPlace(LocalTensor<float> g) {
        // Eight independent 8-row local scans directly in-place on g[64,256].
        for(uint32_t r=1;r<8;++r) {
            for(uint32_t b=0;b<8;++b)
                Add(g[(8*b+r)*256],g[(8*b+r)*256],g[(8*b+r-1)*256],256);
            Barrier();
        }
        for(uint32_t b=1;b<8;++b) {
            const uint32_t last=(b+1)*8-1,previous=b*8-1;
            Add(g[last*256],g[last*256],g[previous*256],256);Barrier();
        }
        BinaryRepeatParams carry{1,1,1,32,32,0};
        for(uint32_t b=1;b<8;++b) {
            const uint32_t first=b*8,previous=first-1;
            for(uint32_t c=0;c<4;++c)
                Add(g[first*256+c*64],g[first*256+c*64],g[previous*256+c*64],64,7,carry);
        }
        Barrier();
    }

    __aicore__ inline void Compensated() {
        Duplicate(lo_,0.0F,4096);Barrier();
        for(uint32_t r=1;r<8;++r)
            for(uint32_t b=0;b<8;++b)
                Pair((8*b+r)*64,(8*b+r)*64,(8*b+r-1)*64);
        for(uint32_t b=1;b<8;++b)
            Pair(((b+1)*8-1)*64,((b+1)*8-1)*64,(b*8-1)*64);
        for(uint32_t b=1;b<8;++b)
            for(uint32_t r=0;r<7;++r)
                Pair((8*b+r)*64,(8*b+r)*64,(8*b-1)*64);
        Add(hi_,hi_,lo_,4096);Barrier();
    }

public:
    __aicore__ inline void Init(LocalTensor<float> scratch) {
        hi_=scratch;lo_=scratch[4096];
        sum_=scratch[8192];virtualB_=scratch[8704];error_=scratch[9216];
    }
    __aicore__ inline void Run(LocalTensor<float> g,bool compensated) {
        if(!compensated) {
            FastInPlace(g);
            return;
        }
        for(uint32_t feature=0;feature<256;feature+=64) {
            for(uint32_t row=0;row<64;++row)
                Adds(hi_[row*64],g[row*256+feature],0.0F,64);
            Barrier();
            Compensated();
            for(uint32_t row=0;row<64;++row)
                Adds(g[row*256+feature],hi_[row*64],0.0F,64);
            Barrier();
        }
    }
};
} // namespace KdaPrepare::Arch22::Sl2

namespace KdaPrepare::Arch22::Sl2 {
using namespace AscendC;

template<class InputT,class GateT,class BetaT>
class VectorStage {
    const PrepareKernelArgs &a_;
    TPipe &pipe_;
    const RecordLayout record_;
    TBuf<TPosition::VECCALC> ub_;
    LocalTensor<float> g_,q_,kh_,factor_,v_,raw_,dma_,small_;
    LocalTensor<InputT> rawK_;
    TEventID vmte2_,mte2v_,vmte3_,mte3v_,vs_,sv_,smte3_;
    bool safeExp_[2]{false,false};

    __aicore__ inline bool WantOut(uint32_t bit) const {
        return (a_.tiling.pipelineVariant & 0x100U)
            ? ((a_.tiling.pipelineVariant & bit) != 0U)
            : true;
    }
    __aicore__ inline void Barrier() { PipeBarrier<PIPE_V>(); }
    __aicore__ inline void ReadReady() {
        SetFlag<HardEvent::MTE2_V>(mte2v_);WaitFlag<HardEvent::MTE2_V>(mte2v_);
    }
    __aicore__ inline void WriteReady() {
        SetFlag<HardEvent::V_MTE3>(vmte3_);WaitFlag<HardEvent::V_MTE3>(vmte3_);
    }
    __aicore__ inline void DrainStores() {
        SetFlag<HardEvent::MTE3_V>(mte3v_);WaitFlag<HardEvent::MTE3_V>(mte3v_);
    }
    __aicore__ inline void ScalarReady() {
        SetFlag<HardEvent::V_S>(vs_);WaitFlag<HardEvent::V_S>(vs_);
    }
    __aicore__ inline void VectorAfterScalar() {
        SetFlag<HardEvent::S_V>(sv_);WaitFlag<HardEvent::S_V>(sv_);
    }
    __aicore__ inline void StoreAfterScalar() {
        SetFlag<HardEvent::S_MTE3>(smte3_);WaitFlag<HardEvent::S_MTE3>(smte3_);
    }
    template<class T> __aicore__ inline void Read(LocalTensor<float> dst,
                                                   GM_ADDR ptr,uint64_t off,uint32_t count) {
        auto gm=Gm<T>(ptr);
        SetFlag<HardEvent::V_MTE2>(vmte2_);
        WaitFlag<HardEvent::V_MTE2>(vmte2_);
        DataCopyExtParams cp{1,static_cast<uint32_t>(count*sizeof(T)),0,0,0};
        DataCopyPadExtParams<T> pad{true,0,0,0};
        if constexpr(sizeof(T)==sizeof(float)) {
            DataCopyPad(dst,gm[off],cp,pad);ReadReady();
        } else {
            auto transfer=dma_.ReinterpretCast<T>();
            DataCopyPad(transfer,gm[off],cp,pad);ReadReady();
            Cast(dst,transfer,RoundMode::CAST_NONE,count);
            Barrier();
        }
    }
    __aicore__ inline void Write(GM_ADDR ptr,uint64_t off,
                                  LocalTensor<float> src,uint32_t count,bool drain=true) {
        if(ptr==nullptr)return;
        auto gm=Gm<float>(ptr);
        WriteReady();
        DataCopyExtParams cp{1,static_cast<uint32_t>(count*4),0,0,0};
        DataCopyPad(gm[off],src,cp);
        if(drain)DrainStores();
    }
    __aicore__ inline void BatchNorm(LocalTensor<float> vals,LocalTensor<float> rstdDst,
                                     uint32_t valid,bool scaleInPlace) {
        if(!a_.tiling.normMode) {
            Duplicate(rstdDst,1.0F,valid);Barrier();
            return;
        }
        Mul(factor_,vals,vals,valid*256);Barrier();
        BinaryRepeatParams fold{1,1,1,32,32,32};
        Add(factor_,factor_,factor_[128],64,valid,fold);
        Add(factor_[64],factor_[64],factor_[192],64,valid,fold);Barrier();
        Add(factor_,factor_,factor_[64],64,valid,fold);Barrier();
        WholeReduceSum(rstdDst,factor_,64,valid,1,1,32);Barrier();
        Adds(rstdDst,rstdDst,a_.tiling.epsilon,valid);Barrier();
        Rsqrt(rstdDst,rstdDst,valid);Barrier();
        if(scaleInPlace) {
            Brcb(small_[1920],rstdDst,2,{1,8});Barrier();
            RhsRowScale(vals,vals,small_[1920],valid);
        }
    }
    __aicore__ inline void LoadBatchBeta(const Work &w,uint32_t lane) {
        const auto &t=a_.tiling;
        const uint32_t h=w.head[lane];
        auto betaDst=small_[384];
        if(w.rows<64) {Duplicate(betaDst,0.0F,64);Barrier();}
        SetFlag<HardEvent::V_MTE2>(vmte2_);WaitFlag<HardEvent::V_MTE2>(vmte2_);
        DataCopyPadExtParams<BetaT> pad{false,0,0,0};
        if(!t.inputSequenceMajor) {
            DataCopyExtParams cp{1,static_cast<uint32_t>(w.rows*sizeof(BetaT)),0,0,0};
            if constexpr(sizeof(BetaT)==sizeof(float)) {
                DataCopyPad(betaDst,Gm<float>(a_.beta)[BetaInputOffset(t,w,h)],cp,pad);
                ReadReady();
            } else {
                auto rawB=dma_.ReinterpretCast<BetaT>();
                DataCopyPad(rawB,Gm<BetaT>(a_.beta)[BetaInputOffset(t,w,h)],cp,pad);
                ReadReady();
                Cast(betaDst,rawB,RoundMode::CAST_NONE,w.rows);Barrier();
            }
        } else {
            constexpr uint32_t BetaTileHeads=8;
            const uint32_t heads=t.valueHeadNum;
            auto rawB=raw_.ReinterpretCast<BetaT>();
            if(heads<=BetaTileHeads) {
                DataCopyExtParams cp{1,static_cast<uint32_t>(w.rows*heads*sizeof(BetaT)),0,0,0};
                DataCopyPad(rawB,Gm<BetaT>(a_.beta)[BetaInputOffset(t,w,0)],cp,pad);
            } else {
                const uint32_t first=(h/BetaTileHeads)*BetaTileHeads;
                const uint32_t cols=heads-first<BetaTileHeads?heads-first:BetaTileHeads;
                DataCopyExtParams cp{static_cast<uint16_t>(w.rows),
                    static_cast<uint32_t>(cols*sizeof(BetaT)),
                    static_cast<uint32_t>((heads-cols)*sizeof(BetaT)),0,0};
                DataCopyPad(rawB,Gm<BetaT>(a_.beta)[BetaInputOffset(t,w,first)],cp,pad);
            }
            ReadReady();
            auto offsets=small_[1792].ReinterpretCast<uint32_t>();
            const uint32_t headOff=(heads<=BetaTileHeads?h:h%BetaTileHeads)*sizeof(BetaT);
            if constexpr(sizeof(BetaT)==sizeof(float)) {
                Gather(betaDst,raw_,offsets,headOff,w.rows);Barrier();
            } else {
                auto packed=dma_.ReinterpretCast<BetaT>();
                Gather(packed.template ReinterpretCast<uint16_t>(),
                       rawB.template ReinterpretCast<uint16_t>(),offsets,headOff,w.rows);
                Barrier();
                Cast(betaDst,packed,RoundMode::CAST_NONE,w.rows);Barrier();
            }
        }
        if(t.betaMode!=0) {
            Abs(dma_,betaDst,w.rows);Barrier();
            Muls(dma_,dma_,-1.0F,w.rows);Barrier();
            Exp(dma_,dma_,w.rows);Barrier();
            Adds(dma_,dma_,1.0F,w.rows);Barrier();
            Mins(betaDst,betaDst,0.0F,w.rows);Barrier();
            Exp(betaDst,betaDst,w.rows);Barrier();
            Div(betaDst,betaDst,dma_,w.rows);Barrier();
            if(t.betaMode==2) {Muls(betaDst,betaDst,2.0F,w.rows);Barrier();}
        }
    }
    __aicore__ inline void ActivateGateAll(const Work &w,uint32_t lane) {
        const auto &t=a_.tiling;
        const uint32_t count=w.rows*256;
        if(t.gateMode==0) {
            if(t.useExp2) {Muls(g_,g_,1.4426950408889634F,count);Barrier();}
            return;
        }
        const uint32_t head=w.head[lane];
        if(t.hasDtBias) {
            Read<float>(factor_,a_.dtBias,static_cast<uint64_t>(head)*256,256);
            for(uint32_t c=0;c<4;++c)
                Add(g_[c*64],g_[c*64],factor_[c*64],64,w.rows,{1,1,1,32,32,0});
            Barrier();
        }
        float a=1.0F;
        if(a_.aLog!=nullptr) {
            auto log=Gm<float>(a_.aLog);
            Duplicate(small_,log.GetValue(head),8);Barrier();
            Exp(small_,small_,8);ScalarReady();a=small_.GetValue(0);
            VectorAfterScalar();
        }
        for(uint32_t begin=0;begin<w.rows;begin+=16) {
            const uint32_t rows=w.rows-begin<16?w.rows-begin:16;
            const uint32_t n=rows*256;
            auto x=g_[begin*256];
            if(t.gateMode==2) {
                Muls(x,x,a,n);Barrier();
                Abs(factor_,x,n);Barrier();Muls(factor_,factor_,-1.0F,n);Barrier();
                Exp(factor_,factor_,n);Barrier();Adds(factor_,factor_,1.0F,n);Barrier();
                Mins(x,x,0.0F,n);Barrier();Exp(x,x,n);Barrier();
                Div(x,x,factor_,n);Barrier();
                Muls(x,x,t.lowerBound,n);Barrier();
            } else {
                Abs(factor_,x,n);Barrier();Muls(factor_,factor_,-1.0F,n);Barrier();
                Exp(factor_,factor_,n);Barrier();
                Adds(q_,factor_,1.0F,n);Barrier();
                Adds(kh_,q_,-1.0F,n);Barrier();
                Sub(kh_,factor_,kh_,n);Barrier();
                Div(kh_,kh_,q_,n);Barrier();
                Ln(v_,q_,n);Barrier();
                Add(v_,v_,kh_,n);Barrier();
                Maxs(x,x,0.0F,n);Barrier();Add(x,x,v_,n);Barrier();
                Muls(x,x,-a,n);Barrier();
            }
        }
        if(t.useExp2) {Muls(g_,g_,1.4426950408889634F,count);Barrier();}
    }
    __aicore__ inline uint64_t RecordBase(uint32_t slot,uint32_t lane) {
        return static_cast<uint64_t>(GetBlockIdx()/GetSubBlockNum())*(4*record_.bytes)+
               static_cast<uint64_t>(2*slot+lane)*record_.bytes;
    }
    __aicore__ inline void LoadNormalizedKBand(const Work &w,uint32_t lane,
                                               uint32_t jBegin,uint32_t rows,
                                               LocalTensor<float> dst) {
        if constexpr(sizeof(InputT)==sizeof(float)) {
            if(jBegin+rows<=32) {
                Adds(dst,rawK_[jBegin*256],0.0F,rows*256);Barrier();
                return;
            }
            const auto &t=a_.tiling;
            const uint64_t stride=static_cast<uint64_t>(
                t.inputSequenceMajor?t.qkHeadNum:1)*256;
            const uint64_t keyIn=QkvInputOffset(t,w,w.qh[lane],t.qkHeadNum,256);
            RhsReadRows(dst,a_.k,keyIn+static_cast<uint64_t>(jBegin)*stride,stride,rows);
            RhsRowScale(dst,dst,small_[1280+jBegin*8],rows);
        } else {
            Cast(dst,rawK_[jBegin*256],RoundMode::CAST_NONE,rows*256);Barrier();
            RhsRowScale(dst,dst,small_[1280+jBegin*8],rows);
        }
    }
    __aicore__ static inline int32_t CeilLog2Pos(float value) {
        if(!(value>0.0F))return -127;
        uint32_t bits=0;
        __builtin_memcpy(&bits,&value,sizeof(bits));
        const uint32_t expBits=(bits>>23)&0xffU;
        if(expBits==0xffU)return 128;
        const int32_t e=static_cast<int32_t>(expBits)-127;
        return (bits&0x7fffffU)?(e+1):e;
    }
    __aicore__ static inline float CausalSpanLimit256(float maxQ,float maxK,bool midpoint) {
        constexpr float kLn2=0.6931471805599453F;
        const int32_t eq=CeilLog2Pos(maxQ);
        const int32_t ek=CeilLog2Pos(maxK);
        if(eq>=128 || ek>=128)return 0.0F;
        const int32_t em=eq>ek?eq:ek;
        // 256 = 2^8
        float limit=static_cast<float>(122-8-em-ek)*kLn2;
        if(midpoint) {
            const float fBound=static_cast<float>(2*(122-em))*kLn2;
            if(fBound<limit)limit=fBound;
            if(limit>84.0F)limit=84.0F;
        } else {
            const float kBound=static_cast<float>(122-ek)*kLn2;
            if(kBound<limit)limit=kBound;
            if(limit>60.0F)limit=60.0F;
        }
        return limit>0.0F?limit:0.0F;
    }
    __aicore__ inline void BandRowAbsMax256(LocalTensor<float> vals,uint32_t valid,float *out) {
        if(valid==0)return;
        Abs(factor_,vals,valid*256);Barrier();
        BinaryRepeatParams fold{1,1,1,32,32,32};
        Max(factor_,factor_,factor_[128],64,valid,fold);
        Max(factor_[64],factor_[64],factor_[192],64,valid,fold);Barrier();
        Max(factor_,factor_,factor_[64],64,valid,fold);Barrier();
        WholeReduceMax(small_[1984],factor_,64,valid,1,1,32,ReduceOrder::ORDER_ONLY_VALUE);
        ScalarReady();
        for(uint32_t i=0;i<valid;++i)out[i]=small_[1984].GetValue(i);
    }
    __aicore__ static inline float GroupMaxQ(const float *qRowMax,uint32_t localStart,uint32_t count) {
        float m=0.0F;
        for(uint32_t i=0;i<count;++i) {
            const float val=qRowMax[localStart+i];
            if(!(val<=m))m=val;
        }
        return m;
    }
    __aicore__ inline void AdaptiveBand(const Work &w,uint32_t lane,uint32_t bandBegin,
        uint32_t valid,uint64_t record,uint64_t &mask,uint64_t &minusRows,
        bool usePrefixAnchor,const float *kPrefMax,const float *qRowMax) {
        const auto &t=a_.tiling;uint32_t begin=bandBegin;
        const uint32_t bandEnd=bandBegin+valid;
        while(begin<bandEnd) {
            uint32_t count=16;
            while(count>bandEnd-begin)count/=2;
            if(usePrefixAnchor) {
                Prefix::Bounds bounds(g_,dma_,small_,factor_,256,t.useExp2,vs_);
                while(true) {
                    const float span=bounds.Anchor(begin,count);
                    const float limit=t.normMode?84.0F:
                        CausalSpanLimit256(GroupMaxQ(qRowMax,begin-bandBegin,count),kPrefMax[begin+count-1],true);
                    if(span<=limit || count==1)break;
                    count/=2;
                }
            } else {
                const float scaleExp=t.useExp2?1.4426950408889634F:1.0F;
                while(count>1) {
                    Sub(small_,g_[begin*256],g_[(begin+count-1)*256],256);Barrier();
                    ReduceMax(small_[1920],small_,factor_,256);ScalarReady();
                    const float limit=(t.normMode?86.0F:
                        CausalSpanLimit256(GroupMaxQ(qRowMax,begin-bandBegin,count),kPrefMax[begin+count-1],false))*scaleExp;
                    if(small_.GetValue(1920)<=limit)break;
                    count/=2;
                }
            }
            const uint32_t end=begin+count;mask|=uint64_t{1}<<(end-1);
            if(!usePrefixAnchor) {
                if(t.normMode) {
                    Muls(small_[512],g_[begin*256],0.5F,256);
                    Muls(small_[768],g_[(end-1)*256],0.5F,256);Barrier();
                    Add(small_[512],small_[512],small_[768],256);Barrier();
                } else {Adds(small_[512],g_[begin*256],0.0F,256);Barrier();}
            }
            const uint32_t local=begin-bandBegin;
            for(uint32_t c=0;c<4;++c)
                Sub(v_[c*64],g_[begin*256+c*64],small_[512+c*64],
                    static_cast<uint64_t>(64),static_cast<uint8_t>(count),{1,1,1,32,32,0});
            Barrier();
            if(!safeExp_[lane]) {
                RhsExp(v_,count*256);
                Mul(q_[local*256],q_[local*256],v_,count*256);
                Mul(kh_[local*256],kh_[local*256],v_,count*256);Barrier();
            } else {
                const uint32_t cnt=count*256;
                if(t.useExp2){Muls(v_,v_,0.6931471805599453F,cnt);Barrier();}
                Mins(v_,v_,320.0F,cnt);Barrier();
                Maxs(v_,v_,-320.0F,cnt);Barrier();
                Muls(v_,v_,0.25F,cnt);Barrier();
                Exp(v_,v_,cnt);Barrier();
                for(uint32_t rep=0;rep<4;++rep) {
                    Mul(q_[local*256],q_[local*256],v_,cnt);
                    Mul(kh_[local*256],kh_[local*256],v_,cnt);Barrier();
                }
            }
            Write(a_.workspace+record+record_.qPlus,begin*256,q_[local*256],count*256,false);
            Write(a_.workspace+record+record_.kPlus,begin*256,kh_[local*256],count*256,true);
            for(uint32_t j=0;j<end;j+=16) {
                const uint32_t rows=end-j<16?end-j:16;
                if(j>0)DrainStores();
                LoadNormalizedKBand(w,lane,j,rows,v_);
                for(uint32_t c=0;c<4;++c)
                    Sub(factor_[c*64],small_[512+c*64],g_[j*256+c*64],
                        static_cast<uint64_t>(64),static_cast<uint8_t>(rows),{1,1,1,32,0,32});
                Barrier();
                RhsMulExpSafe(v_,v_,factor_,rows*256,safeExp_[lane]);
                Write(a_.workspace+record+record_.kMinus,(minusRows+j)*256,v_,rows*256,false);
            }
            DrainStores();
            minusRows+=end;begin=end;
        }
    }
    __aicore__ inline void Header(uint64_t record,uint64_t mask) {
        // Wait for prior vector readers/writers of small_ before scalar overwrite;
        // use 64B-aligned small_[1920..1935], disjoint from k_rstd Brcb small_[1280..1791].
        ScalarReady();
        auto bits=small_.ReinterpretCast<uint32_t>()[1920];
        for(uint32_t i=0;i<16;++i)bits.SetValue(i,0);
        bits.SetValue(0,static_cast<uint32_t>(mask));
        bits.SetValue(1,static_cast<uint32_t>(mask>>32));StoreAfterScalar();
        DataCopy(Gm<uint32_t>(a_.workspace+record+record_.control),bits,16);
    }
public:
    __aicore__ inline VectorStage(const PrepareKernelArgs &a,TPipe &pipe)
        :a_(a),pipe_(pipe),record_(RecordFor(a.tiling.seqLen)) {}
    __aicore__ inline void Init() {
        pipe_.InitBuffer(ub_,184*1024);
        auto bytes=ub_.Get<uint8_t>();
        g_=bytes[0].ReinterpretCast<float>();
        rawK_=bytes[64*1024].ReinterpretCast<InputT>();
        q_=bytes[96*1024].ReinterpretCast<float>();
        kh_=bytes[112*1024].ReinterpretCast<float>();
        factor_=bytes[128*1024].ReinterpretCast<float>();
        v_=bytes[144*1024].ReinterpretCast<float>();
        raw_=bytes[160*1024].ReinterpretCast<float>();
        dma_=bytes[168*1024].ReinterpretCast<float>();
        small_=bytes[176*1024].ReinterpretCast<float>();
        vmte2_=pipe_.AllocEventID<HardEvent::V_MTE2>();
        mte2v_=pipe_.AllocEventID<HardEvent::MTE2_V>();
        vmte3_=pipe_.AllocEventID<HardEvent::V_MTE3>();
        mte3v_=pipe_.AllocEventID<HardEvent::MTE3_V>();
        vs_=pipe_.AllocEventID<HardEvent::V_S>();
        sv_=pipe_.AllocEventID<HardEvent::S_V>();
        smte3_=pipe_.AllocEventID<HardEvent::S_MTE3>();
        if(a_.tiling.inputSequenceMajor) {
            auto offsets=small_[1792].ReinterpretCast<uint32_t>();
            Duplicate(offsets,uint32_t(0),128);Barrier();ScalarReady();
            const uint32_t stride=a_.tiling.valueHeadNum<=8?
                a_.tiling.valueHeadNum*sizeof(BetaT):32;
            for(uint32_t row=0;row<64;++row)offsets.SetValue(row,row*stride);
            VectorAfterScalar();
        }
    }
    __aicore__ inline void Prepare(const Work &w,uint32_t lane,uint32_t slot) {
        const auto &t=a_.tiling;const uint32_t h=w.head[lane],qh=w.qh[lane];
        const uint64_t keyIn=QkvInputOffset(t,w,qh,t.qkHeadNum,256);
        const uint64_t gateIn=GateInputOffset(t,w,h,256);
        const uint64_t cache=Out(t,w,h,t.valueHeadNum,256);
        const uint64_t qkCache=Out(t,w,qh,t.qkHeadNum,256);
        const uint64_t qkStride=static_cast<uint64_t>(t.inputSequenceMajor?t.qkHeadNum:1)*256;
        auto gmK=Gm<InputT>(a_.k);
        DataCopyExtParams kCopy{static_cast<uint16_t>(w.rows),
            static_cast<uint32_t>(256*sizeof(InputT)),
            static_cast<uint32_t>(t.inputSequenceMajor?
                (t.qkHeadNum-1)*256*sizeof(InputT):0),0,0};
        DataCopyPadExtParams<InputT> kPad{false,0,0,0};
        SetFlag<HardEvent::V_MTE2>(vmte2_);WaitFlag<HardEvent::V_MTE2>(vmte2_);
        if constexpr(sizeof(InputT)==2)DataCopyPad(rawK_,gmK[keyIn],kCopy,kPad);
        DataCopyExtParams gCopy{static_cast<uint16_t>(w.rows),
            static_cast<uint32_t>(256*sizeof(GateT)),
            static_cast<uint32_t>(t.inputSequenceMajor?
                (t.valueHeadNum-1)*256*sizeof(GateT):0),0,0};
        DataCopyPadExtParams<GateT> gPad{false,0,0,0};
        auto gateRaw=q_.ReinterpretCast<GateT>();
        if constexpr(sizeof(GateT)==sizeof(float))
            DataCopyPad(g_,Gm<GateT>(a_.rawGate)[gateIn],gCopy,gPad);
        else
            DataCopyPad(gateRaw,Gm<GateT>(a_.rawGate)[gateIn],gCopy,gPad);
        ReadReady();
        if constexpr(sizeof(GateT)!=sizeof(float)) {
            Cast(g_,gateRaw,RoundMode::CAST_NONE,w.rows*256);Barrier();
        }
        ActivateGateAll(w,lane);
        if(w.rows<64) {Duplicate(g_[w.rows*256],0.0F,(64-w.rows)*256);Barrier();}

        // Single scalar sync classification across all 16384 gate steps.
        const bool mayCompensate=t.gateMode==0;
        bool compensated=false,nonIncreasing=true,mild=t.normMode!=0;
        WholeReduceMax(small_,g_,64,128,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
        WholeReduceMax(small_[128],g_[8192],64,128,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
        if(mild) {
            WholeReduceMin(small_[512],g_,64,128,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
            WholeReduceMin(small_[640],g_[8192],64,128,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
        }
        Barrier();
        ReduceMax(small_[768],small_,factor_,256);
        if(mild)ReduceMin(small_[776],small_[512],factor_[256],256);
        ScalarReady();
        if(small_.GetValue(768)>0.0F) {
            if(mayCompensate)compensated=true;
            nonIncreasing=false;
        }
        if(mild && small_.GetValue(776)<(t.useExp2?-7.213475204444817F:-5.0F))mild=false;

        uint64_t endMask=0,minusRows=0;
        GateScan scan;scan.Init(q_);
        scan.Run(g_,compensated);
        const bool usePrefixAnchor=!nonIncreasing;
        const bool adaptive=!(nonIncreasing && mild && t.normMode);
        safeExp_[lane]=!nonIncreasing || !t.normMode;
        // Write gk asynchronously while computing beta and k_rstd (g_ is read-only now).
        Write(a_.gk,cache,g_,w.rows*256,false);

        LoadBatchBeta(w,lane);

        if constexpr(sizeof(InputT)==sizeof(float)) {
            const uint32_t cached=w.rows<32?w.rows:32;
            if(cached) {
                DataCopyExtParams cachedCopy{
                    static_cast<uint16_t>(cached),
                    static_cast<uint32_t>(256*sizeof(InputT)),
                    static_cast<uint32_t>(t.inputSequenceMajor?
                        (t.qkHeadNum-1)*256*sizeof(InputT):0),0,0};
                SetFlag<HardEvent::V_MTE2>(vmte2_);WaitFlag<HardEvent::V_MTE2>(vmte2_);
                DataCopyPad(rawK_,gmK[keyIn],cachedCopy,kPad);
                ReadReady();
            }
        }
        if(w.rows<64) {Duplicate(small_[256],0.0F,64);Barrier();}
        float kPrefMax[64];
        float kCurMax=0.0F;
        const uint32_t maxBands=(t.chunkSize?t.chunkSize:64U)/16U;
        for(uint32_t band=0;band<maxBands;++band) {
            const uint32_t begin=band*16;
            const uint32_t valid=begin<w.rows?(w.rows-begin<16?w.rows-begin:16):0;
            if(!valid)break;
            LocalTensor<float> kBand=kh_;
            if constexpr(sizeof(InputT)==sizeof(float)) {
                if(begin<32) {
                    kBand=rawK_[begin*256];
                    BatchNorm(kBand,small_[256+begin],valid,true);
                } else {
                    RhsReadRows(kh_,a_.k,keyIn+static_cast<uint64_t>(begin)*qkStride,qkStride,valid);
                    BatchNorm(kh_,small_[256+begin],valid,false);
                }
            } else {
                Cast(kh_,rawK_[begin*256],RoundMode::CAST_NONE,valid*256);Barrier();
                BatchNorm(kh_,small_[256+begin],valid,false);
            }
            if(!t.normMode && adaptive) {
                float bandMax[16];
                BandRowAbsMax256(kBand,valid,bandMax);
                for(uint32_t i=0;i<valid;++i) {
                    if(!(bandMax[i]<=kCurMax))kCurMax=bandMax[i];
                    kPrefMax[begin+i]=kCurMax;
                }
            }
        }
        Brcb(small_[1280],small_[256],8,{1,8});Barrier();

        const bool writeQHat=WantOut(4U) && a_.qHat!=nullptr && w.owner[lane];
        const bool writeKHat=WantOut(8U) && a_.kHat!=nullptr && w.owner[lane];
        const bool writeQg=WantOut(2U) && a_.qg!=nullptr;
        const uint64_t record=RecordBase(slot,lane);

        for(uint32_t band=0;band<maxBands;++band) {
            const uint32_t begin=band*16,end=begin+16;
            const uint32_t valid=begin<w.rows?(w.rows-begin<16?w.rows-begin:16):0;
            float qRowMax[16];
            if(valid) {
                if constexpr(sizeof(InputT)==sizeof(float)) {
                    RhsReadRows(q_,a_.q,keyIn+static_cast<uint64_t>(begin)*qkStride,qkStride,valid);
                } else {
                    SetFlag<HardEvent::V_MTE2>(vmte2_);WaitFlag<HardEvent::V_MTE2>(vmte2_);
                    DataCopyExtParams qCopy{static_cast<uint16_t>(valid),
                        static_cast<uint32_t>(256*sizeof(InputT)),
                        static_cast<uint32_t>(t.inputSequenceMajor?
                            (t.qkHeadNum-1)*256*sizeof(InputT):0),0,0};
                    DataCopyPad(raw_.ReinterpretCast<InputT>(),
                        Gm<InputT>(a_.q)[keyIn+begin*qkStride],qCopy,kPad);
                    ReadReady();
                    Cast(q_,raw_.ReinterpretCast<InputT>(),RoundMode::CAST_NONE,valid*256);Barrier();
                }
                BatchNorm(q_,small_[1024+begin],valid,true);
                if(!t.normMode && adaptive) {
                    BandRowAbsMax256(q_,valid,qRowMax);
                }
            }
            if(valid<16) {Duplicate(q_[valid*256],0.0F,(16-valid)*256);Barrier();}
            if(valid && writeQHat)Write(a_.qHat,qkCache+begin*256,q_,valid*256,false);

            if(valid)LoadNormalizedKBand(w,lane,begin,valid,kh_);
            if(valid<16) {Duplicate(kh_[valid*256],0.0F,(16-valid)*256);Barrier();}
            if(valid && writeKHat)Write(a_.kHat,qkCache+begin*256,kh_,valid*256,false);

            const uint32_t last=w.rows<end?w.rows-1:end-1;
            if(valid) {
                Adds(factor_,g_[begin*256],0.0F,valid*256);Barrier();
                RhsMulExpSafe(v_,q_,factor_,valid*256,safeExp_[lane]);
                Muls(factor_,v_,t.scale,valid*256);Barrier();
                if(writeQg)Write(a_.qg,cache+begin*256,v_,valid*256,false);
                Write(a_.qgScaled,cache+begin*256,factor_,valid*256,true);
            } else if(writeQHat || writeKHat) {
                DrainStores();
            }

            if(adaptive) {
                if(valid)AdaptiveBand(w,lane,begin,valid,record,endMask,minusRows,usePrefixAnchor,kPrefMax,qRowMax);
            } else {
                Muls(small_[512],g_[begin*256],0.5F,256);
                Muls(small_[768],g_[last*256],0.5F,256);Barrier();
                Add(small_[512],small_[512],small_[768],256);Barrier();
                if(valid) {
                    for(uint32_t c=0;c<4;++c)
                        Sub(v_[c*64],g_[begin*256+c*64],small_[512+c*64],
                            static_cast<uint64_t>(64),static_cast<uint8_t>(valid),{1,1,1,32,32,0});
                    Barrier();RhsExp(v_,valid*256);
                    Mul(q_,q_,v_,valid*256);
                    Mul(kh_,kh_,v_,valid*256);Barrier();
                }
                Write(a_.workspace+record+record_.qPlus,begin*256,q_,4096,false);
                Write(a_.workspace+record+record_.kPlus,begin*256,kh_,4096,true);
                const uint64_t minus=record_.kMinus+4ULL*16*(band*(band+1)/2)*256;
                for(uint32_t group=0;group<=band;++group) {
                    const uint32_t jBegin=group*16;
                    const uint32_t present=jBegin<w.rows?
                        (w.rows-jBegin<16?w.rows-jBegin:16):0;
                    auto out=(group&1)?q_:factor_;
                    if(group>=2)DrainStores();
                    if(present) {
                        LoadNormalizedKBand(w,lane,jBegin,present,kh_);
                        for(uint32_t c=0;c<4;++c)
                            Sub(v_[c*64],small_[512+c*64],g_[jBegin*256+c*64],
                                static_cast<uint64_t>(64),static_cast<uint8_t>(present),{1,1,1,32,0,32});
                        Barrier();RhsExp(v_,present*256);
                        Mul(out,kh_,v_,present*256);Barrier();
                    }
                    if(present<16) {Duplicate(out[present*256],0.0F,(16-present)*256);Barrier();}
                    Write(a_.workspace+record+minus,jBegin*256,out,4096,false);
                }
                DrainStores();
            }
        }
        DrainStores(); // Retire gk / any async writes before Header / scalar exports.
        Header(record,endMask);
        const uint64_t scalarCache=Out(t,w,h,t.valueHeadNum,1);
        const uint64_t qkScalarCache=Out(t,w,qh,t.qkHeadNum,1);
        if(WantOut(16U) && a_.qRstd!=nullptr && w.owner[lane])Write(a_.qRstd,qkScalarCache,small_[1024],w.rows,false);
        if(WantOut(32U) && a_.kRstd!=nullptr && w.owner[lane])Write(a_.kRstd,qkScalarCache,small_[256],w.rows,false);
        if(WantOut(64U) && a_.betaEff!=nullptr)Write(a_.betaEff,scalarCache,small_[384],w.rows,false);
        DrainStores();
    }
    __aicore__ inline void RhsReadRows(LocalTensor<float> dst,GM_ADDR ptr,
        uint64_t off,uint64_t stride,uint32_t rows) {
        const uint64_t gap=(stride-256)*sizeof(InputT);
        if(gap>0xffffffffULL) {
            for(uint32_t i=0;i<rows;++i)Read<InputT>(dst[i*256],ptr,off+i*stride,256);
            return;
        }
        auto gm=Gm<InputT>(ptr);
        SetFlag<HardEvent::V_MTE2>(vmte2_);WaitFlag<HardEvent::V_MTE2>(vmte2_);
        DataCopyExtParams cp{static_cast<uint16_t>(rows),
            static_cast<uint32_t>(256*sizeof(InputT)),static_cast<uint32_t>(gap),0,0};
        DataCopyPadExtParams<InputT> pad{true,0,0,0};
        if constexpr(sizeof(InputT)==sizeof(float)) {
            DataCopyPad(dst,gm[off],cp,pad);ReadReady();
        } else {
            auto transfer=dma_.ReinterpretCast<InputT>();
            DataCopyPad(transfer,gm[off],cp,pad);ReadReady();
            Cast(dst,transfer,RoundMode::CAST_NONE,rows*256);Barrier();
        }
    }
    __aicore__ inline void RhsCoefficients(uint32_t begin,uint32_t valid) {
        auto rstd=small_[768],beta=small_[800];
        Duplicate(rstd,0.0F,16);Duplicate(beta,0.0F,16);Barrier();
        Copy(rstd.ReinterpretCast<uint32_t>(),small_[256+begin].ReinterpretCast<uint32_t>(),
            static_cast<uint64_t>(valid),1,{1,1,8,8});
        Copy(beta.ReinterpretCast<uint32_t>(),small_[384+begin].ReinterpretCast<uint32_t>(),
            static_cast<uint64_t>(valid),1,{1,1,8,8});Barrier();
        Brcb(small_[512],rstd,2,{1,8});Brcb(small_[640],beta,2,{1,8});Barrier();
    }
    __aicore__ inline void RhsRowScale(LocalTensor<float> dst,
        LocalTensor<float> src,LocalTensor<float> coefficients,uint32_t valid) {
        for(uint32_t c=0;c<4;++c)
            Mul(dst[c*64],src[c*64],coefficients,static_cast<uint64_t>(64),
                static_cast<uint8_t>(valid),{1,1,0,32,32,1});
        Barrier();
    }
    __aicore__ inline void RhsExp(LocalTensor<float> x,uint32_t count) {
        if(a_.tiling.useExp2){Muls(x,x,0.6931471805599453F,count);Barrier();}
        Exp(x,x,count);Barrier();
    }
    __aicore__ inline void RhsMulExpSafe(LocalTensor<float> dst,LocalTensor<float> x,
        LocalTensor<float> d,uint32_t count,bool safeSplit) {
        if(a_.tiling.useExp2){Muls(d,d,0.6931471805599453F,count);Barrier();}
        if(!safeSplit) {
            Exp(d,d,count);Barrier();
            Mul(dst,x,d,count);Barrier();
            return;
        }
        Mins(d,d,320.0F,count);Barrier();
        Maxs(d,d,-320.0F,count);Barrier();
        Muls(d,d,0.25F,count);Barrier();
        Exp(d,d,count);Barrier();
        Mul(dst,x,d,count);Barrier();
        Mul(dst,dst,d,count);Barrier();
        Mul(dst,dst,d,count);Barrier();
        Mul(dst,dst,d,count);Barrier();
    }
    __aicore__ inline void Rhs(const Work &w,uint32_t lane,uint32_t slot) {
        const auto &t=a_.tiling;const uint32_t h=w.head[lane],qh=w.qh[lane];
        const uint64_t record=RecordBase(slot,lane);
        const uint64_t cache=Out(t,w,h,t.valueHeadNum,256);
        const uint64_t kInput=QkvInputOffset(t,w,qh,t.qkHeadNum,256);
        const uint64_t kStride=static_cast<uint64_t>(t.inputSequenceMajor?t.qkHeadNum:1)*256;
        const uint64_t input=QkvInputOffset(t,w,h,t.valueHeadNum,256);
        const uint64_t stride=static_cast<uint64_t>(t.inputSequenceMajor?t.valueHeadNum:1)*256;
        for(uint32_t band=0;band<4;++band) {
            const uint32_t begin=band*16;
            const uint32_t valid=begin<w.rows?(w.rows-begin<16?w.rows-begin:16):0;
            if(valid<16) {Duplicate(q_,0.0F,4096);Duplicate(factor_,0.0F,4096);Barrier();}
            if(valid) {
                RhsCoefficients(begin,valid);auto kSource=kh_;
                if constexpr(sizeof(InputT)==sizeof(float)) {
                    if(begin<32)kSource=rawK_[begin*256];
                    else {
                        RhsReadRows(kh_,a_.k,kInput+begin*kStride,kStride,valid);
                        RhsRowScale(kh_,kh_,small_[512],valid);
                    }
                } else {
                    Cast(kh_,rawK_[begin*256],RoundMode::CAST_NONE,valid*256);Barrier();
                    RhsRowScale(kh_,kh_,small_[512],valid);
                }
                Adds(v_,g_[begin*256],0.0F,valid*256);Barrier();
                RhsMulExpSafe(q_,kSource,v_,valid*256,safeExp_[lane]);
                RhsRowScale(q_,q_,small_[640],valid);
                Write(a_.workspace+record+record_.rhsK,begin*256,q_,4096,false);
                for(uint32_t c=0;c<4;++c)
                    Sub(factor_[c*64],g_[(w.rows-1)*256+c*64],g_[begin*256+c*64],
                        static_cast<uint64_t>(64),static_cast<uint8_t>(valid),{1,1,1,32,0,32});
                Barrier();
                RhsMulExpSafe(v_,kSource,factor_,valid*256,safeExp_[lane]);
                Write(a_.kg,cache+begin*256,v_,valid*256,false);
                RhsReadRows(factor_,a_.v,input+begin*stride,stride,valid);
                RhsRowScale(factor_,factor_,small_[640],valid);
                Write(a_.workspace+record+record_.rhsV,begin*256,factor_,4096,false);
                DrainStores();
            } else {
                Write(a_.workspace+record+record_.rhsK,begin*256,q_,4096,false);
                Write(a_.workspace+record+record_.rhsV,begin*256,factor_,4096,false);
                DrainStores();
            }
        }
    }
    __aicore__ inline void Lower(const Work &w,uint32_t lane,uint32_t slot) {
        const auto &t=a_.tiling;const uint32_t h=w.head[lane];
        const uint32_t bt=t.chunkSize?t.chunkSize:64U;
        const uint64_t record=RecordBase(slot,lane);
        const uint64_t score=Out(t,w,h,t.valueHeadNum,bt);
        // g_[0..4096)=p, g_[4096..8192)=x, g_[8192..16384)=coefficients, q_[0..4096)=aqk.
        auto p=g_,x=g_[4096],coefficients=g_[8192],aqk=q_;
        auto batchIndices=kh_.ReinterpretCast<int32_t>();
        auto gathered=kh_[1024];
        auto invIndices=kh_[2048].ReinterpretCast<int32_t>();
        auto rowCopy=kh_[2112];
        auto negBetaBrc=kh_[2176];

        Duplicate(p,0.0F,4096);
        Duplicate(x,0.0F,4096);
        Duplicate(aqk,0.0F,4096);
        Muls(small_[512],small_[384],-1.0F,64);Barrier();
        Brcb(negBetaBrc,small_[512],8,{1,8});Barrier();
        ScalarReady();
        for(uint32_t i=0;i<64;++i) {
            x.SetValue(i*64+i,1.0F);
            invIndices.SetValue(i,static_cast<int32_t>(i*64*4));
        }
        VectorAfterScalar();

        const uint32_t bands=(w.rows+15)/16;
        for(uint32_t band=0;band<bands;++band) {
            const uint32_t begin=band*16;
            const uint64_t bandRaw=record_.raw+static_cast<uint64_t>(band)*8*KiB;
            Read<float>(factor_,a_.workspace+record+bandRaw,0,1024);
            Read<float>(v_,a_.workspace+record+bandRaw,1024,1024);
            const uint32_t end=w.rows<begin+16?w.rows:begin+16;
            const uint32_t rows=end-begin;
            Muls(factor_,factor_,t.scale,rows*64);
            Mul(v_,v_,negBetaBrc[begin*8],64,rows,{1,1,0,8,8,1});Barrier();
            for(uint32_t i=begin;i<end;++i) {
                const uint32_t local=i-begin;
                Adds(aqk[i*64],factor_[local*64],0.0F,i+1);
                if(i)Adds(p[i*64],v_[local*64],0.0F,i);
            }
            Barrier();
        }
        // Write Aqk asynchronously while running exact FP32 LeafInverse64 in UB.
        if(bt==64U) {
            Write(a_.aqk,score,aqk,w.rows*64,false);
        } else if(a_.aqk!=nullptr && w.rows>0) {
            DataCopyExtParams cp{static_cast<uint16_t>(w.rows),bt*4U,(64U-bt)*4U/32U,0,0};
            WriteReady();
            DataCopyPad(Gm<float>(a_.aqk)[score],aqk,cp);
            DrainStores();
        }

        const uint32_t steps=w.rows>1?w.rows-1:0;
        for(uint32_t begin=0;begin<steps;begin+=16) {
            const uint32_t count=steps-begin<16?steps-begin:16;
            for(uint32_t s=0;s<count;++s)
                Adds(batchIndices[s*64],invIndices,static_cast<int32_t>((begin+s)*4),64);
            Barrier();
            Gather(gathered,p,batchIndices.ReinterpretCast<uint32_t>(),0,64*count);Barrier();
            Brcb(coefficients,gathered,static_cast<uint8_t>(8*count),{1,8});Barrier();
            for(uint32_t s=0;s<count;++s) {
                const uint32_t k=begin+s,first=k+1;
                Adds(rowCopy,x[k*64],0.0F,64);Barrier();
                MulAddDst(x[first*64],rowCopy,coefficients[s*512+first*8],
                          64,static_cast<uint8_t>(w.rows-first),{1,1,0,8,0,1});
                Barrier();
            }
        }
        Write(a_.workspace+record+record_.x,0,x,4096,false);
        if(t.outputMode!=0 && WantOut(1U) && a_.akk!=nullptr) {
            if(bt==64U) {
                Write(a_.akk,score,x,w.rows*64,false);
            } else if(w.rows>0) {
                DataCopyExtParams cp{static_cast<uint16_t>(w.rows),bt*4U,(64U-bt)*4U/32U,0,0};
                WriteReady();
                DataCopyPad(Gm<float>(a_.akk)[score],x,cp);
                DrainStores();
            }
        }
        DrainStores();
    }
    __aicore__ inline void Drain() {
        PipeBarrier<PIPE_ALL>();
        pipe_.ReleaseEventID<HardEvent::V_MTE2>(vmte2_);
        pipe_.ReleaseEventID<HardEvent::MTE2_V>(mte2v_);
        pipe_.ReleaseEventID<HardEvent::V_MTE3>(vmte3_);
        pipe_.ReleaseEventID<HardEvent::MTE3_V>(mte3v_);
        pipe_.ReleaseEventID<HardEvent::V_S>(vs_);
        pipe_.ReleaseEventID<HardEvent::S_V>(sv_);
        pipe_.ReleaseEventID<HardEvent::S_MTE3>(smte3_);
    }
};
} // namespace KdaPrepare::Arch22::Sl2

namespace KdaPrepare::Arch22 {
template<uint32_t Norm,uint32_t Gate,class GateT,class BetaT> class Vector {
    const PrepareKernelArgs &a_;const LegacyRecord record_; TPipe *pipe_; uint32_t core_,lane_;
    TBuf<TPosition::VECCALC> ub_;
    LocalTensor<bfloat16_t> q_,k_,v_;
    LocalTensor<uint8_t> triangle_;
    LocalTensor<float> g_,work_,small_,qr_,kr_,beta_,bias_,blocks_;
    Work w_; uint64_t base_;
    bool aLogCached_=false;
    float lastKg_=0.0F; // Scalar result from the final full-prefix scan, never a public cache.
    template<class T> __aicore__ inline void BindTensor(LocalTensor<T> &dst,
        const LocalTensor<uint8_t> &allocation,uint32_t offset,uint32_t bytes) {
        TBuffAddr address{};
        address.logicPos=static_cast<uint8_t>(TPosition::VECCALC);
        address.bufferHandle=allocation.GetBufferHandle();
        address.bufferAddr=static_cast<uint32_t>(allocation.GetPhyAddr())+offset;
        address.dataLen=bytes;
        dst.SetAddr(address);
        // Materialize all descriptor fields before cross-stage scalar readers.
        volatile TBuffAddr &stored=dst.address_;
        stored.dataLen=address.dataLen;stored.bufferAddr=address.bufferAddr;
        stored.bufferHandle=address.bufferHandle;stored.logicPos=address.logicPos;
        dst.SetShapeInfo(ShapeInfo{});
    }
    template<class T> __aicore__ inline void Read(LocalTensor<T> dst,GM_ADDR ptr,
        uint64_t offset,uint32_t rows,uint32_t width,uint32_t heads,bool tokenMajor=false,bool streaming=false) {
        // A DMA must not reuse UB while an earlier vector producer still writes it.
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        DataCopyExtParams p{static_cast<uint16_t>(rows),static_cast<uint32_t>(width*sizeof(T)),
            static_cast<uint32_t>(tokenMajor?(heads-1)*width*sizeof(T):0),0,0};
        DataCopyPadExtParams<T> pad{false,0,0,0};
        auto source=Gm<T>(ptr,offset);
        if(streaming)source.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        DataCopyPad(dst,source,p,pad);
    }
    __aicore__ inline void DrainStores() {
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
    template<class T> __aicore__ inline void Store(GM_ADDR ptr,uint64_t offset,
        LocalTensor<T> src,uint32_t count) {
        DataCopyExtParams p{1,static_cast<uint32_t>(count*sizeof(T)),0,0,0};
        DataCopyPad(Gm<T>(ptr,offset),src,p);
    }
    template<class T> __aicore__ inline void Write(GM_ADDR ptr,uint64_t offset,
        LocalTensor<T> src,uint32_t count,bool drain=true) {
        VToMte3();Store(ptr,offset,src,count);if(drain)DrainStores();
    }
    __aicore__ inline void RowMultiply(LocalTensor<float> dst,LocalTensor<float> src,
        LocalTensor<float> broadcast,uint32_t rows,uint32_t width) {
        BinaryRepeatParams p{1,1,0,static_cast<uint8_t>(width/8),
            static_cast<uint8_t>(width/8),1};
        Mul(dst,src,broadcast,64,rows,p);
        if(width==128) Mul(dst[64],src[64],broadcast,64,rows,p);
        VBarrier();
    }
    __aicore__ inline void Normalize(LocalTensor<bfloat16_t> src,LocalTensor<float> rstd,bool onesReady=false) {
        if constexpr(Norm!=1) {Duplicate(rstd,1.0F,64);VBarrier();}
        else if(w_.rows<64) {Duplicate(rstd,1.0F,64);VBarrier();}
        if constexpr(Norm==1) {
            auto values=work_,squares=work_[8192],ones=small_[1536];
            uint32_t rows=w_.rows,count=rows*128;
            Cast(values,src,RoundMode::CAST_NONE,count);VBarrier();
            Mul(squares,values,values,count);VBarrier();
            BinaryRepeatParams pairs{1,1,1,16,16,16};
            Add(squares,squares,squares[64],64,rows,pairs);VBarrier();
            WholeReduceSum(rstd,squares,64,rows,1,1,16);VBarrier();
            Adds(rstd,rstd,a_.tiling.epsilon,rows);VBarrier();
            Sqrt(rstd,rstd,rows);VBarrier();
            // BF16 input normalization uses a BF16 denominator; rstd stays FP32.
            // Reduction has retired, so the first128B of squares is free.
            auto denominator=squares.ReinterpretCast<bfloat16_t>();
            Cast(denominator,rstd,RoundMode::CAST_RINT,rows);VBarrier();
            Cast(rstd,denominator,RoundMode::CAST_NONE,rows);VBarrier();
            if(!onesReady) {Duplicate(ones,1.0F,64);VBarrier();}
            Div(rstd,ones,rstd,rows);VBarrier();
            Brcb(blocks_,rstd,8,{1,8});VBarrier();
            RowMultiply(values,values,blocks_,rows,128);
            Cast(src,values,RoundMode::CAST_RINT,count);VBarrier();
        }
    }
    __aicore__ inline void Prepare() {
        // Full-row DMA/Cast overwrites every consumed input element.
        // Partial chunks retain the original complete zero padding.
        if(w_.rows<64) {
            Duplicate(q_,bfloat16_t(0),8192);Duplicate(k_,bfloat16_t(0),8192);
            Duplicate(g_,0.0F,8192);Duplicate(beta_,0.0F,64);
        }
        VBarrier();
        const auto &t=a_.tiling;uint32_t h=w_.head[lane_],qh=w_.qh[lane_];
        Read(q_,a_.q,QkvInputOffset(t,w_,qh,t.qkHeadNum,128),w_.rows,128,t.qkHeadNum,t.inputSequenceMajor,t.qkHeadNum==t.valueHeadNum);
        Read(k_,a_.k,QkvInputOffset(t,w_,qh,t.qkHeadNum,128),w_.rows,128,t.qkHeadNum,t.inputSequenceMajor,t.qkHeadNum==t.valueHeadNum);
        // Input types are selected by the package's existing dtype objects,
        // independently of the six Norm/Gate tiling keys.
        auto gateRaw=work_.template ReinterpretCast<GateT>();
        if constexpr(sizeof(GateT)==sizeof(float)) {
            Read(g_,a_.rawGate,GateInputOffset(t,w_,h,128),w_.rows,128,t.valueHeadNum,t.inputSequenceMajor,true);
        } else {
            // work_ is free until Normalize/GatePrefix. Do not expand in-place.
            Read(gateRaw,a_.rawGate,GateInputOffset(t,w_,h,128),w_.rows,128,t.valueHeadNum,t.inputSequenceMajor,true);
        }
        auto raw=small_[2048].template ReinterpretCast<BetaT>();
        if constexpr(sizeof(BetaT)==2) {
            // Define complete raw/packed conversion blocks, including inactive lanes.
            Duplicate(small_[2048],0.0F,544);VBarrier();
        }
        if(!t.inputSequenceMajor) {
            // Head-major beta is contiguous: FP32 DMA writes beta_ directly;
            // BF16 retains the existing raw scratch and conversion boundary.
            if constexpr(sizeof(BetaT)==sizeof(float)) {
                Read(beta_,a_.beta,BetaInputOffset(t,w_,h),1,w_.rows,1,false);
            } else {
                Read(raw,a_.beta,BetaInputOffset(t,w_,h),1,w_.rows,1,false);
            }
        } else {
            // beta alone has scalar-width rows. Read a bounded head tile,
            // then select this lane's head; never materialize the full tensor.
            constexpr uint32_t BetaTileHeads=8;
            const uint32_t heads=t.valueHeadNum;
            if(heads<=BetaTileHeads) {
                Read(raw,a_.beta,BetaInputOffset(t,w_,0),1,w_.rows*heads,heads,false);
            } else {
                const uint32_t first=(h/BetaTileHeads)*BetaTileHeads;
                const uint32_t columns=heads-first<BetaTileHeads?heads-first:BetaTileHeads;
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                DataCopyExtParams p{static_cast<uint16_t>(w_.rows),static_cast<uint32_t>(columns*sizeof(BetaT)),
                    static_cast<uint32_t>((heads-columns)*sizeof(BetaT)),0,0};
                DataCopyPadExtParams<BetaT> pad{false,0,0,0};
                DataCopyPad(raw,Gm<BetaT>(a_.beta,BetaInputOffset(t,w_,first)),p,pad);
            }
        }
        if constexpr(Gate!=0) {
            if(!aLogCached_)Read(small_[384],a_.aLog,h,1,1,1,false);
            if(t.hasDtBias) Read(bias_,a_.dtBias,uint64_t(h)*128,1,128,1,false);
        }
        Mte2ToV();
        if constexpr(sizeof(GateT)!=sizeof(float)) {
            Cast(g_,gateRaw,RoundMode::CAST_NONE,w_.rows*128);VBarrier();
        }
        if(!t.inputSequenceMajor) {
            if constexpr(sizeof(BetaT)!=sizeof(float)) {
                Cast(beta_,raw,RoundMode::CAST_NONE,w_.rows);
            }
        } else {
            // Scalar rows are padded to 32B by DMA. Gather row starts in
            // Vector, preserving BF16 bits and the original FP32 Cast order.
            auto offsets=small_[BetaGatherIndexSmall].template ReinterpretCast<uint32_t>();
            const uint32_t headOffset=(t.valueHeadNum<=8?h:h%8)*sizeof(BetaT);
            if constexpr(sizeof(BetaT)==sizeof(float)) {
                Gather(beta_,raw,offsets,headOffset,w_.rows);VBarrier();
            } else {
                auto packed=small_[2560].template ReinterpretCast<BetaT>();
                Gather(packed.template ReinterpretCast<uint16_t>(),
                       raw.template ReinterpretCast<uint16_t>(),offsets,headOffset,w_.rows);
                VBarrier();Cast(beta_,packed,RoundMode::CAST_NONE,w_.rows);
            }
        }
        VBarrier();
        if(t.betaMode!=0) {
            Muls(beta_,beta_,-1.0F,w_.rows);VBarrier();
            Exp(beta_,beta_,w_.rows);VBarrier();
            Adds(beta_,beta_,1.0F,w_.rows);VBarrier();
            Duplicate(small_[1536],1.0F,w_.rows);VBarrier();
            Div(beta_,small_[1536],beta_,w_.rows);VBarrier();
            if(t.betaMode==2){Muls(beta_,beta_,2.0F,w_.rows);VBarrier();}
        }
        Normalize(q_,qr_);Normalize(k_,kr_,true);
        if(t.outputMode==1||t.outputMode==2) {
            VToMte3(); // Checkpoints remain read-only until the score batch is drained.
            if(w_.owner[lane_]) {
                Store(a_.qHat,Out(t,w_,qh,t.qkHeadNum,128),q_,w_.rows*128);
                Store(a_.kHat,Out(t,w_,qh,t.qkHeadNum,128),k_,w_.rows*128);
                Store(a_.qRstd,Out(t,w_,qh,t.qkHeadNum,1),qr_,w_.rows);
                Store(a_.kRstd,Out(t,w_,qh,t.qkHeadNum,1),kr_,w_.rows);
            }
            Store(a_.betaEff,Out(t,w_,h,t.valueHeadNum,1),beta_,w_.rows);
        }
        GatePrefix();
        Write(a_.gk,Out(t,w_,h,t.valueHeadNum,128),g_,w_.rows*128,false);
    }
    __aicore__ inline void GatePrefix() {
        uint32_t count=w_.rows*128;
        if constexpr(Gate!=0) {
            float a;
            if(aLogCached_)a=small_.GetValue(ALogCacheSmall+w_.head[lane_]);
            else {
                Exp(small_[384],small_[384],1);VBarrier();VToS();
                a=small_.GetValue(384);
                // Retire this scalar UB reader before the next vector/DMA reuse.
                SToV();
                SetFlag<HardEvent::S_MTE2>(EVENT_ID0);WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
            }
            if(a_.tiling.hasDtBias) {
                BinaryRepeatParams p{1,1,1,16,16,0};
                Add(g_,g_,bias_,64,w_.rows,p);
                Add(g_[64],g_[64],bias_[64],64,w_.rows,p);VBarrier();
            }
            if constexpr(Gate==2) {
                Muls(work_,g_,-a,count);VBarrier();Exp(work_,work_,count);VBarrier();
                Adds(work_,work_,1.0F,count);VBarrier();Duplicate(g_,a_.tiling.lowerBound,count);VBarrier();
                Div(g_,g_,work_,count);VBarrier();
            } else {
                // Compensated log1p(exp(-abs(x))); preserve small Softplus steps.
                for(uint32_t begin=0;begin<w_.rows;begin+=32) {
                    uint32_t n=(w_.rows-begin<32?w_.rows-begin:32)*128;
                    auto x=g_[begin*128],u=work_,sum=work_[4096];
                    auto residual=q_[8192].template ReinterpretCast<float>();
                    Abs(u,x,n);VBarrier();Muls(u,u,-1.0F,n);VBarrier();Exp(u,u,n);VBarrier();
                    Adds(sum,u,1.0F,n);VBarrier();Adds(residual,sum,-1.0F,n);VBarrier();
                    Sub(residual,u,residual,n);VBarrier();Div(residual,residual,sum,n);VBarrier();
                    Ln(u,sum,n);VBarrier();Add(u,u,residual,n);VBarrier();
                    Maxs(x,x,0.0F,n);VBarrier();Add(u,u,x,n);VBarrier();Muls(x,u,-a,n);VBarrier();
                }
            }
        }
        if constexpr(Gate==0 && sizeof(GateT)==sizeof(float)) {
            // Signed precomputed steps need the low rounding residual when
            // prefixes cancel. Keep the same 8-row hierarchy and FP32 output.
            Duplicate(work_,0.0F,8192);VBarrier();
            for(uint32_t row=1;row<8;++row)
                PrefixPair<128,128,128,8>(row*128,row*128,(row-1)*128);
            for(uint32_t block=1;block<8;++block)
                PrefixPair<16,16,16,1>(((block+1)*8-1)*128,
                    ((block+1)*8-1)*128,(block*8-1)*128);
            for(uint32_t block=1;block<8;++block)
                PrefixPair<16,16,0,7>(block*8*128,block*8*128,(block*8-1)*128);
            Add(g_,g_,work_,8192);VBarrier();
        } else {
            // Padded input rows are zero. All scans stop at this work's 64-row chunk.
            // Association differs from sequential FP32: this is separately native-tested.
            BinaryRepeatParams local{1,1,1,128,128,128};
            for(uint32_t r=1;r<8;++r) {
                Add(g_[r*128],g_[r*128],g_[(r-1)*128],64,8,local);
                Add(g_[r*128+64],g_[r*128+64],g_[(r-1)*128+64],64,8,local);VBarrier();
            }
            for(uint32_t block=1;block<8;++block) {
                uint32_t last=(block+1)*8-1,previous=block*8-1;
                Add(g_[last*128],g_[last*128],g_[previous*128],128);VBarrier();
            }
            BinaryRepeatParams carry{1,1,1,16,16,0};
            for(uint32_t block=1;block<8;++block) {
                uint32_t first=block*8,previous=first-1;
                Add(g_[first*128],g_[first*128],g_[previous*128],64,7,carry);
                Add(g_[first*128+64],g_[first*128+64],g_[previous*128+64],64,7,carry);
            }
            VBarrier();
        }
        if(a_.tiling.useExp2){Muls(g_,g_,1.4426950408889634F,count);VBarrier();}
    }
    template<uint8_t D,uint8_t A,uint8_t B,uint8_t Repeats>
    __aicore__ inline void PrefixPair(uint32_t dst,uint32_t lhs,uint32_t rhs) {
        // Work[0,8192): low prefix residuals. Three compact 8x128 FP32
        // temporaries occupy [8192,11264), within the existing 64KiB Work.
        auto sum=work_[8192],virtualB=work_[9216],error=work_[10240];
        for(uint32_t half=0;half<128;half+=64)
            Add(sum[half],g_[lhs+half],g_[rhs+half],64,Repeats,{1,1,1,16,A,B});
        VBarrier();
        for(uint32_t half=0;half<128;half+=64)
            Sub(virtualB[half],sum[half],g_[lhs+half],64,Repeats,{1,1,1,16,16,A});
        VBarrier();
        for(uint32_t half=0;half<128;half+=64)
            Sub(error[half],sum[half],virtualB[half],64,Repeats,{1,1,1,16,16,16});
        VBarrier();
        for(uint32_t half=0;half<128;half+=64)
            Sub(error[half],g_[lhs+half],error[half],64,Repeats,{1,1,1,16,A,16});
        VBarrier();
        for(uint32_t half=0;half<128;half+=64)
            Sub(virtualB[half],g_[rhs+half],virtualB[half],64,Repeats,{1,1,1,16,B,16});
        VBarrier();
        for(uint32_t half=0;half<128;half+=64)
            Add(error[half],error[half],virtualB[half],64,Repeats,{1,1,1,16,16,16});
        VBarrier();
        for(uint32_t half=0;half<128;half+=64)
            Add(work_[dst+half],work_[lhs+half],work_[rhs+half],64,Repeats,{1,1,1,D,A,B});
        VBarrier();
        for(uint32_t half=0;half<128;half+=64)
            Add(work_[dst+half],work_[dst+half],error[half],64,Repeats,{1,1,1,D,D,16});
        VBarrier();
        for(uint32_t half=0;half<128;half+=64)
            Adds(g_[dst+half],sum[half],0.0F,64,Repeats,{1,1,D,16});
        VBarrier();
    }
    template<bool Exp2> __aicore__ inline void Factor(LocalTensor<float> f,
        uint32_t count,float lo,float hi) {
        float scale=Exp2?1.0F:0.6931471805599453F;
        Maxs(f,f,lo*scale,count);VBarrier();Mins(f,f,hi*scale,count);VBarrier();
        if constexpr(Exp2){Muls(f,f,0.6931471805599453F,count);VBarrier();}
        Exp(f,f,count);VBarrier();
    }
    __aicore__ inline void Difference(LocalTensor<float> dst,uint32_t begin,
        uint32_t reference,uint32_t rows,bool negative,bool fence=true) {
        BinaryRepeatParams p{1,1,1,16,static_cast<uint8_t>(negative?0:16),
            static_cast<uint8_t>(negative?16:0)};
        for(uint32_t half=0;half<2;++half) {
            auto x=g_[begin*128+64*half],ref=g_[reference*128+64*half];
            if(negative)Sub(dst[64*half],ref,x,64,rows,p);
            else Sub(dst[64*half],x,ref,64,rows,p);
        }
        if(fence)VBarrier();
    }
    __aicore__ inline LocalTensor<bfloat16_t> MinusBuffer(uint32_t band) {
        if(band<2)return v_[band*2048];
        if(band==2)return q_[8192];
        return k_[8192];
    }
    __aicore__ inline void BoundCopy(LocalTensor<float> dst,LocalTensor<float> src) {
        AscendC::Copy(dst.ReinterpretCast<uint32_t>(),src.ReinterpretCast<uint32_t>(),
                     static_cast<uint64_t>(64),2,{1,1,8,8});VBarrier();
    }
    __aicore__ inline float BoundMax(LocalTensor<float> src,uint32_t count=128) {
        ReduceMax(small_[2176],src,v_.template ReinterpretCast<float>(),count);VToS();
        return small_.GetValue(2176);
    }
    __aicore__ inline float BoundMin(LocalTensor<float> src,uint32_t count=128) {
        ReduceMin(small_[2176],src,v_.template ReinterpretCast<float>(),count);VToS();
        return small_.GetValue(2176);
    }
    __aicore__ inline bool BoundAll(LocalTensor<float> src,uint32_t count,float bound,CMPMODE mode) {
        for(uint32_t block=0;block<count/64;++block) {
            auto mask=v_.template ReinterpretCast<uint8_t>();
            Duplicate(mask.template ReinterpretCast<uint32_t>(),uint32_t(0),8);VBarrier();
            Compares(mask,src[block*64],bound,mode,64);VToS();
            auto bits=mask.template ReinterpretCast<uint32_t>();
            if(bits.GetValue(0)!=0xffffffffU || bits.GetValue(1)!=0xffffffffU)return false;
        }
        return true;
    }
    __aicore__ inline bool OldClampAffected() {
        // All real rows/features, split into count<=4096. Ordinary mild work
        // takes the sufficient bound without the exact four-band scan.
        float high=-MaxFiniteFp32,low=MaxFiniteFp32;
        const uint32_t total=w_.rows*128;
        for(uint32_t start=0;start<total;start+=4096) {
            const uint32_t n=total-start<4096?total-start:4096;
            // Long reductions use the full retired Work bank as shared tmp.
            ReduceMax(small_[2176],g_[start],work_,n);VToS();
            const float hi=small_.GetValue(2176);if(hi>high)high=hi;
            ReduceMin(small_[2176],g_[start],work_,n);VToS();
            const float lo=small_.GetValue(2176);if(lo<low)low=lo;
        }
        const float unit=a_.tiling.useExp2?0.6931471805599453F:1.0F;
        if(high>=low && (high-low)*unit<=80.0F)return false;
        const float clampUnit=a_.tiling.useExp2?1.0F:0.6931471805599453F;
        for(uint32_t begin=0;begin<w_.rows;begin+=16) {
            const uint32_t end=w_.rows-begin<16?w_.rows:begin+16,ref=(begin+end)/2;
            auto pmin=work_,pmax=work_[128],qmin=work_[256],qmax=work_[384];
            auto free=work_[512],delta=work_[640];
            BoundCopy(pmin,g_);BoundCopy(pmax,g_);
            for(uint32_t row=1;row<end;++row) {
                Min(free,pmin,g_[row*128],128);VBarrier();auto old=pmin;pmin=free;free=old;
                Max(free,pmax,g_[row*128],128);VBarrier();old=pmax;pmax=free;free=old;
            }
            BoundCopy(qmin,g_[begin*128]);BoundCopy(qmax,g_[begin*128]);
            for(uint32_t row=begin+1;row<end;++row) {
                Min(free,qmin,g_[row*128],128);VBarrier();auto old=qmin;qmin=free;free=old;
                Max(free,qmax,g_[row*128],128);VBarrier();old=qmax;qmax=free;free=old;
            }
            Sub(delta,qmax,g_[ref*128],128);VBarrier();
            if(!(BoundMax(delta)<=120.0F*clampUnit))return true;
            Sub(delta,qmin,g_[ref*128],128);VBarrier();
            if(!(BoundMin(delta)>=-126.0F*clampUnit))return true;
            Sub(delta,g_[ref*128],pmin,128);VBarrier();
            if(!(BoundMax(delta)<=120.0F*clampUnit))return true;
            Sub(delta,g_[ref*128],pmax,128);VBarrier();
            if(!(BoundMin(delta)>=-126.0F*clampUnit))return true;
        }
        return false;
    }
    __aicore__ inline float FixedAnchor(uint32_t begin,uint32_t end) {
        auto prefix=work_,free=work_[128],third=work_[256];BoundCopy(prefix,g_);
        for(uint32_t row=1;row<end;++row) {
            Min(free,prefix,g_[row*128],128);VBarrier();auto old=prefix;prefix=free;free=old;
        }
        auto query=free,temp=third;BoundCopy(query,g_[begin*128]);
        for(uint32_t row=begin+1;row<end;++row) {
            Max(temp,query,g_[row*128],128);VBarrier();auto old=query;query=temp;temp=old;
        }
        Sub(temp,query,prefix,128);VBarrier();
        if(a_.tiling.useExp2){Muls(temp,temp,0.6931471805599453F,128);VBarrier();}
        const float span=BoundMax(temp);
        Muls(small_[512],query,0.5F,128);VBarrier();
        Muls(temp,prefix,0.5F,128);VBarrier();
        Add(small_[512],small_[512],temp,128);VBarrier();
        // Retired upperK [0xF000,0x10000): real K/norm source ends at0xC000.
        // Qualification completes before any Q/K payload is mutated/published.
        BoundCopy(k_[14336+(begin/8)*256].ReinterpretCast<float>(),small_[512]);
        if(end==w_.rows) {
            Sub(temp,g_[(w_.rows-1)*128],prefix,128);VBarrier();
            if(a_.tiling.useExp2){Muls(temp,temp,0.6931471805599453F,128);VBarrier();}
            lastKg_=BoundMax(temp);
        }
        return span;
    }
    __aicore__ inline bool ActualNormBound(LocalTensor<bfloat16_t> src) {
        const uint32_t rows=w_.rows,count=rows*128;
        auto values=work_,squares=work_[8192],sums=small_[2048];
        Duplicate(sums,1.0F,64);VBarrier();
        Cast(values,src,RoundMode::CAST_NONE,count);VBarrier();
        Mul(squares,values,values,count);VBarrier();
        Add(squares,squares,squares[64],64,rows,{1,1,1,16,16,16});VBarrier();
        WholeReduceSum(sums,squares,64,rows,1,1,16);VBarrier();
        const bool low=BoundAll(sums,64,0.0F,CMPMODE::GE);
        const bool high=BoundAll(sums,64,4.0F,CMPMODE::LE);return low&&high;
    }
    __aicore__ inline bool FixedEligible() {
        for(uint32_t row=0;row<w_.rows;++row) {
            Muls(work_,g_[row*128],a_.tiling.useExp2?0.6931471805599453F:1.0F,128);VBarrier();
            const bool low=BoundAll(work_,128,-4096.0F,CMPMODE::GE);
            const bool high=BoundAll(work_,128,80.0F,CMPMODE::LE);
            if(!low||!high)return false;
        }
        for(uint32_t begin=0;begin<w_.rows;begin+=8) {
            const uint32_t end=w_.rows-begin<8?w_.rows:begin+8;
            const float span=FixedAnchor(begin,end);
            if(!(span<=85.0F))return false;
        }
        // This bound is separate from the group Q/K bounds and does not
        // silently change the original public RHS factor/clamp contract.
        if(!(lastKg_<=84.0F))return false;
        return ActualNormBound(q_)&&ActualNormBound(k_);
    }
    __aicore__ inline void FixedExp(LocalTensor<float> x,uint32_t count) {
        if(a_.tiling.useExp2){Muls(x,x,0.6931471805599453F,count);VBarrier();}
        Exp(x,x,count);VBarrier();
    }
    __aicore__ inline void FixedScorePayload() {
        auto factor=work_,values=work_[8192];auto qOut=q_[8192],kOut=k_[8192];uint32_t minusRows=0;
        for(uint32_t begin=0;begin<w_.rows;begin+=8) {
            const uint32_t end=w_.rows-begin<8?w_.rows:begin+8,count=(end-begin)*128;
            // Copy/PIPE_V retire before Kplus can overwrite consumed anchors.
            // Group6 erases0..3, group7 erases4..7 only after anchor7 is copied.
            BoundCopy(small_[512],k_[14336+(begin/8)*256].ReinterpretCast<float>());
            for(uint32_t row=begin;row<end;++row)Sub(factor[(row-begin)*128],g_[row*128],small_[512],128);
            VBarrier();FixedExp(factor,count);
            Cast(values,q_[begin*128],RoundMode::CAST_NONE,count);VBarrier();
            Mul(values,values,factor,count);VBarrier();Cast(qOut[begin*128],values,RoundMode::CAST_RINT,count);VBarrier();
            Cast(values,k_[begin*128],RoundMode::CAST_NONE,count);VBarrier();
            Mul(values,values,factor,count);VBarrier();Cast(kOut[begin*128],values,RoundMode::CAST_RINT,count);VBarrier();
            VToMte3();Store(a_.workspace+base_,begin*128,qOut[begin*128],count);
            Store(a_.workspace+base_+0x4000,begin*128,kOut[begin*128],count);
            for(uint32_t row=0;row<end;++row)Sub(factor[row*128],small_[512],g_[row*128],128);
            VBarrier();FixedExp(factor,end*128);
            Cast(values,k_,RoundMode::CAST_NONE,end*128);VBarrier();Mul(values,values,factor,end*128);VBarrier();
            Cast(v_,values,RoundMode::CAST_RINT,end*128);VBarrier();
            // Default drain also retires this group's Q/K/checkpoint MTE3 reads
            // before the next Kplus or final ZeroSource reuses any UB source.
            Write(a_.workspace+base_+0x8000,minusRows*128,v_,end*128);minusRows+=end;
        }
        Duplicate(v_,bfloat16_t(0),8192);VBarrier();Write(a_.workspace+base_+record_.zero,0,v_,8192);
    }
    __aicore__ inline void FixedHeader(bool fixed) {
        auto words=small_[2112].template ReinterpretCast<uint32_t>();
        for(uint32_t i=0;i<16;++i)words.SetValue(i,0);
        words.SetValue(0,fixed?1U:0U);SToV();
        // Existing S->V->MTE3 path; no new event allocation or float mask.
        Write(a_.workspace+base_+record_.control,0,words,16);
    }
    template<bool Exp2> __aicore__ inline void ScorePayload() {
        auto factor=work_,values=work_[8192];auto qOut=q_[8192],kOut=k_[8192];
        uint32_t bands=(w_.rows+15)/16,count=bands*2048;
        for(uint32_t band=0;band<bands;++band) {
            uint32_t begin=band*16,end=w_.rows<begin+16?w_.rows:begin+16;
            Difference(factor[begin*128],begin,(begin+end)/2,16,false,false);
        }
        VBarrier();Factor<Exp2>(factor,count,-126,120);
        Cast(values,q_,RoundMode::CAST_NONE,count);VBarrier();
        Mul(values,values,factor,count);VBarrier();Cast(qOut,values,RoundMode::CAST_RINT,count);VBarrier();
        Cast(values,k_,RoundMode::CAST_NONE,count);VBarrier();
        Mul(values,values,factor,count);VBarrier();Cast(kOut,values,RoundMode::CAST_RINT,count);VBarrier();
        VToMte3();
        Store(a_.workspace+base_+Payload,0,qOut,count);
        Store(a_.workspace+base_+Payload+0x4000,0,kOut,count);
        DrainStores(); // Upper Q/K may now become K- sources, preserving their lifetime.
        for(uint32_t band=0;band<bands;++band) {
            uint32_t begin=band*16,end=w_.rows<begin+16?w_.rows:begin+16;
            uint32_t n=16*(band+1);
            Difference(factor,0,(begin+end)/2,n,true);Factor<Exp2>(factor,n*128,-126,120);
            Cast(values,k_,RoundMode::CAST_NONE,n*128);VBarrier();
            Mul(values,values,factor,n*128);VBarrier();
            Cast(MinusBuffer(band),values,RoundMode::CAST_RINT,n*128);VBarrier();
        }
        VToMte3();
        for(uint32_t band=0;band<bands;++band)
            Store(a_.workspace+base_+Payload+MinusOffset(band),0,MinusBuffer(band),16*(band+1)*128);
        DrainStores(); // All three BF16 source buffers are now available to current RHS.
    }
    template<bool Exp2> __aicore__ inline void RhsAndOutputs() {
        const auto &t=a_.tiling;uint32_t count=w_.rows*128,h=w_.head[lane_];
        auto factor=work_,values=work_[8192];auto rhs=q_[8192],qg=k_[8192];
        Brcb(blocks_,beta_,8,{1,8});VBarrier();
        Adds(factor,g_,0.0F,count);VBarrier();Factor<Exp2>(factor,count,-80,80);
        Cast(values,k_,RoundMode::CAST_NONE,count);VBarrier();Mul(values,values,factor,count);VBarrier();
        Cast(rhs,values,RoundMode::CAST_RINT,count);VBarrier();Cast(values,rhs,RoundMode::CAST_NONE,count);VBarrier();
        RowMultiply(values,values,blocks_,w_.rows,128);
        if(w_.rows<64) {Duplicate(rhs,bfloat16_t(0),8192);VBarrier();}
        Cast(rhs,values,RoundMode::CAST_RINT,count);VBarrier();
        Write(a_.workspace+base_+record_.rhsK,0,rhs,8192,false);
        Cast(values,q_,RoundMode::CAST_NONE,count);VBarrier();Mul(values,values,factor,count);VBarrier();
        Cast(qg,values,RoundMode::CAST_RINT,count);VBarrier();
        if(t.outputMode==2)Write(a_.qg,Out(t,w_,h,t.valueHeadNum,128),qg,count,false);
        Cast(values,qg,RoundMode::CAST_NONE,count);VBarrier();Muls(values,values,t.scale,count);VBarrier();
        Cast(v_,values,RoundMode::CAST_RINT,count);VBarrier();
        Write(a_.qgScaled,Out(t,w_,h,t.valueHeadNum,128),v_,count,false);
        DrainStores(); // Release RHS/qg/scaled sources before using the three buffers again.
        Difference(factor,0,w_.rows-1,w_.rows,true);Factor<Exp2>(factor,count,-80,80);
        Cast(values,k_,RoundMode::CAST_NONE,count);VBarrier();Mul(values,values,factor,count);VBarrier();
        Cast(v_,values,RoundMode::CAST_RINT,count);VBarrier();
        Write(a_.kg,Out(t,w_,h,t.valueHeadNum,128),v_,count,false);
        if(w_.rows<64) {Duplicate(qg,bfloat16_t(0),8192);VBarrier();}
        Read(qg,a_.v,QkvInputOffset(t,w_,h,t.valueHeadNum,128),w_.rows,128,t.valueHeadNum,t.inputSequenceMajor,true);Mte2ToV();
        Cast(values,qg,RoundMode::CAST_NONE,count);VBarrier();RowMultiply(values,values,blocks_,w_.rows,128);
        if(w_.rows<64) {Duplicate(rhs,bfloat16_t(0),8192);VBarrier();}
        Cast(rhs,values,RoundMode::CAST_RINT,count);VBarrier();
        Write(a_.workspace+base_+record_.rhsV,0,rhs,8192,false);
    }
    __aicore__ inline void LeafInverse16() {
        if(w_.rows>16) {
            // P is ready before the inverse. Its private upper-G buffer is
            // disjoint from every forward-solve read/write and stays live
            // until the original final MTE3 drain.
            auto cross=g_[4096];
            const uint32_t count=w_.rows>32?2048:1024;
            Duplicate(cross,0.0F,count);VBarrier();
            UnaryRepeatParams copy{1,1,2,8};
            Adds(cross,g_[16*64],0.0F,16,16,copy);
            Adds(cross[768],g_[48*64+32],0.0F,16,16,copy);
            if(w_.rows>32) {
                Adds(cross[1024],g_[32*64],0.0F,16,16,copy);
                Adds(cross[1280],g_[32*64+16],0.0F,16,16,copy);
                Adds(cross[1536],g_[48*64],0.0F,16,16,copy);
                Adds(cross[1792],g_[48*64+16],0.0F,16,16,copy);
            }
            VBarrier();Write(a_.workspace+base_+CrossFp32,0,cross,count,false);
        }
        // Logical inverse[row,column,leaf], physical row pitch72float.
        // A diagonal contains four adjacent ones. Even/odd rows are two
        // disjoint stride19-block streams, avoiding a seed expansion.
        auto inverse=work_;
        Duplicate(inverse,0.0F,1152);VBarrier();
        uint64_t oddMask[2]={0xf0,0};
        Duplicate(inverse,1.0F,static_cast<uint64_t>(4),8,1,19);
        Duplicate(inverse[72],1.0F,oddMask,8,1,19);
        Duplicate(v_,bfloat16_t(0),4096);VBarrier();
        auto indices=small_[InverseGatherIndexSmall].template ReinterpretCast<int32_t>();
        auto batchIndices=work_[2048].template ReinterpretCast<int32_t>();
        auto gathered=work_[4096];
        const uint32_t steps=w_.rows<16?w_.rows-1:15;
        if(steps) {
            auto offsets=triangle_[InverseStepMask].template ReinterpretCast<int32_t>();
            BinaryRepeatParams make{1,1,0,16,0,1};
            Add(batchIndices,indices,offsets,64,steps,make);
            Add(batchIndices[64],indices[64],offsets,64,steps,make);VBarrier();
            Gather(gathered,g_,batchIndices.template ReinterpretCast<uint32_t>(),0,128*steps);VBarrier();
        }
        for(uint32_t k=0;k<steps;++k) {
            BinaryRepeatParams update{1,1,0,9,0,1};
            const uint32_t first=k+1;
            MulAddDst(inverse[first*72],inverse[k*72],gathered[k*128+first*8],64,15-k,update);VBarrier();
        }
        // The original index buffer is dead. Compress each leaf directly
        // into its final ND packet slot; no separate solved-matrix relay.
        auto packed=work_[2048];
        Duplicate(packed,0.0F,2048);VBarrier();
        uint64_t selected=0;
        GatherMask(packed,inverse,static_cast<uint8_t>(3),false,0,{1,16,9,0},selected);
        GatherMask(packed[768],inverse,static_cast<uint8_t>(4),false,0,{1,16,9,0},selected);
        GatherMask(packed[1024],inverse,static_cast<uint8_t>(5),false,0,{1,16,9,0},selected);
        GatherMask(packed[1792],inverse,static_cast<uint8_t>(6),false,0,{1,16,9,0},selected);VBarrier();
        UnaryRepeatParams store{1,1,4,2};
        Cast(v_,packed,RoundMode::CAST_RINT,16,16,store);
        Cast(v_[1040],packed[768],RoundMode::CAST_RINT,16,16,store);
        Cast(v_[2080],packed[1024],RoundMode::CAST_RINT,16,16,store);
        Cast(v_[3120],packed[1792],RoundMode::CAST_RINT,16,16,store);VBarrier();
        if(w_.rows>16)
            Write(a_.workspace+base_+DiagFp32,0,packed,2048,false);
        Write(a_.workspace+base_+Payload,0,v_,4096,false);
        if(a_.tiling.outputMode!=0)
            Write(a_.akk,Out(a_.tiling,w_,w_.head[lane_],a_.tiling.valueHeadNum,64),v_,w_.rows*64,false);
        DrainStores();
    }
    __aicore__ inline void LeafInverse32() {
        Read(v_,a_.workspace+base_+record_.eye,0,1,4096,1,false);Mte2ToV();
        // Two independent 32x32 FP32 matrices, packed as 64 rows x32 columns.
        auto inverse=work_;
        UnaryRepeatParams pack{1,1,4,4};
        Cast(inverse,v_,RoundMode::CAST_NONE,32,32,pack);
        Cast(inverse[1024],v_[32*64+32],RoundMode::CAST_NONE,32,32,pack);VBarrier();
        auto indices=small_[InverseGatherIndexSmall].template ReinterpretCast<int32_t>();
        auto batchIndices=work_[2048].template ReinterpretCast<int32_t>();
        auto gathered=work_[4096],rowCopies=small_[1536];
        uint32_t steps=w_.rows<32?w_.rows-1:31;
        // Q/K are retired; only their GM Lower copy is needed by Cube.
        // Reserve a bounded alias across their combined 64KiB UB region.
        DrainStores();
        auto coefficients=ub_.template GetWithOffset<float>((UbG-UbQ)/4,UbQ);
        if(steps) {
            for(uint32_t k=0;k<steps;++k)
                Adds(batchIndices[k*64],indices,static_cast<int32_t>(k*4),64);
            VBarrier();
            Gather(gathered,g_,batchIndices.template ReinterpretCast<uint32_t>(),0,64*steps);
            VBarrier();
            Brcb(coefficients,gathered,static_cast<uint8_t>(8*steps),{1,8});VBarrier();
        }
        for(uint32_t k=0;k<steps;++k) {
            auto current=coefficients[k*512];
            UnaryRepeatParams rows{1,1,4,128};
            Adds(rowCopies,inverse[k*32],0.0F,32,2,rows);VBarrier();
            BinaryRepeatParams update{1,1,0,4,0,1};
            const uint32_t first=k+1,remaining=31-k;
            MulAddDst(inverse[first*32],rowCopies,current[first*8],32,remaining,update);
            if(w_.rows>32)MulAddDst(inverse[1024+first*32],rowCopies[32],current[256+first*8],32,remaining,update);
            VBarrier();
        }
        // v_ still holds the immutable zero off-diagonal/identity padding.
        Cast(v_,inverse,RoundMode::CAST_RINT,32,32,pack);
        Cast(v_[32*64+32],inverse[1024],RoundMode::CAST_RINT,32,32,pack);VBarrier();
        Write(a_.workspace+base_+Payload,0,v_,4096,false);
        if(a_.tiling.outputMode!=0)
            Write(a_.akk,Out(a_.tiling,w_,w_.head[lane_],a_.tiling.valueHeadNum,64),v_,w_.rows*64,false);
        DrainStores();
    }
    __aicore__ inline void LeafInverse64() {
        Read(v_,a_.workspace+base_+record_.eye,0,1,4096,1,false);Mte2ToV();
        // Keep the local solve in FP32; only the completed inverse is relayed.
        // Work: inverse[0,4096), gather indices[4096,5120), values[5120,6144).
        auto inverse=work_;
        Cast(inverse,v_,RoundMode::CAST_NONE,4096);VBarrier();
        auto indices=small_[InverseGatherIndexSmall].template ReinterpretCast<int32_t>();
        auto batchIndices=work_[4096].template ReinterpretCast<int32_t>();
        auto gathered=work_[5120],rowCopy=small_[1536];
        DrainStores(); // Retire record_.lower/Q/K stores before the Q alias is overwritten.
        auto coefficients=ub_.template GetWithOffset<float>((UbK-UbQ)/4,UbQ);
        const uint32_t steps=w_.rows-1;
        for(uint32_t begin=0;begin<steps;begin+=16) {
            const uint32_t count=steps-begin<16?steps-begin:16;
            for(uint32_t k=0;k<count;++k)
                Adds(batchIndices[k*64],indices,static_cast<int32_t>((begin+k)*4),64);
            VBarrier();
            Gather(gathered,g_,batchIndices.template ReinterpretCast<uint32_t>(),0,64*count);
            VBarrier();
            Brcb(coefficients,gathered,static_cast<uint8_t>(8*count),{1,8});VBarrier();
            for(uint32_t step=0;step<count;++step) {
                const uint32_t k=begin+step,first=k+1;
                Adds(rowCopy,inverse[k*64],0.0F,64);VBarrier();
                BinaryRepeatParams update{1,1,0,8,0,1};
                MulAddDst(inverse[first*64],rowCopy,coefficients[step*512+first*8],
                          64,63-k,update);VBarrier();
            }
        }
        Cast(v_,inverse,RoundMode::CAST_RINT,4096);VBarrier();
        Write(a_.workspace+base_+Payload,0,v_,4096,false);
        if(a_.tiling.outputMode!=0)
            Write(a_.akk,Out(a_.tiling,w_,w_.head[lane_],a_.tiling.valueHeadNum,64),v_,w_.rows*64,false);
        DrainStores();
    }
    __aicore__ inline void KeepTriangle(LocalTensor<float> values,LocalTensor<uint8_t> mask,uint32_t count) {
        if ASCEND_IS_AIV {
            // Same Arch22 mode1 instruction as Select(...,0), with a shared
            // zero CMPMASK. The eight calls do not modify CMPMASK.
            SetMaskCount();SetVectorMask<float>(0,count);
            vsel(reinterpret_cast<__ubuf__ float*>(values.GetPhyAddr()),
                 reinterpret_cast<__ubuf__ float*>(values.GetPhyAddr()),
                 reinterpret_cast<__ubuf__ uint8_t*>(mask.GetPhyAddr()),
                 1,1,1,1,8,8,8,static_cast<uint8_t>(SELMODE::VSEL_TENSOR_SCALAR_MODE));
            ResetMask();SetMaskNorm();
        }
    }
    __aicore__ inline void LowerAndAqk(uint32_t slot) {
        // Cross-core raw-ready orders GM production, not this AIV's preceding
        // RHS vector consumer of work_. Retire that UB reader before raw DMA.
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        auto raw=Gm<float>(a_.workspace+base_+record_.raw);PublishCache(raw);
        uint32_t bands=(w_.rows+15)/16;
        for(uint32_t s=0;s<bands;++s) {
            uint32_t n=16*(s+1),offset=256*s*(s+1);
            DataCopyExtParams p{32,n*4,(64-n)*4,0,0};
            DataCopyPadExtParams<float> pad{false,0,0,0};
            DataCopyPad(work_[offset],raw[s*2048],p,pad);
        }
        Mte2ToV();DrainStores(); // kg uses v_, which becomes the Aqk buffer below.
        if constexpr(Norm==0 || Gate==0)Duplicate(q_,bfloat16_t(0),4096);
        Duplicate(v_,bfloat16_t(0),8192);
        if constexpr(Norm==0 || Gate==0)Duplicate(g_,0.0F,4096);
        else if(bands<4)Duplicate(g_[bands*1024],0.0F,4096-bands*1024);
        if constexpr(Norm!=0 && Gate!=0)Duplicate(small_,0.0F,64);
        VBarrier();
        // Four independent 16-row bands replace the scalar row/beta dispatch.
        Muls(small_[256],beta_,-1.0F,64);VBarrier();
        Brcb(blocks_,small_[256],8,{1,8});VBarrier();
        SetCmpMask(triangle_[ZeroSelectMask].template ReinterpretCast<uint16_t>());VBarrier();
        for(uint32_t band=0;band<bands;++band) {
            uint32_t n=16*(band+1),pack=256*band*(band+1),begin=band*16;
            auto qraw=work_[pack],kraw=work_[pack+16*n];
            auto qtmp=work_[8192],ptmp=work_[10240];
            UnaryRepeatParams cast{1,1,4,static_cast<uint8_t>(n/8)};
            BinaryRepeatParams mul{1,1,0,static_cast<uint8_t>(n/8),static_cast<uint8_t>(n/8),1};
            // Aqk and P have separate producers, consumers and temporary ranges.
            Muls(qtmp,qraw,a_.tiling.scale,16*n);
            Mul(ptmp,kraw,blocks_[begin*8],n,16,mul);VBarrier();
            KeepTriangle(qtmp,triangle_[320+16*band*(band+1)],16*n);
            KeepTriangle(ptmp,triangle_[16*band*(band+1)],16*n);VBarrier();
            Cast(v_[begin*64],qtmp,RoundMode::CAST_RINT,n,16,cast);
            if constexpr(Norm!=0 && Gate!=0) {
                auto magnitudes=work_[12288+pack/2];
                Abs(magnitudes,ptmp,16*n);
            }
            UnaryRepeatParams keep{1,1,8,static_cast<uint8_t>(n/8)};
            if constexpr(Norm!=0 && Gate!=0) {
                Adds(g_.template ReinterpretCast<int32_t>()[begin*64],
                     ptmp.template ReinterpretCast<int32_t>(),int32_t(0),n,16,keep);
            } else {
                Adds(g_[begin*64],ptmp,0.0F,n,16,keep);
                Cast(q_[begin*64],ptmp,RoundMode::CAST_RINT,n,16,cast);
            }
            VBarrier();
        }
        if constexpr(Norm!=0 && Gate!=0) {
            WholeReduceMax(small_,work_[12288],64,2*bands*(bands+1),1,1,8,
                           ReduceOrder::ORDER_ONLY_VALUE);
            // The following drained Aqk Write has V->MTE3->V ordering, which
            // also retires this reduction before the second-stage reduction.
        }
        // Packed masks were initialized once. The selected FP32 zeros cast
        // to the same +0 BF16 bits as the former per-row Duplicate operations.
        // Adaptive classification reads only Small/Work. Its existing
        // choice-store drain also retires Aqk before a risky Eye read.
        if constexpr(Norm!=0 && Gate!=0)
            Write(a_.aqk,Out(a_.tiling,w_,w_.head[lane_],a_.tiling.valueHeadNum,64),v_,w_.rows*64,false);
        else Write(a_.aqk,Out(a_.tiling,w_,w_.head[lane_],a_.tiling.valueHeadNum,64),v_,w_.rows*64);
        if constexpr(Gate==0) {
            Write(a_.workspace+base_+record_.lower,0,q_,4096,false);LeafInverse64();
        }
        else if constexpr(Norm!=0) {
            WholeReduceMax(small_[64],small_,64,1,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);VBarrier();VToS();
            const float magnitude=small_.GetValue(64);
            bool fallback=magnitude>FastInverseMaxCoefficient && magnitude<=MaxFiniteFp32;
            if(fallback) {
                // Preserve the existing special-value evaluation order. Max
                // alone may overlook a NaN mixed with finite large entries.
                // A sum of nonnegative finite magnitudes cannot become NaN;
                // overflow to +Inf still keeps the finite-input FP32 fallback.
                Duplicate(small_[128],0.0F,64);VBarrier();
                WholeReduceSum(small_[128],work_[12288],64,2*bands*(bands+1),1,1,8);VBarrier();
                WholeReduceSum(small_[192],small_[128],64,1,1,1,8);VBarrier();VToS();
                const float sum=small_.GetValue(192);
                fallback=sum==sum;
            }
            if(!fallback) {
                Duplicate(q_,bfloat16_t(0),4096);VBarrier();
                for(uint32_t band=0;band<bands;++band) {
                    uint32_t n=16*(band+1),begin=band*16;
                    UnaryRepeatParams cast{1,1,4,8};
                    Cast(q_[begin*64],g_[begin*64],RoundMode::CAST_RINT,n,16,cast);
                }
                VBarrier();
                Write(a_.workspace+base_+record_.lower,0,q_,4096,false);
            }
            if(!fallback && a_.tiling.outputMode!=0) {
                // Fast Save reuses v_ before the shared choice drain.
                DrainStores();
                Duplicate(v_,bfloat16_t(0),4096);VBarrier();
                Write(a_.akk,Out(a_.tiling,w_,w_.head[lane_],a_.tiling.valueHeadNum,64),v_,w_.rows*64,false);
            }
            small_.SetValue(64,fallback?1.0F:0.0F);SToV();
            Write(a_.workspace+base_+InverseChoice,0,small_[64],1,false);
            DrainStores();
            // Fast Cube work can overlap the other AIV's FP32 solve. All
            // public fast-path zeroing must retire before Cube writes Akk.
            CrossCoreSetFlag<0x2,PIPE_MTE3>(LowerChoiceReadyBase+slot);
            if(fallback)LeafInverse16();
        }
        else {
            Write(a_.workspace+base_+record_.lower,0,q_,4096,false);LeafInverse32();
        }

    }
    __aicore__ inline void TriangleOnce() {
        // 4 band-packed masks: 32+64+96+128 bytes per strict/inclusive set.
        // UbMask's existing 2 KiB holds both immutable 320-byte sets.
        auto words=triangle_.template ReinterpretCast<uint16_t>();
        for(uint32_t band=0;band<4;++band) {
            uint32_t offset=8*band*(band+1),width=band+1;
            for(uint32_t row=0;row<16;++row) {
                for(uint32_t col=0;col<width;++col) {
                    uint32_t count=16*(band-col)+row;
                    uint16_t strict=count>=16?0xffff:static_cast<uint16_t>((1U<<count)-1);
                    uint16_t inclusive=count>=15?0xffff:static_cast<uint16_t>((1U<<(count+1))-1);
                    words.SetValue(offset+row*width+col,strict);
                    words.SetValue(160+offset+row*width+col,inclusive);
                }
            }
        }
        SToV();
        if constexpr(Norm!=0 && Gate!=0) {
            auto offsets=triangle_[InverseStepMask].template ReinterpretCast<int32_t>();
            for(uint32_t k=0;k<15;++k)Duplicate(offsets[k*8],static_cast<int32_t>(k*4),8);
            VBarrier();
        }
        Duplicate(triangle_[ZeroSelectMask].template ReinterpretCast<uint32_t>(),uint32_t(0),8);
        VBarrier();
    }
    __aicore__ inline void IdentityOnce() {
        Duplicate(k_,bfloat16_t(0),4096);VBarrier();VToS();
        for(uint32_t r=0;r<64;++r)k_.SetValue(r*64+r,bfloat16_t(1));
        SToV();
        // Private immutable GM regions. Both complete before the first score-ready.
        for(uint32_t slot=0;slot<2;++slot)
            Write(a_.workspace+GmLane(core_,slot,lane_,record_)+record_.eye,0,k_,4096);
    }

    __aicore__ inline void InitALogCache() {
        if constexpr(Gate!=0) {
            uint32_t heads=a_.tiling.valueHeadNum;
            if(heads<=ALogCacheHeads) {
                Read(small_[ALogCacheSmall],a_.aLog,0,1,heads,1,false);
                Mte2ToV();Exp(small_[ALogCacheSmall],small_[ALogCacheSmall],heads);
                VBarrier();VToS();aLogCached_=true;
            }
        }
    }

public:
    __aicore__ inline Vector(const PrepareKernelArgs &a):a_(a),record_(LegacyRecordFor(a.tiling.normMode==1 && a.tiling.gateMode==0)) {}
    __aicore__ inline void Init(const PrepareKernelArgs &a,TPipe *pipe) {
        pipe_=pipe;uint32_t sub=GetSubBlockNum();core_=GetBlockIdx()/sub;lane_=GetSubBlockIdx();
        pipe_->InitBuffer(ub_,UbBytes);
        // TBuf still owns the same single UB allocation. Explicitly initialize
        // every descriptor field before it persists across stages.
        auto bytes=ub_.template Get<uint8_t>();
        BindTensor(q_,bytes,UbQ,UbK-UbQ);BindTensor(k_,bytes,UbK,UbG-UbK);
        BindTensor(g_,bytes,UbG,UbWork-UbG);BindTensor(work_,bytes,UbWork,UbV-UbWork);
        BindTensor(v_,bytes,UbV,UbSmall-UbV);BindTensor(small_,bytes,UbSmall,UbMask-UbSmall);
        BindTensor(triangle_,bytes,UbMask,UbBytes-UbMask);
        BindTensor(qr_,bytes,UbSmall,256);BindTensor(kr_,bytes,UbSmall+256,256);
        BindTensor(beta_,bytes,UbSmall+512,256);BindTensor(bias_,bytes,UbSmall+1024,512);
        BindTensor(blocks_,bytes,UbSmall+4096,2048);
        if(core_<a_.tiling.usedCoreNum){
            {
                auto offsets=small_[InverseGatherIndexSmall].template ReinterpretCast<uint32_t>();
                if constexpr(Norm!=0 && Gate!=0) {
                    for(uint32_t i=0;i<128;++i) {
                        const uint32_t row=i/8,leaf=i%4;
                        offsets.SetValue(i,((leaf*16+row)*64+leaf*16)*4);
                    }
                } else for(uint32_t row=0;row<64;++row)
                    offsets.SetValue(row,(row*64+(Gate==0?0:(row/32)*32))*4);
                SToV();
            }
            if(a_.tiling.inputSequenceMajor) { // Sequence-major beta tile indices only.
                auto offsets=small_[BetaGatherIndexSmall].template ReinterpretCast<uint32_t>();
                // BF16 Gather may consume a full 128-entry offset register pair.
                // Upper masked lanes have neutral indices in the existing spare UB.
                Duplicate(offsets,uint32_t(0),128);VBarrier();VToS();
                const uint32_t stride=a_.tiling.valueHeadNum<=8?
                    a_.tiling.valueHeadNum*sizeof(BetaT):32;
                for(uint32_t row=0;row<64;++row)offsets.SetValue(row,row*stride);
                SToV();
            }
            InitALogCache();TriangleOnce();IdentityOnce();
        }
    }
    __aicore__ inline void Process() {
        if(core_>=a_.tiling.usedCoreNum)return;
        uint32_t generation=0;
        for(uint64_t job=core_;job<WorkCount(a_.tiling);job+=a_.tiling.usedCoreNum,++generation) {
            uint64_t workJob=job;
            if constexpr(Norm!=0 && Gate!=0)workJob=RotateWork(a_.tiling,job,core_,generation);
            uint32_t slot=generation&1;w_=Describe(a_,workJob);base_=GmLane(core_,slot,lane_,record_);
            CrossCoreWaitFlag<0x2,PIPE_MTE3>(6+slot);
            if(w_.active[lane_]&&w_.rows) {
                Prepare();
                const bool fixed=record_.extended && OldClampAffected() && FixedEligible();
                if(fixed)FixedScorePayload();
                else if(a_.tiling.useExp2)ScorePayload<true>();else ScorePayload<false>();
                if(record_.extended)FixedHeader(fixed);
            }
            PublishCache(Gm<uint8_t>(a_.workspace+base_));
            CrossCoreSetFlag<0x2,PIPE_MTE3>(slot);
            if(w_.active[lane_]&&w_.rows) {
                if(a_.tiling.useExp2)RhsAndOutputs<true>();else RhsAndOutputs<false>();
            }
            CrossCoreSetFlag<0x2,PIPE_MTE3>(RhsReadyBase+slot);
            CrossCoreWaitFlag<0x2,PIPE_MTE2>(2+slot);
            if(w_.active[lane_]&&w_.rows)LowerAndAqk(slot);
            else if constexpr(Norm!=0 && Gate!=0)
                CrossCoreSetFlag<0x2,PIPE_MTE3>(LowerChoiceReadyBase+slot);
            PublishCache(Gm<uint8_t>(a_.workspace+base_));
            CrossCoreSetFlag<0x2,PIPE_MTE3>(4+slot);
        }
        CrossCoreWaitFlag<0x2,PIPE_MTE3>(6);
        CrossCoreWaitFlag<0x2,PIPE_MTE3>(7);
    }
};
}
