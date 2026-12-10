// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "chunk_kda_fwd_prepare_common.h"
#include "chunk_kda_fwd_prepare_prefix_bounds.h"
#include "chunk_kda_fwd_prepare_sl2_layout.h"
#include "chunk_kda_fwd_prepare_sl2_scan.h"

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
    __aicore__ inline void Barrier() { PipeBarrier<PIPE_V>(); }
    __aicore__ inline void ReadReady() {
        SetFlag<HardEvent::MTE2_V>(mte2v_);WaitFlag<HardEvent::MTE2_V>(mte2v_);
    }
    __aicore__ inline void WriteReady() {
        SetFlag<HardEvent::V_MTE3>(vmte3_);WaitFlag<HardEvent::V_MTE3>(vmte3_);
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
        // MTE2 must not replace a UB destination until its last Vector
        // consumer retires. This also protects the shared conversion bank
        // used by the 16-bit input variants.
        SetFlag<HardEvent::V_MTE2>(vmte2_);
        WaitFlag<HardEvent::V_MTE2>(vmte2_);
        DataCopyExtParams cp{1,static_cast<uint32_t>(count*sizeof(T)),0,0,0};
        DataCopyPadExtParams<T> pad{true,0,0,0};
        if constexpr(sizeof(InputT)==sizeof(float) &&
                     sizeof(T)==sizeof(float)) {
            // Native FP32 needs no UB conversion. Direct GM->destination
            // avoids one redundant 256-element Vector copy/barrier on each
            // of the repeated K/Q/V row fetches.
            DataCopyPad(dst,gm[off],cp,pad);ReadReady();
        } else {
            auto transfer=dma_.ReinterpretCast<T>();
            DataCopyPad(transfer,gm[off],cp,pad);ReadReady();
            if constexpr(sizeof(T)==sizeof(float)) Adds(dst,dma_,0.0F,count);
            else Cast(dst,transfer,RoundMode::CAST_NONE,count);
            Barrier();
        }
    }
    __aicore__ inline void Write(GM_ADDR ptr,uint64_t off,
                                  LocalTensor<float> src,uint32_t count) {
        if(ptr==nullptr)return;
        auto gm=Gm<float>(ptr);
        WriteReady();
        DataCopyExtParams cp{1,static_cast<uint32_t>(count*4),0,0,0};
        DataCopyPad(gm[off],src,cp);
        SetFlag<HardEvent::MTE3_V>(mte3v_);WaitFlag<HardEvent::MTE3_V>(mte3v_);
    }
    __aicore__ inline float Normalize(LocalTensor<float> row,bool enabled) {
        if(!enabled)return 1.0F;
        Mul(factor_,row,row,256);Barrier();
        ReduceSum(small_,factor_,small_[64],256);ScalarReady();
        float sum=small_.GetValue(0);
        Duplicate(small_,sum+a_.tiling.epsilon,8);Barrier();
        Rsqrt(small_,small_,8);ScalarReady();
        const float rstd=small_.GetValue(0);
        VectorAfterScalar();
        Muls(row,row,rstd,256);Barrier();
        return rstd;
    }
    __aicore__ inline float Beta(const Work &w,uint32_t lane,uint32_t row) {
        const auto &t=a_.tiling;
        const uint64_t off=BetaInputOffset(t,w,w.head[lane])+
            static_cast<uint64_t>(row)*(t.inputSequenceMajor?t.valueHeadNum:1);
        // Bisheng cannot lower a scalar bf16->float cast from GM. Move the
        // scalar through UB, where the vector Cast has a supported lowering.
        Read<BetaT>(small_,a_.beta,off,1);
        ScalarReady();
        const float raw=small_.GetValue(0);
        if(t.betaMode==0)return raw;
        Duplicate(small_,raw,8);Barrier();
        // Stable sigmoid, including negative input. The scalar branch is
        // confined to 64 beta values, never a matrix reduction.
        Abs(small_[16],small_,8);Barrier();
        Muls(small_[16],small_[16],-1.0F,8);Barrier();
        Exp(small_[16],small_[16],8);Barrier();
        Adds(small_[16],small_[16],1.0F,8);Barrier();
        Mins(small_,small_,0.0F,8);Barrier();
        Exp(small_,small_,8);Barrier();
        Div(small_,small_,small_[16],8);ScalarReady();
        float beta=small_.GetValue(0);
        if(t.betaMode==2)beta*=2.0F;
        return beta;
    }
    __aicore__ inline void ActivateGate(LocalTensor<float> x,const Work &w,
                                         uint32_t lane) {
        const auto &t=a_.tiling;
        if(t.gateMode==0)return;
        const uint32_t head=w.head[lane];
        if(t.hasDtBias) {
            Read<float>(factor_,a_.dtBias,static_cast<uint64_t>(head)*256,256);
            Add(x,x,factor_,256);Barrier();
        }
        float a=1.0F;
        if(a_.aLog!=nullptr) {
            auto log=Gm<float>(a_.aLog);
            Duplicate(small_,log.GetValue(head),8);Barrier();
            Exp(small_,small_,8);ScalarReady();a=small_.GetValue(0);
        }
        if(t.gateMode==2) {
            Muls(x,x,a,256);Barrier();
            Abs(factor_,x,256);Barrier();Muls(factor_,factor_,-1.0F,256);Barrier();
            Exp(factor_,factor_,256);Barrier();Adds(factor_,factor_,1.0F,256);Barrier();
            Mins(x,x,0.0F,256);Barrier();Exp(x,x,256);Barrier();
            Div(x,x,factor_,256);Barrier();
            Muls(x,x,t.lowerBound,256);Barrier();
        } else {
            Abs(factor_,x,256);Barrier();Muls(factor_,factor_,-1.0F,256);Barrier();
            Exp(factor_,factor_,256);Barrier();
            // Mainline's vector log1p residual preserves weak softplus
            // steps without 256 scalar UB reads and writes per token.
            Adds(raw_,factor_,1.0F,256);Barrier();
            Adds(dma_,raw_,-1.0F,256);Barrier();
            Sub(dma_,factor_,dma_,256);Barrier();
            Div(dma_,dma_,raw_,256);Barrier();
            Ln(v_,raw_,256);Barrier();
            Add(v_,v_,dma_,256);Barrier();
            Maxs(x,x,0.0F,256);Barrier();Add(x,x,v_,256);Barrier();
            Muls(x,x,-a,256);Barrier();
        }
    }
    __aicore__ inline uint64_t RecordBase(uint32_t slot,uint32_t lane) {
        return static_cast<uint64_t>(GetBlockIdx()/GetSubBlockNum())*(4*record_.bytes)+
               static_cast<uint64_t>(2*slot+lane)*record_.bytes;
    }
    __aicore__ inline void RawK(const Work &w,uint32_t lane,uint32_t row,
                                LocalTensor<float> dst) {
        if constexpr(sizeof(InputT)==sizeof(float)) {
            // A 64x256 FP32 K tile would overlap the q/kh banks of this
            // 184 KiB UB layout. Fetch one row from the original GM input;
            // every downstream matrix panel remains FP32 and Cube-resident.
            const auto &t=a_.tiling;
            const uint64_t stride=static_cast<uint64_t>(
                t.inputSequenceMajor?t.valueHeadNum:1)*256;
            const uint64_t off=QkvInputOffset(t,w,w.head[lane],t.valueHeadNum,256)+
                static_cast<uint64_t>(row)*stride;
            Read<InputT>(dst,a_.k,off,256);
        } else {
            Cast(dst,rawK_[row*256],RoundMode::CAST_NONE,256);Barrier();
        }
    }
    __aicore__ inline void NormalizedK(const Work &w,uint32_t lane,uint32_t row,
                                        LocalTensor<float> dst) {
        if constexpr(sizeof(InputT)==sizeof(float)) {
            // The first two 16-row bands remain normalized in the otherwise
            // unused FP32 rawK_ bank until this work's Rhs has retired.
            if(row<32) {
                Adds(dst,rawK_[row*256],0.0F,256);Barrier();
                return;
            }
        }
        RawK(w,lane,row,dst);
        ScalarReady();const float rstd=small_.GetValue(256+row);
        VectorAfterScalar();
        Muls(dst,dst,rstd,256);Barrier();
    }
    __aicore__ inline void Factor(LocalTensor<float> dst,
                                  LocalTensor<float> src,LocalTensor<float> exponent) {
        if(a_.tiling.useExp2) {
            Muls(exponent,exponent,0.6931471805599453F,256);Barrier();
        }
        Exp(exponent,exponent,256);Barrier();Mul(dst,src,exponent,256);Barrier();
    }
    __aicore__ inline void AdaptiveBand(const Work &w,uint32_t lane,uint32_t bandBegin,
        uint32_t valid,uint64_t record,uint64_t &mask,uint64_t &minusRows,bool prefixQualified) {
        const auto &t=a_.tiling;uint32_t begin=bandBegin;
        const uint32_t bandEnd=bandBegin+valid;
        while(begin<bandEnd) {
            uint32_t count=16;
            while(count>bandEnd-begin)count/=2;
            if(prefixQualified) {
                Prefix::Bounds bounds(g_,dma_,small_,factor_,256,t.useExp2,vs_);
                while(true) {
                    const float span=bounds.Anchor(begin,count);
                    if(span<=84.0F || count==1)break;
                    count/=2;
                }
            } else {
            while(count>1) {
                Sub(small_,g_[begin*256],g_[(begin+count-1)*256],256);Barrier();
                if(t.useExp2){Muls(small_,small_,0.6931471805599453F,256);Barrier();}
                ReduceMax(small_[1536],small_,factor_,256);ScalarReady();
                if(small_.GetValue(1536)<=(t.normMode?86.0F:60.0F))break;
                count/=2;
            }
            }
            const uint32_t end=begin+count;mask|=uint64_t{1}<<(end-1);
            if(!prefixQualified) {
            if(t.normMode) {
                Muls(small_[512],g_[begin*256],0.5F,256);Barrier();
                Muls(small_[768],g_[(end-1)*256],0.5F,256);Barrier();
                Add(small_[512],small_[512],small_[768],256);Barrier();
            } else {Adds(small_[512],g_[begin*256],0.0F,256);Barrier();}
            }
            for(uint32_t row=begin;row<end;++row) {
                const uint32_t local=row-bandBegin;
                Sub(small_,g_[row*256],small_[512],256);Barrier();
                Factor(q_[local*256],q_[local*256],small_);
                Mul(kh_[local*256],kh_[local*256],small_,256);Barrier();
            }
            const uint32_t local=begin-bandBegin;
            Write(a_.workspace+record+record_.qPlus,begin*256,q_[local*256],count*256);
            Write(a_.workspace+record+record_.kPlus,begin*256,kh_[local*256],count*256);
            for(uint32_t j=0;j<end;j+=16) {
                const uint32_t rows=end-j<16?end-j:16;
                for(uint32_t i=0;i<rows;++i) {
                    const uint32_t row=j+i;
                    NormalizedK(w,lane,row,v_);
                    Sub(small_,small_[512],g_[row*256],256);Barrier();
                    Factor(factor_[i*256],v_,small_);
                }
                Write(a_.workspace+record+record_.kMinus,(minusRows+j)*256,factor_,rows*256);
            }
            minusRows+=end;begin=end;
        }
    }
    __aicore__ inline void Header(uint64_t record,uint64_t mask) {
        auto bits=small_.ReinterpretCast<uint32_t>()[1280];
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
    }
    __aicore__ inline void Prepare(const Work &w,uint32_t lane,uint32_t slot) {
        const auto &t=a_.tiling;const uint32_t h=w.head[lane];
        const uint64_t keyIn=QkvInputOffset(t,w,h,t.valueHeadNum,256);
        const uint64_t gateIn=GateInputOffset(t,w,h,256);
        const uint64_t cache=Out(t,w,h,t.valueHeadNum,256);
        const uint64_t stride=static_cast<uint64_t>(t.inputSequenceMajor?t.valueHeadNum:1)*256;
        auto gmK=Gm<InputT>(a_.k);
        DataCopyExtParams kCopy{static_cast<uint16_t>(w.rows),
            static_cast<uint32_t>(256*sizeof(InputT)),
            static_cast<uint32_t>(t.inputSequenceMajor?
                (t.valueHeadNum-1)*256*sizeof(InputT):0),0,0};
        DataCopyPadExtParams<InputT> kPad{false,0,0,0};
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
        for(uint32_t row=0;row<w.rows;++row) {
            ActivateGate(g_[row*256],w,lane);
            if(t.useExp2) {Muls(g_[row*256],g_[row*256],1.4426950408889634F,256);Barrier();}
        }
        for(uint32_t row=w.rows;row<64;++row)Duplicate(g_[row*256],0.0F,256);
        Barrier();
        // Preactivated FP32 inputs can contain cancelling positive steps.
        // Four vector reductions classify a whole chunk once; nonpositive
        // steps (including strong decay) use the batched K128 scan. Only a
        // chunk with a positive step needs the compensated pair scan.
        // Prototype's covered domain is offline-qualified finite nonincreasing G.
        // Positive/exceptional domains retain old behavior and remain an open gate.
        const bool mayCompensate=t.gateMode==0;
        bool compensated=false,nonIncreasing=true,mild=t.normMode!=0;
        for(uint32_t band=0;band<4;++band) {
            ReduceMax(small_,g_[band*4096],factor_,4096);ScalarReady();
            if(small_.GetValue(0)>0.0F) {
                if(mayCompensate)compensated=true;
                nonIncreasing=false;
            }
            if(mild) {
                ReduceMin(small_,g_[band*4096],factor_,4096);ScalarReady();
                if(small_.GetValue(0)<(t.useExp2?-7.213475204444817F:-5.0F))mild=false;
            }
        }
        uint64_t endMask=0,minusRows=0;
        GateScan scan;scan.Init(q_); // scan borrows 38 KiB across q/kh/factor.
        scan.Run(g_,compensated);
        const bool prefixQualified=t.normMode && !nonIncreasing &&
            Prefix::Bounds(g_,dma_,small_,factor_,256,t.useExp2,vs_).Eligible(w.rows);
        const bool adaptive=(nonIncreasing && !mild)||prefixQualified;
        Write(a_.gk,cache,g_,w.rows*256);
        if constexpr(sizeof(InputT)==sizeof(float)) {
            const uint32_t cached=w.rows<32?w.rows:32;
            if(cached) {
                // rawK_ is exactly 32 KiB. Batch the strided GM input for
                // the two most frequently reused K groups into that bank.
                DataCopyExtParams cachedCopy{
                    static_cast<uint16_t>(cached),
                    static_cast<uint32_t>(256*sizeof(InputT)),
                    static_cast<uint32_t>(t.inputSequenceMajor?
                        (t.valueHeadNum-1)*256*sizeof(InputT):0),0,0};
                SetFlag<HardEvent::V_MTE2>(vmte2_);
                WaitFlag<HardEvent::V_MTE2>(vmte2_);
                DataCopyPad(rawK_,gmK[keyIn],cachedCopy,kPad);
                ReadReady();
            }
        }
        for(uint32_t row=0;row<w.rows;++row) {
            float rstd;
            if constexpr(sizeof(InputT)==sizeof(float)) {
                if(row<32) rstd=Normalize(rawK_[row*256],t.normMode!=0);
                else {RawK(w,lane,row,kh_);rstd=Normalize(kh_,t.normMode!=0);}
            } else {
                RawK(w,lane,row,kh_);
                rstd=Normalize(kh_,t.normMode!=0);
            }
            small_.SetValue(256+row,rstd);
            const float beta=Beta(w,lane,row);
            small_.SetValue(384+row,beta);
        }
        // Four 16-row bands; all Kminus prefixes use the current band anchor.
        const uint64_t record=RecordBase(slot,lane);
        for(uint32_t band=0;band<4;++band) {
            const uint32_t begin=band*16,end=begin+16;
            const uint32_t valid=begin<w.rows?(w.rows-begin<16?w.rows-begin:16):0;
            if(valid) {
                if constexpr(sizeof(InputT)==sizeof(float)) {
                    // FP32's 16-row Q band is 16 KiB, while the raw DMA bank
                    // is 8 KiB. Transfer one row through that bank and place
                    // it in the 16 KiB FP32 q bank before normalization.
                    for(uint32_t i=0;i<valid;++i)
                        Read<InputT>(q_[i*256],a_.q,
                            keyIn+static_cast<uint64_t>(begin+i)*stride,256);
                } else {
                    DataCopyExtParams qCopy{static_cast<uint16_t>(valid),
                        static_cast<uint32_t>(256*sizeof(InputT)),
                        static_cast<uint32_t>(t.inputSequenceMajor?
                            (t.valueHeadNum-1)*256*sizeof(InputT):0),0,0};
                    DataCopyPad(raw_.ReinterpretCast<InputT>(),
                        Gm<InputT>(a_.q)[keyIn+begin*stride],qCopy,kPad);
                    ReadReady();
                    Cast(q_,raw_.ReinterpretCast<InputT>(),RoundMode::CAST_NONE,
                         valid*256);Barrier();
                }
            }
            for(uint32_t i=begin;i<end;++i) {
                if(i<w.rows) {
                    float rstd=Normalize(q_[(i-begin)*256],t.normMode!=0);
                    // ReduceSum uses the low scratch region on later rows.
                    small_.SetValue(1024+i,rstd);
                } else Duplicate(q_[(i-begin)*256],0.0F,256);
            }
            Barrier();
            if(valid && a_.qHat!=nullptr)
                Write(a_.qHat,cache+begin*256,q_,valid*256);
            const uint32_t last=w.rows<end?w.rows-1:end-1;
            for(uint32_t i=0;i<16;++i) {
                const uint32_t row=begin+i;
                if(row<w.rows)NormalizedK(w,lane,row,kh_[i*256]);
                else Duplicate(kh_[i*256],0.0F,256);
            }
            Barrier();
            if(valid && a_.kHat!=nullptr)
                Write(a_.kHat,cache+begin*256,kh_,valid*256);
            Muls(small_[512],g_[begin*256],0.5F,256);Barrier();
            Muls(small_[768],g_[last*256],0.5F,256);Barrier();
            Add(small_[512],small_[512],small_[768],256);Barrier();
            for(uint32_t i=0;i<16;++i) {
                const uint32_t row=begin+i;
                if(row<w.rows) {
                    // qg uses qhat before the q_ bank becomes record_.qPlus.
                    Adds(small_,g_[row*256],0.0F,256);Barrier();
                    Factor(v_[i*256],q_[i*256],small_);
                    Muls(factor_[i*256],v_[i*256],t.scale,256);Barrier();
                }
            }
            if(valid && a_.qg!=nullptr)
                Write(a_.qg,cache+begin*256,v_,valid*256);
            if(valid)Write(a_.qgScaled,cache+begin*256,factor_,valid*256);
            if(adaptive) {
                if(valid)AdaptiveBand(w,lane,begin,valid,record,endMask,minusRows,prefixQualified);
            } else {
            for(uint32_t i=0;i<valid;++i) {
                const uint32_t row=begin+i;
                Sub(small_,g_[row*256],small_[512],256);Barrier();
                Factor(q_[i*256],q_[i*256],small_);
                Sub(small_,g_[row*256],small_[512],256);Barrier();
                Factor(kh_[i*256],kh_[i*256],small_);
            }
            Write(a_.workspace+record+record_.qPlus,begin*256,q_,4096);
            Write(a_.workspace+record+record_.kPlus,begin*256,kh_,4096);
            const uint64_t minus=record_.kMinus+4ULL*16*(band*(band+1)/2)*256;
            for(uint32_t group=0;group<=band;++group) {
                const uint32_t jBegin=group*16;
                const bool cachedK=sizeof(InputT)==sizeof(float) &&
                    a_.kHat!=nullptr;
                if constexpr(sizeof(InputT)==sizeof(float)) {
                    if(cachedK) {
                        // The public FP32 k_hat band was published by Write
                        // before this factor group. One contiguous 16-row
                        // MTE2 read replaces sixteen strided raw-K reads and
                        // sixteen repeat normalizations; kh_ is free after
                        // record_.kPlus is written.
                        const uint32_t present=jBegin<w.rows?
                            (w.rows-jBegin<16?w.rows-jBegin:16):0;
                        if(present)Read<float>(kh_,a_.kHat,
                            cache+static_cast<uint64_t>(jBegin)*256,
                            present*256);
                        for(uint32_t m=present;m<16;++m)
                            Duplicate(kh_[m*256],0.0F,256);
                        Barrier();
                    }
                }
                for(uint32_t j=jBegin;j<jBegin+16;++j) {
                    if constexpr(sizeof(InputT)==sizeof(float)) {
                        if(!cachedK && j<32 && j<w.rows) {
                            Sub(small_,small_[512],g_[j*256],256);Barrier();
                            Factor(factor_[(j-jBegin)*256],
                                   rawK_[j*256],small_);
                            continue;
                        }
                    }
                    if(!cachedK) {
                        if(j<w.rows)NormalizedK(w,lane,j,kh_);
                        else Duplicate(kh_,0.0F,256);
                    }
                    Sub(small_,small_[512],g_[j*256],256);Barrier();
                    Factor(factor_[(j-jBegin)*256],
                        cachedK?kh_[(j-jBegin)*256]:kh_,small_);
                }
                Write(a_.workspace+record+minus,jBegin*256,factor_,4096);
            }
            }
        }
        if(adaptive) {
            // P/X/relay0/relay1 are dead before RAW_READY; seed one64x256 zero tile.
            Duplicate(factor_,0.0F,4096);Barrier();
            for(uint32_t block=0;block<4;++block)
                Write(a_.workspace+record+record_.p,block*4096,factor_,4096);
        }
        Header(record,endMask);
        const uint64_t scalarCache=Out(t,w,h,t.valueHeadNum,1);
        if(a_.qRstd!=nullptr)Write(a_.qRstd,scalarCache,small_[1024],w.rows);
        if(a_.kRstd!=nullptr)Write(a_.kRstd,scalarCache,small_[256],w.rows);
        if(a_.betaEff!=nullptr)Write(a_.betaEff,scalarCache,small_[384],w.rows);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void RhsReadRows(LocalTensor<float> dst,GM_ADDR ptr,
        uint64_t off,uint64_t stride,uint32_t rows) {
        const uint64_t gap=(stride-256)*sizeof(InputT);
        // DataCopyExtParams stores its GM row gap in uint32 bytes. Preserve
        // the original uint64 address path if an unusual head pitch exceeds it.
        if(gap>0xffffffffULL) {
            for(uint32_t i=0;i<rows;++i)Read<InputT>(dst[i*256],ptr,off+i*stride,256);
            return;
        }
        auto gm=Gm<InputT>(ptr); // Retain the production CACHE_MODE_DISABLE.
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
        // Adaptive anchors are dead after Prepare/PAYLOAD. The real rstd,
        // beta, q-rstd and integer header regions remain untouched.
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
    __aicore__ inline void Rhs(const Work &w,uint32_t lane,uint32_t slot) {
        const auto &t=a_.tiling;const uint32_t h=w.head[lane];
        const uint64_t record=RecordBase(slot,lane);
        const uint64_t cache=Out(t,w,h,t.valueHeadNum,256);
        const uint64_t input=QkvInputOffset(t,w,h,t.valueHeadNum,256);
        const uint64_t stride=static_cast<uint64_t>(t.inputSequenceMajor?t.valueHeadNum:1)*256;
        VectorAfterScalar(); // Prepare scalar coefficient stores -> Copy/Brcb.
        for(uint32_t band=0;band<4;++band) {
            const uint32_t begin=band*16;
            const uint32_t valid=begin<w.rows?(w.rows-begin<16?w.rows-begin:16):0;
            Duplicate(q_,0.0F,4096);Duplicate(factor_,0.0F,4096);Barrier();
            if(valid) {
                RhsCoefficients(begin,valid);auto kSource=kh_;
                if constexpr(sizeof(InputT)==sizeof(float)) {
                    // These rows already contain the exact normalized bits.
                    if(begin<32)kSource=rawK_[begin*256];
                    else {
                        RhsReadRows(kh_,a_.k,input+begin*stride,stride,valid);
                        RhsRowScale(kh_,kh_,small_[512],valid);
                    }
                } else {
                    Cast(kh_,rawK_[begin*256],RoundMode::CAST_NONE,valid*256);Barrier();
                    RhsRowScale(kh_,kh_,small_[512],valid);
                }
                Adds(q_,g_[begin*256],0.0F,valid*256);Barrier();RhsExp(q_,valid*256);
                Mul(q_,kSource,q_,valid*256);Barrier();RhsRowScale(q_,q_,small_[640],valid);
                for(uint32_t c=0;c<4;++c)
                    Sub(v_[c*64],g_[(w.rows-1)*256+c*64],g_[begin*256+c*64],
                        static_cast<uint64_t>(64),static_cast<uint8_t>(valid),{1,1,1,32,0,32});
                Barrier();RhsExp(v_,valid*256);Mul(v_,kSource,v_,valid*256);Barrier();
                RhsReadRows(factor_,a_.v,input+begin*stride,stride,valid);
                RhsRowScale(factor_,factor_,small_[640],valid);
            }
            // valid0 still clears the two complete RHS bands in the record.
            Write(a_.workspace+record+record_.rhsK,begin*256,q_,4096);
            Write(a_.workspace+record+record_.rhsV,begin*256,factor_,4096);
            if(valid)Write(a_.kg,cache+begin*256,v_,valid*256);
        }
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Lower(const Work &w,uint32_t lane,uint32_t slot) {
        const auto &t=a_.tiling;const uint32_t h=w.head[lane];
        const uint64_t record=RecordBase(slot,lane);
        const uint64_t score=Out(t,w,h,t.valueHeadNum,64);
        auto p=g_,x=g_[4096],aqk=factor_;
        Duplicate(p,0.0F,4096);Duplicate(x,0.0F,4096);
        Duplicate(aqk,0.0F,4096);
        ScalarReady(); // V clears must retire before scalar diagonal stores.
        for(uint32_t i=0;i<64;++i)x.SetValue(i*64+i,1.0F);
        VectorAfterScalar(); // Identity stores retire before row Vector writes.
        for(uint32_t band=0;band<4;++band) {
            const uint32_t begin=band*16;
            if(begin>=w.rows)break;
            const uint64_t bandRaw=record_.raw+static_cast<uint64_t>(band)*8*KiB;
            // One DMA per half-band, instead of two GM reads for every row.
            // Fixpipe's physical pitch is 64 columns; only j<=i is consumed.
            Read<float>(q_,a_.workspace+record+bandRaw,0,1024);
            Read<float>(kh_,a_.workspace+record+bandRaw,1024,1024);
            const uint32_t end=w.rows<begin+16?w.rows:begin+16;
            for(uint32_t i=begin;i<end;++i) {
                const uint32_t local=i-begin;
                const float beta=small_.GetValue(384+i);
                Muls(aqk[i*64],q_[local*64],t.scale,i+1);
                if(i) {
                    Muls(p[i*64],kh_[local*64],-beta,i);
                    Muls(x[i*64],kh_[local*64],-beta,i);
                }
            }
        }
        StoreAfterScalar(); // Covers the identity stores before public/GM MTE3.
        Write(a_.aqk,score,aqk,w.rows*64);
        // record_.x starts as I+record_.p. Form the exact identity once per work and publish
        // it with Lower, instead of editing the squared GM relay 5 times.
        Sub(aqk,x,p,4096);Barrier();
        Write(a_.workspace+record+record_.identity,0,aqk,4096);
        Write(a_.workspace+record+record_.p,0,p,4096);
        Write(a_.workspace+record+record_.x,0,x,4096);
        PipeBarrier<PIPE_ALL>();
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
