// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "chunk_kda_fwd_prepare_common.h"
#include "chunk_kda_fwd_prepare_vector.h"
#include "chunk_kda_fwd_prepare_bf128_norm.h"
#include "chunk_kda_fwd_prepare_small_layout.h"
#include "chunk_kda_fwd_prepare_small_adaptive.h"
#include "chunk_kda_fwd_prepare_small_scan.h"
#include "chunk_kda_fwd_prepare_private_pair_repeat.h"
#include "chunk_kda_fwd_prepare_small_kminus_batch.h"
#include "chunk_kda_fwd_prepare_private_prefix_resident.h"
#include "chunk_kda_fwd_prepare_private_beta_packed.h"
#include "chunk_kda_fwd_prepare_private_absolute_qg.h"
#include "chunk_kda_fwd_prepare_private_adaptive_qkplus.h"
#include "chunk_kda_fwd_prepare_private_rhs128.h"

namespace KdaPrepare::Arch22::Small {
using namespace AscendC;

template<class InputT,class GateT,class BetaT>
class VectorStage {
    const PrepareKernelArgs &a_;
    TPipe &pipe_;
    const uint32_t key_,value_,kp_,vp_;
    const RecordLayout record_;
    TBuf<TPosition::VECCALC> ub_;
    LocalTensor<float> g_,q_,kh_,factor_,v_,raw_,dma_,small_;
    TEventID vmte2_,mte2v_,vmte3_,mte3v_,vs_,sv_,smte3_;
    bool safeExp_[2]{false,false};
    __aicore__ inline bool WantOut(uint32_t bit) const {
        return (a_.tiling.pipelineVariant & 0x80U)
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
        // MTE2 must not replace a UB destination until its last Vector
        // consumer retires. This also protects the shared conversion bank
        // used by the 16-bit input variants.
        SetFlag<HardEvent::V_MTE2>(vmte2_);
        WaitFlag<HardEvent::V_MTE2>(vmte2_);
        DataCopyExtParams cp{1,static_cast<uint32_t>(count*sizeof(T)),0,0,0};
        DataCopyPadExtParams<T> pad{true,0,0,0};
        if constexpr(sizeof(T)==sizeof(float)) {
            if ((count & 7U) == 0) {
                DataCopyPad(dst,gm[off],cp,pad);ReadReady();
            } else {
                DataCopyPad(dma_,gm[off],cp,pad);ReadReady();
                Adds(dst,dma_,0.0F,count);Barrier();
            }
        } else {
            auto transfer=dma_.ReinterpretCast<T>();
            DataCopyPad(transfer,gm[off],cp,pad);ReadReady();
            Cast(dst,transfer,RoundMode::CAST_NONE,count);
            Barrier();
        }
    }
    __aicore__ inline void Write(GM_ADDR ptr,uint64_t off,
                                  LocalTensor<float> src,uint32_t count,bool drain=true) {
        if(ptr==nullptr || count==0)return;
        auto gm=Gm<float>(ptr);
        WriteReady();
        DataCopyExtParams cp{1,static_cast<uint32_t>(count*4),0,0,0};
        DataCopyPad(gm[off],src,cp);
        if(drain)DrainStores();
    }
    // Public caches have the exact logical row width; local factors and
    // operands have Kp/Vp. DataCopyPad stores only blockLen bytes per GM row,
    // including on the last row of the tensor.
    __aicore__ inline void WriteRows(GM_ADDR ptr,uint64_t off,
                                     LocalTensor<float> src,uint32_t rows,
                                     uint32_t logical,uint32_t padded) {
        if(ptr==nullptr || rows==0)return;
        // Aligned public rows are contiguous in both UB and GM. One MTE3
        // transaction also retires the source after its final VEC writer;
        // the short K60/K100 rows keep their exact per-row bound.
        if(logical==padded) {
            Write(ptr,off,src,rows*logical);
            return;
        }
        // UB advances by padded*4 bytes. MTE3 rounds each source blockLen
        // up to a 32-byte data block before applying srcStride, whereas GM
        // advances by the exact logical*4 bytes (dstStride is byte-based).
        // K60: 240 -> 256 UB bytes, gap 0 blocks. K100: 400 -> 416 UB
        // bytes, then gap 3 blocks to the next 512-byte padded row.
        const uint32_t blockBytes=logical*4;
        const uint32_t roundedBytes=(blockBytes+31U)&~31U;
        const uint32_t gapBlocks=(padded*4-roundedBytes)/32;
        DataCopyExtParams cp{static_cast<uint16_t>(rows),blockBytes,
            gapBlocks,0,0};
        WriteReady();
        DataCopyPad(Gm<float>(ptr)[off],src,cp);
        SetFlag<HardEvent::MTE3_V>(mte3v_);
        WaitFlag<HardEvent::MTE3_V>(mte3v_);
    }
    template<class T> __aicore__ inline void ReadPadded(
        LocalTensor<float> dst,GM_ADDR ptr,uint64_t off,
        uint32_t logical,uint32_t padded) {
        // VEC destinations must start on a 32-byte boundary. Clearing only
        // dst[logical] faults for K60/K100; clear the aligned whole row first.
        if(padded>logical) {Duplicate(dst,0.0F,padded);Barrier();}
        Read<T>(dst,ptr,off,logical);
    }
    template<class T> __aicore__ inline void ReadAlignedRows(
        LocalTensor<float> dst,GM_ADDR ptr,uint64_t off,
        uint32_t rows,uint32_t width,uint32_t headCount) {
        if(rows==0)return;
        // This path is only called when the logical width already fills its
        // 32-byte UB row. GM tokens can be interleaved by head, while UB rows
        // remain contiguous. The source stride is measured in bytes.
        const uint32_t count=rows*width;
        const uint32_t gap=(headCount-1)*width*sizeof(T);
        DataCopyExtParams cp{static_cast<uint16_t>(rows),
            static_cast<uint32_t>(width*sizeof(T)),gap,0,0};
        DataCopyPadExtParams<T> pad{true,0,0,0};
        SetFlag<HardEvent::V_MTE2>(vmte2_);
        WaitFlag<HardEvent::V_MTE2>(vmte2_);
        if constexpr(sizeof(T)==sizeof(float)) {
            DataCopyPad(dst,Gm<T>(ptr)[off],cp,pad);
            ReadReady();
        } else {
            auto transfer=dma_.ReinterpretCast<T>();
            DataCopyPad(transfer,Gm<T>(ptr)[off],cp,pad);
            ReadReady();
            Cast(dst,transfer,RoundMode::CAST_NONE,count);
            Barrier();
        }
    }
    template<class T> __aicore__ inline void ReadPaddedRows(
        LocalTensor<float> dst,GM_ADDR ptr,uint64_t off,
        uint32_t rows,uint32_t logical,uint32_t padded,
        uint32_t headCount) {
        if(rows==0)return;
        // Copy each exact GM row. A2 DataCopyPad permits at most 32 bytes of
        // left+right padding: K60 fits, but K100 needs a zeroed UB bank and
        // a destination stride over its remaining padded tail.
        const uint32_t count=rows*padded;
        const uint32_t gap=(headCount-1)*logical*sizeof(T);
        const uint32_t tailBytes=(padded-logical)*sizeof(T);
        const bool directPad=tailBytes<=32;
        const uint32_t roundedBytes=(logical*sizeof(T)+31U)&~31U;
        const uint32_t dstGapBlocks=directPad?0:
            (padded*sizeof(T)-roundedBytes)/32;
        DataCopyExtParams cp{static_cast<uint16_t>(rows),
            static_cast<uint32_t>(logical*sizeof(T)),gap,dstGapBlocks,0};
        // The copied row must explicitly zero the final partial 32-byte
        // block. A pre-zeroed UB destination alone does not establish the
        // values of bytes written by DataCopyPad in that block.
        const uint32_t rightElems=directPad?padded-logical:
            (roundedBytes-logical*sizeof(T))/sizeof(T);
        DataCopyPadExtParams<T> pad{true,0,
            static_cast<uint8_t>(rightElems),0};
        if(!directPad) {
            if constexpr(sizeof(T)==sizeof(float))
                Duplicate(dst,0.0F,count);
            else
                Duplicate(dma_,0.0F,count*sizeof(T)/4);
            Barrier();
        }
        SetFlag<HardEvent::V_MTE2>(vmte2_);
        WaitFlag<HardEvent::V_MTE2>(vmte2_);
        if constexpr(sizeof(T)==sizeof(float)) {
            DataCopyPad(dst,Gm<T>(ptr)[off],cp,pad);
            ReadReady();
        } else {
            auto transfer=dma_.ReinterpretCast<T>();
            DataCopyPad(transfer,Gm<T>(ptr)[off],cp,pad);
            ReadReady();
            Cast(dst,transfer,RoundMode::CAST_NONE,count);
            Barrier();
        }
    }
    __aicore__ inline void RefinedRsqrt(LocalTensor<float> rstd,uint32_t rows) {
        // The square bank's last consumer (WholeReduceSum) has retired.
        // Keep S after epsilon; original rstd is the exact fallback source.
        auto saved=dma_,temp=dma_[64],refined=dma_[128];
        Duplicate(saved,1.0F,64);Barrier();
        Adds(saved,rstd,0.0F,rows);Barrier();
        Rsqrt(rstd,rstd,rows);Barrier();
        // Preserve (S*r)*r: r*r alone can underflow at large finite S.
        Mul(temp,saved,rstd,rows);Barrier();
        Mul(temp,temp,rstd,rows);Barrier();
        Muls(temp,temp,-0.5F,rows);Barrier();
        Adds(temp,temp,1.5F,rows);Barrier();
        Mul(refined,rstd,temp,rows);Barrier();
        auto masks=factor_.ReinterpretCast<uint16_t>();
        auto m0=masks,m1=masks[16];
        Duplicate(masks,static_cast<uint16_t>(0),32);Barrier();
        Compares(m0.ReinterpretCast<uint8_t>(),saved,1.1754943508222875e-38F,CMPMODE::GE,64);
        Barrier();
        Compares(m1.ReinterpretCast<uint8_t>(),saved,3.4028234663852886e38F,CMPMODE::LE,64);
        Barrier();
        And(m0,m0,m1,static_cast<int32_t>(16));Barrier();
        // Disjoint Select and raw vcopy avoid a Select alias assumption.
        // Only real rows are written: Q owns one 16-row rstd band.
        Select(temp,m0.ReinterpretCast<uint8_t>(),refined,rstd,SELMODE::VSEL_CMPMASK_SPR,rows);
        Barrier();
        Copy(rstd.ReinterpretCast<uint32_t>(),temp.ReinterpretCast<uint32_t>(),
             static_cast<uint64_t>(rows),1,{1,1,8,8});
        // Select's mask reads retire before the caller reuses factor_ in Brcb.
        Barrier();
    }
    __aicore__ inline bool PrivateBf128Compute() const {
        if constexpr(IsSameType<InputT,bfloat16_t>::value) {
            const auto &t=a_.tiling;
            return key_==128 && value_==128 && t.gateMode==0;
        }
        return false;
    }
    __aicore__ inline bool LegacyBf128Normalize() const {
        return PrivateBf128Compute() && a_.tiling.normMode==1;
    }
    __aicore__ static inline int32_t CeilLog2Pos(float value) {
        if(!(value>0.0F))return -127;
        uint32_t bits=0;
        __builtin_memcpy(&bits,&value,sizeof(bits));
        const uint32_t expBits=(bits>>23)&0xffU;
        if(expBits==0xffU)return 128; // Inf or NaN
        const int32_t e=static_cast<int32_t>(expBits)-127;
        return (bits&0x7fffffU)?(e+1):e;
    }
    __aicore__ inline float CausalSpanLimit(float maxQ,float maxK,bool midpoint) const {
        constexpr float kLn2=0.6931471805599453F;
        const int32_t eq=CeilLog2Pos(maxQ);
        const int32_t ek=CeilLog2Pos(maxK);
        if(eq>=128 || ek>=128)return 0.0F;
        const int32_t em=eq>ek?eq:ek;
        const int32_t ekp=kp_==128?7:6;
        // Keep kp_ * max(|q|,|k|) * |k| * exp(span) <= 2^122 < FLT_MAX.
        float limit=static_cast<float>(122-ekp-em-ek)*kLn2;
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
    __aicore__ inline void ComputeRowAbsMax(LocalTensor<float> dst,
                                            LocalTensor<float> src,uint32_t rows) {
        if(rows==0)return;
        Abs(dma_,src,rows*kp_);Barrier();
        if(kp_==128) {
            BinaryRepeatParams half{1,1,1,16,16,16};
            Max(dma_,dma_,dma_[64],64,rows,half);Barrier();
        }
        WholeReduceMax(dst,dma_,64,rows,1,1,kp_/8,ReduceOrder::ORDER_ONLY_VALUE);Barrier();
    }
    __aicore__ inline void NormalizeQ(uint32_t begin,uint32_t rows,bool enabled) {
        auto rstd=small_[1024+begin];
        Duplicate(rstd,1.0F,16);Barrier();
        if(!enabled || rows==0)return;
        if(LegacyBf128Normalize()) {
            Bf128Norm::Normalize(q_,rstd,dma_,factor_,rows,2,a_.tiling.epsilon);
            return;
        }
        // Q is a 16-row band. Its input conversion has retired, so dma_
        // can hold all FP32 squares without displacing the resident K/G.
        Mul(dma_,q_,q_,rows*kp_);Barrier();
        if(kp_==128) {
            BinaryRepeatParams half{1,1,1,16,16,16};
            Add(dma_,dma_,dma_[64],64,rows,half);Barrier();
        }
        WholeReduceSum(rstd,dma_,64,rows,1,1,kp_/8);Barrier();
        Adds(rstd,rstd,a_.tiling.epsilon,rows);Barrier();
        RefinedRsqrt(rstd,rows);
        Brcb(factor_,rstd,2,{1,8});Barrier();
        BinaryRepeatParams rowScale{1,1,0,
            static_cast<uint8_t>(kp_/8),static_cast<uint8_t>(kp_/8),1};
        Mul(q_,q_,factor_,64,rows,rowScale);
        if(kp_==128)Mul(q_[64],q_[64],factor_,64,rows,rowScale);
        Barrier();
    }
    __aicore__ inline void NormalizeK(uint32_t rows,bool enabled) {
        auto rstd=small_[256];
        Duplicate(rstd,1.0F,64);Barrier();
        if(!enabled)return;
        if(LegacyBf128Normalize()) {
            Bf128Norm::Normalize(kh_,rstd,dma_,factor_,rows,8,a_.tiling.epsilon);
            return;
        }
        // The input conversion has retired. Its DMA bank is now a 64xKp
        // FP32 square bank, independent of gate and normalized-K residency.
        Mul(dma_,kh_,kh_,rows*kp_);Barrier();
        if(kp_==128) {
            BinaryRepeatParams half{1,1,1,16,16,16};
            Add(dma_,dma_,dma_[64],64,rows,half);Barrier();
        }
        WholeReduceSum(rstd,dma_,64,rows,1,1,kp_/8);Barrier();
        Adds(rstd,rstd,a_.tiling.epsilon,rows);Barrier();
        RefinedRsqrt(rstd,rows);
        // Each scalar is expanded to eight FP32 lanes. The source matrix
        // remains in kh_; factor_ is free until score-factor generation.
        Brcb(factor_,rstd,8,{1,8});Barrier();
        BinaryRepeatParams rowScale{1,1,0,
            static_cast<uint8_t>(kp_/8),static_cast<uint8_t>(kp_/8),1};
        Mul(kh_,kh_,factor_,64,rows,rowScale);
        if(kp_==128)Mul(kh_[64],kh_[64],factor_,64,rows,rowScale);
        Barrier();
    }
    __aicore__ inline void LoadBatchBeta(const Work &w,uint32_t lane) {
        const auto &t=a_.tiling;
        const uint32_t h=w.head[lane];
        auto betaDst=small_[384];
        if(w.rows<64) {Duplicate(betaDst,0.0F,64);Barrier();}
        if(w.rows==0)return;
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
            auto offsets=small_[1408].ReinterpretCast<uint32_t>();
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
        if(t.gateMode==0) {
            if(t.useExp2 && w.rows) {
                Muls(g_,g_,1.4426950408889634F,w.rows*kp_);Barrier();
            }
            if(w.rows<64) {Duplicate(g_[w.rows*kp_],0.0F,(64-w.rows)*kp_);Barrier();}
            return;
        }
        const uint32_t head=w.head[lane];
        if(t.hasDtBias && w.rows) {
            ReadPadded<float>(factor_,a_.dtBias,
                              static_cast<uint64_t>(head)*key_,key_,kp_);
            const uint8_t step=static_cast<uint8_t>(kp_/8);
            Add(g_,g_,factor_,uint64_t(64),static_cast<uint8_t>(w.rows),{1,1,1,step,step,0});
            if(kp_==128)Add(g_[64],g_[64],factor_[64],uint64_t(64),static_cast<uint8_t>(w.rows),{1,1,1,step,step,0});
            Barrier();
        }
        float a=1.0F;
        if(a_.aLog!=nullptr) {
            Read<float>(small_,a_.aLog,head,1);
            ScalarReady();
            const float raw=small_.GetValue(0);
            VectorAfterScalar();
            Duplicate(small_,raw,8);Barrier();
            Exp(small_,small_,8);ScalarReady();a=small_.GetValue(0);
            VectorAfterScalar();
        }
        for(uint32_t begin=0;begin<w.rows;begin+=16) {
            const uint32_t rows=w.rows-begin<16?w.rows-begin:16;
            const uint32_t n=rows*kp_;
            auto x=g_[begin*kp_];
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
                Adds(raw_,factor_,1.0F,n);Barrier();
                Adds(dma_,raw_,-1.0F,n);Barrier();
                Sub(dma_,factor_,dma_,n);Barrier();
                Div(dma_,dma_,raw_,n);Barrier();
                Ln(v_,raw_,n);Barrier();
                Add(v_,v_,dma_,n);Barrier();
                Maxs(x,x,0.0F,n);Barrier();Add(x,x,v_,n);Barrier();
                Muls(x,x,-a,n);Barrier();
            }
        }
        if(key_!=kp_ && w.rows) {
            Duplicate(factor_,1.0F,kp_);Barrier();ScalarReady();
            for(uint32_t c=key_;c<kp_;++c)factor_.SetValue(c,0.0F);
            VectorAfterScalar();
            const uint8_t step=static_cast<uint8_t>(kp_/8);
            const uint32_t colOff=kp_==128?64U:0U;
            Mul(g_[colOff],g_[colOff],factor_[colOff],uint64_t(64),
                static_cast<uint8_t>(w.rows),{1,1,1,step,step,0});
            Barrier();
        }
        if(t.useExp2 && w.rows) {
            Muls(g_,g_,1.4426950408889634F,w.rows*kp_);Barrier();
        }
        if(w.rows<64) {Duplicate(g_[w.rows*kp_],0.0F,(64-w.rows)*kp_);Barrier();}
    }
    __aicore__ inline uint64_t RecordBase(uint32_t slot,uint32_t lane) {
        return Small::RecordBase(GetBlockIdx()/GetSubBlockNum(),
                                 slot,lane,record_);
    }
    __aicore__ static inline float GroupMaxQ(const float *qRowMax,uint32_t localStart,uint32_t count) {
        float m=0.0F;
        for(uint32_t i=0;i<count;++i) {
            const float val=qRowMax[localStart+i];
            if(!(val<=m))m=val;
        }
        return m;
    }
    // Adaptive per-group splitting: valid rows are compact in Q/K storage;
    // only KMinus prefixes need the separately bounded arena. Every decision
    // for [begin, end) depends strictly on causal rows [0, end).
    __aicore__ inline void AdaptiveBand(const Work &w,uint32_t lane,uint32_t slot,
        uint32_t band,uint32_t valid,uint64_t record,uint64_t &mask,uint64_t &minusRows,
        bool usePrefixAnchor,bool residentPrefix,const float *kPrefMax,const float *qRowMax) {
        const auto &t=a_.tiling;
        const uint32_t bandBegin=band*16,bandEnd=bandBegin+valid;
        const uint64_t arena=AdaptiveBase(GetBlockIdx()/GetSubBlockNum(),slot,lane,
            t.usedCoreNum,t.smallAdaptiveRows,key_,value_);
        uint32_t begin=bandBegin;
        while(begin<bandEnd) {
            uint32_t count=16;
            while(count>bandEnd-begin)count/=2;
            if(usePrefixAnchor) {
                if(residentPrefix) {
                    Prefix::Resident128Bounds bounds(g_,v_,dma_,small_,factor_,t.useExp2,vs_);
                    while(true) {
                        const float span=bounds.Anchor(raw_,bandBegin,begin,count);
                        const float limit=t.normMode?84.0F:
                            CausalSpanLimit(GroupMaxQ(qRowMax,begin-bandBegin,count),kPrefMax[begin+count-1],true);
                        if(span<=limit || count==1)break;
                        count/=2;
                    }
                } else {
                    Prefix::Bounds bounds(g_,dma_,small_,factor_,kp_,t.useExp2,vs_);
                    while(true) {
                        const float span=bounds.Anchor(begin,count);
                        const float limit=t.normMode?84.0F:
                            CausalSpanLimit(GroupMaxQ(qRowMax,begin-bandBegin,count),kPrefMax[begin+count-1],true);
                        if(span<=limit || count==1)break;
                        count/=2;
                    }
                }
            } else {
                while(count>1) {
                    Sub(small_,g_[begin*kp_],g_[(begin+count-1)*kp_],kp_);Barrier();
                    if(t.useExp2) { Muls(small_,small_,0.6931471805599453F,kp_);Barrier(); }
                    ReduceMax(small_[128],small_,factor_,kp_);ScalarReady();
                    const float limit=t.normMode?86.0F:
                        CausalSpanLimit(GroupMaxQ(qRowMax,begin-bandBegin,count),kPrefMax[begin+count-1],false);
                    if(small_.GetValue(128)<=limit)break;
                    count/=2;
                }
            }
            const uint32_t end=begin+count;
            mask|=uint64_t{1}<<(end-1);
            if(!usePrefixAnchor) {
                if(t.normMode) {
                    Muls(small_[512],g_[begin*kp_],0.5F,kp_);Barrier();
                    Muls(small_[768],g_[(end-1)*kp_],0.5F,kp_);Barrier();
                    Add(small_[512],small_[512],small_[768],kp_);Barrier();
                } else {
                    Adds(small_[512],g_[begin*kp_],0.0F,kp_);Barrier();
                }
            }
            AdaptiveQKPlusBatch::Compute(q_[(begin-bandBegin)*kp_],
                v_[(begin-bandBegin)*kp_],g_[begin*kp_],kh_[begin*kp_],
                small_[512],dma_,count,kp_,t.useExp2,safeExp_[lane]);
            const uint32_t local=begin-bandBegin;
            Write(a_.workspace+record+record_.qPlus,static_cast<uint64_t>(begin)*kp_,q_[local*kp_],count*kp_,false);
            Write(a_.workspace+record+record_.kPlus,static_cast<uint64_t>(begin)*kp_,v_[local*kp_],count*kp_,false);
            const uint32_t n=((end+15)/16)*16;
            KminusBatch::Compute(dma_,small_[512],g_,kh_,end,n,kp_,t.useExp2,safeExp_[lane],factor_);
            Write(a_.workspace+arena,minusRows*kp_,dma_,n*kp_);
            minusRows+=n;begin=end;
        }
        (void)w;
    }
    __aicore__ inline void Header(uint64_t record,uint64_t mask) {
        ScalarReady();
        auto bits=small_.ReinterpretCast<uint32_t>()[1280];
        for(uint32_t i=0;i<16;++i)bits.SetValue(i,0);
        bits.SetValue(0,static_cast<uint32_t>(mask));
        bits.SetValue(1,static_cast<uint32_t>(mask>>32));
        StoreAfterScalar();
        DataCopy(Gm<uint32_t>(a_.workspace+record+record_.control),bits,16);
        DrainStores();
    }
public:
    __aicore__ inline VectorStage(const PrepareKernelArgs &a,TPipe &pipe)
        :a_(a),pipe_(pipe),key_(a.tiling.keyDim),value_(a.tiling.valueDim),
         kp_(Pad(key_)),vp_(PadValue(value_)),record_(RecordFor(key_,value_)) {}
    __aicore__ inline void Init() {
        pipe_.InitBuffer(ub_,180*1024);
        auto bytes=ub_.Get<uint8_t>();
        g_=bytes[0].ReinterpretCast<float>();
        kh_=bytes[32*1024].ReinterpretCast<float>();
        q_=bytes[64*1024].ReinterpretCast<float>();
        factor_=bytes[72*1024].ReinterpretCast<float>();
        v_=bytes[80*1024].ReinterpretCast<float>();
        raw_=bytes[112*1024].ReinterpretCast<float>();
        dma_=bytes[120*1024].ReinterpretCast<float>();
        small_=bytes[168*1024].ReinterpretCast<float>();
        vmte2_=pipe_.AllocEventID<HardEvent::V_MTE2>();
        mte2v_=pipe_.AllocEventID<HardEvent::MTE2_V>();
        vmte3_=pipe_.AllocEventID<HardEvent::V_MTE3>();
        mte3v_=pipe_.AllocEventID<HardEvent::MTE3_V>();
        vs_=pipe_.AllocEventID<HardEvent::V_S>();
        sv_=pipe_.AllocEventID<HardEvent::S_V>();
        smte3_=pipe_.AllocEventID<HardEvent::S_MTE3>();
        auto invIdx=small_[1600].ReinterpretCast<int32_t>();
        Duplicate(invIdx,int32_t(0),64);
        if(a_.tiling.inputSequenceMajor) {
            Duplicate(small_[1408].ReinterpretCast<uint32_t>(),uint32_t(0),64);
        }
        Barrier();ScalarReady();
        for(uint32_t row=0;row<64;++row)invIdx.SetValue(row,static_cast<int32_t>(row*64*4));
        if(a_.tiling.inputSequenceMajor) {
            auto offsets=small_[1408].ReinterpretCast<uint32_t>();
            const uint32_t stride=a_.tiling.valueHeadNum<=8?
                a_.tiling.valueHeadNum*sizeof(BetaT):32;
            for(uint32_t row=0;row<64;++row)offsets.SetValue(row,row*stride);
        }
        VectorAfterScalar();
    }
    __aicore__ inline void Prepare(const Work &w,uint32_t lane,uint32_t slot) {
        const auto &t=a_.tiling;
        const uint32_t h=w.head[lane],qh=w.qh[lane];
        const uint32_t qkHeads=t.inputSequenceMajor?t.qkHeadNum:1;
        const uint64_t keyIn=QkvInputOffset(t,w,qh,t.qkHeadNum,key_);
        const uint64_t gateIn=GateInputOffset(t,w,h,key_);
        const uint64_t cache=Out(t,w,h,t.valueHeadNum,key_);
        const uint64_t qkCache=Out(t,w,qh,t.qkHeadNum,key_);
        const uint64_t qkStride=static_cast<uint64_t>(qkHeads)*key_;
        const uint64_t record=RecordBase(slot,lane);

        // G and Khat stay in separate UB banks through RHS. The public
        // k_hat output is optional and is never used as internal scratch.
        if(key_==kp_)
            ReadAlignedRows<GateT>(g_,a_.rawGate,gateIn,w.rows,key_,
                                   t.inputSequenceMajor?t.valueHeadNum:1);
        else
            ReadPaddedRows<GateT>(g_,a_.rawGate,gateIn,w.rows,key_,kp_,
                                  t.inputSequenceMajor?t.valueHeadNum:1);
        ActivateGateAll(w,lane);
        const bool mayCompensate=t.gateMode==0 && sizeof(GateT)==sizeof(float);
        bool compensated=false,nonIncreasing=true,mild=t.normMode!=0;
        if(mayCompensate || t.smallAdaptiveMode) {
            const uint32_t blocks=kp_; // 64*kp_/64
            WholeReduceMax(small_,g_,64,blocks,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
            if(t.smallAdaptiveMode && mild) {
                WholeReduceMin(small_[640],g_,64,blocks,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
            }
            Barrier();
            ReduceMax(small_[128],small_,factor_,blocks);
            if(t.smallAdaptiveMode && mild) {
                ReduceMin(small_[768],small_[640],factor_[256],blocks);
            }
            ScalarReady();
            if(small_.GetValue(128)>0.0F) {
                if(mayCompensate)compensated=true;
                nonIncreasing=false;
            }
            if(t.smallAdaptiveMode && mild) {
                const float bound=t.useExp2?-7.213475204444817F:-5.0F;
                if(small_.GetValue(768)<bound)mild=false;
            }
        }
        if(compensated) {
            GateScanPairRepeat scan;scan.Init(q_);scan.Run(g_,true,kp_);
        } else {
            GateScan scan;scan.Init(q_);scan.Run(g_,false,kp_);
        }
        // Only norm-on mild non-increasing chunks can safely use the fixed
        // 16-row midpoint path. All non-monotonic, strong-negative, or norm-off
        // chunks stay on adaptive causal splitting without whole-chunk bailout.
        const bool usePrefixAnchor=t.smallAdaptiveMode && !nonIncreasing;
        const bool adaptive=t.smallAdaptiveMode && !(nonIncreasing && mild && t.normMode);
        safeExp_[lane]=!nonIncreasing || !t.normMode;
        const bool residentPrefix=usePrefixAnchor && (kp_==128);
        if(residentPrefix && w.rows) {
            Prefix::Resident128Bounds(g_,v_,dma_,small_,factor_,t.useExp2,vs_)
                .BuildPrefix(w.rows);
        }
        uint64_t endMask=0,minusRows=0;
        if(key_==kp_)
            Write(a_.gk,cache,g_,w.rows*key_,false);
        else
            WriteRows(a_.gk,cache,g_,w.rows,key_,kp_);

        if(key_==kp_)
            ReadAlignedRows<InputT>(kh_,a_.k,keyIn,w.rows,key_,qkHeads);
        else
            ReadPaddedRows<InputT>(kh_,a_.k,keyIn,w.rows,key_,kp_,qkHeads);
        NormalizeK(w.rows,t.normMode!=0);
        float kPrefMax[64];
        if(!t.normMode && adaptive && w.rows) {
            ComputeRowAbsMax(small_[2176],kh_,w.rows);
            ScalarReady();
            float cur=0.0F;
            for(uint32_t r=0;r<w.rows;++r) {
                const float val=small_[2176].GetValue(r);
                if(!(val<=cur))cur=val;
                kPrefMax[r]=cur;
            }
        }
        LoadBatchBeta(w,lane);
        for(uint32_t row=w.rows;row<64;++row)
            Duplicate(kh_[row*kp_],0.0F,kp_);
        Barrier();
        if(WantOut(8U) && w.owner[lane])WriteRows(a_.kHat,qkCache,kh_,w.rows,key_,kp_);

        for(uint32_t band=0;band<4;++band) {
            const uint32_t begin=band*16,end=begin+16;
            const uint32_t valid=begin<w.rows?
                (w.rows-begin<16?w.rows-begin:16):0;
            if(key_==kp_)
                ReadAlignedRows<InputT>(q_,a_.q,
                    keyIn+static_cast<uint64_t>(begin)*qkStride,valid,key_,qkHeads);
            else
                ReadPaddedRows<InputT>(q_,a_.q,
                    keyIn+static_cast<uint64_t>(begin)*qkStride,valid,key_,kp_,qkHeads);
            NormalizeQ(begin,valid,t.normMode!=0);
            float qRowMax[16];
            if(!t.normMode && adaptive && valid) {
                ComputeRowAbsMax(small_[2240],q_,valid);
                ScalarReady();
                for(uint32_t i=0;i<valid;++i)qRowMax[i]=small_[2240].GetValue(i);
            }
            for(uint32_t i=valid;i<16;++i)
                Duplicate(q_[i*kp_],0.0F,kp_);
            Barrier();
            if(WantOut(4U) && w.owner[lane])
                WriteRows(a_.qHat,qkCache+static_cast<uint64_t>(begin)*key_,
                          q_,valid,key_,kp_);
            if(residentPrefix && valid) {
                // Absolute QG below overwrites v_[0..8KiB). Preserve this
                // band's real prefix rows before that first overwrite;
                // future bands remain in v_[8..32KiB) until copied.
                Prefix::Resident128Bounds(g_,v_,dma_,small_,factor_,t.useExp2,vs_)
                    .CopyBand(raw_,begin,valid);
            }
            if(!adaptive) {
                const uint32_t last=w.rows<end?w.rows-1:end-1;
                Muls(small_[512],g_[begin*kp_],0.5F,kp_);Barrier();
                Muls(small_[768],g_[last*kp_],0.5F,kp_);Barrier();
                Add(small_[512],small_[512],small_[768],kp_);Barrier();
            }

            AbsoluteQGBatch::Compute(v_,factor_,q_,g_[begin*kp_],
                                     valid,kp_,t.useExp2,t.scale,safeExp_[lane]);
            if(WantOut(2U)) {
                if(key_==kp_)
                    Write(a_.qg,cache+static_cast<uint64_t>(begin)*key_,v_,valid*key_,false);
                else
                    WriteRows(a_.qg,cache+static_cast<uint64_t>(begin)*key_,v_,valid,key_,kp_);
            }
            WriteRows(a_.qgScaled,cache+static_cast<uint64_t>(begin)*key_,
                      factor_,valid,key_,kp_);

            if(adaptive) {
                if(valid)AdaptiveBand(w,lane,slot,band,valid,record,endMask,minusRows,
                    usePrefixAnchor,residentPrefix,kPrefMax,qRowMax);
                continue;
            }

            if(valid) {
                AdaptiveQKPlusBatch::Compute(q_,v_,g_[begin*kp_],kh_[begin*kp_],
                                             small_[512],dma_,valid,kp_,t.useExp2);
            }
            if(valid<16) {Duplicate(v_[valid*kp_],0.0F,(16-valid)*kp_);Barrier();}
            Write(a_.workspace+record+record_.qPlus,
                  static_cast<uint64_t>(begin)*kp_,q_,16*kp_,false);
            Write(a_.workspace+record+record_.kPlus,
                  static_cast<uint64_t>(begin)*kp_,v_,16*kp_,false);

            const uint64_t minus=record_.kMinus+KMinusBand(band,kp_);
            const uint32_t paddedMinusRows=(band+1)*16;
            const uint32_t realMinusRows=w.rows<paddedMinusRows?w.rows:paddedMinusRows;
            KminusBatch::Compute(dma_,small_[512],g_,kh_,realMinusRows,
                                 paddedMinusRows,kp_,t.useExp2);
            Write(a_.workspace+record+minus,0,dma_,paddedMinusRows*kp_);
        }
        if(adaptive) {
            // Old KMinus is retired in this branch: reuse its first 32 rows
            // as the zero source for AIC L1 padding, without another arena.
            Duplicate(factor_,0.0F,16*kp_);Barrier();
            Write(a_.workspace+record+record_.kMinus,0,factor_,16*kp_,false);
            Write(a_.workspace+record+record_.kMinus,16*kp_,factor_,16*kp_,true);
        }
        if(t.smallAdaptiveMode)Header(record,endMask);
        const uint64_t scalarCache=Out(t,w,h,t.valueHeadNum,1);
        const uint64_t qkScalarCache=Out(t,w,qh,t.qkHeadNum,1);
        if(WantOut(16U) && w.owner[lane])Write(a_.qRstd,qkScalarCache,small_[1024],w.rows,false);
        if(WantOut(32U) && w.owner[lane])Write(a_.kRstd,qkScalarCache,small_[256],w.rows,false);
        if(WantOut(64U))Write(a_.betaEff,scalarCache,small_[384],w.rows,false);
        DrainStores();
    }

    __aicore__ inline void Rhs(const Work &w,uint32_t lane,uint32_t slot) {
        const auto &t=a_.tiling;
        const uint32_t h=w.head[lane];
        const uint64_t record=RecordBase(slot,lane);
        const uint64_t keyCache=Out(t,w,h,t.valueHeadNum,key_);
        const uint64_t valueIn=QkvInputOffset(t,w,h,t.valueHeadNum,value_);
        const uint64_t valueStride=static_cast<uint64_t>(
            t.inputSequenceMajor?t.valueHeadNum:1)*value_;
        for(uint32_t band=0;band<4;++band) {
            const uint32_t begin=band*16;
            const uint32_t valid=begin<w.rows?
                (w.rows-begin<16?w.rows-begin:16):0;
            if(valid<16) {
                Duplicate(q_,0.0F,16*kp_);
                Duplicate(factor_,0.0F,16*vp_);
                Barrier();
            }
            if(value_==vp_)
                ReadAlignedRows<InputT>(raw_,a_.v,
                    valueIn+static_cast<uint64_t>(begin)*valueStride,
                    valid,value_,t.inputSequenceMajor?t.valueHeadNum:1);
            else
                ReadPaddedRows<InputT>(raw_,a_.v,
                    valueIn+static_cast<uint64_t>(begin)*valueStride,
                    valid,value_,vp_,
                    t.inputSequenceMajor?t.valueHeadNum:1);
            if(valid) {
                RhsBatch128::Compute(q_,v_,factor_,raw_,kh_,g_,small_,dma_,
                                     begin,valid,w.rows,kp_,vp_,t.useExp2,safeExp_[lane]);
            }
            Write(a_.workspace+record+record_.rhsK,
                  static_cast<uint64_t>(begin)*kp_,q_,16*kp_,false);
            Write(a_.workspace+record+record_.rhsV,
                  static_cast<uint64_t>(begin)*vp_,factor_,16*vp_,false);
            if(valid)
                WriteRows(a_.kg,keyCache+static_cast<uint64_t>(begin)*key_,
                          v_,valid,key_,kp_);
            else
                DrainStores();
        }
    }

    __aicore__ inline void TailStore(const Work &w,uint32_t lane,uint32_t slot) {
        const auto &t=a_.tiling;
        const uint32_t h=w.head[lane];
        const uint64_t record=RecordBase(slot,lane);
        if(key_!=kp_) {
            const uint64_t out=Out(t,w,h,t.valueHeadNum,key_);
            for(uint32_t begin=0;begin<w.rows;begin+=16) {
                const uint32_t valid=w.rows-begin<16?w.rows-begin:16;
                Read<float>(raw_,a_.workspace+record+record_.qPlus,
                            static_cast<uint64_t>(begin)*kp_,valid*kp_);
                WriteRows(a_.w,out+static_cast<uint64_t>(begin)*key_,
                          raw_,valid,key_,kp_);
            }
        }
        if(value_!=vp_) {
            const uint64_t out=Out(t,w,h,t.valueHeadNum,value_);
            for(uint32_t begin=0;begin<w.rows;begin+=16) {
                const uint32_t valid=w.rows-begin<16?w.rows-begin:16;
                Read<float>(raw_,a_.workspace+record+record_.kPlus,
                            static_cast<uint64_t>(begin)*vp_,valid*vp_);
                WriteRows(a_.u,out+static_cast<uint64_t>(begin)*value_,
                          raw_,valid,value_,vp_);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Lower(const Work &w,uint32_t lane,uint32_t slot) {
        const auto &t=a_.tiling;const uint32_t h=w.head[lane];
        const uint64_t record=RecordBase(slot,lane);
        const uint64_t score=Out(t,w,h,t.valueHeadNum,64);
        // g_[0..4096)=p, g_[4096..8192)=x, kh_[0..4096)=aqk, v_[0..8192)=coefficients.
        auto p=g_,x=g_[4096],aqk=kh_,coefficients=v_;
        auto batchIndices=kh_[4096].ReinterpretCast<int32_t>();
        auto gathered=kh_[5120];
        auto invIndices=small_[1600].ReinterpretCast<int32_t>();
        auto negBetaBrc=kh_[6272];

        Duplicate(p,0.0F,4096);
        Duplicate(x,0.0F,4096);
        Duplicate(aqk,0.0F,4096);
        Muls(small_[1536],small_[384],-1.0F,64);Barrier();
        Brcb(negBetaBrc,small_[1536],8,{1,8});Barrier();
        ScalarReady();
        for(uint32_t i=0;i<64;++i)x.SetValue(i*64+i,1.0F);
        VectorAfterScalar();

        const uint32_t bands=(w.rows+15)/16;
        for(uint32_t band=0;band<bands;++band) {
            const uint32_t begin=band*16;
            const uint64_t bandRaw=record_.raw+RawBand(band);
            Read<float>(q_,a_.workspace+record+bandRaw,0,2048);
            const uint32_t end=w.rows<begin+16?w.rows:begin+16;
            const uint32_t rows=end-begin;
            Muls(q_,q_,t.scale,rows*64);
            Mul(q_[1024],q_[1024],negBetaBrc[begin*8],64,rows,{1,1,0,8,8,1});Barrier();
            for(uint32_t i=begin;i<end;++i) {
                const uint32_t local=i-begin;
                Adds(aqk[i*64],q_[local*64],0.0F,i+1);
                if(i)Adds(p[i*64],q_[1024+local*64],0.0F,i);
            }
            Barrier();
        }
        // Write Aqk asynchronously while running exact FP32 LeafInverse64 in UB.
        Write(a_.aqk,score,aqk,w.rows*64,false);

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
                MulAddDst(x[first*64],x[k*64],coefficients[s*512+first*8],
                          64,static_cast<uint8_t>(w.rows-first),{1,1,0,8,0,1});
                Barrier();
            }
        }
        Write(a_.workspace+record+record_.x,0,x,4096,false);
        if(t.outputMode!=0 && WantOut(1U) && a_.akk!=nullptr) {
            Write(a_.akk,score,x,w.rows*64,false);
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
} // namespace KdaPrepare::Arch22::Small
