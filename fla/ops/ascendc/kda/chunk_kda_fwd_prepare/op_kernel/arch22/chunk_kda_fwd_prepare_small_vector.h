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
#include "chunk_kda_fwd_prepare_private_raw_norm_whole.h"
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
            // A short GM block may write through the next 32-byte UB unit.
            // For K60/K100 keep that unit in a separate aligned transfer
            // bank, then VEC-copy only valid elements into the zeroed row.
            // Aligned K64/K128 retain the direct, zero-copy FP32 path.
            if ((count & 7U) == 0) {
                DataCopyPad(dst,gm[off],cp,pad);ReadReady();
            } else {
                DataCopyPad(dma_,gm[off],cp,pad);ReadReady();
                Adds(dst,dma_,0.0F,count);Barrier();
            }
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
        if(ptr==nullptr || count==0)return;
        auto gm=Gm<float>(ptr);
        WriteReady();
        DataCopyExtParams cp{1,static_cast<uint32_t>(count*4),0,0,0};
        DataCopyPad(gm[off],src,cp);
        SetFlag<HardEvent::MTE3_V>(mte3v_);WaitFlag<HardEvent::MTE3_V>(mte3v_);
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
        if constexpr(sizeof(InputT)==sizeof(float) &&
                     sizeof(T)==sizeof(float)) {
            DataCopyPad(dst,Gm<T>(ptr)[off],cp,pad);
            ReadReady();
        } else {
            auto transfer=dma_.ReinterpretCast<T>();
            DataCopyPad(transfer,Gm<T>(ptr)[off],cp,pad);
            ReadReady();
            if constexpr(sizeof(T)==sizeof(float)) Adds(dst,dma_,0.0F,count);
            else Cast(dst,transfer,RoundMode::CAST_NONE,count);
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
            if constexpr(sizeof(InputT)==sizeof(float) &&
                         sizeof(T)==sizeof(float))
                Duplicate(dst,0.0F,count);
            else
                Duplicate(dma_,0.0F,count*sizeof(T)/4);
            Barrier();
        }
        SetFlag<HardEvent::V_MTE2>(vmte2_);
        WaitFlag<HardEvent::V_MTE2>(vmte2_);
        if constexpr(sizeof(InputT)==sizeof(float) &&
                     sizeof(T)==sizeof(float)) {
            DataCopyPad(dst,Gm<T>(ptr)[off],cp,pad);
            ReadReady();
        } else {
            auto transfer=dma_.ReinterpretCast<T>();
            DataCopyPad(transfer,Gm<T>(ptr)[off],cp,pad);
            ReadReady();
            if constexpr(sizeof(T)==sizeof(float)) Adds(dst,dma_,0.0F,count);
            else Cast(dst,transfer,RoundMode::CAST_NONE,count);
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
            return key_==128 && value_==128 && t.gateMode==0 &&
                t.qkHeadNum==t.valueHeadNum;
        }
        return false;
    }
    __aicore__ inline bool LegacyBf128Normalize() const {
        return PrivateBf128Compute() && a_.tiling.normMode==1;
    }
    __aicore__ inline bool BatchPrivateRawGate(uint32_t rows) {
        if constexpr(IsSameType<GateT,float>::value) {
            if(PrivateBf128Compute()) {
                // gateMode is exactly zero here. Each real element retains
                // the original single FP32 unit-conversion multiplication;
                // no scan/classification consumer starts before it retires.
                if(a_.tiling.useExp2 && rows) {
                    Muls(g_,g_,1.4426950408889634F,rows*kp_);Barrier();
                }
                if(rows<64)Duplicate(g_[rows*kp_],0.0F,(64-rows)*kp_);
                return true;
            }
        }
        return false;
    }
    __aicore__ inline RawNormBounds::Limits MeasureRawNorm(const Work &w,uint64_t keyIn) {
        if constexpr(IsSameType<InputT,bfloat16_t>::value) {
            float maximum=0.0F;
            if(w.rows==0)return RawNormBounds::Classify(maximum);
            const uint32_t heads=a_.tiling.inputSequenceMajor?a_.tiling.valueHeadNum:1;
            const uint32_t gap=(heads-1)*128*sizeof(bfloat16_t);
            for(uint32_t source=0;source<2;++source) {
                // Before G/K residency: kh holds BF DMA, dma its exact FP32
                // lift, and g the absolute/squared values. Existing record
                // credit/previous Lower retirement precede this borrower.
                auto transfer=kh_.ReinterpretCast<bfloat16_t>();
                SetFlag<HardEvent::V_MTE2>(vmte2_);
                WaitFlag<HardEvent::V_MTE2>(vmte2_);
                DataCopyExtParams cp{static_cast<uint16_t>(w.rows),128*2,gap,0,0};
                DataCopyPadExtParams<bfloat16_t> pad{true,0,0,0};
                DataCopyPad(transfer,Gm<bfloat16_t>(source?a_.k:a_.q)[keyIn],cp,pad);
                ReadReady();
                Cast(dma_,transfer,RoundMode::CAST_NONE,w.rows*128);Barrier();
                float tileMax;
                if(!RawNormBounds::WholeTile(dma_,g_,factor_,small_,w.rows,vs_,tileMax))
                    return RawNormBounds::Limits{};
                if(tileMax>maximum)maximum=tileMax;
            }
            return RawNormBounds::Classify(maximum);
        }
        return RawNormBounds::Limits{};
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
            ReadPadded<float>(factor_,a_.dtBias,
                              static_cast<uint64_t>(head)*key_,key_,kp_);
            Add(x,x,factor_,key_);Barrier();
        }
        float a=1.0F;
        if(a_.aLog!=nullptr) {
            Read<float>(small_,a_.aLog,head,1);
            ScalarReady();
            const float raw=small_.GetValue(0);
            Duplicate(small_,raw,8);Barrier();
            Exp(small_,small_,8);ScalarReady();a=small_.GetValue(0);
        }
        if(t.gateMode==2) {
            Muls(x,x,a,key_);Barrier();
            Abs(factor_,x,key_);Barrier();Muls(factor_,factor_,-1.0F,key_);Barrier();
            Exp(factor_,factor_,key_);Barrier();Adds(factor_,factor_,1.0F,key_);Barrier();
            Mins(x,x,0.0F,key_);Barrier();Exp(x,x,key_);Barrier();
            Div(x,x,factor_,key_);Barrier();
            Muls(x,x,t.lowerBound,key_);Barrier();
        } else {
            Abs(factor_,x,key_);Barrier();Muls(factor_,factor_,-1.0F,key_);Barrier();
            Exp(factor_,factor_,key_);Barrier();
            // Mainline's vector log1p residual preserves weak softplus
            // steps without 256 scalar UB reads and writes per token.
            Adds(raw_,factor_,1.0F,key_);Barrier();
            Adds(dma_,raw_,-1.0F,key_);Barrier();
            Sub(dma_,factor_,dma_,key_);Barrier();
            Div(dma_,dma_,raw_,key_);Barrier();
            Ln(v_,raw_,key_);Barrier();
            Add(v_,v_,dma_,key_);Barrier();
            Maxs(x,x,0.0F,key_);Barrier();Add(x,x,v_,key_);Barrier();
            Muls(x,x,-a,key_);Barrier();
        }
    }
    __aicore__ inline uint64_t RecordBase(uint32_t slot,uint32_t lane) {
        return Small::RecordBase(GetBlockIdx()/GetSubBlockNum(),
                                 slot,lane,record_);
    }
    __aicore__ inline LocalTensor<float> NormalizedK(uint32_t row) {
        return kh_[row*kp_];
    }
    __aicore__ inline void Factor(LocalTensor<float> dst,
                                  LocalTensor<float> src,LocalTensor<float> exponent) {
        if(a_.tiling.useExp2) {
            Muls(exponent,exponent,0.6931471805599453F,kp_);Barrier();
        }
        Exp(exponent,exponent,kp_);Barrier();Mul(dst,src,exponent,kp_);Barrier();
    }
    // Isolated normal-range P0 candidate: valid rows are compact in old Q/K
    // storage. Only KMinus prefixes need the separately bounded arena.
    __aicore__ inline void AdaptiveBand(const Work &w,uint32_t lane,uint32_t slot,
        uint32_t band,uint32_t valid,uint64_t record,uint64_t &mask,uint64_t &minusRows,bool prefixQualified,float prefixSpan=84.0F) {
        const auto &t=a_.tiling;
        const uint32_t bandBegin=band*16,bandEnd=bandBegin+valid;
        const uint64_t arena=AdaptiveBase(GetBlockIdx()/GetSubBlockNum(),slot,lane,
            t.usedCoreNum,t.smallAdaptiveRows,key_,value_);
        uint32_t begin=bandBegin;
        // Ordinary norm-on rows have bounded L2 norms: a midpoint span86
        // keeps even the unmasked upper triangle finite. Norm-off retains
        // first-anchor/span60 only when the new raw-norm/prefix qualification fails.
        const float spanLimit=t.normMode?86.0F:60.0F;
        const bool batchKminus=PrivateBf128Compute();
        while(begin<bandEnd) {
            uint32_t count=16;
            while(count>bandEnd-begin)count/=2;
            if(prefixQualified) {
                if(PrivateBf128Compute()) {
                    Prefix::Resident128Bounds bounds(g_,v_,dma_,small_,factor_,t.useExp2,vs_);
                    while(true) {
                        const float span=bounds.Anchor(raw_,bandBegin,begin,count);
                        if(span<=prefixSpan || count==1)break;
                        count/=2;
                    }
                } else {
                Prefix::Bounds bounds(g_,dma_,small_,factor_,kp_,t.useExp2,vs_);
                while(true) {
                    const float span=bounds.Anchor(begin,count);
                    if(span<=84.0F || count==1)break;
                    count/=2;
                }
                }
            } else {
            while(count>1) {
                Sub(small_,g_[begin*kp_],g_[(begin+count-1)*kp_],kp_);Barrier();
                if(t.useExp2) { Muls(small_,small_,0.6931471805599453F,kp_);Barrier(); }
                ReduceMax(small_[128],small_,factor_,kp_);ScalarReady();
                if(small_.GetValue(128)<=spanLimit)break;
                count/=2;
            }
            }
            const uint32_t end=begin+count;
            mask|=uint64_t{1}<<(end-1);
            if(!prefixQualified) {
            if(t.normMode) {
                Muls(small_[512],g_[begin*kp_],0.5F,kp_);Barrier();
                Muls(small_[768],g_[(end-1)*kp_],0.5F,kp_);Barrier();
                Add(small_[512],small_[512],small_[768],kp_);Barrier();
            } else {
                Adds(small_[512],g_[begin*kp_],0.0F,kp_);Barrier();
            }
            }
            if(batchKminus) {
                AdaptiveQKPlusBatch::Compute(q_[(begin-bandBegin)*kp_],
                    v_[(begin-bandBegin)*kp_],g_[begin*kp_],kh_[begin*kp_],
                    small_[512],dma_,count,t.useExp2);
            } else {
            for(uint32_t row=begin;row<end;++row) {
                const uint32_t local=row-bandBegin;
                Sub(small_,g_[row*kp_],small_[512],kp_);Barrier();
                Factor(q_[local*kp_],q_[local*kp_],small_);
                Mul(v_[local*kp_],NormalizedK(row),small_,kp_);Barrier();
            }
            }
            const uint32_t local=begin-bandBegin;
            Write(a_.workspace+record+record_.qPlus,static_cast<uint64_t>(begin)*kp_,q_[local*kp_],count*kp_);
            Write(a_.workspace+record+record_.kPlus,static_cast<uint64_t>(begin)*kp_,v_[local*kp_],count*kp_);
            const uint32_t n=((end+15)/16)*16;
            if(batchKminus) {
                // Q normalization and Prefix::Anchor have retired their DMA
                // reads. The original Write drains MTE3 before the next
                // anchor or input DMA may replace this 32KiB source.
                KminusBatch::Compute(dma_,small_[512],g_,kh_,end,n,kp_,t.useExp2);
                Write(a_.workspace+arena,minusRows*kp_,dma_,n*kp_);
            } else {
            for(uint32_t j=0;j<n;j+=16) {
                for(uint32_t i=0;i<16;++i) {
                    const uint32_t row=j+i;
                    if(row<end) {
                        Sub(small_,small_[512],g_[row*kp_],kp_);Barrier();
                        Factor(factor_[i*kp_],NormalizedK(row),small_);
                    } else {
                        // Invalid physical columns are zeroed BEFORE Exp.
                        Duplicate(factor_[i*kp_],0.0F,kp_);
                    }
                }
                Write(a_.workspace+arena,(minusRows+j)*kp_,factor_,16*kp_);
            }
            }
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
        PipeBarrier<PIPE_ALL>();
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
    }
    __aicore__ inline void Prepare(const Work &w,uint32_t lane,uint32_t slot) {
        const auto &t=a_.tiling;
        const uint32_t h=w.head[lane];
        const uint64_t keyIn=QkvInputOffset(t,w,h,t.valueHeadNum,key_);
        const uint64_t gateIn=GateInputOffset(t,w,h,key_);
        const uint64_t cache=Out(t,w,h,t.valueHeadNum,key_);
        const uint64_t stride=static_cast<uint64_t>(
            t.inputSequenceMajor?t.valueHeadNum:1)*key_;
        const uint64_t record=RecordBase(slot,lane);

        RawNormBounds::Limits rawLimits;
        if(PrivateBf128Compute() && !t.normMode)
            rawLimits=MeasureRawNorm(w,keyIn);

        // G and Khat stay in separate UB banks through RHS. The public
        // k_hat output is optional and is never used as internal scratch.
        if(key_==kp_)
            ReadAlignedRows<GateT>(g_,a_.rawGate,gateIn,w.rows,key_,
                                   t.inputSequenceMajor?t.valueHeadNum:1);
        else
            ReadPaddedRows<GateT>(g_,a_.rawGate,gateIn,w.rows,key_,kp_,
                                  t.inputSequenceMajor?t.valueHeadNum:1);
        if(!BatchPrivateRawGate(w.rows)) {
            for(uint32_t row=0;row<w.rows;++row) {
                ActivateGate(g_[row*kp_],w,lane);
                if(t.useExp2) {
                    Muls(g_[row*kp_],g_[row*kp_],1.4426950408889634F,kp_);
                    Barrier();
                }
            }
            for(uint32_t row=w.rows;row<64;++row)
                Duplicate(g_[row*kp_],0.0F,kp_);
        }
        Barrier();
        const bool mayCompensate=t.gateMode==0 && sizeof(GateT)==sizeof(float);
        bool compensated=false,nonIncreasing=true,mild=t.normMode!=0;
        if(mayCompensate || t.smallAdaptiveMode) {
            for(uint32_t start=0;start<64*kp_;start+=4096) {
                const uint32_t count=64*kp_-start<4096?64*kp_-start:4096;
                ReduceMax(small_,g_[start],factor_,count);
                ScalarReady();
                if(small_.GetValue(0)>0.0F) {
                    if(mayCompensate)compensated=true;
                    nonIncreasing=false;
                }
                if(t.smallAdaptiveMode && mild) {
                    ReduceMin(small_,g_[start],factor_,count);ScalarReady();
                    const float bound=t.useExp2?-7.213475204444817F:-5.0F;
                    if(small_.GetValue(0)<bound)mild=false;
                }
            }
        }
        if(PrivateBf128Compute() && compensated) {
            GateScanPairRepeat scan;scan.Init(q_);scan.Run(g_,true,kp_);
        } else {
            GateScan scan;scan.Init(q_);scan.Run(g_,compensated,kp_);
        }
        // No vector scratch survives subsequent input DMA/normalization.
        bool prefixQualified=t.smallAdaptiveMode && t.normMode && !nonIncreasing &&
            (PrivateBf128Compute()
                ? Prefix::Resident128Bounds(g_,v_,dma_,small_,factor_,t.useExp2,vs_).Eligible(w.rows)
                : Prefix::Bounds(g_,dma_,small_,factor_,kp_,t.useExp2,vs_).Eligible(w.rows));
        if(PrivateBf128Compute() && !t.normMode && t.smallAdaptiveMode && rawLimits.qualified)
            prefixQualified=Prefix::Resident128Bounds(g_,v_,dma_,small_,factor_,t.useExp2,vs_)
                .Eligible(w.rows,rawLimits.upper,rawLimits.recovery);
        const bool adaptive=t.smallAdaptiveMode && ((nonIncreasing && !mild)||prefixQualified);
        uint64_t endMask=0,minusRows=0;
        WriteRows(a_.gk,cache,g_,w.rows,key_,kp_);

        if(key_==kp_)
            ReadAlignedRows<InputT>(kh_,a_.k,keyIn,w.rows,key_,
                                    t.inputSequenceMajor?t.valueHeadNum:1);
        else
            ReadPaddedRows<InputT>(kh_,a_.k,keyIn,w.rows,key_,kp_,
                                   t.inputSequenceMajor?t.valueHeadNum:1);
        NormalizeK(w.rows,t.normMode!=0);
        bool betaGathered=false;
        if constexpr(IsSameType<BetaT,float>::value) {
            if(PrivateBf128Compute() && t.betaMode==0 && t.inputSequenceMajor &&
               w.rows && t.valueHeadNum &&
               (uint64_t(t.valueHeadNum)-1)*sizeof(float)<=0xFFFFFFFFULL) {
                BetaPacked::GatherFloat(small_[384],dma_,
                    small_[512].ReinterpretCast<uint32_t>(),a_.beta,
                    BetaInputOffset(t,w,h),w.rows,t.valueHeadNum,
                    mte2v_,vmte2_,vs_,sv_);
                betaGathered=true;
            }
        }
        if(!betaGathered) {
            for(uint32_t row=0;row<w.rows;++row) {
                small_.SetValue(384+row,Beta(w,lane,row));
            }
        }
        for(uint32_t row=w.rows;row<64;++row)
            Duplicate(kh_[row*kp_],0.0F,kp_);
        Barrier();
        WriteRows(a_.kHat,cache,kh_,w.rows,key_,kp_);

        for(uint32_t band=0;band<4;++band) {
            const uint32_t begin=band*16,end=begin+16;
            const uint32_t valid=begin<w.rows?
                (w.rows-begin<16?w.rows-begin:16):0;
            if(key_==kp_)
                ReadAlignedRows<InputT>(q_,a_.q,
                    keyIn+static_cast<uint64_t>(begin)*stride,valid,key_,
                    t.inputSequenceMajor?t.valueHeadNum:1);
            else
                ReadPaddedRows<InputT>(q_,a_.q,
                    keyIn+static_cast<uint64_t>(begin)*stride,valid,key_,kp_,
                    t.inputSequenceMajor?t.valueHeadNum:1);
            NormalizeQ(begin,valid,t.normMode!=0);
            for(uint32_t i=valid;i<16;++i)
                Duplicate(q_[i*kp_],0.0F,kp_);
            Barrier();
            WriteRows(a_.qHat,cache+static_cast<uint64_t>(begin)*key_,
                      q_,valid,key_,kp_);
            if(prefixQualified && PrivateBf128Compute() && valid) {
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

            if(PrivateBf128Compute()) {
                AbsoluteQGBatch::Compute(v_,factor_,q_,g_[begin*kp_],
                                         valid,t.useExp2,t.scale);
            } else {
            for(uint32_t i=0;i<valid;++i) {
                const uint32_t row=begin+i;
                Adds(small_,g_[row*kp_],0.0F,kp_);Barrier();
                Factor(v_[i*kp_],q_[i*kp_],small_);
                Muls(factor_[i*kp_],v_[i*kp_],t.scale,kp_);Barrier();
            }
            }
            WriteRows(a_.qg,cache+static_cast<uint64_t>(begin)*key_,
                      v_,valid,key_,kp_);
            WriteRows(a_.qgScaled,cache+static_cast<uint64_t>(begin)*key_,
                      factor_,valid,key_,kp_);

            if(adaptive) {
                if(valid)AdaptiveBand(w,lane,slot,band,valid,record,endMask,minusRows,prefixQualified,
                    !t.normMode&&rawLimits.qualified?rawLimits.span:84.0F);
                continue;
            }

            for(uint32_t i=0;i<16;++i) {
                const uint32_t row=begin+i;
                if(row<w.rows) {
                    Sub(small_,g_[row*kp_],small_[512],kp_);Barrier();
                    Factor(q_[i*kp_],q_[i*kp_],small_);
                    Mul(v_[i*kp_],NormalizedK(row),small_,kp_);Barrier();
                } else Duplicate(v_[i*kp_],0.0F,kp_);
            }
            Write(a_.workspace+record+record_.qPlus,
                  static_cast<uint64_t>(begin)*kp_,q_,16*kp_);
            Write(a_.workspace+record+record_.kPlus,
                  static_cast<uint64_t>(begin)*kp_,v_,16*kp_);

            const uint64_t minus=record_.kMinus+KMinusBand(band,kp_);
            if(PrivateBf128Compute()) {
                const uint32_t paddedMinusRows=(band+1)*16;
                const uint32_t realMinusRows=w.rows<paddedMinusRows?w.rows:paddedMinusRows;
                KminusBatch::Compute(dma_,small_[512],g_,kh_,realMinusRows,
                                     paddedMinusRows,kp_,t.useExp2);
                Write(a_.workspace+record+minus,0,dma_,paddedMinusRows*kp_);
            } else {
                for(uint32_t group=0;group<=band;++group) {
                    const uint32_t jBegin=group*16;
                    for(uint32_t i=0;i<16;++i) {
                        const uint32_t row=jBegin+i;
                        if(row<w.rows) {
                            Sub(small_,small_[512],g_[row*kp_],kp_);Barrier();
                            Factor(factor_[i*kp_],NormalizedK(row),small_);
                        } else Duplicate(factor_[i*kp_],0.0F,kp_);
                    }
                    Write(a_.workspace+record+minus,
                          static_cast<uint64_t>(jBegin)*kp_,factor_,16*kp_);
                }
            }
        }
        if(adaptive) {
            // Old KMinus is retired in this branch: reuse its first 32 rows
            // as the zero source for AIC L1 padding, without another arena.
            Duplicate(factor_,0.0F,16*kp_);Barrier();
            Write(a_.workspace+record+record_.kMinus,0,factor_,16*kp_);
            Write(a_.workspace+record+record_.kMinus,16*kp_,factor_,16*kp_);
        }
        if(t.smallAdaptiveMode)Header(record,endMask);
        const uint64_t scalarCache=Out(t,w,h,t.valueHeadNum,1);
        Write(a_.qRstd,scalarCache,small_[1024],w.rows);
        Write(a_.kRstd,scalarCache,small_[256],w.rows);
        Write(a_.betaEff,scalarCache,small_[384],w.rows);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Rhs(const Work &w,uint32_t lane,uint32_t slot) {
        const auto &t=a_.tiling;
        const uint32_t h=w.head[lane];
        const uint64_t record=RecordBase(slot,lane);
        const uint64_t keyCache=Out(t,w,h,t.valueHeadNum,key_);
        const uint64_t valueIn=QkvInputOffset(t,w,h,t.valueHeadNum,value_);
        const uint64_t valueStride=static_cast<uint64_t>(
            t.inputSequenceMajor?t.valueHeadNum:1)*value_;
        bool batchRhs=false;
        if constexpr(IsSameType<BetaT,float>::value) {
            // Same exact conditions that produced beta by GatherFloat.
            // Prepare's final PIPE_ALL retires its Vector producer and
            // the old anchor scratch before coefficients reuse it.
            batchRhs=PrivateBf128Compute() && t.betaMode==0 &&
                t.inputSequenceMajor && w.rows && t.valueHeadNum &&
                (uint64_t(t.valueHeadNum)-1)*sizeof(float)<=0xFFFFFFFFULL;
        }
        for(uint32_t band=0;band<4;++band) {
            const uint32_t begin=band*16;
            const uint32_t valid=begin<w.rows?
                (w.rows-begin<16?w.rows-begin:16):0;
            Duplicate(q_,0.0F,16*kp_);
            Duplicate(factor_,0.0F,16*vp_);
            Barrier();
            if(value_==vp_)
                ReadAlignedRows<InputT>(raw_,a_.v,
                    valueIn+static_cast<uint64_t>(begin)*valueStride,
                    valid,value_,t.inputSequenceMajor?t.valueHeadNum:1);
            else
                ReadPaddedRows<InputT>(raw_,a_.v,
                    valueIn+static_cast<uint64_t>(begin)*valueStride,
                    valid,value_,vp_,
                    t.inputSequenceMajor?t.valueHeadNum:1);
            if(batchRhs && valid==16) {
                // Complete bands only: partial/zero bands keep the original
                // row path, preserving the small-tail cost and semantics.
                RhsBatch128::Compute(q_,v_,factor_,raw_,kh_,g_,small_,
                                     begin,16,w.rows,t.useExp2);
            } else {
            for(uint32_t i=0;i<valid;++i) {
                const uint32_t row=begin+i;
                const float beta=small_.GetValue(384+row);
                Adds(small_,g_[row*kp_],0.0F,kp_);Barrier();
                Factor(q_[i*kp_],NormalizedK(row),small_);
                Muls(q_[i*kp_],q_[i*kp_],beta,kp_);Barrier();
                Sub(small_,g_[(w.rows-1)*kp_],g_[row*kp_],kp_);Barrier();
                Factor(v_[i*kp_],NormalizedK(row),small_);
                Muls(factor_[i*vp_],raw_[i*vp_],beta,vp_);Barrier();
            }
            }
            Write(a_.workspace+record+record_.rhsK,
                  static_cast<uint64_t>(begin)*kp_,q_,16*kp_);
            Write(a_.workspace+record+record_.rhsV,
                  static_cast<uint64_t>(begin)*vp_,factor_,16*vp_);
            WriteRows(a_.kg,keyCache+static_cast<uint64_t>(begin)*key_,
                      v_,valid,key_,kp_);
        }
        PipeBarrier<PIPE_ALL>();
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
        auto p=g_,x=g_[4096],aqk=kh_;
        bool copyX=false;
        if constexpr(IsSameType<BetaT,float>::value)
            copyX=PrivateBf128Compute() && t.betaMode==0 && t.inputSequenceMajor;
        Duplicate(p,0.0F,4096);
        if(!copyX)Duplicate(x,0.0F,4096);
        Duplicate(aqk,0.0F,4096);
        if(!copyX) {
            ScalarReady(); // Original fallback diagonal publication.
            for(uint32_t i=0;i<64;++i)x.SetValue(i*64+i,1.0F);
            VectorAfterScalar();
        }
        for(uint32_t band=0;band<4;++band) {
            const uint32_t begin=band*16;
            if(begin>=w.rows)break;
            const uint64_t bandRaw=record_.raw+RawBand(band);
            // One DMA per half-band, instead of two GM reads for every row.
            // Fixpipe's physical pitch is 64 columns; only j<=i is consumed.
            if(copyX) Read<float>(q_,a_.workspace+record+bandRaw,0,2048);
            else {
                Read<float>(q_,a_.workspace+record+bandRaw,0,1024);
                Read<float>(factor_,a_.workspace+record+bandRaw,1024,1024);
            }
            auto rawK=copyX?q_[1024]:factor_;
            const uint32_t end=w.rows<begin+16?w.rows:begin+16;
            for(uint32_t i=begin;i<end;++i) {
                const uint32_t local=i-begin;
                const float beta=small_.GetValue(384+i);
                Muls(aqk[i*64],q_[local*64],t.scale,i+1);
                if(i) {
                    Muls(p[i*64],rawK[local*64],-beta,i);
                    if(!copyX)Muls(x[i*64],rawK[local*64],-beta,i);
                }
            }
        }
        if(copyX) {
            // RHS ended with PIPE_ALL and drained Writes; it already read
            // the same beta values. Lower does not modify small_[384:448].
            Barrier(); // All real P row Muls retire before this full read.
            Copy(x.ReinterpretCast<uint32_t>(),p.ReinterpretCast<uint32_t>(),
                 uint64_t(64),uint8_t(64),{1,1,8,8});
            Barrier();
            ScalarReady(); // Copy must retire before Scalar diagonal stores.
            for(uint32_t i=0;i<64;++i)x.SetValue(i*64+i,1.0F);
            VectorAfterScalar(); // Same pair, moved after the Copy.
        }
        StoreAfterScalar(); // Original Scalar-to-MTE3 publication retained.
        Write(a_.aqk,score,aqk,w.rows*64);
        // X starts as I+P. Form the exact identity once per work and publish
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
} // namespace KdaPrepare::Arch22::Small
