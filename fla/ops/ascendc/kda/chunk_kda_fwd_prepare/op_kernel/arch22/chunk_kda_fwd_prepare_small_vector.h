// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "chunk_kda_fwd_prepare_common.h"
#include "chunk_kda_fwd_prepare_small_layout.h"
#include "chunk_kda_fwd_prepare_small_scan.h"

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
    __aicore__ inline void NormalizeQ(uint32_t begin,uint32_t rows,bool enabled) {
        auto rstd=small_[1024+begin];
        Duplicate(rstd,1.0F,16);Barrier();
        if(!enabled || rows==0)return;
        // Q is a 16-row band. Its input conversion has retired, so dma_
        // can hold all FP32 squares without displacing the resident K/G.
        Mul(dma_,q_,q_,rows*kp_);Barrier();
        if(kp_==128) {
            BinaryRepeatParams half{1,1,1,16,16,16};
            Add(dma_,dma_,dma_[64],64,rows,half);Barrier();
        }
        WholeReduceSum(rstd,dma_,64,rows,1,1,kp_/8);Barrier();
        Adds(rstd,rstd,a_.tiling.epsilon,rows);Barrier();
        Rsqrt(rstd,rstd,rows);Barrier();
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
        // The input conversion has retired. Its DMA bank is now a 64xKp
        // FP32 square bank, independent of gate and normalized-K residency.
        Mul(dma_,kh_,kh_,rows*kp_);Barrier();
        if(kp_==128) {
            BinaryRepeatParams half{1,1,1,16,16,16};
            Add(dma_,dma_,dma_[64],64,rows,half);Barrier();
        }
        WholeReduceSum(rstd,dma_,64,rows,1,1,kp_/8);Barrier();
        Adds(rstd,rstd,a_.tiling.epsilon,rows);Barrier();
        Rsqrt(rstd,rstd,rows);Barrier();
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

        // G and Khat stay in separate UB banks through RHS. The public
        // k_hat output is optional and is never used as internal scratch.
        if(key_==kp_)
            ReadAlignedRows<GateT>(g_,a_.rawGate,gateIn,w.rows,key_,
                                   t.inputSequenceMajor?t.valueHeadNum:1);
        else
            ReadPaddedRows<GateT>(g_,a_.rawGate,gateIn,w.rows,key_,kp_,
                                  t.inputSequenceMajor?t.valueHeadNum:1);
        for(uint32_t row=0;row<w.rows;++row) {
            ActivateGate(g_[row*kp_],w,lane);
            if(t.useExp2) {
                Muls(g_[row*kp_],g_[row*kp_],1.4426950408889634F,kp_);
                Barrier();
            }
        }
        for(uint32_t row=w.rows;row<64;++row)
            Duplicate(g_[row*kp_],0.0F,kp_);
        Barrier();
        bool compensated=t.gateMode==0 && sizeof(GateT)==sizeof(float);
        if(compensated) {
            compensated=false;
            for(uint32_t start=0;start<64*kp_;start+=4096) {
                const uint32_t count=64*kp_-start<4096?64*kp_-start:4096;
                ReduceMax(small_,g_[start],factor_,count);
                ScalarReady();
                if(small_.GetValue(0)>0.0F)compensated=true;
            }
        }
        GateScan scan;scan.Init(q_);
        scan.Run(g_,compensated,kp_);
        WriteRows(a_.gk,cache,g_,w.rows,key_,kp_);

        if(key_==kp_)
            ReadAlignedRows<InputT>(kh_,a_.k,keyIn,w.rows,key_,
                                    t.inputSequenceMajor?t.valueHeadNum:1);
        else
            ReadPaddedRows<InputT>(kh_,a_.k,keyIn,w.rows,key_,kp_,
                                   t.inputSequenceMajor?t.valueHeadNum:1);
        NormalizeK(w.rows,t.normMode!=0);
        for(uint32_t row=0;row<w.rows;++row) {
            small_.SetValue(384+row,Beta(w,lane,row));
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
            const uint32_t last=w.rows<end?w.rows-1:end-1;
            Muls(small_[512],g_[begin*kp_],0.5F,kp_);Barrier();
            Muls(small_[768],g_[last*kp_],0.5F,kp_);Barrier();
            Add(small_[512],small_[512],small_[768],kp_);Barrier();

            for(uint32_t i=0;i<valid;++i) {
                const uint32_t row=begin+i;
                Adds(small_,g_[row*kp_],0.0F,kp_);Barrier();
                Factor(v_[i*kp_],q_[i*kp_],small_);
                Muls(factor_[i*kp_],v_[i*kp_],t.scale,kp_);Barrier();
            }
            WriteRows(a_.qg,cache+static_cast<uint64_t>(begin)*key_,
                      v_,valid,key_,kp_);
            WriteRows(a_.qgScaled,cache+static_cast<uint64_t>(begin)*key_,
                      factor_,valid,key_,kp_);

            for(uint32_t i=0;i<16;++i) {
                const uint32_t row=begin+i;
                if(row<w.rows) {
                    Sub(small_,g_[row*kp_],small_[512],kp_);Barrier();
                    Factor(q_[i*kp_],q_[i*kp_],small_);
                    Sub(small_,g_[row*kp_],small_[512],kp_);Barrier();
                    Factor(v_[i*kp_],NormalizedK(row),small_);
                } else Duplicate(v_[i*kp_],0.0F,kp_);
            }
            Write(a_.workspace+record+record_.qPlus,
                  static_cast<uint64_t>(begin)*kp_,q_,16*kp_);
            Write(a_.workspace+record+record_.kPlus,
                  static_cast<uint64_t>(begin)*kp_,v_,16*kp_);

            const uint64_t minus=record_.kMinus+KMinusBand(band,kp_);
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
        Duplicate(p,0.0F,4096);Duplicate(x,0.0F,4096);
        Duplicate(aqk,0.0F,4096);
        ScalarReady(); // V clears must retire before scalar diagonal stores.
        for(uint32_t i=0;i<64;++i)x.SetValue(i*64+i,1.0F);
        VectorAfterScalar(); // Identity stores retire before row Vector writes.
        for(uint32_t band=0;band<4;++band) {
            const uint32_t begin=band*16;
            if(begin>=w.rows)break;
            const uint64_t bandRaw=record_.raw+RawBand(band);
            // One DMA per half-band, instead of two GM reads for every row.
            // Fixpipe's physical pitch is 64 columns; only j<=i is consumed.
            Read<float>(q_,a_.workspace+record+bandRaw,0,1024);
            Read<float>(factor_,a_.workspace+record+bandRaw,1024,1024);
            const uint32_t end=w.rows<begin+16?w.rows:begin+16;
            for(uint32_t i=begin;i<end;++i) {
                const uint32_t local=i-begin;
                const float beta=small_.GetValue(384+i);
                Muls(aqk[i*64],q_[local*64],t.scale,i+1);
                if(i) {
                    Muls(p[i*64],factor_[local*64],-beta,i);
                    Muls(x[i*64],factor_[local*64],-beta,i);
                }
            }
        }
        StoreAfterScalar(); // Covers the identity stores before public/GM MTE3.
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
