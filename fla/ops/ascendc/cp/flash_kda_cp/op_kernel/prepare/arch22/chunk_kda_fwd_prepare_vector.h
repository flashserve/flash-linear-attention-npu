// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "chunk_kda_fwd_prepare_common.h"

namespace KdaPrepare::Arch22 {
template<uint32_t Norm,uint32_t Gate,class GateT,class BetaT, bool OnePhysicalHead = false,
         bool NegateRhsK = false, bool Bounded = false> class Vector {
    const PrepareKernelArgs &a_; TPipe *pipe_; uint32_t core_,lane_;
    TBuf<TPosition::VECCALC> ub_;
    LocalTensor<bfloat16_t> q_,k_,v_;
    LocalTensor<uint8_t> triangle_;
    LocalTensor<float> g_,work_,small_,qr_,kr_,beta_,bias_,blocks_;
    Work w_; uint64_t base_;
    bool aLogCached_=false;
    bool intervals_=false;
#ifdef FLA_CP_IO
    bool boundedPrefix_=false;
#endif
#include "chunk_kda_fwd_prepare_interval.inc"
#ifdef FLA_CP_OVERLAP_SCAN
    GM_ADDR scaledRows_ = nullptr;
    uint32_t rowHeads_ = 0;
#endif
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
        if constexpr(OnePhysicalHead) {
            if(!a_.tiling.normMode) {
                // PrepareFull shares this constant with beta sigmoid.
                if(!onesReady) {Duplicate(small_[1536],1.0F,64);VBarrier();}
                return;
            }
        }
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
            if(!onesReady) {Duplicate(ones,1.0F,64);VBarrier();}
            Div(rstd,ones,rstd,rows);VBarrier();
            Brcb(blocks_,rstd,8,{1,8});VBarrier();
            RowMultiply(values,values,blocks_,rows,128);
            Cast(src,values,RoundMode::CAST_RINT,count);VBarrier();
        }
    }
#ifdef FLA_CP_OVERLAP
    __aicore__ inline void ReadTile(LocalTensor<bfloat16_t> dst, GM_ADDR base, uint64_t offset) {
        auto data = Gm<bfloat16_t>(base, offset);
        data.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        DataCopy(dst, data, 64 * 128);
    }
    // Only BNSD full blocks use this path. During the DMA batch, raw Gate
    // occupies v_ instead of work_. The preceding slot drained all its stores.
    __aicore__ inline void PrepareFull(bool applySigmoid) {
        const auto &t = a_.tiling;
        const uint32_t h = w_.head[lane_], qh = w_.qh[lane_];
        auto raw = small_[2048].template ReinterpretCast<bfloat16_t>();
        const auto release = pipe_->AllocEventID<HardEvent::V_MTE2>();
        SetFlag<HardEvent::V_MTE2>(release);
        WaitFlag<HardEvent::V_MTE2>(release);
        pipe_->ReleaseEventID<HardEvent::V_MTE2>(release);
        const uint64_t offset = QkvInputOffset(t,w_,qh,t.qkHeadNum,128);
        ReadTile(q_,a_.q,offset);
        const auto qReady = pipe_->AllocEventID<HardEvent::MTE2_V>();
        SetFlag<HardEvent::MTE2_V>(qReady);
        ReadTile(k_,a_.k,offset);
        ReadTile(v_,a_.rawGate,GateInputOffset(t,w_,h,128));
        DataCopy(raw,Gm<bfloat16_t>(a_.beta,BetaInputOffset(t,w_,h)),64);
        // Normalize only uses Q, Work, qr_, blocks_ and the ones vector.
        // The next three DMA destinations are disjoint from them.
        WaitFlag<HardEvent::MTE2_V>(qReady);
        pipe_->ReleaseEventID<HardEvent::MTE2_V>(qReady);
        Normalize(q_,qr_);
        Mte2ToV();
        Cast(g_,v_,RoundMode::CAST_NONE,8192);
        Cast(beta_,raw,RoundMode::CAST_NONE,64);VBarrier();
        if(applySigmoid) {
            Muls(beta_,beta_,-1.0F,64);VBarrier();
            Exp(beta_,beta_,64);VBarrier();
            Adds(beta_,beta_,1.0F,64);VBarrier();
            Div(beta_,small_[1536],beta_,64);VBarrier();
        }
        Normalize(k_,kr_,true);
        GatePrefix();
        if(!Bounded && intervals_) {
            const auto tile = Out(t,w_,h,t.valueHeadNum,1) / 64;
#ifdef FLA_CP_SCAN_VARIANT
            if (a_.w) Write(a_.gk,tile*128,work_[63*128],128,false);
#else
            Write(a_.gk,tile*128,work_[63*128],128,false);
#endif
            return;
        }
        const auto tile = Out(t,w_,h,t.valueHeadNum,1) / 64;
#ifdef FLA_CP_SCAN_VARIANT
        if (a_.w) Write(a_.gk,tile*128,g_[63*128],128,false);
#else
        Write(a_.gk,tile*128,g_[63*128],128,false);
#endif
    }
#endif
#ifdef FLA_CP_IO
    __aicore__ inline const __gm__ FlashKdaCp::Contract::ForwardIO *ReadDescriptor() {
#ifdef FLA_CP_SEGMENTS
        return a_.io;
#else
        return a_.inputView;
#endif
    }

    // Head and window offsets have already been applied. The two virtual
    // time lanes occupy adjacent parts of this physical head.
    template<class T>
    __aicore__ inline void ReadView(LocalTensor<T> dst, GM_ADDR base, int which, uint64_t offset) {
        auto strides = ReadDescriptor()->stride[which];
        uint64_t pitch = strides[1], inner = strides[2];
        const int width = which == 4 ? 1 : 128;
        auto data = Gm<T>(base,offset*pitch);
        if (width == 1 && pitch == 1) {
            Read(dst,base,offset,1,w_.rows,1);
        } else if (inner == 1 && pitch >= width && pitch-width <= UINT32_MAX/sizeof(T)) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            DataCopyExtParams p{static_cast<uint16_t>(w_.rows),static_cast<uint32_t>(width*sizeof(T)),
                static_cast<uint32_t>((pitch-width)*sizeof(T)),0,0};
            DataCopyPadExtParams<T> pad{false,0,0,0};
            DataCopyPad(dst,data,p,pad);
        } else {
            // Unusual channel views or scalar beta. No expanded GM copy.
            VToS();
            using Word = typename std::conditional<sizeof(T)==2,uint16_t,uint32_t>::type;
            auto bits = dst.template ReinterpretCast<Word>();
            auto src = reinterpret_cast<__gm__ Word*>(base) + offset*pitch;
            for (int r = 0; r < w_.rows; ++r)
                for (int c = 0; c < width; ++c) bits.SetValue(r*width+c,src[r*pitch+c*inner]);
            SToV();
        }
    }

    __aicore__ inline uint64_t Row() {
        return Out(a_.tiling,w_,w_.head[lane_],a_.tiling.valueHeadNum,1);
    }
#endif
    __aicore__ inline void Prepare() {
#if defined(FLA_CP_OVERLAP) && !defined(FLA_CP_EXTENDED)
        if constexpr (OnePhysicalHead && Norm==1 && Gate==2 &&
                      sizeof(GateT)==2 && sizeof(BetaT)==2) {
            const auto &t = a_.tiling;
            if (w_.rows==64 && !t.inputSequenceMajor && !t.hasDtBias &&
                t.betaMode==1 && !t.outputMode && aLogCached_) {
                PrepareFull(true);
                return;
            }
        }
#endif
        // Full-row DMA/Cast overwrites every consumed input element.
        // Partial chunks retain the original complete zero padding.
        if(w_.rows<64) {
            Duplicate(q_,bfloat16_t(0),8192);Duplicate(k_,bfloat16_t(0),8192);
            Duplicate(g_,0.0F,8192);Duplicate(beta_,0.0F,64);
        }
        VBarrier();
        const auto &t=a_.tiling;uint32_t h=w_.head[lane_],qh=w_.qh[lane_];
#ifdef FLA_CP_IO
        if (ReadDescriptor()) {
            ReadView(q_,a_.q,0,Row());
            ReadView(k_,a_.k,1,Row());
        } else
#endif
        {
            Read(q_,a_.q,QkvInputOffset(t,w_,qh,t.qkHeadNum,128),w_.rows,128,t.qkHeadNum,t.inputSequenceMajor,t.qkHeadNum==t.valueHeadNum);
            Read(k_,a_.k,QkvInputOffset(t,w_,qh,t.qkHeadNum,128),w_.rows,128,t.qkHeadNum,t.inputSequenceMajor,t.qkHeadNum==t.valueHeadNum);
        }
#ifdef FLA_CP_EXTENDED
        // Only the typed DMA and conversion depend on the two storage types.
        auto gateRaw=work_.template ReinterpretCast<bfloat16_t>();
        auto raw=small_[2048].template ReinterpretCast<bfloat16_t>();
        const auto go=GateInputOffset(t,w_,h,128), bo=BetaInputOffset(t,w_,h);
#ifdef FLA_CP_IO
        if (ReadDescriptor()) {
            if (a_.gateFloat) ReadView(g_,a_.rawGate,3,Row());
            else ReadView(gateRaw,a_.rawGate,3,Row());
            if (a_.betaFloat) ReadView(beta_,a_.beta,4,Row());
            else ReadView(raw,a_.beta,4,Row());
        } else
#endif
        {
            if (a_.gateFloat) Read(g_,a_.rawGate,go,w_.rows,128,t.valueHeadNum,false,true);
            else Read(gateRaw,a_.rawGate,go,w_.rows,128,t.valueHeadNum,false,true);
            if (a_.betaFloat) Read(beta_,a_.beta,bo,1,w_.rows,1,false);
            else Read(raw,a_.beta,bo,1,w_.rows,1,false);
        }
        Mte2ToV();
        if (!a_.gateFloat) { Cast(g_,gateRaw,RoundMode::CAST_NONE,w_.rows*128);VBarrier(); }
        if (!a_.betaFloat) { Cast(beta_,raw,RoundMode::CAST_NONE,w_.rows);VBarrier(); }
#else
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
#endif
        if(t.betaMode!=0) {
            Muls(beta_,beta_,-1.0F,w_.rows);VBarrier();
            Exp(beta_,beta_,w_.rows);VBarrier();
            Adds(beta_,beta_,1.0F,w_.rows);VBarrier();
            Duplicate(small_[1536],1.0F,w_.rows);VBarrier();
            Div(beta_,small_[1536],beta_,w_.rows);VBarrier();
            if(t.betaMode==2){Muls(beta_,beta_,2.0F,w_.rows);VBarrier();}
        }
        Normalize(q_,qr_);Normalize(k_,kr_,true);
#ifdef FLA_CP_IO
        if (a_.io && a_.io->h0) {
            const auto &io = *a_.io;
            const auto row = a_.qkRow + Row();
            VToMte3();
            if (io.qHat && a_.ownsQk) {
                Store(reinterpret_cast<GM_ADDR>(io.qHat),row*128,q_,w_.rows*128);
                Store(reinterpret_cast<GM_ADDR>(io.kHat),row*128,k_,w_.rows*128);
                Store(reinterpret_cast<GM_ADDR>(io.qRstd),row,qr_,w_.rows);
                Store(reinterpret_cast<GM_ADDR>(io.kRstd),row,kr_,w_.rows);
            }
            if (io.betaEff) Store(reinterpret_cast<GM_ADDR>(io.betaEff),a_.valueRow+Row(),beta_,w_.rows);
            DrainStores();
        }
#endif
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
        if(!Bounded && intervals_) {
#ifdef FLA_CP_IO
            if (a_.io && a_.io->gk)
                Write(reinterpret_cast<GM_ADDR>(a_.io->gk),(a_.valueRow+Row())*128,work_,w_.rows*128);
#endif
            if constexpr (OnePhysicalHead) {
                // The batched CP consumer reads only the decay at the last valid row.
                const auto tile = Out(t,w_,h,t.valueHeadNum,1) / 64;
#ifdef FLA_CP_SCAN_VARIANT
                if (a_.w) Write(a_.gk,tile*128,work_[(w_.rows-1)*128],128,false);
#else
                Write(a_.gk,tile*128,work_[(w_.rows-1)*128],128,false);
#endif
            } else {
                Write(a_.gk,Out(t,w_,h,t.valueHeadNum,128),work_,w_.rows*128,false);
            }
            return;
        }
#ifdef FLA_CP_IO
        if (a_.io && a_.io->gk)
            Write(reinterpret_cast<GM_ADDR>(a_.io->gk),(a_.valueRow+Row())*128,g_,w_.rows*128);
#endif
        if constexpr (OnePhysicalHead) {
            // The batched CP consumer reads only the decay at the last valid row.
            const auto tile = Out(t,w_,h,t.valueHeadNum,1) / 64;
#ifdef FLA_CP_SCAN_VARIANT
            if (a_.w) Write(a_.gk,tile*128,g_[(w_.rows-1)*128],128,false);
#else
            Write(a_.gk,tile*128,g_[(w_.rows-1)*128],128,false);
#endif
        } else {
            Write(a_.gk,Out(t,w_,h,t.valueHeadNum,128),g_,w_.rows*128,false);
        }
    }
    // Only the rare extreme-alpha path rereads the raw logarithm. The common
    // case still uses the cached exponential. No additional persistent UB.
    __aicore__ inline float LogScale() {
        Read(small_[384],a_.aLog,OnePhysicalHead?0:w_.head[lane_],1,1,1,false);
        Mte2ToV();VBarrier();VToS();
        float z=small_.GetValue(384);
        SToV();
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        return z;
    }
    __aicore__ __attribute__((noinline)) void LogSoftplus(float logScale) {
        for(uint32_t begin=0;begin<w_.rows;begin+=32) {
            const uint32_t n=(w_.rows-begin<32?w_.rows-begin:32)*128;
            auto x=g_[begin*128],u=work_,v=work_[4096],tail=work_[8192];
            // log softplus(x) = min(x,0) + correction(x). Below -16 the
            // correction is less than a float ulp at 1. Keep x+logScale
            // together to preserve cancellation even for very large logits.
            Mins(tail,x,0.0F,n);
            Maxs(v,x,-16.0F,n);VBarrier();
            Adds(tail,tail,logScale,n);
            Abs(u,v,n);VBarrier();Muls(u,u,-1.0F,n);VBarrier();
            Exp(u,u,n);VBarrier();
            auto sum=work_[12288],err=q_[8192].template ReinterpretCast<float>();
            Adds(sum,u,1.0F,n);VBarrier();Adds(err,sum,-1.0F,n);VBarrier();
            Sub(err,u,err,n);VBarrier();Div(err,err,sum,n);VBarrier();
            Ln(u,sum,n);VBarrier();Add(u,u,err,n);
            Maxs(sum,v,0.0F,n);VBarrier();Add(u,u,sum,n);VBarrier();
            Ln(u,u,n);Mins(v,v,0.0F,n);VBarrier();
            Sub(u,u,v,n);VBarrier();Add(u,u,tail,n);VBarrier();
            Exp(u,u,n);VBarrier();Muls(x,u,-1.0F,n);VBarrier();
        }
    }
    // Keep the cold branch inline for assisted DB. Outlining it also
    // changes the code compiled for the ordinary (finite-scale) loop.
#if defined(FLA_CP_SCAN_VARIANT) && !defined(FLA_CP_ZIGZAG) && FLASH_KDA_CP_ASSISTED && !FLASH_KDA_CP_MULTI_ROOT
    __aicore__ inline
#else
    __aicore__ __attribute__((noinline))
#endif
    void ExtremeSafe(uint32_t count) {
        // Split before exponentiation: zero logits stay exactly
        // zero. At logScale>=160 even the least positive normal
        // FP32 input saturates the sigmoid.
        float z=LogScale();
        Duplicate(work_,(z<160.0F?z:160.0F)*0.5F,128);VBarrier();
        Exp(work_,work_,128);VBarrier();
        BinaryRepeatParams p{1,1,1,16,16,0};
        for(uint32_t half=0;half<128;half+=64)
            Mul(g_[half],g_[half],work_[half],64,w_.rows,p);
        VBarrier();
        for(uint32_t half=0;half<128;half+=64)
            Mul(g_[half],g_[half],work_[half],64,w_.rows,p);
        VBarrier();Muls(work_,g_,-1.0F,count);VBarrier();
    }
    __aicore__ inline void GatePrefix() {
        uint32_t count=w_.rows*128;
        if(Bounded || a_.tiling.gateMode!=0) {
            float a;
            if(aLogCached_)a=small_.GetValue(ALogCacheSmall+(OnePhysicalHead ? 0 : w_.head[lane_]));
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
            if(Bounded || a_.tiling.gateMode==2) {
                if(a>1.0e35F) ExtremeSafe(count);
                else {
                    Muls(work_,g_,-a,count);VBarrier();
                }
                Exp(work_,work_,count);VBarrier();
                Adds(work_,work_,1.0F,count);VBarrier();Duplicate(g_,a_.tiling.lowerBound,count);VBarrier();
                Div(g_,g_,work_,count);VBarrier();
            } else if(a>1.0e8F || a<1.0e-35F) {
                LogSoftplus(LogScale());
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
        if constexpr (!Bounded) {
            intervals_ = NeedsIntervals();
#ifdef FLA_CP_EXTENDED
            intervals_ = intervals_ || a_.directScores;
#endif
        }
        if(!Bounded && intervals_) {
            IntervalPrefix();
            return;
        }
#ifdef FLA_CP_EXTENDED
        if (!Bounded && a_.gateFloat && a_.tiling.gateMode == 0) {
#else
        if constexpr(Gate==0 && sizeof(GateT)==sizeof(float)) {
#endif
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
    template<bool Exp2> __aicore__ inline void ScorePayload(uint32_t slot) {
        if(!Bounded && intervals_) {
            IntervalPayload(slot);
            return;
        }
        auto factor=work_,values=work_[8192];auto qOut=q_[8192],kOut=k_[8192];
        uint32_t bands=(w_.rows+15)/16,count=bands*2048;
        for(uint32_t band=0;band<bands;++band) {
            uint32_t begin=band*16,end=w_.rows<begin+16?w_.rows:begin+16;
            Difference(factor[begin*128],begin,(begin+end)/2,16,false,false);
        }
        VBarrier();Factor<Exp2>(factor,count,-126,120);
        Cast(values,q_,RoundMode::CAST_NONE,count);VBarrier();
        Mul(values,values,factor,count);VBarrier();Cast(qOut,values,RoundMode::CAST_RINT,count);VBarrier();
#ifdef FLA_CP_OVERLAP
        // Keep the converted K live across all score panels. Each panel owns its factor slice.
        Cast(values,k_,RoundMode::CAST_NONE,count);VBarrier();
        Mul(factor,values,factor,count);VBarrier();Cast(kOut,factor,RoundMode::CAST_RINT,count);VBarrier();
        VToMte3();
        Store(a_.workspace+base_+Payload,0,qOut,count);
        Store(a_.workspace+base_+Payload+0x4000,0,kOut,count);
        // K- for the first two panels is disjoint from both in-flight Q/K stores.
        if(bands>=2) {
            uint32_t end=w_.rows<32?w_.rows:32;
            Difference(factor,0,8,16,true,false);
            Difference(factor[2048],0,(16+end)/2,32,true);
            Factor<Exp2>(factor,6144,-126,120);
            Mul(factor,values,factor,2048);
            Mul(factor[2048],values,factor[2048],4096);VBarrier();
            Cast(v_,factor,RoundMode::CAST_RINT,6144);VBarrier();
            VToMte3();
            for(uint32_t j=0;j<2;++j)
                Store(a_.workspace+base_+Payload+MinusOffset(j),0,MinusBuffer(j),16*(j+1)*128);
        }
        // Both lanes have stored Q+, K+ and the first two K- panels.
        // Reuse follows the same slot release as the complete payload.
        if(w_.rows==64 && w_.active[1]) {
            CrossCoreSetFlag<0x2,PIPE_MTE3>(ScoreEarlyBase+slot);
        }
        DrainStores(); // Panels two and three may now overwrite upper Q and K.
        for(uint32_t band=bands>=2?2:0;band<bands;++band) {
            uint32_t begin=band*16,end=w_.rows<begin+16?w_.rows:begin+16;
            uint32_t n=16*(band+1);
            Difference(factor,0,(begin+end)/2,n,true);Factor<Exp2>(factor,n*128,-126,120);
            Mul(factor,values,factor,n*128);VBarrier();
            Cast(MinusBuffer(band),factor,RoundMode::CAST_RINT,n*128);VBarrier();
            Write(a_.workspace+base_+Payload+MinusOffset(band),0,MinusBuffer(band),n*128,false);
        }
#else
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
#endif
        DrainStores(); // All three BF16 source buffers are now available to current RHS.
    }
    __aicore__ inline void LoadValue(LocalTensor<bfloat16_t> dst,uint32_t h) {
        const auto &t=a_.tiling;
        if(w_.rows<64) {Duplicate(dst,bfloat16_t(0),8192);VBarrier();}
#ifdef FLA_CP_IO
        if (ReadDescriptor()) {
            ReadView(dst,a_.v,2,Row());
            return;
        }
#endif
        Read(dst,a_.v,QkvInputOffset(t,w_,h,t.valueHeadNum,128),w_.rows,128,
             t.valueHeadNum,t.inputSequenceMajor,true);
    }
    __aicore__ inline void ReadScores(uint32_t slot) {
        CrossCoreWaitFlag<0x2,PIPE_MTE2>(2+slot);
        // The Cube flag covers GM production. Retire this lane's last
        // vector read of the lower Work slice before overwriting it.
        const auto release=pipe_->AllocEventID<HardEvent::V_MTE2>();
        SetFlag<HardEvent::V_MTE2>(release);WaitFlag<HardEvent::V_MTE2>(release);
        pipe_->ReleaseEventID<HardEvent::V_MTE2>(release);
        auto raw=Gm<float>(a_.workspace+base_+Raw);PublishCache(raw);
        uint32_t bands=(w_.rows+15)/16;
        for(uint32_t s=0;s<bands;++s) {
            uint32_t n=16*(s+1),offset=256*s*(s+1);
            DataCopyExtParams p{32,n*4,(64-n)*4,0,0};
            DataCopyPadExtParams<float> pad{false,0,0,0};
            DataCopyPad(work_[offset],raw[s*2048],p,pad);
        }
    }
    // The aligned specialization uses the retired legacy bias slice
    // through LowerAndAqk. Extended retains dtBias across iterations.
    static constexpr uint32_t NegativeBeta = 256; // floats relative to small_
    static constexpr uint32_t CachedBiasBytes = 2048;
    static constexpr uint32_t BroadcastBytes = 4096;
    static_assert((NegativeBeta + 64) * sizeof(float) <= CachedBiasBytes);
    static_assert(CachedBiasBytes + 128 * sizeof(float) <= BroadcastBytes);
    static_assert(UbSmall + BroadcastBytes + 2048 <= UbMask);
#ifdef FLA_CP_ALIGNED_PREPARE
    static constexpr bool SignedBeta = OnePhysicalHead && Gate == 2 && NegateRhsK;
#else
    static constexpr bool SignedBeta = false;
#endif
    template<bool Exp2> __aicore__ inline void RhsAndOutputs(uint32_t slot) {
        const auto &t=a_.tiling;uint32_t count=w_.rows*128,h=w_.head[lane_];
        auto factor=work_,values=work_[8192];auto rhs=q_[8192],qg=k_[8192];
        if constexpr (SignedBeta) {
            Muls(small_[NegativeBeta],beta_,-1.0F,64);VBarrier();
            Brcb(blocks_,small_[NegativeBeta],8,{1,8});VBarrier();
        } else {
            Brcb(blocks_,beta_,8,{1,8});VBarrier();
        }
#ifdef FLA_CP_SCAN_VARIANT
        if (!a_.w) {
            // No prior state and no successor. Beta*V and Aqk are the
            // only consumers after the scores. Keep both slot handoffs.
            LoadValue(qg,h);
        } else {
#endif
        if(!Bounded && intervals_) {
            if constexpr(Exp2) {Muls(factor,factor,0.6931471805599453F,count);VBarrier();}
            Exp(factor,factor,count);VBarrier();
        } else {
            Adds(factor,g_,0.0F,count);VBarrier();Factor<Exp2>(factor,count,-80,80);
        }
#ifdef FLA_CP_OVERLAP
        // ScorePayload keeps FP32 K in the upper half of work_. Only the lower
        // half is written by the gate factor. Use K once more before reusing UB.
        Mul(values,values,factor,count);VBarrier();
#else
        Cast(values,k_,RoundMode::CAST_NONE,count);VBarrier();Mul(values,values,factor,count);VBarrier();
#endif
        // Apply beta in FP32. Round only the final Cube operand.
        RowMultiply(values,values,blocks_,w_.rows,128);
        // Private CP buffer stores -W. All CP consumers add its products.
        if constexpr (SignedBeta) {
            Brcb(blocks_,beta_,8,{1,8});VBarrier();
        } else if constexpr (NegateRhsK) {
            Muls(values,values,-1.0F,count);VBarrier();
        }
        if(w_.rows<64) {Duplicate(rhs,bfloat16_t(0),8192);VBarrier();}
        Cast(rhs,values,RoundMode::CAST_RINT,count);VBarrier();
        Write(a_.workspace+base_+RhsK,0,rhs,8192,false);
        Cast(values,q_,RoundMode::CAST_NONE,count);VBarrier();Mul(values,values,factor,count);VBarrier();
        if(t.outputMode==2) {
            Cast(qg,values,RoundMode::CAST_RINT,count);VBarrier();
            Write(a_.qg,Out(t,w_,h,t.valueHeadNum,128),qg,count,false);
        }
        // The separate unscaled output must not round the scaled product.
        Muls(values,values,t.scale,count);VBarrier();
        Cast(v_,values,RoundMode::CAST_RINT,count);VBarrier();
#ifdef FLA_CP_IO
        if (a_.io && a_.io->qg)
            Write(reinterpret_cast<GM_ADDR>(a_.io->qg),(a_.valueRow+Row())*128,v_,count,false);
#endif
#ifdef FLA_CP_OVERLAP_SCAN
        if constexpr (OnePhysicalHead) {
            if (w_.rows == 64) {
                // Only this head's own output rows are used before Finalize.
                VToMte3();
                DataCopyExtParams copy{64,256,0,(rowHeads_-1)*256,0};
                auto pos = Out(t,w_,h,t.valueHeadNum,128)*rowHeads_;
                DataCopyPad(Gm<bfloat16_t>(scaledRows_,pos),v_,copy);
            } else {
                Write(a_.qgScaled,0,v_,count,false);
            }
        } else {
            Write(a_.qgScaled,Out(t,w_,h,t.valueHeadNum,128),v_,count,false);
        }
#else
        Write(a_.qgScaled,Out(t,w_,h,t.valueHeadNum,128),v_,count,false);
#endif
        DrainStores(); // Release RHS/qg/scaled sources before using the three buffers again.
#ifdef FLA_CP_OVERLAP
        // Qg has drained. V can occupy its UB slice while Kg uses lower K.
        LoadValue(qg,h);
#endif
        if(!Bounded && intervals_) IntervalSuffix();
        else {
            Difference(factor,0,w_.rows-1,w_.rows,true);Factor<Exp2>(factor,count,-80,80);
        }
        Cast(values,k_,RoundMode::CAST_NONE,count);VBarrier();Mul(values,values,factor,count);VBarrier();
        Cast(v_,values,RoundMode::CAST_RINT,count);VBarrier();
        Write(a_.kg,Out(t,w_,h,t.valueHeadNum,128),v_,count,false);
#ifdef FLA_CP_IO
        if (a_.io && a_.io->kg)
            Write(reinterpret_cast<GM_ADDR>(a_.io->kg),(a_.valueRow+Row())*128,v_,count,false);
#endif
#ifndef FLA_CP_OVERLAP
        LoadValue(qg,h);
#endif
#ifdef FLA_CP_SCAN_VARIANT
        }
#endif
        Mte2ToV();
#ifdef FLA_CP_OVERLAP
        // Kg has consumed factor. Scores occupy work_[0:5120] and
        // the remaining RHS uses only values at work_[8192:16384].
        // The next MTE2->V fence is at the start of LowerAndAqk.
        ReadScores(slot);
#endif
        Cast(values,qg,RoundMode::CAST_NONE,count);VBarrier();RowMultiply(values,values,blocks_,w_.rows,128);
        if(w_.rows<64) {Duplicate(rhs,bfloat16_t(0),8192);VBarrier();}
        Cast(rhs,values,RoundMode::CAST_RINT,count);VBarrier();
        Write(a_.workspace+base_+RhsV,0,rhs,8192,false);
    }
    __aicore__ inline void LeafInverse16(uint32_t slot) {
        if(w_.rows>16) {
            // Pack the off-diagonal FP32 blocks before solving the leaves.
            // They do not alias the leaf inputs or the forward-solve scratch.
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
        // Release both Aqk and the cross blocks. The leaf solve reuses v_.
        CrossCoreSetFlag<0x2,PIPE_MTE3>(CrossReadyBase+slot);
        DrainStores();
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
        uint32_t bands=(w_.rows+15)/16;
        Mte2ToV();DrainStores(); // kg uses v_, which becomes the Aqk buffer below.
        if(!Bounded && intervals_) IntervalScores();
        Duplicate(v_,bfloat16_t(0),8192);
        if(bands<4)Duplicate(g_[bands*1024],0.0F,4096-bands*1024);
        VBarrier();
        // Four independent 16-row bands replace the scalar row/beta dispatch.
        if constexpr(!SignedBeta) {Muls(small_[NegativeBeta],beta_,-1.0F,64);VBarrier();}
        Brcb(blocks_,small_[NegativeBeta],8,{1,8});VBarrier();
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
            UnaryRepeatParams keep{1,1,8,static_cast<uint8_t>(n/8)};
            Adds(g_.template ReinterpretCast<int32_t>()[begin*64],
                 ptmp.template ReinterpretCast<int32_t>(),int32_t(0),n,16,keep);
            VBarrier();
        }
#ifdef FLA_CP_SCAN_VARIANT
        if (!a_.w) {
            Write(a_.aqk,lane_ * 4096,v_,w_.rows*64,false);
        } else
#endif
        {
            Write(a_.aqk,Out(a_.tiling,w_,w_.head[lane_],a_.tiling.valueHeadNum,64),v_,w_.rows*64,false);
        }
#ifdef FLA_CP_IO
        if (a_.io && a_.io->aqk)
            Write(reinterpret_cast<GM_ADDR>(a_.io->aqk),(a_.valueRow+Row())*64,v_,w_.rows*64,false);
#endif
        LeafInverse16(slot);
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
        {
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
            Write(a_.workspace+GmLane(core_,slot,lane_)+Eye,0,k_,4096);
    }

    __aicore__ inline void InitALogCache() {
        if constexpr(Gate!=0) {
            const uint32_t heads=OnePhysicalHead ? 1 : a_.tiling.valueHeadNum;
            if(heads<=ALogCacheHeads) {
                if constexpr(OnePhysicalHead) {
                    if(!a_.aLog) {
                        Duplicate(small_[ALogCacheSmall],1.0F,8);
                        VBarrier();VToS();aLogCached_=true;
                        return;
                    }
                }
                Read(small_[ALogCacheSmall],a_.aLog,0,1,heads,1,false);
                Mte2ToV();Exp(small_[ALogCacheSmall],small_[ALogCacheSmall],heads);
                VBarrier();VToS();aLogCached_=true;
            }
        }
    }

public:
#ifdef FLA_CP_OVERLAP_SCAN
    __aicore__ inline Vector(const PrepareKernelArgs &a, GM_ADDR scaledRows = nullptr, uint32_t rowHeads = 0)
        : a_(a), scaledRows_(scaledRows), rowHeads_(rowHeads) {}
#else
    __aicore__ inline Vector(const PrepareKernelArgs &a):a_(a) {}
#endif
    __aicore__ inline void Init(const PrepareKernelArgs &a,TPipe *pipe, bool privateGroup=false) {
        pipe_=pipe;uint32_t sub=GetSubBlockNum();core_=privateGroup ? 0 : GetBlockIdx()/sub;lane_=GetSubBlockIdx();
        pipe_->InitBuffer(ub_,UbBytes);
        // TBuf still owns the same single UB allocation. Explicitly initialize
        // every descriptor field before it persists across stages.
        auto bytes=ub_.template Get<uint8_t>();
        BindTensor(q_,bytes,UbQ,UbK-UbQ);BindTensor(k_,bytes,UbK,UbG-UbK);
        BindTensor(g_,bytes,UbG,UbWork-UbG);BindTensor(work_,bytes,UbWork,UbV-UbWork);
        BindTensor(v_,bytes,UbV,UbSmall-UbV);BindTensor(small_,bytes,UbSmall,UbMask-UbSmall);
        BindTensor(triangle_,bytes,UbMask,UbBytes-UbMask);
        BindTensor(qr_,bytes,UbSmall,256);BindTensor(kr_,bytes,UbSmall+256,256);
        BindTensor(beta_,bytes,UbSmall+512,256);
#ifdef FLA_CP_EXTENDED
        // small_[256..319] is reused for -beta. Keep the cached vector
        // in [512,640), disjoint from this scratch and blocks_ at 1024.
        BindTensor(bias_,bytes,UbSmall+CachedBiasBytes,512);
#else
        BindTensor(bias_,bytes,UbSmall+1024,512);
#endif
        BindTensor(blocks_,bytes,UbSmall+BroadcastBytes,2048);
        if(core_<a_.tiling.usedCoreNum){
#if defined(FLA_CP_SESSION)
            // Every owner and helper has a private immutable table and
            // two initialized identities, including short and ragged spans.
            // DMA reads only immutable session ranges. Both destinations are
            // disjoint from beta and A_log. No buffer is shared with the next job.
            if constexpr (Norm == 1 && Gate == 2 && OnePhysicalHead) {
                static_assert(InverseStepMask + 15 * 32 <= MaskBytes);
                static_assert(MaskBytes <= UbBytes - UbMask);
                auto table = a_.workspace + GroupBytes;
                DataCopy(triangle_, Gm<uint8_t>(table), MaskBytes);
                DataCopy(small_[InverseGatherIndexSmall].template ReinterpretCast<uint32_t>(),
                         Gm<uint32_t>(table + MaskBytes), IndexCount);
                Mte2ToV();
                InitALogCache();
#ifdef FLA_CP_EXTENDED
                // One physical head per batch, including the two virtual
                // time lanes. Refresh the bias when a new batch is bound.
                if (a_.tiling.hasDtBias) {
                    Read(bias_,a_.dtBias,0,1,128,1,false);
                    Mte2ToV();
                }
#endif
                return;
            }
#endif
            {
                auto offsets=small_[InverseGatherIndexSmall].template ReinterpretCast<uint32_t>();
                for(uint32_t i=0;i<128;++i) {
                    const uint32_t row=i/8,leaf=i%4;
                    offsets.SetValue(i,((leaf*16+row)*64+leaf*16)*4);
                }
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
    template<bool Full = false> __aicore__ inline void Process() {
        if(core_>=a_.tiling.usedCoreNum)return;
        uint32_t generation=0;
        const uint64_t jobs = Full ? a_.tiling.totalChunks : WorkCount(a_.tiling);
        for(uint64_t job=core_;job<jobs;job+=a_.tiling.usedCoreNum,++generation) {
            if constexpr (Full) {
                w_ = PairedWork(generation);
            } else {
                uint64_t workJob=job;
                if constexpr(Norm!=0 && Gate!=0)workJob=RotateWork(a_.tiling,job,core_,generation);
                w_=Describe(a_,workJob);
            }
#ifdef FLA_CP_SCAN_VARIANT
            // Input pointers were rebased for this subcore before Init.
            // Lane index still owns its original generation, signals and output.
            if constexpr (OnePhysicalHead) {
                if (!a_.w) {
                    w_.head[lane_] = 0;
                    w_.qh[lane_] = 0;
                }
            }
#endif
            uint32_t slot=generation&1;base_=GmLane(core_,slot,lane_);
            CrossCoreWaitFlag<0x2,PIPE_MTE3>(6+slot);
            if(w_.active[lane_]&&w_.rows) {
#ifdef FLA_CP_OVERLAP
                if constexpr (Full) {
                    // Aligned Pair and Columns accept external beta, too.
                    PrepareFull(a_.tiling.betaMode!=0);
                    ScorePayload<false>(slot);
                } else
#endif
                {
                    Prepare();
                    if(a_.tiling.useExp2)ScorePayload<true>(slot);else ScorePayload<false>(slot);
                }
            }
            PublishCache(Gm<uint8_t>(a_.workspace+base_));
            CrossCoreSetFlag<0x2,PIPE_MTE3>(slot);
            if(w_.active[lane_]&&w_.rows) {
                if constexpr (Full) RhsAndOutputs<false>(slot);
                else if(a_.tiling.useExp2)RhsAndOutputs<true>(slot);else RhsAndOutputs<false>(slot);
            }
            CrossCoreSetFlag<0x2,PIPE_MTE3>(RhsReadyBase+slot);
            if(w_.active[lane_]&&w_.rows) {
#ifndef FLA_CP_OVERLAP
                ReadScores(slot);
#endif
                LowerAndAqk(slot);
            } else {
                CrossCoreWaitFlag<0x2,PIPE_MTE2>(2+slot);
                CrossCoreSetFlag<0x2,PIPE_MTE3>(CrossReadyBase+slot);
            }
            PublishCache(Gm<uint8_t>(a_.workspace+base_));
            CrossCoreSetFlag<0x2,PIPE_MTE3>(4+slot);
        }
        CrossCoreWaitFlag<0x2,PIPE_MTE3>(6);
        CrossCoreWaitFlag<0x2,PIPE_MTE3>(7);
    }
};
}
