// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "tail_math.h"
#include "matrix_stages.h"
namespace KDA::Arch22::Pipeline64 {
struct TailInputs {
    Matrix qhat,khat,g,raw,beta,rstdQ,rstdK,dq,dk,dg,dbeta;
    uint64_t bias,aLog,betaPartial,exchange,parameterPartial;
    uint32_t rows,normalize,gateMode,betaMode,useExp2;
    float lowerBound;
};
// The owning AIC services one exchange per normalized row, plus one final
// parameter exchange. No consumer reads the other AIV's partial before ACK.
__aicore__ inline void TailExchangeCube(uint32_t rows,bool normalize) {
    for(uint32_t i=0;i<(normalize?rows:0)+1;++i) {
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(RETIRE_READY);
        AscendC::CrossCoreSetFlag<0x2,PIPE_MTE2>(RETIRE_ACK);
    }
}
class Tail {
    using F=AscendC::LocalTensor<float>;
    F s_,transfer_,small_,extra_;
    uint32_t lane_;
    bool hasExtra_=false;
    bool kv256_=false;
    template<class T>
    __aicore__ inline void Read(F dst,uint64_t address,uint64_t offset,uint32_t n) {
        using namespace AscendC;
        GlobalTensor<T> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address));
        if(!kv256_)gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        auto raw=transfer_.ReinterpretCast<T>();
        DataCopyExtParams cp{1,uint32_t(n*sizeof(T)),0,0,0};
        DataCopyPadExtParams<T> pad{true,0,0,T(0)};
        DataCopyPad(raw,gm[offset],cp,pad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr(sizeof(T)==4)Adds(dst,transfer_,0.0f,n);
        else Cast(dst,raw,RoundMode::CAST_NONE,n);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
    template<class T>
    __aicore__ inline void Write(F src,uint64_t address,uint64_t offset,uint32_t n) {
        using namespace AscendC;
        auto raw=transfer_.ReinterpretCast<T>();
        if constexpr(sizeof(T)==4)Adds(transfer_,src,0.0f,n);
        else Cast(raw,src,RoundMode::CAST_RINT,n);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        GlobalTensor<T> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address));
        DataCopyExtParams cp{1,uint32_t(n*sizeof(T)),0,0,0};DataCopyPad(gm[offset],raw,cp);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    __aicore__ inline void ScalarReady() {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    }
    __aicore__ inline void Exchange(uint64_t address,float first,float second) {
        using namespace AscendC;
        Duplicate(small_[32],0.0f,8);ScalarReady();
        small_.SetValue(32,first);small_.SetValue(33,second);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        GlobalTensor<float> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(address));
        if(!kv256_)gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopy(gm[lane_*8],small_[32],8);
        CrossCoreSetFlag<0x2,PIPE_MTE3>(RETIRE_READY);
        CrossCoreWaitFlag<0x2,PIPE_MTE2>(RETIRE_ACK);
        DataCopy(small_[48],gm,16);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    }
public:
    static constexpr uint32_t FLOATS=11776;
    __aicore__ inline void Init(F scratch,bool kv256=false) {
        s_=scratch;transfer_=s_[15*256];small_=s_[16*256];lane_=AscendC::GetSubBlockIdx();hasExtra_=false;kv256_=kv256;
    }
    __aicore__ inline void Init(F scratch,F extra,bool kv256=false) {
        s_=scratch;transfer_=s_[15*256];small_=s_[16*256];extra_=extra;lane_=AscendC::GetSubBlockIdx();hasExtra_=true;kv256_=kv256;
    }
    template<class T>
    __aicore__ inline void ReadBlock(F dst,uint64_t address,uint32_t stride,
                                     uint32_t rows,uint32_t n,uint32_t pitch) {
        using namespace AscendC;
        constexpr uint32_t block=32/sizeof(T);
        const uint32_t aligned=(n+block-1)/block*block;
        // DMA fills the complete pitch when its block padding matches it.
        if(aligned!=pitch)Duplicate(transfer_,0.f,1024);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        GlobalTensor<T> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address));
        if(!kv256_)gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        auto raw=transfer_.ReinterpretCast<T>();
        DataCopyExtParams cp{uint16_t(rows),uint32_t(n*sizeof(T)),uint32_t((stride-n)*sizeof(T)),
            uint32_t((pitch-aligned)/block),0};
        DataCopyPadExtParams<T> pad{true,0,uint8_t(aligned-n),T(0)};
        DataCopyPad(raw,gm,cp,pad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr(sizeof(T)==4)Adds(dst,transfer_,0.f,rows*pitch);
        else Cast(dst,raw,RoundMode::CAST_NONE,rows*pitch);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
    // CAND3: FP32 planes can be fetched straight into their aligned tile (the
    // owner gate-off path has n==pitch==covered by the direct form). The caller
    // issues several of these back to back and waits once afterwards, so the
    // MTE2 queue runs back to back instead of stalling after every plane.
    __aicore__ inline void ReadBlockDirectF32(AscendC::LocalTensor<float> dst,uint64_t address,
                                              uint32_t stride,uint32_t rows,uint32_t n,uint32_t pitch) {
        using namespace AscendC;
        const uint32_t aligned=(n+7)/8*8;
        GlobalTensor<float> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(address));
        if(!kv256_)gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopyExtParams cp{uint16_t(rows),uint32_t(n*4),uint32_t((stride-n)*4),
            uint32_t((pitch-aligned)/8),0};
        DataCopyPadExtParams<float> pad{true,0,uint8_t(aligned-n),0.0f};
        DataCopyPad(dst,gm,cp,pad);
    }
    template<class T>
    __aicore__ inline void WriteBlock(F src,uint64_t address,uint32_t stride,
                                      uint32_t rows,uint32_t n,uint32_t pitch) {
        using namespace AscendC;
        constexpr uint32_t block=32/sizeof(T);
        const uint32_t aligned=(n+block-1)/block*block;
        auto raw=transfer_.ReinterpretCast<T>();
        if constexpr(sizeof(T)==4)Adds(transfer_,src,0.f,rows*pitch);
        else Cast(raw,src,RoundMode::CAST_RINT,rows*pitch);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        GlobalTensor<T> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address));
        if(!kv256_)gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopyExtParams cp{uint16_t(rows),uint32_t(n*sizeof(T)),uint32_t((pitch-aligned)/block),
            uint32_t((stride-n)*sizeof(T)),0};
        DataCopyPad(gm,raw,cp);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    // CAND6: cast and publish dq/dk together. Two staging tiles let both casts
    // run before one V->MTE3 edge and both DMA writes before one MTE3->V /
    // MTE3->MTE2 edge, cutting four pipeline edges per pane to three. Only
    // 2-byte InputT uses this form; dg keeps its own FP32 write.
    template<class InputT>
    __aicore__ inline void WriteBlockPair(F dqSrc,uint64_t dqAddress,uint32_t dqStride,
        F dkSrc,uint64_t dkAddress,uint32_t dkStride,
        uint32_t rows,uint32_t n,uint32_t pitch) {
        using namespace AscendC;
        constexpr uint32_t blockIn=32/sizeof(InputT);
        const uint32_t alignedIn=(n+blockIn-1)/blockIn*blockIn;
        auto stA=transfer_,stB=transfer_[1024];
        AscendC::LocalTensor<InputT> rawA=stA.ReinterpretCast<InputT>();
        AscendC::LocalTensor<InputT> rawB=stB.ReinterpretCast<InputT>();
        Cast(rawA,dqSrc,RoundMode::CAST_RINT,rows*pitch);
        Cast(rawB,dkSrc,RoundMode::CAST_RINT,rows*pitch);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        GlobalTensor<InputT> gq,gk;
        gq.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(dqAddress));
        gk.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(dkAddress));
        if(!kv256_) {
            gq.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            gk.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        DataCopyExtParams cq{uint16_t(rows),uint32_t(n*sizeof(InputT)),uint32_t((pitch-alignedIn)/blockIn),
            uint32_t((dqStride-n)*sizeof(InputT)),0};
        DataCopyExtParams ck{uint16_t(rows),uint32_t(n*sizeof(InputT)),uint32_t((pitch-alignedIn)/blockIn),
            uint32_t((dkStride-n)*sizeof(InputT)),0};
        DataCopyPad(gq,rawA,cq);DataCopyPad(gk,rawB,ck);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    // Norm-off stage: eight rows share each DMA/cast/gate operation. The
    // recurrence itself retains the original reverse-token FP32 add order.
    template<class InputT,class GateT,class BetaT,bool Owner=false>
    __aicore__ inline void RunBlocked(const Layout &l,uint64_t record,const TailInputs &in) {
        using namespace AscendC;
        const uint32_t start=Owner?0:lane_*(l.kp/2);
        const uint32_t n=Owner?l.k:(l.k>start?(l.k-start<l.kp/2?l.k-start:l.kp/2):0);
        const uint32_t pitch=Pad16(n);
        auto dq=s_,dk=s_[1024],gradient=s_[2048],raw=s_[3072],dg=s_[4096],da=s_[5120];
        auto temp=s_[6144],denom=s_[7168],aux=s_[8192];
        auto suffix=s_[10240],bias=s_[10496],totalA=s_[10752],totalBias=s_[11008];
        transfer_=s_[9216];small_=s_[11264];auto db=s_[11520],beta=s_[11648];
        Duplicate(suffix,0.f,1024);PipeBarrier<PIPE_V>();
        if(in.bias && in.gateMode)ReadBlock<float>(bias,in.bias+start*4,n,1,n,pitch);
        float a=1.f;
        if(in.aLog && in.gateMode) {
            Read<float>(small_,in.aLog,0,1);Exp(small_,small_,1);ScalarReady();a=small_.GetValue(0);
        }
        for(uint32_t end=in.rows;end>0;) {
            const uint32_t batch=Owner?4:8;
            const uint32_t count=end<batch?end:batch,first=end-count,elements=count*pitch;
            const uint64_t pos=(uint64_t(first)*l.kp+start)*4;
            ReadBlock<float>(dq,record+l.Offset(Key::Dq)+pos,l.kp,count,n,pitch);
            ReadBlock<float>(dk,record+l.Offset(Key::Dk)+pos,l.kp,count,n,pitch);
            ReadBlock<float>(gradient,record+l.Offset(Key::Dg)+pos,l.kp,count,n,pitch);
            WriteBlock<InputT>(dq,in.dq.address+(uint64_t(first)*in.dq.rowStride+start)*sizeof(InputT),in.dq.rowStride,count,n,pitch);
            WriteBlock<InputT>(dk,in.dk.address+(uint64_t(first)*in.dk.rowStride+start)*sizeof(InputT),in.dk.rowStride,count,n,pitch);
            for(uint32_t r=count;r>0;--r) {
                Add(suffix,suffix,gradient[(r-1)*pitch],pitch);PipeBarrier<PIPE_V>();
                Muls(gradient[(r-1)*pitch],suffix,in.useExp2?1.4426950408889634f:1.f,pitch);PipeBarrier<PIPE_V>();
            }
            if(in.gateMode) {
                ReadBlock<GateT>(raw,in.raw.address+(uint64_t(first)*in.raw.rowStride+start)*sizeof(GateT),in.raw.rowStride,count,n,pitch);
                for(uint32_t c=0;c<pitch;c+=64) {
                    const uint32_t width=pitch-c<64?pitch-c:64;
                    Add(raw[c],raw[c],bias[c],uint64_t(width),uint8_t(count),
                        {1,1,1,uint8_t(pitch/8),uint8_t(pitch/8),0});
                }
                PipeBarrier<PIPE_V>();
            }
            GateDerivative(dg,da,gradient,raw,temp,denom,aux,a,in.lowerBound,in.gateMode,elements);PipeBarrier<PIPE_V>();
            for(uint32_t r=count;r>0;--r) {
                Add(totalA,totalA,da[(r-1)*pitch],pitch);
                if(in.gateMode)Add(totalBias,totalBias,dg[(r-1)*pitch],pitch);
                PipeBarrier<PIPE_V>();
            }
            WriteBlock<GateT>(dg,in.dg.address+(uint64_t(first)*in.dg.rowStride+start)*sizeof(GateT),in.dg.rowStride,count,n,pitch);
            end=first;
        }
        ReadBlock<float>(db,in.betaPartial,64,2,64,64);
        ReadBlock<float>(beta,in.beta.address,in.rows,1,in.rows,Pad16(in.rows));
        Add(db,db,db[64],in.rows);PipeBarrier<PIPE_V>();
        if(in.betaMode) {
            Muls(temp,beta,in.betaMode==1?-1.f:-.5f,in.rows);PipeBarrier<PIPE_V>();
            Adds(temp,temp,1.f,in.rows);PipeBarrier<PIPE_V>();
            Mul(temp,temp,beta,in.rows);PipeBarrier<PIPE_V>();Mul(db,db,temp,in.rows);PipeBarrier<PIPE_V>();
        }
        const uint32_t half=(in.rows+1)/2,begin=Owner?0:lane_*half,valid=in.rows>begin?in.rows-begin:0;
        const uint32_t count=Owner?in.rows:(valid<half?valid:half);
        if(count) {
            // Copy db[begin..begin+count-1] to 32B-aligned small_ so WriteBlock never
            // issues a VEC instruction on an unaligned UB offset when rows is small/odd.
            SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
            for(uint32_t i=0;i<count;++i)small_.SetValue(i,db.GetValue(begin+i));
            SetFlag<HardEvent::S_V>(EVENT_ID0);WaitFlag<HardEvent::S_V>(EVENT_ID0);
            WriteBlock<BetaT>(small_,in.dbeta.address+begin*sizeof(BetaT),count,1,count,Pad16(count));
        }
        ReduceSum(small_,totalA,aux,n);ScalarReady();
        float sumA=small_.GetValue(0);
        if constexpr(!Owner) {Exchange(in.exchange,sumA,0.f);sumA=small_.GetValue(48)+small_.GetValue(56);}
        Write<float>(totalBias,in.parameterPartial,start,Owner?l.kp:l.kp/2);
        if(Owner || lane_==0) {Duplicate(small_,sumA,8);PipeBarrier<PIPE_V>();Write<float>(small_,in.parameterPartial,l.kp,1);}
    }
    template<class InputT,class GateT,class BetaT,bool Owner=false>
    __aicore__ inline void RunImpl(const Layout &l,uint64_t record,const TailInputs &in,
                                   bool dgFused=false,F projBuf=F{}) {
        if(!in.normalize) {
            if(Owner && dgFused && hasExtra_ && l.k==256 &&
               in.beta.rowStride==1 && in.dbeta.rowStride==1) {
                using namespace AscendC;
                transfer_=s_[16896];small_=s_[16*256];
                auto db=s_[17*256],beta=small_[384],betaFactor=small_[448];
                auto dqBatch=s_[18*256],dkBatch=s_[26*256],tmpK=extra_[2048];
                Read<float>(db,in.betaPartial,0,128);
                Read<float>(beta,in.beta.address,0,in.rows);
                Add(db,db,db[64],in.rows);PipeBarrier<PIPE_V>();
                BetaDerivative(db,db,beta,betaFactor,in.betaMode,in.rows);PipeBarrier<PIPE_V>();
                Write<BetaT>(db,in.dbeta.address,0,in.rows);
                for(uint32_t end=in.rows;end>0;) {
                    const uint32_t count=end<8?end:8,first=end-count,elements=count*256;
                    const uint64_t firstOffset=uint64_t(first)*l.kp;
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    ReadBlockDirectF32(dqBatch,record+l.Offset(Key::Dq)+firstOffset*4,l.kp,count,256,256);
                    ReadBlockDirectF32(dkBatch,record+l.Offset(Key::Dk)+firstOffset*4,l.kp,count,256,256);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    if constexpr(sizeof(InputT)!=4) {
                        Cast(tmpK.ReinterpretCast<InputT>(),dqBatch,RoundMode::CAST_RINT,elements);
                        Cast(transfer_.ReinterpretCast<InputT>(),dkBatch,RoundMode::CAST_RINT,elements);
                    }
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    GlobalTensor<InputT> gq,gk;
                    gq.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(
                        in.dq.address+uint64_t(first)*in.dq.rowStride*sizeof(InputT)));
                    gk.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(
                        in.dk.address+uint64_t(first)*in.dk.rowStride*sizeof(InputT)));
                    if constexpr(sizeof(InputT)==4) {
                        if(in.dq.rowStride==256) DataCopy(gq,dqBatch,elements);
                        else {
                            DataCopyExtParams cq{uint16_t(count),uint32_t(256*4),0,
                                uint32_t((in.dq.rowStride-256)*4),0};
                            DataCopyPad(gq,dqBatch,cq);
                        }
                        if(in.dk.rowStride==256) DataCopy(gk,dkBatch,elements);
                        else {
                            DataCopyExtParams ck{uint16_t(count),uint32_t(256*4),0,
                                uint32_t((in.dk.rowStride-256)*4),0};
                            DataCopyPad(gk,dkBatch,ck);
                        }
                    } else {
                        auto dqSrc=tmpK.ReinterpretCast<InputT>();
                        auto dkSrc=transfer_.ReinterpretCast<InputT>();
                        if(in.dq.rowStride==256) DataCopy(gq,dqSrc,elements);
                        else {
                            DataCopyExtParams cq{uint16_t(count),uint32_t(256*sizeof(InputT)),0,
                                uint32_t((in.dq.rowStride-256)*sizeof(InputT)),0};
                            DataCopyPad(gq,dqSrc,cq);
                        }
                        if(in.dk.rowStride==256) DataCopy(gk,dkSrc,elements);
                        else {
                            DataCopyExtParams ck{uint16_t(count),uint32_t(256*sizeof(InputT)),0,
                                uint32_t((in.dk.rowStride-256)*sizeof(InputT)),0};
                            DataCopyPad(gk,dkSrc,ck);
                        }
                    }
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    end=first;
                }
                return;
            }
            RunBlocked<InputT,GateT,BetaT,Owner>(l,record,in);return;
        }
        // Four-row FP32 norm panes reuse the existing F7 arena. Transfer must
        // stay separate from the batched panes for ReadBlock/WriteBlock.
        // 8-row panes need a 2048-float staging buffer (8*256 floats).
        transfer_=s_[16896];small_=s_[16*256];
        using namespace AscendC;
        const uint32_t start=Owner?0:lane_*(l.kp/2);
        const uint32_t n=Owner?l.k:(l.k>start?(l.k-start<l.kp/2?l.k-start:l.kp/2):0);
        const uint32_t pitch=Pad16(n);
        // 8-row panes: two 4-row panes' worth of DMA per loop iteration, so the
        // per-record DMA count and loop overhead roughly halve. Row math order
        // is unchanged (rows are still handled one by one from the tail).
        auto dqBatch=s_[18*256],dkBatch=s_[26*256],qBatch=s_[34*256],kBatch=s_[42*256];
        auto gradientBatch=s_[50*256],rawBatch=s_[58*256];
        auto suffix=s_[1280];
        auto x=s_[1536],bias=s_[1792],dg=s_[2048],da=s_[2304],totalA=s_[2560],totalBias=s_[2816];
        auto t=s_[3072],denom=s_[3328],aux=s_[3584],db=s_[17*256];
        // RFETCH: rstd is a per-row plane. Read the whole record's plane once
        // into the arena slack instead of issuing two 16-byte DMAs per pane.
        auto rstdQAll=s_[19072],rstdKAll=s_[19584];
        auto proj=s_[18944];
        // The public owner has contiguous beta/dbeta. Keep partials in
        // [4352, 4480), beta in [4480, 4544), factor in [4544, 4608).
        auto beta=small_[384],betaFactor=small_[448];
        auto betaBatch=small_[128],dbetaBatch=small_[192];
        Duplicate(suffix,0.0f,256);Duplicate(totalA,0.0f,256);Duplicate(totalBias,0.0f,256);
        Duplicate(bias,0.0f,256);PipeBarrier<PIPE_V>();
        Read<float>(db,in.betaPartial,0,128);
        const bool contiguousBeta=Owner && in.beta.rowStride==1 && in.dbeta.rowStride==1;
        if(contiguousBeta) {
            Read<float>(beta,in.beta.address,0,in.rows);
            Add(db,db,db[64],in.rows);PipeBarrier<PIPE_V>();
            BetaDerivative(db,db,beta,betaFactor,in.betaMode,in.rows);PipeBarrier<PIPE_V>();
            Write<BetaT>(db,in.dbeta.address,0,in.rows);
        }
        if(in.bias && in.gateMode)Read<float>(bias,in.bias,start,n);
        float a=1.f;
        if(in.aLog && in.gateMode) { Read<float>(small_,in.aLog,0,1);Exp(small_,small_,1);ScalarReady();a=small_.GetValue(0); }
        const bool fastVec=Owner && hasExtra_ && n==256 && pitch==256 &&
            contiguousBeta && in.rstdQ.rowStride==1 && in.rstdK.rowStride==1;
        if(fastVec) {
            auto tmpQ=extra_,tmpK=extra_[2048];
            auto redQ=extra_[4096],redK=extra_[4352];
            auto pqVec=extra_[4608],pkVec=extra_[4672],pqBrc=extra_[4736],pkBrc=extra_[4800];
            auto rstdQFlat=extra_[4864],rstdKFlat=extra_[4928];
            auto rstdQBrc=extra_[4992],rstdKBrc=extra_[5504];
            auto daBatch=extra_[6144],gtTmp=extra_[8192],gtDen=extra_[10240],gtAux=extra_[12288];
            {
                GlobalTensor<float> gqR,gkR;
                gqR.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in.rstdQ.address));
                gkR.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in.rstdK.address));
                DataCopyExtParams rp{1,in.rows*4,0,0,0};
                DataCopyPadExtParams<float> rpad{true,0,uint8_t(Pad8(in.rows)-in.rows),0.f};
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                DataCopyPad(rstdQFlat,gqR,rp,rpad);
                DataCopyPad(rstdKFlat,gkR,rp,rpad);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Brcb(rstdQBrc,rstdQFlat,uint8_t((in.rows+7)/8),{1,8});
                Brcb(rstdKBrc,rstdKFlat,uint8_t((in.rows+7)/8),{1,8});
                PipeBarrier<PIPE_V>();
            }
            if(dgFused) {
                auto pqBrcAll=extra_[6144],pkBrcAll=extra_[6656];
                Brcb(pqBrcAll,projBuf,uint8_t((in.rows+7)/8),{1,8});
                Brcb(pkBrcAll,projBuf[64],uint8_t((in.rows+7)/8),{1,8});
                PipeBarrier<PIPE_V>();
                for(uint32_t end=in.rows;end>0;) {
                    const uint32_t count=end<8?end:8,first=end-count,elements=count*256;
                    const uint64_t firstOffset=uint64_t(first)*l.kp;
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    ReadBlockDirectF32(dqBatch,record+l.Offset(Key::Dq)+firstOffset*4,l.kp,count,256,256);
                    ReadBlockDirectF32(dkBatch,record+l.Offset(Key::Dk)+firstOffset*4,l.kp,count,256,256);
                    ReadBlockDirectF32(qBatch,in.qhat.address+uint64_t(first)*in.qhat.rowStride*4,
                                       in.qhat.rowStride,count,256,256);
                    ReadBlockDirectF32(kBatch,in.khat.address+uint64_t(first)*in.khat.rowStride*4,
                                       in.khat.rowStride,count,256,256);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    for(uint32_t c=0;c<256;c+=64) {
                        Mul(tmpQ[c],qBatch[c],pqBrcAll[first*8],uint64_t(64),uint8_t(count),{1,1,0,32,32,1});
                        Mul(tmpK[c],kBatch[c],pkBrcAll[first*8],uint64_t(64),uint8_t(count),{1,1,0,32,32,1});
                    }
                    PipeBarrier<PIPE_V>();
                    Sub(dqBatch,dqBatch,tmpQ,elements);
                    Sub(dkBatch,dkBatch,tmpK,elements);
                    PipeBarrier<PIPE_V>();
                    for(uint32_t c=0;c<256;c+=64) {
                        Mul(dqBatch[c],dqBatch[c],rstdQBrc[first*8],uint64_t(64),uint8_t(count),{1,1,0,32,32,1});
                        Mul(dkBatch[c],dkBatch[c],rstdKBrc[first*8],uint64_t(64),uint8_t(count),{1,1,0,32,32,1});
                    }
                    PipeBarrier<PIPE_V>();
                    if constexpr(sizeof(InputT)!=4) {
                        Cast(tmpK.ReinterpretCast<InputT>(),dqBatch,RoundMode::CAST_RINT,elements);
                        Cast(transfer_.ReinterpretCast<InputT>(),dkBatch,RoundMode::CAST_RINT,elements);
                    }
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    GlobalTensor<InputT> gq,gk;
                    gq.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(
                        in.dq.address+uint64_t(first)*in.dq.rowStride*sizeof(InputT)));
                    gk.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(
                        in.dk.address+uint64_t(first)*in.dk.rowStride*sizeof(InputT)));
                    if constexpr(sizeof(InputT)==4) {
                        if(in.dq.rowStride==256) DataCopy(gq,dqBatch,elements);
                        else {
                            DataCopyExtParams cq{uint16_t(count),uint32_t(256*4),0,
                                uint32_t((in.dq.rowStride-256)*4),0};
                            DataCopyPad(gq,dqBatch,cq);
                        }
                        if(in.dk.rowStride==256) DataCopy(gk,dkBatch,elements);
                        else {
                            DataCopyExtParams ck{uint16_t(count),uint32_t(256*4),0,
                                uint32_t((in.dk.rowStride-256)*4),0};
                            DataCopyPad(gk,dkBatch,ck);
                        }
                    } else {
                        auto dqSrc=tmpK.ReinterpretCast<InputT>();
                        auto dkSrc=transfer_.ReinterpretCast<InputT>();
                        if(in.dq.rowStride==256) DataCopy(gq,dqSrc,elements);
                        else {
                            DataCopyExtParams cq{uint16_t(count),uint32_t(256*sizeof(InputT)),0,
                                uint32_t((in.dq.rowStride-256)*sizeof(InputT)),0};
                            DataCopyPad(gq,dqSrc,cq);
                        }
                        if(in.dk.rowStride==256) DataCopy(gk,dkSrc,elements);
                        else {
                            DataCopyExtParams ck{uint16_t(count),uint32_t(256*sizeof(InputT)),0,
                                uint32_t((in.dk.rowStride-256)*sizeof(InputT)),0};
                            DataCopyPad(gk,dkSrc,ck);
                        }
                    }
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    end=first;
                }
                return;
            }
            for(uint32_t end=in.rows;end>0;) {
                const uint32_t count=end<8?end:8,first=end-count,elements=count*256;
                const uint64_t firstOffset=uint64_t(first)*l.kp;
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                ReadBlockDirectF32(dqBatch,record+l.Offset(Key::Dq)+firstOffset*4,l.kp,count,256,256);
                ReadBlockDirectF32(dkBatch,record+l.Offset(Key::Dk)+firstOffset*4,l.kp,count,256,256);
                ReadBlockDirectF32(qBatch,in.qhat.address+uint64_t(first)*in.qhat.rowStride*4,
                                   in.qhat.rowStride,count,256,256);
                ReadBlockDirectF32(kBatch,in.khat.address+uint64_t(first)*in.khat.rowStride*4,
                                   in.khat.rowStride,count,256,256);
                ReadBlockDirectF32(gradientBatch,record+l.Offset(Key::Dg)+firstOffset*4,l.kp,count,256,256);
                if(in.gateMode) {
                    if constexpr(sizeof(GateT)==4) {
                        ReadBlockDirectF32(rawBatch,in.raw.address+uint64_t(first)*in.raw.rowStride*4,
                                           in.raw.rowStride,count,256,256);
                    } else {
                        GlobalTensor<GateT> gmR;
                        gmR.SetGlobalBuffer(reinterpret_cast<__gm__ GateT*>(
                            in.raw.address+uint64_t(first)*in.raw.rowStride*sizeof(GateT)));
                        auto rawIn=transfer_.ReinterpretCast<GateT>();
                        DataCopyExtParams rcp{uint16_t(count),uint32_t(256*sizeof(GateT)),
                            uint32_t((in.raw.rowStride-256)*sizeof(GateT)),0,0};
                        DataCopyPadExtParams<GateT> rpad{false,0,0,GateT(0)};
                        DataCopyPad(rawIn,gmR,rcp,rpad);
                    }
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                if constexpr(sizeof(GateT)!=4) {
                    if(in.gateMode) {
                        Cast(rawBatch,transfer_.ReinterpretCast<GateT>(),RoundMode::CAST_NONE,elements);
                    }
                }
                // Vectorized 8-row NormDerivative (zero scalar loop, zero V_S stalls)
                Mul(tmpQ,qBatch,dqBatch,elements);
                Mul(tmpK,kBatch,dkBatch,elements);
                PipeBarrier<PIPE_V>();
                BlockReduceSum(redQ,tmpQ,int32_t(count*4),64,1,1,8);
                BlockReduceSum(redK,tmpK,int32_t(count*4),64,1,1,8);
                PipeBarrier<PIPE_V>();
                WholeReduceSum(pqVec,redQ,32,int32_t(count),1,1,4);
                WholeReduceSum(pkVec,redK,32,int32_t(count),1,1,4);
                PipeBarrier<PIPE_V>();
                Brcb(pqBrc,pqVec,1,{1,8});
                Brcb(pkBrc,pkVec,1,{1,8});
                PipeBarrier<PIPE_V>();
                for(uint32_t c=0;c<256;c+=64) {
                    Mul(tmpQ[c],qBatch[c],pqBrc,uint64_t(64),uint8_t(count),{1,1,0,32,32,1});
                    Mul(tmpK[c],kBatch[c],pkBrc,uint64_t(64),uint8_t(count),{1,1,0,32,32,1});
                }
                PipeBarrier<PIPE_V>();
                Sub(dqBatch,dqBatch,tmpQ,elements);
                Sub(dkBatch,dkBatch,tmpK,elements);
                PipeBarrier<PIPE_V>();
                for(uint32_t c=0;c<256;c+=64) {
                    Mul(dqBatch[c],dqBatch[c],rstdQBrc[first*8],uint64_t(64),uint8_t(count),{1,1,0,32,32,1});
                    Mul(dkBatch[c],dkBatch[c],rstdKBrc[first*8],uint64_t(64),uint8_t(count),{1,1,0,32,32,1});
                }
                PipeBarrier<PIPE_V>();
                // In-place reverse suffix sum preserving exact FP32 add order
                Add(gradientBatch[(count-1)*256],suffix,gradientBatch[(count-1)*256],256);
                PipeBarrier<PIPE_V>();
                for(uint32_t r=count-1;r>0;--r) {
                    Add(gradientBatch[(r-1)*256],gradientBatch[r*256],gradientBatch[(r-1)*256],256);
                    PipeBarrier<PIPE_V>();
                }
                Adds(suffix,gradientBatch,0.f,256);
                if(in.useExp2) {
                    Muls(gradientBatch,gradientBatch,1.4426950408889634f,elements);
                }
                PipeBarrier<PIPE_V>();
                if(in.gateMode) {
                    for(uint32_t c=0;c<256;c+=64)
                        Add(rawBatch[c],rawBatch[c],bias[c],uint64_t(64),uint8_t(count),{1,1,1,32,32,0});
                    PipeBarrier<PIPE_V>();
                    GateDerivative(gradientBatch,daBatch,gradientBatch,rawBatch,
                                   gtTmp,gtDen,gtAux,a,in.lowerBound,in.gateMode,elements);
                    PipeBarrier<PIPE_V>();
                    for(uint32_t r=count;r>0;--r) {
                        Add(totalA,totalA,daBatch[(r-1)*256],256);
                        Add(totalBias,totalBias,gradientBatch[(r-1)*256],256);
                        PipeBarrier<PIPE_V>();
                    }
                }
                // Cast all 3 outputs (dg, dq, dk) into disjoint staging buffers before one V_MTE3
                if constexpr(sizeof(GateT)!=4)
                    Cast(tmpQ.ReinterpretCast<GateT>(),gradientBatch,RoundMode::CAST_RINT,elements);
                if constexpr(sizeof(InputT)!=4) {
                    Cast(tmpK.ReinterpretCast<InputT>(),dqBatch,RoundMode::CAST_RINT,elements);
                    Cast(transfer_.ReinterpretCast<InputT>(),dkBatch,RoundMode::CAST_RINT,elements);
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                GlobalTensor<GateT> gg;
                gg.SetGlobalBuffer(reinterpret_cast<__gm__ GateT*>(
                    in.dg.address+uint64_t(first)*in.dg.rowStride*sizeof(GateT)));
                GlobalTensor<InputT> gq,gk;
                gq.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(
                    in.dq.address+uint64_t(first)*in.dq.rowStride*sizeof(InputT)));
                gk.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(
                    in.dk.address+uint64_t(first)*in.dk.rowStride*sizeof(InputT)));
                if constexpr(sizeof(GateT)==4) {
                    if(in.dg.rowStride==256) DataCopy(gg,gradientBatch,elements);
                    else {
                        DataCopyExtParams cg{uint16_t(count),uint32_t(256*sizeof(GateT)),0,
                            uint32_t((in.dg.rowStride-256)*sizeof(GateT)),0};
                        DataCopyPad(gg,gradientBatch,cg);
                    }
                } else {
                    auto dgSrc=tmpQ.ReinterpretCast<GateT>();
                    if(in.dg.rowStride==256) DataCopy(gg,dgSrc,elements);
                    else {
                        DataCopyExtParams cg{uint16_t(count),uint32_t(256*sizeof(GateT)),0,
                            uint32_t((in.dg.rowStride-256)*sizeof(GateT)),0};
                        DataCopyPad(gg,dgSrc,cg);
                    }
                }
                if constexpr(sizeof(InputT)==4) {
                    if(in.dq.rowStride==256) DataCopy(gq,dqBatch,elements);
                    else {
                        DataCopyExtParams cq{uint16_t(count),uint32_t(256*sizeof(InputT)),0,
                            uint32_t((in.dq.rowStride-256)*sizeof(InputT)),0};
                        DataCopyPad(gq,dqBatch,cq);
                    }
                    if(in.dk.rowStride==256) DataCopy(gk,dkBatch,elements);
                    else {
                        DataCopyExtParams ck{uint16_t(count),uint32_t(256*sizeof(InputT)),0,
                            uint32_t((in.dk.rowStride-256)*sizeof(InputT)),0};
                        DataCopyPad(gk,dkBatch,ck);
                    }
                } else {
                    auto dqSrc=tmpK.ReinterpretCast<InputT>();
                    auto dkSrc=transfer_.ReinterpretCast<InputT>();
                    if(in.dq.rowStride==256) DataCopy(gq,dqSrc,elements);
                    else {
                        DataCopyExtParams cq{uint16_t(count),uint32_t(256*sizeof(InputT)),0,
                            uint32_t((in.dq.rowStride-256)*sizeof(InputT)),0};
                        DataCopyPad(gq,dqSrc,cq);
                    }
                    if(in.dk.rowStride==256) DataCopy(gk,dkSrc,elements);
                    else {
                        DataCopyExtParams ck{uint16_t(count),uint32_t(256*sizeof(InputT)),0,
                            uint32_t((in.dk.rowStride-256)*sizeof(InputT)),0};
                        DataCopyPad(gk,dkSrc,ck);
                    }
                }
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                end=first;
            }
            if(in.gateMode) {
                ReduceSum(small_,totalA,aux,n);ScalarReady();
                float sumA=small_.GetValue(0);
                Write<float>(totalBias,in.parameterPartial,0,l.kp);
                Duplicate(small_,sumA,8);PipeBarrier<PIPE_V>();Write<float>(small_,in.parameterPartial,l.kp,1);
            }
            return;
        }
        ReadBlock<float>(rstdQAll,in.rstdQ.address,in.rstdQ.rowStride,in.rows,1,8);
        ReadBlock<float>(rstdKAll,in.rstdK.address,in.rstdK.rowStride,in.rows,1,8);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        for(uint32_t end=in.rows;end>0;) {
            const uint32_t count=end<8?end:8,first=end-count;
            const uint64_t firstOffset=uint64_t(first)*l.kp+start;
            const bool directPlanes=(n%8==0 && pitch==n);
            if(!in.gateMode && directPlanes) {
                // One V->MTE2 edge per pane, then all five planes are queued
                // and awaited once (CAND3).
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                ReadBlockDirectF32(dqBatch,record+l.Offset(Key::Dq)+firstOffset*4,l.kp,count,n,pitch);
                ReadBlockDirectF32(dkBatch,record+l.Offset(Key::Dk)+firstOffset*4,l.kp,count,n,pitch);
                ReadBlockDirectF32(qBatch,in.qhat.address+(uint64_t(first)*in.qhat.rowStride+start)*4,
                                   in.qhat.rowStride,count,n,pitch);
                ReadBlockDirectF32(kBatch,in.khat.address+(uint64_t(first)*in.khat.rowStride+start)*4,
                                   in.khat.rowStride,count,n,pitch);
                ReadBlockDirectF32(gradientBatch,record+l.Offset(Key::Dg)+firstOffset*4,l.kp,count,n,pitch);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            } else {
            ReadBlock<float>(dqBatch,record+l.Offset(Key::Dq)+firstOffset*4,l.kp,count,n,pitch);
            ReadBlock<float>(dkBatch,record+l.Offset(Key::Dk)+firstOffset*4,l.kp,count,n,pitch);
            ReadBlock<float>(qBatch,in.qhat.address+(uint64_t(first)*in.qhat.rowStride+start)*4,
                             in.qhat.rowStride,count,n,pitch);
            ReadBlock<float>(kBatch,in.khat.address+(uint64_t(first)*in.khat.rowStride+start)*4,
                             in.khat.rowStride,count,n,pitch);
            ReadBlock<float>(gradientBatch,record+l.Offset(Key::Dg)+firstOffset*4,l.kp,count,n,pitch);
            }
            if(in.gateMode)
                ReadBlock<GateT>(rawBatch,in.raw.address+
                    (uint64_t(first)*in.raw.rowStride+start)*sizeof(GateT),
                    in.raw.rowStride,count,n,pitch);
            if(!contiguousBeta)
                ReadBlock<float>(betaBatch,in.beta.address+uint64_t(first)*in.beta.rowStride*4,
                                 in.beta.rowStride,count,1,8);
            // Complete both row projections before crossing Vector→Scalar.
            // Exchange uses small_[32..63], so keep all projections at 192..255.
            for(uint32_t r=count;r>0;--r) {
                auto dq=dqBatch[(r-1)*pitch],dk=dkBatch[(r-1)*pitch];
                auto q=qBatch[(r-1)*pitch],k=kBatch[(r-1)*pitch];
                Mul(t,q,dq,n);Mul(denom,k,dk,n);PipeBarrier<PIPE_V>();
                ReduceSum(proj[(r-1)*16],t,aux,n);
                ReduceSum(proj[8+(r-1)*16],denom,aux,n);
                PipeBarrier<PIPE_V>();
            }
            ScalarReady();
            for(uint32_t r=count;r>0;--r) {
                const uint32_t row=first+r-1;
                auto dq=dqBatch[(r-1)*pitch],dk=dkBatch[(r-1)*pitch];
                auto q=qBatch[(r-1)*pitch],k=kBatch[(r-1)*pitch];
                float pq=proj.GetValue((r-1)*16),pk=proj.GetValue(8+(r-1)*16);
                if constexpr(!Owner) {
                    Exchange(in.exchange,pq,pk);
                    pq=small_.GetValue(48)+small_.GetValue(56);
                    pk=small_.GetValue(49)+small_.GetValue(57);
                }
                const float rq=rstdQAll.GetValue(row*8),rk=rstdKAll.GetValue(row*8);
                NormDerivative(dq,dq,q,t,pq,rq,true,n);PipeBarrier<PIPE_V>();NormDerivative(dk,dk,k,t,pk,rk,true,n);
                PipeBarrier<PIPE_V>();
                auto gradient=gradientBatch[(r-1)*pitch],x=rawBatch[(r-1)*pitch];
                Add(suffix,suffix,gradient,n);PipeBarrier<PIPE_V>();
                Muls(gradient,suffix,in.useExp2?1.4426950408889634f:1.f,n);PipeBarrier<PIPE_V>();
                if(in.gateMode) {
                    Add(x,x,bias,n);PipeBarrier<PIPE_V>();
                }
                GateDerivative(gradient,da,gradient,x,t,denom,aux,a,in.lowerBound,in.gateMode,n);PipeBarrier<PIPE_V>();
                Add(totalA,totalA,da,n);
                if(in.gateMode)Add(totalBias,totalBias,gradient,n);
                PipeBarrier<PIPE_V>();
                if(!contiguousBeta) {
                    const float be=betaBatch.GetValue((r-1)*8);
                    float grad=db.GetValue(row)+db.GetValue(64+row);
                    if(in.betaMode==1)grad*=be*(1.f-be);
                    else if(in.betaMode==2)grad*=be*(1.f-.5f*be);
                    Duplicate(dbetaBatch[(r-1)*8],grad,8);PipeBarrier<PIPE_V>();
                }
            }
            // CAND6: dq/dk publish in one batched pair when InputT is 2-byte
            // (the measured path); dg keeps its own FP32 write first.
            WriteBlock<GateT>(gradientBatch,in.dg.address+
                (uint64_t(first)*in.dg.rowStride+start)*sizeof(GateT),
                in.dg.rowStride,count,n,pitch);
            if constexpr(sizeof(InputT)==2) {
                if(!in.gateMode) {
                    WriteBlockPair<InputT>(dqBatch,in.dq.address+
                        (uint64_t(first)*in.dq.rowStride+start)*sizeof(InputT),in.dq.rowStride,
                        dkBatch,in.dk.address+
                        (uint64_t(first)*in.dk.rowStride+start)*sizeof(InputT),in.dk.rowStride,
                        count,n,pitch);
                } else {
                    WriteBlock<InputT>(dqBatch,in.dq.address+
                        (uint64_t(first)*in.dq.rowStride+start)*sizeof(InputT),
                        in.dq.rowStride,count,n,pitch);
                    WriteBlock<InputT>(dkBatch,in.dk.address+
                        (uint64_t(first)*in.dk.rowStride+start)*sizeof(InputT),
                        in.dk.rowStride,count,n,pitch);
                }
            } else {
                WriteBlock<InputT>(dqBatch,in.dq.address+
                    (uint64_t(first)*in.dq.rowStride+start)*sizeof(InputT),
                    in.dq.rowStride,count,n,pitch);
                WriteBlock<InputT>(dkBatch,in.dk.address+
                    (uint64_t(first)*in.dk.rowStride+start)*sizeof(InputT),
                    in.dk.rowStride,count,n,pitch);
            }
            if(!contiguousBeta) {
                const uint32_t split=(in.rows+1)/2;
                const uint32_t betaBegin=Owner?first:(lane_==0?first:(first>split?first:split));
                const uint32_t betaEnd=Owner?end:(lane_==0?(end<split?end:split):end);
                if(betaEnd>betaBegin)
                    WriteBlock<BetaT>(dbetaBatch[(betaBegin-first)*8],
                        in.dbeta.address+uint64_t(betaBegin)*in.dbeta.rowStride*sizeof(BetaT),
                        in.dbeta.rowStride,betaEnd-betaBegin,1,8);
            }
            end=first;
        }
        ReduceSum(small_,totalA,aux,n);ScalarReady();
        float sumA=small_.GetValue(0);
        if constexpr(!Owner) {Exchange(in.exchange,sumA,0.0f);sumA=small_.GetValue(48)+small_.GetValue(56);}
        Write<float>(totalBias,in.parameterPartial,start,Owner?l.kp:l.kp/2);
        if(Owner || lane_==0) { Duplicate(small_,sumA,8);PipeBarrier<PIPE_V>();Write<float>(small_,in.parameterPartial,l.kp,1); }
    }
    template<class InputT,class GateT,class BetaT>
    __aicore__ inline void Run(const Layout &l,uint64_t record,const TailInputs &in) {
        RunImpl<InputT,GateT,BetaT,false>(l,record,in);
    }
    template<class InputT,class GateT,class BetaT>
    __aicore__ inline void RunOwner(const Layout &l,uint64_t record,const TailInputs &in,
                                    bool dgFused=false,F projBuf=F{}) {
        RunImpl<InputT,GateT,BetaT,true>(l,record,in,dgFused,projBuf);
    }
};
} // namespace KDA::Arch22::Pipeline64
