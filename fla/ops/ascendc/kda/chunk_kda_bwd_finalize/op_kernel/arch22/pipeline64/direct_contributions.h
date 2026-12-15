// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "matrix_stages.h"
#include "tail_math.h"
#include "score_products.h"
namespace KDA::Arch22::Pipeline64 {
struct ContributionInputs {
    Matrix q,k,g,dqRaw,value,h,dnext,dv;
    uint64_t beta,betaPartial;
    uint32_t rows;
    float scale,exponentDerivative;
};
// F5 direct branches. FP32 scratch is shared with the later direct-score/tail
// phases: only one of those Vector phases may own this arena at a time.
class DirectContributions {
    using F=AscendC::LocalTensor<float>;
    F scratch_;
    uint32_t lane_;
    bool kv256_=false;
    __aicore__ inline void Read(F dst,Matrix m,uint32_t row,uint32_t col,uint32_t rows,uint32_t cols,uint32_t pitch) {
        using namespace AscendC;
        GlobalTensor<float> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(m.address));
        if(!kv256_)gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopyExtParams cp{uint16_t(rows),cols*4,(m.rowStride-cols)*4,(pitch-Pad8(cols))/8,0};
        DataCopyPadExtParams<float> pad{true,0,uint8_t(Pad8(cols)-cols),0.0f};
        DataCopyPad(dst,gm[uint64_t(row)*m.rowStride+col],cp,pad);
    }
    __aicore__ inline void Write(F src,Matrix m,uint32_t col,uint32_t rows,uint32_t cols,uint32_t pitch) {
        using namespace AscendC;
        GlobalTensor<float> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(m.address));
        if(!kv256_)gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopyExtParams cp{uint16_t(rows),cols*4,(pitch-Pad8(cols))/8,(m.rowStride-cols)*4,0};
        DataCopyPad(gm[col],src,cp);
    }
    __aicore__ inline void Ready() {
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    }
    __aicore__ inline void Free() {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    __aicore__ inline void RowBeta(F product,F db,F reduce,F sum,uint32_t rows,uint32_t n) {
        using namespace AscendC;
        WholeReduceSum(sum,product,n,rows,1,1,4);PipeBarrier<PIPE_V>();
        Add(db,db,sum,rows);PipeBarrier<PIPE_V>();
    }
public:
    static constexpr uint32_t FLOATS=21568;
    __aicore__ inline void Init(F scratch,bool kv256=false) { scratch_=scratch;lane_=AscendC::GetSubBlockIdx();kv256_=kv256; }
    __aicore__ inline void SetVirtualHalf(uint32_t half) {lane_=half;}
    __aicore__ inline F PanelGradient() {return scratch_[12288];}
    __aicore__ inline void InitPanelBeta(const ContributionInputs &in) {
        using namespace AscendC;
        auto beta=scratch_[20864],db=scratch_[20928],broadcast=scratch_[21056];
        Duplicate(db,0.f,128);
        SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
        Read(beta,{in.beta,64,1},0,0,1,in.rows,64);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        Ready();Brcb(broadcast,beta,uint8_t((in.rows+7)/8),{1,8});PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void RunKeyPanel(const Layout &l,uint64_t record,
                                       const ContributionInputs &in,uint32_t col,uint32_t half) {
        using namespace AscendC;
        lane_=half;
        auto q=scratch_,k=q[2048],g=q[4096],qr=q[6144],rk=q[8192],kg=q[10240];
        auto dq=q[12288],dk=q[14336],dg=q[16384],ex=q[18432];
        auto last=q[20480],gl=last[64],state=last[128],z=last[192],reduce=last[256],sum=last[320];
        auto db=q[20928+half*64],betaBroadcast=q[21056];
        const uint32_t feature=col+half*32,n=l.k>feature?(l.k-feature<32?l.k-feature:32):0;
        if(!n)return;
        if(n<32)Duplicate(q,0.0f,20480);
        Duplicate(last,0.0f,256);Free();
        Read(q,in.q,0,feature,in.rows,n,32);Read(k,in.k,0,feature,in.rows,n,32);
        Read(g,in.g,0,feature,in.rows,n,32);Read(qr,in.dqRaw,0,feature,in.rows,n,32);
        Read(rk,{record+l.Offset(Key::Drk),l.kp,1},0,feature,in.rows,n,32);
        Read(kg,{record+l.Offset(Key::Dkg),l.kp,1},0,feature,in.rows,n,32);Ready();
        Adds(gl,g[(in.rows-1)*32],0.0f,32);
        Muls(ex,g,in.exponentDerivative,in.rows*32);PipeBarrier<PIPE_V>();Exp(ex,ex,in.rows*32);PipeBarrier<PIPE_V>();
        Mul(dq,qr,ex,in.rows*32);Mul(dk,rk,ex,in.rows*32);PipeBarrier<PIPE_V>();
        Muls(dq,dq,in.scale,in.rows*32);
        Mul(qr,dk,k,in.rows*32);PipeBarrier<PIPE_V>();RowBeta(qr,db,reduce,sum,in.rows,n);
        Mul(dk,dk,betaBroadcast,uint64_t(32),uint8_t(in.rows),{1,1,0,4,4,1});
        PipeBarrier<PIPE_V>();Mul(dg,dq,q,in.rows*32);Mul(qr,dk,k,in.rows*32);PipeBarrier<PIPE_V>();
        Add(dg,dg,qr,in.rows*32);PipeBarrier<PIPE_V>();Muls(dg,dg,in.exponentDerivative,in.rows*32);
        Sub(g,gl,g,uint64_t(32),uint8_t(in.rows),{1,1,1,4,0,4});
        PipeBarrier<PIPE_V>();Muls(g,g,in.exponentDerivative,in.rows*32);PipeBarrier<PIPE_V>();
        Exp(g,g,in.rows*32);PipeBarrier<PIPE_V>();Mul(kg,kg,g,in.rows*32);PipeBarrier<PIPE_V>();
        Add(dk,dk,kg,in.rows*32);Mul(kg,kg,k,in.rows*32);PipeBarrier<PIPE_V>();
        Muls(kg,kg,in.exponentDerivative,in.rows*32);PipeBarrier<PIPE_V>();Sub(dg,dg,kg,in.rows*32);
        PipeBarrier<PIPE_V>();
        for(uint32_t active=in.rows;active>1;) {
            const uint32_t halfRows=active/2;
            Add(kg,kg,kg[halfRows*32],halfRows*32);PipeBarrier<PIPE_V>();
            if(active%2) {Adds(kg[halfRows*32],kg[(active-1)*32],0.f,32);PipeBarrier<PIPE_V>();}
            active=halfRows+active%2;
        }
        Adds(last,kg,0.f,32);PipeBarrier<PIPE_V>();
        if(in.h.rowStride!=1 && l.v==256 && n==32) {
            // Contiguous 16x256 reads into dead [0..12287] scratch (4 DMAs instead of 8 strided DMAs)
            auto hb=scratch_, dhb=scratch_[4096], red=scratch_[8192];
            GlobalTensor<float> hGm, dhGm;
            hGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in.h.address));
            dhGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in.dnext.address));
            for(uint32_t r0=0;r0<32;r0+=16) {
                Free();
                DataCopy(hb,hGm[uint64_t(feature+r0)*256ULL],4096);
                DataCopy(dhb,dhGm[uint64_t(feature+r0)*256ULL],4096);
                Ready();
                Mul(hb,hb,dhb,4096);PipeBarrier<PIPE_V>();
                BlockReduceSum(red,hb,64,64,1,1,8);PipeBarrier<PIPE_V>();
                WholeReduceSum(state[r0],red,32,16,1,1,4);PipeBarrier<PIPE_V>();
            }
        } else {
            for(uint32_t v=0;v<l.v;v+=64) {
                uint32_t nv=l.v-v<64?l.v-v:64;
                if(n<32 || nv<64)Duplicate(q,0.0f,4096);
                Free();
                if(in.h.rowStride==1) {
                    Read(q,in.h.T(),v,feature,nv,n,32);Read(k,in.dnext.T(),v,feature,nv,n,32);
                } else {
                    Read(q,in.h,feature,v,n,nv,64);Read(k,in.dnext,feature,v,n,nv,64);
                }
                Ready();Mul(q,q,k,2048);PipeBarrier<PIPE_V>();
                if(in.h.rowStride==1) {
                    for(uint32_t j=0;j<nv;++j){Add(state,state,q[j*32],32);PipeBarrier<PIPE_V>();}
                } else {
                    WholeReduceSum(z,q,64,n,1,1,8);PipeBarrier<PIPE_V>();Add(state,state,z,n);PipeBarrier<PIPE_V>();
                }
            }
        }
        Muls(gl,gl,in.exponentDerivative,32);PipeBarrier<PIPE_V>();Exp(gl,gl,32);PipeBarrier<PIPE_V>();
        Mul(state,state,gl,32);PipeBarrier<PIPE_V>();Muls(state,state,in.exponentDerivative,32);PipeBarrier<PIPE_V>();
        Add(last,last,state,32);PipeBarrier<PIPE_V>();Add(dg[(in.rows-1)*32],dg[(in.rows-1)*32],last,32);
        PipeBarrier<PIPE_V>();
        // No GM Dq/Dk/Dg write here. The caller hands this one half-panel to
        // ScoreMerge in the same arena, then publishes the final three panes.
    }
    // Fused KV256 panel path: combines RunKeyPanel + ScoreMerge + projQ/projK
    // accumulation + dg reverse-cumsum & direct dgOut write in a single pass.
    // Consumes AIC-computed CUBE_RH diagonal blocks from Key::Band[0..32KiB),
    // keeps q/k/g resident in UB across both direct & score contributions, and
    // skips GM writes/reads of expPlus/expMinus/qPlus/kPlus/kMinus/Key::Dg.
    template<class GateT>
    __aicore__ inline void RunKeyPanelMerged(const Layout &l,uint64_t record,
        const ContributionInputs &in,Matrix scoreQuery,Matrix scoreDa,Matrix scoreKey,
        Matrix dgOut,uint32_t col,uint32_t half,F extra,F projQ,F projK,
        bool useExp2,bool negateDrk) {
        using namespace AscendC;
        lane_=half;
        auto q=scratch_,k=q[2048],g=q[4096],qr=q[6144],rk=q[8192],kg=q[10240];
        auto dq=q[12288],dk=q[14336],dg=q[16384],ex=q[18432];
        auto last=q[20480],gl=last[64],state=last[128],z=last[192],reduce=last[256],sum=last[320];
        auto db=q[20928+half*64],betaBroadcast=q[21056];
        auto em=extra,tmp1=extra[2048],tmp2=extra[4096],rhBuf=extra[6144];
        const uint32_t feature=col+half*32,start=half*32;
        Duplicate(last,0.0f,256);Free();
        Read(q,in.q,0,feature,64,32,32);Read(k,in.k,0,feature,64,32,32);
        Read(g,in.g,0,feature,64,32,32);Read(qr,in.dqRaw,0,feature,64,32,32);
        Read(rk,{record+l.Offset(Key::Drk),l.kp,1},0,feature,64,32,32);
        Read(kg,{record+l.Offset(Key::Dkg),l.kp,1},0,feature,64,32,32);
        GlobalTensor<float> rhGm;
        rhGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
            record+l.Offset(Key::Band)+uint64_t(feature/32)*4096ULL));
        DataCopy(rhBuf,rhGm,1024);
        Ready();
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        for(uint32_t i=0;i<32;++i)state.SetValue(i,rhBuf.GetValue(i*33));
        SetFlag<HardEvent::S_V>(EVENT_ID0);WaitFlag<HardEvent::S_V>(EVENT_ID0);
        if(negateDrk) {Muls(rk,rk,-1.f,2048);PipeBarrier<PIPE_V>();}
        Adds(gl,g[63*32],0.0f,32);
        Muls(ex,g,in.exponentDerivative,2048);PipeBarrier<PIPE_V>();Exp(ex,ex,2048);PipeBarrier<PIPE_V>();
        Mul(dq,qr,ex,2048);Mul(dk,rk,ex,2048);PipeBarrier<PIPE_V>();
        Muls(dq,dq,in.scale,2048);
        Mul(qr,dk,k,2048);PipeBarrier<PIPE_V>();RowBeta(qr,db,reduce,sum,64,32);
        Mul(dk,dk,betaBroadcast,uint64_t(32),uint8_t(64),{1,1,0,4,4,1});
        PipeBarrier<PIPE_V>();Mul(dg,dq,q,2048);Mul(qr,dk,k,2048);PipeBarrier<PIPE_V>();
        Add(dg,dg,qr,2048);PipeBarrier<PIPE_V>();Muls(dg,dg,in.exponentDerivative,2048);
        // Keep g[4096..6143] live for ScoreMerge; write gl-g into dead qr[6144..8191].
        Sub(qr,gl,g,uint64_t(32),uint8_t(64),{1,1,1,4,0,4});
        PipeBarrier<PIPE_V>();Muls(qr,qr,in.exponentDerivative,2048);PipeBarrier<PIPE_V>();
        Exp(qr,qr,2048);PipeBarrier<PIPE_V>();Mul(kg,kg,qr,2048);PipeBarrier<PIPE_V>();
        Add(dk,dk,kg,2048);Mul(kg,kg,k,2048);PipeBarrier<PIPE_V>();
        Muls(kg,kg,in.exponentDerivative,2048);PipeBarrier<PIPE_V>();Sub(dg,dg,kg,2048);
        PipeBarrier<PIPE_V>();
        for(uint32_t active=64;active>1;active/=2) {
            const uint32_t halfRows=active/2;
            Add(kg,kg,kg[halfRows*32],halfRows*32);PipeBarrier<PIPE_V>();
        }
        Adds(last,kg,0.f,32);
        Muls(gl,gl,in.exponentDerivative,32);PipeBarrier<PIPE_V>();Exp(gl,gl,32);PipeBarrier<PIPE_V>();
        Mul(state,state,gl,32);PipeBarrier<PIPE_V>();Muls(state,state,in.exponentDerivative,32);PipeBarrier<PIPE_V>();
        Add(last,last,state,32);PipeBarrier<PIPE_V>();Add(dg[63*32],dg[63*32],last,32);
        PipeBarrier<PIPE_V>();
        // Read ONLY the 3 score product results (24 KiB) into dead qr/rk/kg slots.
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        Read(qr,scoreQuery,0,start,64,32,32);
        Read(rk,scoreDa,0,start,64,32,32);
        Read(kg,scoreKey,0,start,64,32,32);
        Ready();
        // Recompute ep/em from UB-resident g (zero GM reads of qPlus/kPlus/kMinus/ep/em).
        Sub(ex,g,g[32*32],uint64_t(32),uint8_t(64),{1,1,1,4,4,0});PipeBarrier<PIPE_V>();
        Muls(ex,ex,in.exponentDerivative,2048);PipeBarrier<PIPE_V>();
        Muls(em,ex,-1.f,2048);PipeBarrier<PIPE_V>();
        Exp(ex,ex,2048);Exp(em,em,2048);PipeBarrier<PIPE_V>();
        // Merge score gradients into dq, dk, dg in-place.
        Mul(tmp1,qr,ex,2048);Mul(tmp2,rk,ex,2048);PipeBarrier<PIPE_V>();
        Add(dq,dq,tmp1,2048);Add(dk,dk,tmp2,2048);
        Mul(tmp1,tmp1,q,2048);Mul(qr,kg,em,2048);PipeBarrier<PIPE_V>();
        Add(dk,dk,qr,2048);Sub(tmp2,tmp2,qr,2048);PipeBarrier<PIPE_V>();
        Mul(tmp2,tmp2,k,2048);PipeBarrier<PIPE_V>();
        Add(tmp1,tmp1,tmp2,2048);PipeBarrier<PIPE_V>();
        Muls(tmp1,tmp1,in.exponentDerivative,2048);PipeBarrier<PIPE_V>();
        Add(dg,dg,tmp1,2048);PipeBarrier<PIPE_V>();
        // Accumulate L2-norm projections projQ[64] and projK[64] while q/k/dq/dk are hot in UB.
        Mul(tmp1,q,dq,2048);Mul(tmp2,k,dk,2048);PipeBarrier<PIPE_V>();
        WholeReduceSum(sum,tmp1,32,64,1,1,4);PipeBarrier<PIPE_V>();
        Add(projQ,projQ,sum,64);
        WholeReduceSum(sum,tmp2,32,64,1,1,4);PipeBarrier<PIPE_V>();
        Add(projK,projK,sum,64);PipeBarrier<PIPE_V>();
        // 6-step Hillis-Steele reverse suffix sum on dg[64,32] (6 PIPE_V barriers vs 63).
        Add(tmp1,dg,dg[1*32],63*32);Adds(tmp1[63*32],dg[63*32],0.f,32);PipeBarrier<PIPE_V>();
        Add(dg,tmp1,tmp1[2*32],62*32);Adds(dg[62*32],tmp1[62*32],0.f,2*32);PipeBarrier<PIPE_V>();
        Add(tmp1,dg,dg[4*32],60*32);Adds(tmp1[60*32],dg[60*32],0.f,4*32);PipeBarrier<PIPE_V>();
        Add(dg,tmp1,tmp1[8*32],56*32);Adds(dg[56*32],tmp1[56*32],0.f,8*32);PipeBarrier<PIPE_V>();
        Add(tmp1,dg,dg[16*32],48*32);Adds(tmp1[48*32],dg[48*32],0.f,16*32);PipeBarrier<PIPE_V>();
        Add(dg,tmp1,tmp1[32*32],32*32);Adds(dg[32*32],tmp1[32*32],0.f,32*32);PipeBarrier<PIPE_V>();
        if(useExp2) {Muls(dg,dg,1.4426950408889634f,2048);PipeBarrier<PIPE_V>();}
        // Stage narrow GateT cast into extra[6144..8191] (disjoint from BetaStash [0..4223])
        // so MTE3 writes of dq/dk/dg overlap with BetaStash MTE2+V!
        auto dgStage=extra[6144];
        if constexpr(sizeof(GateT)!=4) {
            Cast(dgStage.ReinterpretCast<GateT>(),dg,RoundMode::CAST_RINT,2048);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        Write(dq,{record+l.Offset(Key::Dq),l.kp,1},feature,64,32,32);
        Write(dk,{record+l.Offset(Key::Dk),l.kp,1},feature,64,32,32);
        GlobalTensor<GateT> dgGm;
        dgGm.SetGlobalBuffer(reinterpret_cast<__gm__ GateT*>(dgOut.address));
        DataCopyExtParams dgCp{64,uint32_t(32*sizeof(GateT)),0,
            uint32_t((dgOut.rowStride-32)*sizeof(GateT)),0};
        if constexpr(sizeof(GateT)==4) DataCopyPad(dgGm[feature],dg,dgCp);
        else DataCopyPad(dgGm[feature],dgStage.ReinterpretCast<GateT>(),dgCp);
    }
    // Extract the 256 diagonal floats of CUBE_RH (8 x 32x32 blocks in Key::Band[0..32KiB))
    // into UB rhDiag[256], freeing all 64 KiB of Key::Band for Banded16 double-buffering.
    __aicore__ inline void ExtractRhDiag(const Layout &l,uint64_t record,F rhDiag) {
        using namespace AscendC;
        auto buf=scratch_;
        GlobalTensor<float> rhGm;
        rhGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(record+l.Offset(Key::Band)));
        for(uint32_t b=0;b<8;++b) {
            Free();
            DataCopy(buf,rhGm[uint64_t(b)*1024ULL],1024);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            for(uint32_t i=0;i<32;++i)rhDiag.SetValue(b*32U+i,buf.GetValue(i*33U));
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);WaitFlag<HardEvent::S_V>(EVENT_ID0);
    }
    // Batched B=32 fused key panel for KV256 gate-on:
    // reads CUBE_RH on the fly (zero ExtractRhDiag), loads all 3 bands' query/da/key
    // with 3 contiguous 96x32 reads (1 MTE2 drain), 1 batched Exp (6144 floats),
    // fuses projQ/projK, 6-step Hillis-Steele reverse cumsum, GateDerivative, and
    // totalA/totalBias parameter partials in a single pass.
    template<class GateT>
    __aicore__ inline float RunKeyPanelBanded32(const Layout &l,uint64_t record,
        const ContributionInputs &in,Matrix scoreQuery96,Matrix scoreDa96,Matrix scoreKey96,
        Matrix rawG,uint64_t biasAddr,Matrix dgOut,uint64_t paramPartial,
        uint32_t col,uint32_t half,F extra,F projQ,F projK,
        float aExp,float lowerBound,uint32_t gateMode,bool useExp2,bool negateDrk) {
        using namespace AscendC;
        lane_=half;
        auto q=scratch_,k=q[2048],g=q[4096],qr=q[6144],rk=q[8192],kg=q[10240];
        auto dq=q[12288],dk=q[14336],dg=q[16384],ex=q[18432];
        auto last=q[20480],gl=last[64],state=last[128],z=last[192],reduce=last[256],sum=last[320];
        auto db=q[20928+half*64],betaBroadcast=q[21056];
        auto rhBuf=extra[6144];
        const uint32_t feature=col+half*32,start=half*32;
        Duplicate(last,0.0f,256);Free();
        Read(q,in.q,0,feature,64,32,32);Read(k,in.k,0,feature,64,32,32);
        Read(g,in.g,0,feature,64,32,32);Read(qr,in.dqRaw,0,feature,64,32,32);
        Read(rk,{record+l.Offset(Key::Drk),l.kp,1},0,feature,64,32,32);
        Read(kg,{record+l.Offset(Key::Dkg),l.kp,1},0,feature,64,32,32);
        GlobalTensor<float> rhGm;
        rhGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
            record+l.Offset(Key::Band)+uint64_t(feature/32)*4096ULL));
        DataCopy(rhBuf,rhGm,1024);
        Ready();
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        for(uint32_t i=0;i<32;++i)state.SetValue(i,rhBuf.GetValue(i*33));
        SetFlag<HardEvent::S_V>(EVENT_ID0);WaitFlag<HardEvent::S_V>(EVENT_ID0);
        if(negateDrk) {Muls(rk,rk,-1.f,2048);PipeBarrier<PIPE_V>();}
        Adds(gl,g[63*32],0.0f,32);
        Muls(ex,g,in.exponentDerivative,2048);PipeBarrier<PIPE_V>();Exp(ex,ex,2048);PipeBarrier<PIPE_V>();
        Mul(dq,qr,ex,2048);Mul(dk,rk,ex,2048);PipeBarrier<PIPE_V>();
        Muls(dq,dq,in.scale,2048);
        Mul(qr,dk,k,2048);PipeBarrier<PIPE_V>();RowBeta(qr,db,reduce,sum,64,32);
        Mul(dk,dk,betaBroadcast,uint64_t(32),uint8_t(64),{1,1,0,4,4,1});
        PipeBarrier<PIPE_V>();Mul(dg,dq,q,2048);Mul(qr,dk,k,2048);PipeBarrier<PIPE_V>();
        Add(dg,dg,qr,2048);PipeBarrier<PIPE_V>();Muls(dg,dg,in.exponentDerivative,2048);
        Sub(qr,gl,g,uint64_t(32),uint8_t(64),{1,1,1,4,0,4});
        PipeBarrier<PIPE_V>();Muls(qr,qr,in.exponentDerivative,2048);PipeBarrier<PIPE_V>();
        Exp(qr,qr,2048);PipeBarrier<PIPE_V>();Mul(kg,kg,qr,2048);PipeBarrier<PIPE_V>();
        Add(dk,dk,kg,2048);Mul(kg,kg,k,2048);PipeBarrier<PIPE_V>();
        Muls(kg,kg,in.exponentDerivative,2048);PipeBarrier<PIPE_V>();Sub(dg,dg,kg,2048);
        PipeBarrier<PIPE_V>();
        for(uint32_t active=64;active>1;active/=2) {
            const uint32_t halfRows=active/2;
            Add(kg,kg,kg[halfRows*32],halfRows*32);PipeBarrier<PIPE_V>();
        }
        Adds(last,kg,0.f,32);
        Muls(gl,gl,in.exponentDerivative,32);PipeBarrier<PIPE_V>();Exp(gl,gl,32);PipeBarrier<PIPE_V>();
        Mul(state,state,gl,32);PipeBarrier<PIPE_V>();Muls(state,state,in.exponentDerivative,32);PipeBarrier<PIPE_V>();
        Add(last,last,state,32);PipeBarrier<PIPE_V>();Add(dg[63*32],dg[63*32],last,32);
        PipeBarrier<PIPE_V>();
        // Read all 3 bands' score outputs in 3 contiguous 96x32 DMAs (1 MTE2 drain).
        auto sq=q[6144],sd=q[9216],sk=extra;
        auto ep=extra[3072],em=extra[6144],t1=extra[9216],t2=extra[12288];
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        Read(sq,scoreQuery96,0,start,96,32,32);
        Read(sd,scoreDa96,0,start,96,32,32);
        Read(sk,scoreKey96,0,start,96,32,32);
        Ready();
        // Batched ep/em for all 3 bands (6144 floats in ONE Muls + ONE Exp!)
        Sub(ep,      g,       g[16*32],uint64_t(32),uint8_t(32),{1,1,1,4,4,0});
        Sub(ep[1024],g[32*32],g[32*32],uint64_t(32),uint8_t(32),{1,1,1,4,4,0});
        Sub(ep[2048],g[32*32],g[48*32],uint64_t(32),uint8_t(32),{1,1,1,4,4,0});
        Sub(em,      g[16*32],g,       uint64_t(32),uint8_t(32),{1,1,1,4,0,4});
        Sub(em[1024],g[32*32],g,       uint64_t(32),uint8_t(32),{1,1,1,4,0,4});
        Sub(em[2048],g[48*32],g[32*32],uint64_t(32),uint8_t(32),{1,1,1,4,0,4});
        PipeBarrier<PIPE_V>();
        Muls(ep,ep,in.exponentDerivative,6144);PipeBarrier<PIPE_V>();
        Exp(ep,ep,6144);PipeBarrier<PIPE_V>();
        // Multiply all 3 bands' query/da/key by ep/em in 3 bulk vector ops
        Mul(sq,sq,ep,3072);Mul(sd,sd,ep,3072);Mul(sk,sk,em,3072);
        PipeBarrier<PIPE_V>();
        // Fold band 1 + band 2 (both on query rows 32..63) and band 0 + band 1 (both on key rows 0..31)
        Add(sq[1024],sq[1024],sq[2048],1024);
        Add(sd[1024],sd[1024],sd[2048],1024);
        Add(sk,sk,sk[1024],1024);
        PipeBarrier<PIPE_V>();
        // Now sq[0..2047] = total query-side dq, sd[0..2047] = total query-side dk,
        // sk[0..1023] = key-side dk rows 0..31, sk[2048..3071] = key-side dk rows 32..63!
        Add(dq,dq,sq,2048);
        Add(dk,dk,sd,2048);
        Add(dk,dk,sk,1024);
        Add(dk[1024],dk[1024],sk[2048],1024);
        Mul(t1,sq,q,2048);
        Sub(t2,sd,sk,1024);
        Sub(t2[1024],sd[1024],sk[2048],1024);
        PipeBarrier<PIPE_V>();
        Mul(t2,t2,k,2048);PipeBarrier<PIPE_V>();
        Add(t1,t1,t2,2048);PipeBarrier<PIPE_V>();
        Muls(t1,t1,in.exponentDerivative,2048);PipeBarrier<PIPE_V>();
        Add(dg,dg,t1,2048);PipeBarrier<PIPE_V>();
        // Accumulate L2-norm projections while q/k/dq/dk are hot in UB.
        Mul(t1,q,dq,2048);Mul(t2,k,dk,2048);PipeBarrier<PIPE_V>();
        WholeReduceSum(sum,t1,32,64,1,1,4);PipeBarrier<PIPE_V>();
        Add(projQ,projQ,sum,64);
        WholeReduceSum(sum,t2,32,64,1,1,4);PipeBarrier<PIPE_V>();
        Add(projK,projK,sum,64);PipeBarrier<PIPE_V>();
        // 6-step Hillis-Steele reverse suffix sum on dg[64,32].
        Add(t1,dg,dg[1*32],63*32);Adds(t1[63*32],dg[63*32],0.f,32);PipeBarrier<PIPE_V>();
        Add(dg,t1,t1[2*32],62*32);Adds(dg[62*32],t1[62*32],0.f,2*32);PipeBarrier<PIPE_V>();
        Add(t1,dg,dg[4*32],60*32);Adds(t1[60*32],dg[60*32],0.f,4*32);PipeBarrier<PIPE_V>();
        Add(dg,t1,t1[8*32],56*32);Adds(dg[56*32],t1[56*32],0.f,8*32);PipeBarrier<PIPE_V>();
        Add(t1,dg,dg[16*32],48*32);Adds(t1[48*32],dg[48*32],0.f,16*32);PipeBarrier<PIPE_V>();
        Add(dg,t1,t1[32*32],32*32);Adds(dg[32*32],t1[32*32],0.f,32*32);PipeBarrier<PIPE_V>();
        if(useExp2) {Muls(dg,dg,1.4426950408889634f,2048);PipeBarrier<PIPE_V>();}
        // Fuse GateDerivative + totalA / totalBias right here in UB!
        auto rawF=extra,daTerm=extra[2048],gtT=extra[4096],dgStage=extra[6144];
        auto biasBuf=extra[8192],gtDen=extra[10240],gtAux=extra[12288],rawIn=extra[14336];
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        if constexpr(sizeof(GateT)==4) {
            Read(rawF,rawG,0,feature,64,32,32);
        } else {
            GlobalTensor<GateT> gmR;
            gmR.SetGlobalBuffer(reinterpret_cast<__gm__ GateT*>(rawG.address));
            DataCopyExtParams rcp{64,uint32_t(32*sizeof(GateT)),
                uint32_t((rawG.rowStride-32)*sizeof(GateT)),0,0};
            DataCopyPadExtParams<GateT> rpad{false,0,0,GateT(0)};
            DataCopyPad(rawIn.ReinterpretCast<GateT>(),gmR[feature],rcp,rpad);
        }
        if(biasAddr) Read(biasBuf,{biasAddr,256,1},0,feature,1,32,32);
        Ready();
        if constexpr(sizeof(GateT)!=4) {
            Cast(rawF,rawIn.ReinterpretCast<GateT>(),RoundMode::CAST_NONE,2048);
            PipeBarrier<PIPE_V>();
        }
        if(biasAddr) {
            Add(rawF,rawF,biasBuf,uint64_t(32),uint8_t(64),{1,1,1,4,4,0});
            PipeBarrier<PIPE_V>();
        }
        GateDerivative(dg,daTerm,dg,rawF,gtT,gtDen,gtAux,aExp,lowerBound,gateMode,2048);
        PipeBarrier<PIPE_V>();
        Adds(gtAux,dg,0.f,2048);PipeBarrier<PIPE_V>();
        for(uint32_t active=64;active>1;active/=2) {
            const uint32_t hR=active/2;
            Add(daTerm,daTerm,daTerm[hR*32],hR*32);
            Add(gtAux,gtAux,gtAux[hR*32],hR*32);
            PipeBarrier<PIPE_V>();
        }
        Adds(biasBuf,gtAux,0.f,32);
        WholeReduceSum(sum,daTerm,32,1,1,1,4);
        SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const float sumAHalf=sum.GetValue(0);
        if constexpr(sizeof(GateT)!=4) {
            Cast(dgStage.ReinterpretCast<GateT>(),dg,RoundMode::CAST_RINT,2048);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        Write(dq,{record+l.Offset(Key::Dq),l.kp,1},feature,64,32,32);
        Write(dk,{record+l.Offset(Key::Dk),l.kp,1},feature,64,32,32);
        GlobalTensor<float> biasGm;
        biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(paramPartial));
        DataCopy(biasGm[feature],biasBuf,32);
        GlobalTensor<GateT> dgGm;
        dgGm.SetGlobalBuffer(reinterpret_cast<__gm__ GateT*>(dgOut.address));
        DataCopyExtParams dgCp{64,uint32_t(32*sizeof(GateT)),0,
            uint32_t((dgOut.rowStride-32)*sizeof(GateT)),0};
        if constexpr(sizeof(GateT)==4) DataCopyPad(dgGm[feature],dg,dgCp);
        else DataCopyPad(dgGm[feature],dgStage.ReinterpretCast<GateT>(),dgCp);
        return sumAHalf;
    }
    // Owner-parallel B=16 fused key panel for KV256 gate-on:
    // merges direct contributions (from UB rhDiag) + all 7 banded score products
    // (recomputing ep/em from UB-resident g) + L2-norm projQ/projK + 6-step reverse
    // suffix sum + GateDerivative + parameter partials (totalA/totalBias) + dgOut write.
    template<class GateT>
    __aicore__ inline float RunKeyPanelBanded16(const Layout &l,uint64_t record,
        const ContributionInputs &in,const ScoreInputs *bandOut,
        Matrix rawG,uint64_t biasAddr,Matrix dgOut,uint64_t paramPartial,
        uint32_t col,uint32_t half,F extra,F projQ,F projK,F rhDiag,
        float aExp,float lowerBound,uint32_t gateMode,bool useExp2,bool negateDrk) {
        using namespace AscendC;
        lane_=half;
        auto q=scratch_,k=q[2048],g=q[4096],qr=q[6144],rk=q[8192],kg=q[10240];
        auto dq=q[12288],dk=q[14336],dg=q[16384],ex=q[18432];
        auto last=q[20480],gl=last[64],state=last[128],z=last[192],reduce=last[256],sum=last[320];
        auto db=q[20928+half*64],betaBroadcast=q[21056];
        auto em=extra,tmp1=extra[2048],tmp2=extra[4096];
        const uint32_t feature=col+half*32,start=half*32;
        Duplicate(last,0.0f,256);
        Adds(state,rhDiag[feature],0.0f,32);
        Free();
        Read(q,in.q,0,feature,64,32,32);Read(k,in.k,0,feature,64,32,32);
        Read(g,in.g,0,feature,64,32,32);Read(qr,in.dqRaw,0,feature,64,32,32);
        Read(rk,{record+l.Offset(Key::Drk),l.kp,1},0,feature,64,32,32);
        Read(kg,{record+l.Offset(Key::Dkg),l.kp,1},0,feature,64,32,32);
        Ready();
        if(negateDrk) {Muls(rk,rk,-1.f,2048);PipeBarrier<PIPE_V>();}
        Adds(gl,g[63*32],0.0f,32);
        Muls(ex,g,in.exponentDerivative,2048);PipeBarrier<PIPE_V>();Exp(ex,ex,2048);PipeBarrier<PIPE_V>();
        Mul(dq,qr,ex,2048);Mul(dk,rk,ex,2048);PipeBarrier<PIPE_V>();
        Muls(dq,dq,in.scale,2048);
        Mul(qr,dk,k,2048);PipeBarrier<PIPE_V>();RowBeta(qr,db,reduce,sum,64,32);
        Mul(dk,dk,betaBroadcast,uint64_t(32),uint8_t(64),{1,1,0,4,4,1});
        PipeBarrier<PIPE_V>();Mul(dg,dq,q,2048);Mul(qr,dk,k,2048);PipeBarrier<PIPE_V>();
        Add(dg,dg,qr,2048);PipeBarrier<PIPE_V>();Muls(dg,dg,in.exponentDerivative,2048);
        Sub(qr,gl,g,uint64_t(32),uint8_t(64),{1,1,1,4,0,4});
        PipeBarrier<PIPE_V>();Muls(qr,qr,in.exponentDerivative,2048);PipeBarrier<PIPE_V>();
        Exp(qr,qr,2048);PipeBarrier<PIPE_V>();Mul(kg,kg,qr,2048);PipeBarrier<PIPE_V>();
        Add(dk,dk,kg,2048);Mul(kg,kg,k,2048);PipeBarrier<PIPE_V>();
        Muls(kg,kg,in.exponentDerivative,2048);PipeBarrier<PIPE_V>();Sub(dg,dg,kg,2048);
        PipeBarrier<PIPE_V>();
        for(uint32_t active=64;active>1;active/=2) {
            const uint32_t halfRows=active/2;
            Add(kg,kg,kg[halfRows*32],halfRows*32);PipeBarrier<PIPE_V>();
        }
        Adds(last,kg,0.f,32);
        Muls(gl,gl,in.exponentDerivative,32);PipeBarrier<PIPE_V>();Exp(gl,gl,32);PipeBarrier<PIPE_V>();
        Mul(state,state,gl,32);PipeBarrier<PIPE_V>();Muls(state,state,in.exponentDerivative,32);PipeBarrier<PIPE_V>();
        Add(last,last,state,32);PipeBarrier<PIPE_V>();Add(dg[63*32],dg[63*32],last,32);
        PipeBarrier<PIPE_V>();
        // Merge all 7 banded score outputs in-place into UB-resident dq/dk/dg.
        static constexpr uint16_t bQ[7]={0,16,16,32,32,48,48};
        static constexpr uint16_t bK[7]={0,0,16,0,32,0,48};
        static constexpr uint16_t bM[7]={16,16,16,16,16,16,16};
        static constexpr uint16_t bN[7]={16,16,16,32,16,48,16};
        for(uint32_t bi=0;bi<7;++bi) {
            const uint32_t qRow=bQ[bi],kRow=bK[bi],mR=bM[bi],nR=bN[bi];
            const uint32_t refRow=(qRow==kRow)?(qRow+8U):qRow;
            const uint32_t qElems=mR*32U,kElems=nR*32U;
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            Read(qr,bandOut[bi].query,0,start,mR,32,32);
            Read(rk,bandOut[bi].da,0,start,mR,32,32);
            Read(kg,bandOut[bi].key,0,start,nR,32,32);
            Ready();
            Sub(ex,g[qRow*32U],g[refRow*32U],uint64_t(32),uint8_t(mR),{1,1,1,4,4,0});
            Sub(em,g[refRow*32U],g[kRow*32U],uint64_t(32),uint8_t(nR),{1,1,1,4,0,4});
            PipeBarrier<PIPE_V>();
            Muls(ex,ex,in.exponentDerivative,qElems);
            Muls(em,em,in.exponentDerivative,kElems);
            PipeBarrier<PIPE_V>();
            Exp(ex,ex,qElems);Exp(em,em,kElems);
            PipeBarrier<PIPE_V>();
            // Query side (rows qRow..qRow+mR-1)
            Mul(tmp1,qr,ex,qElems);Mul(tmp2,rk,ex,qElems);PipeBarrier<PIPE_V>();
            Add(dq[qRow*32U],dq[qRow*32U],tmp1,qElems);
            Add(dk[qRow*32U],dk[qRow*32U],tmp2,qElems);
            Mul(tmp1,tmp1,q[qRow*32U],qElems);Mul(tmp2,tmp2,k[qRow*32U],qElems);PipeBarrier<PIPE_V>();
            Add(tmp1,tmp1,tmp2,qElems);PipeBarrier<PIPE_V>();
            Muls(tmp1,tmp1,in.exponentDerivative,qElems);PipeBarrier<PIPE_V>();
            Add(dg[qRow*32U],dg[qRow*32U],tmp1,qElems);PipeBarrier<PIPE_V>();
            // Key side (rows kRow..kRow+nR-1)
            Mul(tmp1,kg,em,kElems);PipeBarrier<PIPE_V>();
            Add(dk[kRow*32U],dk[kRow*32U],tmp1,kElems);
            Mul(tmp1,tmp1,k[kRow*32U],kElems);PipeBarrier<PIPE_V>();
            Muls(tmp1,tmp1,-in.exponentDerivative,kElems);PipeBarrier<PIPE_V>();
            Add(dg[kRow*32U],dg[kRow*32U],tmp1,kElems);PipeBarrier<PIPE_V>();
        }
        // Accumulate L2-norm projections while q/k/dq/dk are hot in UB.
        Mul(tmp1,q,dq,2048);Mul(tmp2,k,dk,2048);PipeBarrier<PIPE_V>();
        WholeReduceSum(sum,tmp1,32,64,1,1,4);PipeBarrier<PIPE_V>();
        Add(projQ,projQ,sum,64);
        WholeReduceSum(sum,tmp2,32,64,1,1,4);PipeBarrier<PIPE_V>();
        Add(projK,projK,sum,64);PipeBarrier<PIPE_V>();
        // 6-step Hillis-Steele reverse suffix sum on dg[64,32].
        Add(tmp1,dg,dg[1*32],63*32);Adds(tmp1[63*32],dg[63*32],0.f,32);PipeBarrier<PIPE_V>();
        Add(dg,tmp1,tmp1[2*32],62*32);Adds(dg[62*32],tmp1[62*32],0.f,2*32);PipeBarrier<PIPE_V>();
        Add(tmp1,dg,dg[4*32],60*32);Adds(tmp1[60*32],dg[60*32],0.f,4*32);PipeBarrier<PIPE_V>();
        Add(dg,tmp1,tmp1[8*32],56*32);Adds(dg[56*32],tmp1[56*32],0.f,8*32);PipeBarrier<PIPE_V>();
        Add(tmp1,dg,dg[16*32],48*32);Adds(tmp1[48*32],dg[48*32],0.f,16*32);PipeBarrier<PIPE_V>();
        Add(dg,tmp1,tmp1[32*32],32*32);Adds(dg[32*32],tmp1[32*32],0.f,32*32);PipeBarrier<PIPE_V>();
        if(useExp2) {Muls(dg,dg,1.4426950408889634f,2048);PipeBarrier<PIPE_V>();}
        // Fuse GateDerivative + totalA / totalBias right here in UB!
        auto rawF=extra,daTerm=extra[2048],gtT=extra[4096],dgStage=extra[6144];
        auto biasBuf=extra[8192],gtDen=extra[10240],gtAux=extra[12288],rawIn=extra[14336];
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        if constexpr(sizeof(GateT)==4) {
            Read(rawF,rawG,0,feature,64,32,32);
        } else {
            GlobalTensor<GateT> gmR;
            gmR.SetGlobalBuffer(reinterpret_cast<__gm__ GateT*>(rawG.address));
            DataCopyExtParams rcp{64,uint32_t(32*sizeof(GateT)),
                uint32_t((rawG.rowStride-32)*sizeof(GateT)),0,0};
            DataCopyPadExtParams<GateT> rpad{false,0,0,GateT(0)};
            DataCopyPad(rawIn.ReinterpretCast<GateT>(),gmR[feature],rcp,rpad);
        }
        if(biasAddr) {
            Read(biasBuf,{biasAddr,256,1},0,feature,1,32,32);
        }
        Ready();
        if constexpr(sizeof(GateT)!=4) {
            Cast(rawF,rawIn.ReinterpretCast<GateT>(),RoundMode::CAST_NONE,2048);
            PipeBarrier<PIPE_V>();
        }
        if(biasAddr) {
            Add(rawF,rawF,biasBuf,uint64_t(32),uint8_t(64),{1,1,1,4,4,0});
            PipeBarrier<PIPE_V>();
        }
        GateDerivative(dg,daTerm,dg,rawF,gtT,gtDen,gtAux,aExp,lowerBound,gateMode,2048);
        PipeBarrier<PIPE_V>();
        // Copy dg into gtAux for 6-step binary row reduction -> totalBias[32] into biasBuf (extra[8192])
        Adds(gtAux,dg,0.f,2048);PipeBarrier<PIPE_V>();
        for(uint32_t active=64;active>1;active/=2) {
            const uint32_t hR=active/2;
            Add(daTerm,daTerm,daTerm[hR*32],hR*32);
            Add(gtAux,gtAux,gtAux[hR*32],hR*32);
            PipeBarrier<PIPE_V>();
        }
        Adds(biasBuf,gtAux,0.f,32);
        WholeReduceSum(sum,daTerm,32,1,1,1,4);
        SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const float sumAHalf=sum.GetValue(0);
        if constexpr(sizeof(GateT)!=4) {
            Cast(dgStage.ReinterpretCast<GateT>(),dg,RoundMode::CAST_RINT,2048);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        Write(dq,{record+l.Offset(Key::Dq),l.kp,1},feature,64,32,32);
        Write(dk,{record+l.Offset(Key::Dk),l.kp,1},feature,64,32,32);
        GlobalTensor<float> biasGm;
        biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(paramPartial));
        DataCopy(biasGm[feature],biasBuf,32);
        GlobalTensor<GateT> dgGm;
        dgGm.SetGlobalBuffer(reinterpret_cast<__gm__ GateT*>(dgOut.address));
        DataCopyExtParams dgCp{64,uint32_t(32*sizeof(GateT)),0,
            uint32_t((dgOut.rowStride-32)*sizeof(GateT)),0};
        if constexpr(sizeof(GateT)==4) DataCopyPad(dgGm[feature],dg,dgCp);
        else DataCopyPad(dgGm[feature],dgStage.ReinterpretCast<GateT>(),dgCp);
        return sumAHalf;
    }
    template<class InputT>
    __aicore__ inline void RunValuePanels(const Layout &l,uint64_t record,
                                          const ContributionInputs &in,uint32_t half) {
        using namespace AscendC;
        lane_=half;
        auto q=scratch_,k=q[2048],g=q[4096],qr=q[6144],reduce=q[20736],sum=q[20800];
        auto db=q[20928+half*64],betaBroadcast=q[21056];
        for(uint32_t tile=0;tile<l.v;tile+=64) {
            const uint32_t col=tile+half*32,n=l.v>col?(l.v-col<32?l.v-col:32):0;
            if(!n)continue;
            if(n<32)Duplicate(q,0.0f,4096);
            Free();Read(q,{record+l.Offset(Value::Drv),l.vp,1},0,col,in.rows,n,32);
            GlobalTensor<InputT> raw;raw.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(in.value.address));
            auto transfer=g.ReinterpretCast<InputT>();
            constexpr uint32_t block=32/sizeof(InputT);
            uint32_t aligned=(n+block-1)/block*block;
            DataCopyExtParams cp{uint16_t(in.rows),uint32_t(n*sizeof(InputT)),
                uint32_t((in.value.rowStride-n)*sizeof(InputT)),uint32_t((32-aligned)/block),0};
            DataCopyPadExtParams<InputT> pad{true,0,uint8_t(aligned-n),InputT(0)};
            DataCopyPad(transfer,raw[col],cp,pad);Ready();
            if constexpr(sizeof(InputT)==4)Adds(k,g,0.0f,in.rows*32);
            else Cast(k,transfer,RoundMode::CAST_NONE,in.rows*32);
            PipeBarrier<PIPE_V>();Mul(qr,q,k,in.rows*32);PipeBarrier<PIPE_V>();RowBeta(qr,db,reduce,sum,in.rows,n);
            Mul(q,q,betaBroadcast,uint64_t(32),uint8_t(in.rows),{1,1,0,4,4,1});
            PipeBarrier<PIPE_V>();
            if constexpr(sizeof(InputT)==4)Adds(g,q,0.0f,in.rows*32);
            else Cast(transfer,q,RoundMode::CAST_RINT,in.rows*32);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            GlobalTensor<InputT> dv;dv.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(in.dv.address));
            DataCopyExtParams wr{uint16_t(in.rows),uint32_t(n*sizeof(InputT)),uint32_t((32-aligned)/block),
                uint32_t((in.dv.rowStride-n)*sizeof(InputT)),0};
            DataCopyPad(dv[col],transfer,wr);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
    }
    __aicore__ inline void CommitPanelBeta(const ContributionInputs &in,F stash,uint32_t half) {
        using namespace AscendC;
        auto db=scratch_[20928+half*64];
        const uint32_t row=half*32;
        for(uint32_t c=0;c<4;++c) {
            Add(db[row],db[row],stash[c*128+half*64+row],32);
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        Write(db,{in.betaPartial+half*64*4,64,1},0,1,in.rows,64);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
    template<class InputT>
    __aicore__ inline void Run(const Layout &l,uint64_t record,const ContributionInputs &in,bool negateDrk=false) {
        using namespace AscendC;
        auto q=scratch_,k=q[2048],g=q[4096],qr=q[6144],rk=q[8192],kg=q[10240];
        auto dq=q[12288],dk=q[14336],dg=q[16384],ex=q[18432];
        auto last=q[20480],gl=last[64],state=last[128],z=last[192],reduce=last[256],sum=last[320];
        auto beta=last[384],db=last[448];
        auto betaBroadcast=scratch_[21056];
        Duplicate(db,0.0f,64);
        SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
        Read(beta,{in.beta,64,1},0,0,1,in.rows,64);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        Ready();Brcb(betaBroadcast,beta,uint8_t((in.rows+7)/8),{1,8});PipeBarrier<PIPE_V>();
        for(uint32_t tile=0;tile<l.k;tile+=64) {
            const uint32_t col=tile+lane_*32,n=l.k>col?(l.k-col<32?l.k-col:32):0;
            if(!n)continue;
            if(n<32)Duplicate(q,0.0f,20480);
            Duplicate(last,0.0f,256);Free();
            Read(q,in.q,0,col,in.rows,n,32);Read(k,in.k,0,col,in.rows,n,32);Read(g,in.g,0,col,in.rows,n,32);
            Read(qr,in.dqRaw,0,col,in.rows,n,32);
            Read(rk,{record+l.Offset(Key::Drk),l.kp,1},0,col,in.rows,n,32);
            Read(kg,{record+l.Offset(Key::Dkg),l.kp,1},0,col,in.rows,n,32);Ready();
            if(negateDrk) {Muls(rk,rk,-1.f,in.rows*32);PipeBarrier<PIPE_V>();}
            Adds(gl,g[(in.rows-1)*32],0.0f,32);
            Muls(ex,g,in.exponentDerivative,in.rows*32);PipeBarrier<PIPE_V>();Exp(ex,ex,in.rows*32);PipeBarrier<PIPE_V>();
            Mul(dq,qr,ex,in.rows*32);Mul(dk,rk,ex,in.rows*32);PipeBarrier<PIPE_V>();
            Muls(dq,dq,in.scale,in.rows*32);
            // drk * khat * exp(G) must retain its beta derivative at beta=0.
            Mul(qr,dk,k,in.rows*32);PipeBarrier<PIPE_V>();RowBeta(qr,db,reduce,sum,in.rows,n);
            Mul(dk,dk,betaBroadcast,uint64_t(32),uint8_t(in.rows),{1,1,0,4,4,1});
            PipeBarrier<PIPE_V>();Mul(dg,dq,q,in.rows*32);Mul(qr,dk,k,in.rows*32);PipeBarrier<PIPE_V>();
            Add(dg,dg,qr,in.rows*32);PipeBarrier<PIPE_V>();Muls(dg,dg,in.exponentDerivative,in.rows*32);
            Sub(g,gl,g,uint64_t(32),uint8_t(in.rows),{1,1,1,4,0,4});
            PipeBarrier<PIPE_V>();Muls(g,g,in.exponentDerivative,in.rows*32);PipeBarrier<PIPE_V>();
            Exp(g,g,in.rows*32);PipeBarrier<PIPE_V>();Mul(kg,kg,g,in.rows*32);PipeBarrier<PIPE_V>();
            Add(dk,dk,kg,in.rows*32);Mul(kg,kg,k,in.rows*32);PipeBarrier<PIPE_V>();
            Muls(kg,kg,in.exponentDerivative,in.rows*32);PipeBarrier<PIPE_V>();Sub(dg,dg,kg,in.rows*32);
            PipeBarrier<PIPE_V>();
            // kg's token rows are dead after the subtraction above. Reduce
            // the full row plane in a fixed FP32 tree instead of 64 barriers.
            for(uint32_t active=in.rows;active>1;) {
                const uint32_t half=active/2;
                Add(kg,kg,kg[half*32],half*32);PipeBarrier<PIPE_V>();
                if(active%2) {Adds(kg[half*32],kg[(active-1)*32],0.f,32);PipeBarrier<PIPE_V>();}
                active=half+active%2;
            }
            Adds(last,kg,0.f,32);PipeBarrier<PIPE_V>();
            // State decay contribution. Reuse dead input planes for H*Dnext.
            for(uint32_t v=0;v<l.v;v+=64) {
                uint32_t nv=l.v-v<64?l.v-v:64;
                if(n<32 || nv<64)Duplicate(q,0.0f,4096);
                Free();
                if(in.h.rowStride==1) {
                    Read(q,in.h.T(),v,col,nv,n,32);Read(k,in.dnext.T(),v,col,nv,n,32);
                } else {
                    Read(q,in.h,col,v,n,nv,64);Read(k,in.dnext,col,v,n,nv,64);
                }
                Ready();Mul(q,q,k,2048);PipeBarrier<PIPE_V>();
                if(in.h.rowStride==1) {
                    for(uint32_t j=0;j<nv;++j){Add(state,state,q[j*32],32);PipeBarrier<PIPE_V>();}
                } else {
                    WholeReduceSum(z,q,64,n,1,1,8);PipeBarrier<PIPE_V>();Add(state,state,z,n);PipeBarrier<PIPE_V>();
                }
            }
            Muls(gl,gl,in.exponentDerivative,32);PipeBarrier<PIPE_V>();Exp(gl,gl,32);PipeBarrier<PIPE_V>();
            Mul(state,state,gl,32);PipeBarrier<PIPE_V>();Muls(state,state,in.exponentDerivative,32);PipeBarrier<PIPE_V>();
            Add(last,last,state,32);PipeBarrier<PIPE_V>();Add(dg[(in.rows-1)*32],dg[(in.rows-1)*32],last,32);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            Write(dq,{record+l.Offset(Key::Dq),l.kp,1},col,in.rows,n,32);
            Write(dk,{record+l.Offset(Key::Dk),l.kp,1},col,in.rows,n,32);
            Write(dg,{record+l.Offset(Key::Dg),l.kp,1},col,in.rows,n,32);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
        for(uint32_t tile=0;tile<l.v;tile+=64) {
            const uint32_t col=tile+lane_*32,n=l.v>col?(l.v-col<32?l.v-col:32):0;
            if(!n)continue;
            if(n<32)Duplicate(q,0.0f,4096);
            Free();
            Read(q,{record+l.Offset(Value::Drv),l.vp,1},0,col,in.rows,n,32);
            GlobalTensor<InputT> raw;raw.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(in.value.address));
            auto transfer=g.ReinterpretCast<InputT>();
            constexpr uint32_t block=32/sizeof(InputT);
            uint32_t aligned=(n+block-1)/block*block;
            DataCopyExtParams cp{uint16_t(in.rows),uint32_t(n*sizeof(InputT)),
                uint32_t((in.value.rowStride-n)*sizeof(InputT)),uint32_t((32-aligned)/block),0};
            DataCopyPadExtParams<InputT> pad{true,0,uint8_t(aligned-n),InputT(0)};
            DataCopyPad(transfer,raw[col],cp,pad);Ready();
            if constexpr(sizeof(InputT)==4)Adds(k,g,0.0f,in.rows*32);
            else Cast(k,transfer,RoundMode::CAST_NONE,in.rows*32);
            PipeBarrier<PIPE_V>();Mul(qr,q,k,in.rows*32);PipeBarrier<PIPE_V>();RowBeta(qr,db,reduce,sum,in.rows,n);
            Mul(q,q,betaBroadcast,uint64_t(32),uint8_t(in.rows),{1,1,0,4,4,1});
            PipeBarrier<PIPE_V>();
            if constexpr(sizeof(InputT)==4)Adds(g,q,0.0f,in.rows*32);
            else Cast(transfer,q,RoundMode::CAST_RINT,in.rows*32);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            GlobalTensor<InputT> dv;dv.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(in.dv.address));
            DataCopyExtParams wr{uint16_t(in.rows),uint32_t(n*sizeof(InputT)),uint32_t((32-aligned)/block),
                uint32_t((in.dv.rowStride-n)*sizeof(InputT)),0};
            DataCopyPad(dv[col],transfer,wr);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        Write(db,{in.betaPartial+lane_*64*4,64,1},0,1,in.rows,64);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
};
} // namespace KDA::Arch22::Pipeline64
