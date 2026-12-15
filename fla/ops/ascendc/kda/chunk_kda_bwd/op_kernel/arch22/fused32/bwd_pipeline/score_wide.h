#pragma once
#include "../p64/score_pipeline.h"
namespace KDA::Arch22::Fused32::BackwardPipeline {
using namespace KDA::Arch22::Pipeline64;
// Record zero owns final gradients and dL. Record one contains two disjoint
// 16-row factor/result slots; slot i is last consumed before publishing i+2.
struct WideViews {
    Matrix qp,kp,km,ep,em,dq,dkp,dkm,ds,dlb,rkk;
};
__aicore__ inline WideViews Wide(const Layout &l,uint64_t base,uint32_t slot) {
    const uint64_t r=base+l.recordBytes;
    const uint64_t key=r+uint64_t(slot)*16*l.kp*4,score=r+uint64_t(slot)*16*64*4;
    return {{key+l.Offset(Key::Rk),l.kp,1},{key+l.Offset(Key::Dw),l.kp,1},
        {key+l.Offset(Key::Drk),l.kp,1},{key+l.Offset(Key::Dkg),l.kp,1},
        {key+l.Offset(Key::Band),l.kp,1},{key+l.Offset(Key::Dq),l.kp,1},
        {key+l.Offset(Key::Dg),l.kp,1},{key+l.Offset(Key::Dk),l.kp,1},
        {score+l.Offset(Score::Da),64,1},{score+l.Offset(Score::Middle),64,1},
        {score+l.Offset(Score::Rkk),64,1}};
}
__aicore__ inline Product WideProduct(uint32_t kind,const Layout &l,uint64_t base,uint32_t slot) {
    const auto w=Wide(l,base,slot);
    switch(kind) {
        case 0:return {w.ds,w.km,w.dq,16,l.k,16,Epilogue::Assign};
        case 1:return {w.ds.T(),w.qp,w.dkm,16,l.k,16,Epilogue::Assign};
        case 2:return {w.dlb,w.km,w.dkp,16,l.k,16,Epilogue::Assign};
        case 3:return {w.dlb.T(),w.kp,w.dkm,16,l.k,16,Epilogue::Assign};
        default:return {w.kp,w.km.T(),w.rkk,16,16,l.k,Epilogue::Assign};
    }
}
__aicore__ inline void WideReady() {
    AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(RETIRE_READY);
    AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(RETIRE_ACK);
}
template<uint32_t Width,bool Resident=false,bool Exponent=false>
class WideVector {
    static_assert(Width==32 || Width==64,"C32 wide score supports 32/64-column Vector batches");
    static_assert(13*16*Width<=21568,"wide score must fit the existing FP32 arena");
    static_assert(!Resident || Width==64,"resident gradients use the bounded K128/K256 arena");
    static_assert(!Resident || 19*16*Width<=21568,"two resident column panels must fit the arena");
    static_assert(!Exponent || (Resident && 21*16*Width<=21568),"exponent planes require bounded resident layout");
    using F=AscendC::LocalTensor<float>;
    F s_;
    enum Root : uint32_t {Workspace,Q,K,G,DS,Beta,Exchange,RootCount};
#ifdef C32_SCORE_VIEWS
    AscendC::GlobalTensor<float> roots_[RootCount];
    uint64_t rootAddress_[RootCount];
    __aicore__ inline void Bind(Root root,uint64_t address,uint64_t elements) {
        rootAddress_[root]=address;
        roots_[root].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(address),elements);
        roots_[root].SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
#endif
    template<Root Source>
    __aicore__ inline AscendC::GlobalTensor<float> View(Matrix m) {
#ifdef C32_SCORE_VIEWS
        // Difference is between raw addresses in the SAME root, never encoded pointers.
        return roots_[Source][(m.address-rootAddress_[Source])/sizeof(float)];
#else
        AscendC::GlobalTensor<float> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(m.address));
        gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        return gm;
#endif
    }
    __aicore__ inline void Ready() {
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    }
    __aicore__ inline void Free() {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    template<Root Source=Workspace>
    __aicore__ inline void Read(F dst,Matrix m,uint32_t row,uint32_t col,uint32_t nr,uint32_t n,uint32_t pitch=Width) {
        using namespace AscendC;
        auto gm=View<Source>(m);
        DataCopyExtParams cp{uint16_t(nr),n*4,(m.rowStride-n)*4,(pitch-Pad8(n))/8,0};
        DataCopyPadExtParams<float> pad{true,0,uint8_t(Pad8(n)-n),0.f};
        DataCopyPad(dst,gm[uint64_t(row)*m.rowStride+col],cp,pad);
    }
    template<Root Source=Workspace>
    __aicore__ inline void Write(F src,Matrix m,uint32_t row,uint32_t col,uint32_t nr,uint32_t n,uint32_t pitch=Width) {
        using namespace AscendC;
        auto gm=View<Source>(m);
        DataCopyExtParams cp{uint16_t(nr),n*4,(pitch-Pad8(n))/8,(m.rowStride-n)*4,0};
        DataCopyPad(gm[uint64_t(row)*m.rowStride+col],src,cp);
    }
public:
    __aicore__ inline void Init(F s,const Layout &l,uint64_t base,const FinalizeWorkInputs &x) {
        s_=s;
#ifdef C32_SCORE_VIEWS
        // This path handles exactly 32 valid rows; external roots retain physical strides.
        Bind(Workspace,base,2*l.recordBytes/sizeof(float));
        Bind(Q,x.direct.q.address,31*x.direct.q.rowStride+l.k);
        Bind(K,x.direct.k.address,31*x.direct.k.rowStride+l.k);
        Bind(G,x.direct.g.address,31*x.direct.g.rowStride+l.k);
        Bind(DS,x.ds.address,31*x.ds.rowStride+32);
        Bind(Beta,x.direct.beta,32);
        Bind(Exchange,x.tail.exchange,16);
#endif
    }
    __aicore__ inline void Gradients(const Layout &l,uint64_t base,bool store) {
        if constexpr(Resident) {
            constexpr uint32_t e=16*Width;
            const Matrix q{base+l.Offset(Key::Dq),l.kp,1},k{base+l.Offset(Key::Dk),l.kp,1},g{base+l.Offset(Key::Dg),l.kp,1};
            for(uint32_t col=AscendC::GetSubBlockIdx()*Width;col<l.k;col+=2*Width) {
                Free();auto state=s_[(Exponent?5:7)*e+(col/(2*Width))*6*e];
                if(store) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    Write(state,q,0,col,32,Width);Write(state[2*e],k,0,col,32,Width);Write(state[4*e],g,0,col,32,Width);
                } else {
                    Read(state,q,0,col,32,Width);Read(state[2*e],k,0,col,32,Width);Read(state[4*e],g,0,col,32,Width);Ready();
                }
            }
            Free();
        }
    }
    __aicore__ inline bool Prepare(const Layout &l,uint64_t base,const FinalizeWorkInputs &x,const Band &b,uint32_t slot) {
        using namespace AscendC;
        const auto w=Wide(l,base,slot);const uint32_t lane=GetSubBlockIdx();
        constexpr uint32_t elements=16*Width;
        auto q=s_,k=s_[elements],km=s_[2*elements];
        auto ref=s_[(Exponent?3:5)*elements],tmp=s_[(Exponent?3:5)*elements+Width];
        auto reduce=s_[Exponent?3200:5*elements+Width+32];
        bool safe=true;
        for(uint32_t col=lane*Width;col<l.k;col+=2*Width) {
            auto ep=s_[Exponent?(17+2*(col/(2*Width)))*elements:3*elements];
            auto em=Exponent?ep[elements]:s_[4*elements];
            Free();
            Read<Q>(q,x.direct.q,b.query,col,16,Width);Read<K>(k,x.direct.k,b.query,col,16,Width);
            Read<K>(km,x.direct.k,b.key,col,16,Width);
            Read<G>(ep,x.direct.g,b.query,col,16,Width);Read<G>(em,x.direct.g,b.key,col,16,Width);
            Read<G>(ref,x.direct.g,b.query==b.key?b.query+8:b.query,col,1,Width);Ready();
            Sub(ep,ep,ref,uint64_t(Width),uint8_t(16),{1,1,1,Width/8,Width/8,0});
            Sub(em,ref,em,uint64_t(Width),uint8_t(16),{1,1,1,Width/8,0,Width/8});PipeBarrier<PIPE_V>();
            Muls(ep,ep,x.direct.exponentDerivative,elements);Muls(em,em,x.direct.exponentDerivative,elements);PipeBarrier<PIPE_V>();
            ReduceMax(tmp,ep,reduce,elements,false);PipeBarrier<PIPE_V>();
            ReduceMax(tmp[8],em,reduce,elements,false);
            SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
            const float a=tmp.GetValue(0),z=tmp.GetValue(8);
            safe=safe && a==a && z==z && a<=32.f && z<=32.f;
            if(safe) {
                Exp(ep,ep,elements);Exp(em,em,elements);PipeBarrier<PIPE_V>();
                Mul(q,q,ep,elements);Mul(k,k,ep,elements);Mul(km,km,em,elements);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                Write(q,w.qp,0,col,16,Width);Write(k,w.kp,0,col,16,Width);Write(km,w.km,0,col,16,Width);
                if constexpr(!Exponent) {Write(ep,w.ep,0,col,16,Width);Write(em,w.em,0,col,16,Width);}
            }
        }
        Free();
        auto ds=s_,dl=s_[512],beta=s_[1024],broadcast=s_[1056];
        const uint32_t row=lane*8;
        Read<DS>(ds,x.ds,b.query+row,b.key,8,16,32);
        Read(dl,{base+l.Offset(Score::Dl),64,1},b.query+row,b.key,8,16,32);
        Read<Beta>(beta,{x.direct.beta,64,1},0,b.query+row,1,8,32);Ready();
        Brcb(broadcast,beta,1,{1,8});PipeBarrier<PIPE_V>();
        Mul(dl,dl,broadcast,uint64_t(16),uint8_t(8),{1,1,0,4,4,1});
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        Write(ds,w.ds,row,0,8,16,32);Write(dl,w.dlb,row,0,8,16,32);Free();
        Duplicate(tmp,safe?1.f:0.f,8);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        Write<Exchange>(tmp,{x.tail.exchange,16,1},0,lane*8,1,8,8);Free();
        WideReady();
        Read<Exchange>(tmp,{x.tail.exchange,16,1},0,0,1,16,16);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        return tmp.GetValue(0)!=0.f && tmp.GetValue(8)!=0.f;
    }
    __aicore__ inline void MergeExponent(const Layout &l,uint64_t base,const FinalizeWorkInputs &x,const Band &b,uint32_t slot) {
        using namespace AscendC;
        constexpr uint32_t e=16*Width;
        const auto w=Wide(l,base,slot);
        auto a=s_,z=s_[e],q=s_[2*e],k=s_[3*e],t=s_[4*e];
        for(uint32_t col=GetSubBlockIdx()*Width;col<l.k;col+=2*Width) {
            const uint32_t panel=col/(2*Width);
            auto dq=s_[(5+6*panel)*e],dk=dq[2*e],dg=dq[4*e];
            auto ep=s_[(17+2*panel)*e],em=ep[e];
            Free();Read(a,w.dq,0,col,16,Width);Read(z,w.dkp,0,col,16,Width);
            Read(q,w.qp,0,col,16,Width);Read(k,w.kp,0,col,16,Width);Ready();
            Mul(t,a,q,e);PipeBarrier<PIPE_V>();
            Mul(q,z,k,e);PipeBarrier<PIPE_V>();Add(t,t,q,e);PipeBarrier<PIPE_V>();
            Muls(t,t,x.direct.exponentDerivative,e);PipeBarrier<PIPE_V>();Add(dg[b.query*Width],dg[b.query*Width],t,e);
            Mul(a,a,ep,e);Mul(z,z,ep,e);PipeBarrier<PIPE_V>();
            Add(dq[b.query*Width],dq[b.query*Width],a,e);Add(dk[b.query*Width],dk[b.query*Width],z,e);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            Read(a,w.dkm,0,col,16,Width);Read(k,w.km,0,col,16,Width);Ready();
            Mul(t,a,k,e);PipeBarrier<PIPE_V>();Muls(t,t,-x.direct.exponentDerivative,e);PipeBarrier<PIPE_V>();
            Add(dg[b.key*Width],dg[b.key*Width],t,e);
            Mul(a,a,em,e);PipeBarrier<PIPE_V>();Add(dk[b.key*Width],dk[b.key*Width],a,e);
        }
        Free();ScoreBand beta;beta.Init(s_);
        beta.Beta(l,base+l.recordBytes+uint64_t(slot)*16*64*4,b,x.direct.betaPartial,base);
    }
    __aicore__ inline void Merge(const Layout &l,uint64_t base,const FinalizeWorkInputs &x,const Band &b,uint32_t slot) {
        if constexpr(Exponent) {MergeExponent(l,base,x,b,slot);return;}
        using namespace AscendC;
        const auto w=Wide(l,base,slot);
        const Matrix oq{base+l.Offset(Key::Dq),l.kp,1},ok{base+l.Offset(Key::Dk),l.kp,1},og{base+l.Offset(Key::Dg),l.kp,1};
        constexpr uint32_t elements=16*Width;
        const uint32_t temp=Resident?0:6*elements;
        auto a=s_[temp],z=s_[temp+elements],q=s_[temp+2*elements],k=s_[temp+3*elements],ep=s_[temp+4*elements],t=s_[temp+5*elements],u=s_[temp+6*elements];
        for(uint32_t col=GetSubBlockIdx()*Width;col<l.k;col+=2*Width) {
            auto dq=s_[Resident?(7+(col/(2*Width))*6)*elements:0],dk=dq[2*elements],dg=dq[4*elements];
            Free();
            if constexpr(!Resident) {Read(dq,oq,0,col,32,Width);Read(dk,ok,0,col,32,Width);Read(dg,og,0,col,32,Width);}
            Read(a,w.dq,0,col,16,Width);Read(z,w.dkp,0,col,16,Width);
            Read(q,w.qp,0,col,16,Width);Read(k,w.kp,0,col,16,Width);Read(ep,w.ep,0,col,16,Width);Ready();
            Mul(t,a,ep,elements);Mul(u,z,ep,elements);PipeBarrier<PIPE_V>();
            Add(dq[b.query*Width],dq[b.query*Width],t,elements);Add(dk[b.query*Width],dk[b.query*Width],u,elements);
            Mul(t,a,q,elements);Mul(u,z,k,elements);PipeBarrier<PIPE_V>();Add(t,t,u,elements);PipeBarrier<PIPE_V>();
            Muls(t,t,x.direct.exponentDerivative,elements);PipeBarrier<PIPE_V>();Add(dg[b.query*Width],dg[b.query*Width],t,elements);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            Read(a,w.dkm,0,col,16,Width);Read(k,w.km,0,col,16,Width);Read(ep,w.em,0,col,16,Width);Ready();
            Mul(t,a,ep,elements);Mul(u,a,k,elements);PipeBarrier<PIPE_V>();
            Add(dk[b.key*Width],dk[b.key*Width],t,elements);Muls(u,u,-x.direct.exponentDerivative,elements);PipeBarrier<PIPE_V>();
            Add(dg[b.key*Width],dg[b.key*Width],u,elements);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            if constexpr(!Resident) {Write(dq,oq,0,col,32,Width);Write(dk,ok,0,col,32,Width);Write(dg,og,0,col,32,Width);}
        }
        Free();
        ScoreBand beta;beta.Init(s_);beta.Beta(l,base+l.recordBytes+uint64_t(slot)*16*64*4,b,x.direct.betaPartial,base);
    }
};
// Only WideProduct operands/results use this one record1 allocation.
// It does not bind public Q/K/G or retain any data beyond the original credits.
struct WideCube {
    Cube &cube;
#ifdef C32_CUBE_ROOT_VIEWS
    AscendC::GlobalTensor<float> record;
    uint64_t raw;
#endif
    __aicore__ inline void Init(const Layout &l,uint64_t base) {
#ifdef C32_CUBE_ROOT_VIEWS
        raw=base+l.recordBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(raw),l.recordBytes/sizeof(float));
        record.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
#endif
    }
    template<class... Args>
    __aicore__ inline void Multiply(Args... args) {
#ifdef C32_CUBE_ROOT_VIEWS
        cube.Multiply<true>(args...,&record,raw);
#else
        cube.Multiply(args...);
#endif
    }
};
__aicore__ inline void WideScoreCube(Cube &cube,const Layout &l,uint64_t base,const FinalizeWorkInputs &x) {
    WideCube native{cube};native.Init(l,base);
    Band bands[6];const uint32_t count=ColumnBands(bands,32,16,0,l.k);
    for(uint32_t index=0;index<count;++index) {
        cube.RetireRecord();const bool safe=cube.BandSafe(x.tail.exchange);
        cube.InvalidateScratch(base,l.inputs);
        if(safe) {
            for(uint32_t kind=0;kind<=2;kind+=2) {
                const auto p=WideProduct(kind,l,base,index%2);
                for(uint32_t j=0;j<Tiles(p);++j) {const auto t=GetTile(p,j);
                    native.Multiply(t.mp,t.np,Pad8(p.k),p.a.rowStride==1,p.b.rowStride==1,&p,t.row,t.col,true,false,true);}
            }
            const auto a=WideProduct(1,l,base,index%2),b=WideProduct(3,l,base,index%2);
            for(uint32_t j=0;j<Tiles(a);++j) {const auto t=GetTile(a,j);
                native.Multiply(t.mp,t.np,Pad8(a.k),true,false,&a,t.row,t.col,true,false,false);
                native.Multiply(t.mp,t.np,Pad8(b.k),true,false,&b,t.row,t.col,true,true,true);}
            const auto p=WideProduct(4,l,base,index%2);const auto t=GetTile(p,0);
            native.Multiply(t.mp,t.np,Pad8(p.k),false,true,&p,0,0,true,false,true);
            AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(SCORE_NATIVE_READY);
        }
        cube.RetireRecord();
#ifdef C32_SCORE_RESIDENT
        if((l.k==128 || l.k==256) && !safe) {
            cube.RetireRecord(); // both K64 stores before K32-panel fallback
            cube.RetireRecord(); // both K32-panel stores before K64 reload
        }
#endif
    }
    cube.RetireRecord(); // final merge; earlier merges precede slot reuse
}
template<uint32_t Width,bool Resident=false,bool Exponent=false>
__aicore__ inline void WideScoreVectorColumns(MatrixVector &vector,AscendC::LocalTensor<float> scratch,
    const Layout &l,uint64_t base,const FinalizeWorkInputs &x) {
    WideVector<Width,Resident,Exponent> wide;wide.Init(scratch,l,base,x);wide.Gradients(l,base,false);
    Band bands[6];const uint32_t count=ColumnBands(bands,32,16,0,l.k);
    if constexpr(Resident) {
        for(uint32_t index=0;index<count;++index) {
            const auto b=bands[index];const bool safe=wide.Prepare(l,base,x,b,index%2);
            if(safe)AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(SCORE_NATIVE_READY);
            WideReady();
            if(safe)wide.Merge(l,base,x,b,index%2);
            else {
                wide.Gradients(l,base,true);WideReady();
                DirectScore score;score.Init(scratch);
                DirectScoreInputs s{x.direct.q,x.direct.k,x.direct.g,x.ds,
                    {base+l.Offset(Score::Dl),64,1},{base+l.Offset(Key::Dq),l.kp,1},
                    {base+l.Offset(Key::Dk),l.kp,1},{base+l.Offset(Key::Dg),l.kp,1},
                    x.direct.beta,x.direct.betaPartial,32,0,0,x.direct.exponentDerivative,true};
                s.queryStart=b.query;s.queryRows=16;s.keyStart=b.key;s.keyRows=16;
                for(uint32_t col=0;col<l.k;col+=64) {
                    s.columns=l.k-col<64?l.k-col:64;s.columnStart=col;score.Run(s);
                }
                WideReady();wide.Gradients(l,base,false);
            }
        }
        wide.Gradients(l,base,true);WideReady();return;
    }
    bool safe=wide.Prepare(l,base,x,bands[0],0);
    for(uint32_t index=0;index<count;++index) {
        const auto b=bands[index];
        if(safe)AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(SCORE_NATIVE_READY);
        WideReady();
        bool nextSafe=false;
        if(index+1<count)nextSafe=wide.Prepare(l,base,x,bands[index+1],(index+1)%2);
        if(safe)wide.Merge(l,base,x,b,index%2);
        else {
            DirectScore score;score.Init(scratch);
            DirectScoreInputs s{x.direct.q,x.direct.k,x.direct.g,x.ds,
                {base+l.Offset(Score::Dl),64,1},{base+l.Offset(Key::Dq),l.kp,1},
                {base+l.Offset(Key::Dk),l.kp,1},{base+l.Offset(Key::Dg),l.kp,1},
                x.direct.beta,x.direct.betaPartial,32,0,0,x.direct.exponentDerivative,true};
            s.queryStart=b.query;s.queryRows=16;s.keyStart=b.key;s.keyRows=16;
            // The protected implementation has K64-panel UB ownership.
            for(uint32_t col=0;col<l.k;col+=64) {
                s.columns=l.k-col<64?l.k-col:64;s.columnStart=col;score.Run(s);
            }
        }
        safe=nextSafe;
    }
    WideReady();
    (void)vector;
}
__aicore__ inline void WideScoreVector(MatrixVector &vector,AscendC::LocalTensor<float> scratch,
    const Layout &l,uint64_t base,const FinalizeWorkInputs &x) {
#ifdef C32_SCORE_RESIDENT
#ifdef C32_SCORE_EXP_RESIDENT
    if(l.k==128 || l.k==256) {WideScoreVectorColumns<64,true,true>(vector,scratch,l,base,x);return;}
#else
    if(l.k==128 || l.k==256) {WideScoreVectorColumns<64,true>(vector,scratch,l,base,x);return;}
#endif
#endif
    if(l.k>=128)WideScoreVectorColumns<64>(vector,scratch,l,base,x);
    else WideScoreVectorColumns<32>(vector,scratch,l,base,x);
}
} // namespace KDA::Arch22::Fused32::BackwardPipeline
