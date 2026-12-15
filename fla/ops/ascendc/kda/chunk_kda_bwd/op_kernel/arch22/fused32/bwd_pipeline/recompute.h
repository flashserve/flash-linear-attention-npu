#pragma once
#include "saved.h"
#include "../softplus.h"
namespace KDA::Arch22::Fused32::BackwardPipeline {
// All operands and outputs here are FP32 internal caches. Restrict native
// writeback to full MMAD tiles: padded tail writes must never reach public or
// densely packed rebuild caches. Both engines choose the same transport.
__aicore__ inline bool RebuildNative(const Product *p,uint32_t count) {
    // Isolation fallback: the public repeated-launch FP32-gate case exposed
    // an L0B conflict in the native writeback loop. Keep both engines on the
    // existing result-credit transport until the bank lifetime is proven.
#ifndef C32_REBUILD_NATIVE_PROBE
    return false; // Production remains frozen; explicit isolated probe only.
#endif
    if(!count)return false;
    for(uint32_t i=0;i<count;++i)
        if(!DirectOperand(p[i]) || p[i].epilogue!=Epilogue::Assign ||
           p[i].m%16 || p[i].n%16 || p[i].out.colStride!=1 ||
           p[i].out.rowStride<p[i].n || p[i].out.rowStride%8 || p[i].out.address%32)
            return false;
    return true;
}
__aicore__ inline void RebuildCubeStage(Cube &cube,const Product *p,uint32_t count,uint64_t base,uint64_t bytes) {
    if(!RebuildNative(p,count)){CubeStage(cube,p,count,base,bytes);return;}
    cube.InvalidateScratch(base,bytes);
    for(uint32_t i=0;i<count;++i)for(uint32_t j=0;j<Tiles(p[i]);++j) {
        const auto t=GetTile(p[i],j);
        cube.Multiply(t.mp,t.np,Pad8(p[i].k),p[i].a.rowStride==1,p[i].b.rowStride==1,
                      &p[i],t.row,t.col,true);
    }
    AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(SCORE_NATIVE_READY);
    cube.RetireRecord();
}
__aicore__ inline void RebuildVectorStage(MatrixVector &vector,const Product *p,uint32_t count) {
    if(!RebuildNative(p,count)){vector.RunStage(p,count,true);return;}
    AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(SCORE_NATIVE_READY);
    Publish();
}
// One head owner rebuilds one sequence, then consumes it in reverse. Every
// barrier is between that owner's Cube and two Vector lanes only.
class RebuildVector {
    using F=AscendC::LocalTensor<float>;
    F s_;
public:
    __aicore__ inline void Init(F s){s_=s;}
    __aicore__ inline void Ready(){
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    }
    __aicore__ inline void Free(){
        using namespace AscendC;
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    template<class T>
    __aicore__ inline void Read(F dst,Matrix src,uint32_t row,uint32_t col,uint32_t rows,uint32_t width) {
        using namespace AscendC;
        GlobalTensor<T> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(src.address));
        gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        constexpr uint32_t block=32/sizeof(T);
        const uint32_t padded=(width+block-1)/block*block;
        auto raw=s_[8192].ReinterpretCast<T>();
        DataCopyExtParams cp{uint16_t(rows),uint32_t(width*sizeof(T)),uint32_t((src.rowStride-width)*sizeof(T)),(32-padded)/block,0};
        DataCopyPadExtParams<T> pad{true,0,uint8_t(padded-width),T(0)};
        DataCopyPad(raw,gm[uint64_t(row)*src.rowStride+col],cp,pad);Ready();
        if constexpr(sizeof(T)==4)Adds(dst,s_[8192],0.f,rows*32);
        else Cast(dst,raw,RoundMode::CAST_NONE,rows*32);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
    __aicore__ inline void Write(F src,Matrix dst,uint32_t row,uint32_t col,uint32_t rows,uint32_t width) {
        using namespace AscendC;
        GlobalTensor<float> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dst.address));
        gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyExtParams cp{uint16_t(rows),width*4,(32-Pad8(width))/8,(dst.rowStride-width)*4,0};
        DataCopyPad(gm[uint64_t(row)*dst.rowStride+col],src,cp);
    }
    template<class GateT,class B>
    __aicore__ inline void GateAndFactors(const Views<B> &view,const Saved::Chunk &x) {
        using namespace AscendC;
        const auto &c=view.c;const auto &p=view.plan;const auto &r=p.records.record;
        const uint64_t record=view.base+p.records.Record(x.scan);
        const Matrix q{record+r.Offset(Saved::Key::Qhat),r.paddedK,1};
        const Matrix k{record+r.Offset(Saved::Key::Khat),r.paddedK,1};
        const auto gate=view.Derived(view.b.G,x.token,c.keys,p.rebuildG);
        const auto qg=view.Derived(view.b.qg,x.token,c.keys,p.rebuildQg);
        const auto kg=view.Derived(view.b.kg,x.token,c.keys,p.rebuildKg);
        auto g=s_,a=s_[1024],z=s_[2048],qv=s_[3072],kv=s_[4096],temp=s_[5120],bias=s_[6144],scalar=s_[6208];
        float alpha=1.f;
        if(c.gateMode && view.b.aLog) {
            Read<float>(scalar,{reinterpret_cast<uint64_t>(view.b.aLog)+view.head*4,1,1},0,0,1,1);
            Exp(scalar,scalar,1);
            SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);alpha=scalar.GetValue(0);
        }
        for(uint32_t col=GetSubBlockIdx()*32;col<c.keys;col+=64) {
            const uint32_t n=c.keys-col<32?c.keys-col:32;Free();
            if(!c.gateMode)Read<float>(g,view.CacheView(view.b.G,x.token,c.keys),0,col,x.rows,n);
            else {
                const Matrix raw{reinterpret_cast<uint64_t>(view.b.g)+view.Input(x.token,c.keys,c.gateTimeMajor)*sizeof(GateT),c.gateTimeMajor?c.heads*c.keys:c.keys,1};
                Read<GateT>(g,raw,0,col,x.rows,n);
                if(view.b.bias) {
                    Read<float>(bias,{reinterpret_cast<uint64_t>(view.b.bias)+uint64_t(view.head)*c.keys*4,c.keys,1},0,col,1,n);
                    Add(g,g,bias,uint64_t(32),uint8_t(x.rows),{1,1,1,4,4,0});PipeBarrier<PIPE_V>();
                }
                if(c.gateMode==2) {
                    Muls(g,g,alpha,x.rows*32);PipeBarrier<PIPE_V>();
                    Abs(a,g,x.rows*32);Mins(z,g,0.f,x.rows*32);PipeBarrier<PIPE_V>();
                    Muls(a,a,-1.f,x.rows*32);PipeBarrier<PIPE_V>();
                    Exp(a,a,x.rows*32);Exp(z,z,x.rows*32);PipeBarrier<PIPE_V>();
                    Adds(a,a,1.f,x.rows*32);PipeBarrier<PIPE_V>();
                    Div(g,z,a,x.rows*32);PipeBarrier<PIPE_V>();Muls(g,g,c.lowerBound,x.rows*32);
                } else {
                    Abs(a,g,x.rows*32);PipeBarrier<PIPE_V>();Muls(a,a,-1.f,x.rows*32);PipeBarrier<PIPE_V>();
                    Exp(a,a,x.rows*32);PipeBarrier<PIPE_V>();Adds(z,a,1.f,x.rows*32);PipeBarrier<PIPE_V>();
                    Ln(z,z,x.rows*32);PipeBarrier<PIPE_V>();CorrectSmallLog1p(z,a,x.rows*32);
                    Maxs(g,g,0.f,x.rows*32);PipeBarrier<PIPE_V>();Add(g,g,z,x.rows*32);PipeBarrier<PIPE_V>();
                    Muls(g,g,-alpha,x.rows*32);
                }
                PipeBarrier<PIPE_V>();
                if(c.useExp2){Muls(g,g,1.4426950408889634f,x.rows*32);PipeBarrier<PIPE_V>();}
                for(uint32_t row=1;row<x.rows;++row){Add(g[row*32],g[row*32],g[(row-1)*32],32);PipeBarrier<PIPE_V>();}
            }
            Write(g,gate,0,col,x.rows,n);Free();
            Read<float>(qv,q,0,col,x.rows,n);Read<float>(kv,k,0,col,x.rows,n);
            Sub(a,g[(x.rows-1)*32],g,uint64_t(32),uint8_t(x.rows),{1,1,1,4,0,4});
            Adds(temp,g,0.f,x.rows*32);PipeBarrier<PIPE_V>();
            if(c.useExp2){Muls(a,a,.6931471805599453f,x.rows*32);Muls(temp,temp,.6931471805599453f,x.rows*32);PipeBarrier<PIPE_V>();}
            Exp(a,a,x.rows*32);Exp(temp,temp,x.rows*32);PipeBarrier<PIPE_V>();
            Mul(qv,qv,temp,x.rows*32);Mul(kv,kv,a,x.rows*32);PipeBarrier<PIPE_V>();
            Write(qv,qg,0,col,x.rows,n);Write(kv,kg,0,col,x.rows,n);Free();
        }
    }
    __aicore__ inline void Difference(Matrix out,Matrix u,uint32_t rows,uint32_t width) {
        using namespace AscendC;
        for(uint32_t col=GetSubBlockIdx()*32;col<width;col+=64) {
            const uint32_t n=width-col<32?width-col:32;Free();
            Read<float>(s_,out,0,col,rows,n);Read<float>(s_[1024],u,0,col,rows,n);
            Sub(s_,s_[1024],s_,rows*32);PipeBarrier<PIPE_V>();Write(s_,out,0,col,rows,n);Free();
        }
    }
    __aicore__ inline void State(Matrix old,Matrix term,Matrix next,Matrix gate,uint32_t rows,uint32_t k,uint32_t v,bool vf,bool exp2) {
        if(vf){old=old.T();next=next.T();}
        WideStateMerge wide;wide.Init(s_);wide.Run<false>(old,term,{},next,gate,rows,k,v,vf,exp2,1.f);
    }
};

template<class DataT,class GateT,class BetaT>
struct RebuildSequence {
    template<class B>
    __aicore__ inline void Products(Product (&p)[4],const Views<B>&v,const Saved::Chunk &x) const {
        const auto &c=v.c;const auto &l=v.plan.finalize;
        const uint64_t f=v.base+v.plan.finalizeOffset;
        const auto w=v.Derived(v.b.w,x.token,c.keys,v.plan.rebuildW);
        const Matrix u{v.base+v.plan.rebuildU,c.values,1};
        const auto vn=v.Derived(v.b.vn,x.token,c.values,v.plan.rebuildVn);
        const auto kg=v.Derived(v.b.kg,x.token,c.keys,v.plan.rebuildKg);
        const Matrix term{v.base+v.plan.records.Record(0)+v.plan.records.record.Offset(Saved::State::TermQ),c.stateVFirst?v.plan.records.record.paddedK:v.plan.records.record.paddedV,1};
        p[0]={v.CacheView(v.b.akk,x.token,32),{f+l.Offset(Key::Rk),l.kp,1},w,x.rows,c.keys,x.rows,Epilogue::Assign};
        p[1]={p[0].a,{f+l.Offset(Value::Rv),l.vp,1},u,x.rows,c.values,x.rows,Epilogue::Assign};
        p[2]={w,v.H(x),vn,x.rows,c.values,c.keys,Epilogue::Assign};
        if(c.stateVFirst)p[3]={vn.T(),kg,term,c.values,c.keys,x.rows,Epilogue::Assign};
        else p[3]={kg.T(),vn,term,c.keys,c.values,x.rows,Epilogue::Assign};
    }
    template<class B>
    __aicore__ inline void CubeSequence(Cube &cube,const Views<B>&v,const Sequence&seq,uint32_t) const {
        const uint32_t count=Saved::ChunkCount(seq.length);if(!count)return;
        cube.RetireRecord();
        for(uint32_t i=0;i<count;++i) {
            auto x=Saved::Resolve(seq.start,seq.length,seq.firstChunk,count-1-i);
            cube.RetireRecord();cube.RetireRecord();
            Product p[4];Products(p,v,x);RebuildCubeStage(cube,p,2,v.base,v.plan.bytes);
            RebuildCubeStage(cube,p+2,1,v.base,v.plan.bytes);cube.RetireRecord();
            RebuildCubeStage(cube,p+3,1,v.base,v.plan.bytes);cube.RetireRecord();
        }
    }
    template<class B>
    __aicore__ inline void VectorSequence(MatrixVector &vector,AscendC::LocalTensor<float> scratch,const Views<B>&v,const Sequence&seq,uint32_t sequence) const {
        const uint32_t count=Saved::ChunkCount(seq.length);if(!count)return;
        const auto &c=v.c;const auto &r=v.plan.records.record;
        IO io;io.Init(vector.OperandScratch());RebuildVector rv;rv.Init(scratch);
        auto first=Saved::Resolve(seq.start,seq.length,seq.firstChunk,count-1);
        Matrix h=v.H(first);if(c.stateVFirst)h=h.T();
        const uint32_t height=c.stateVFirst?c.values:c.keys,width=c.stateVFirst?c.keys:c.values;
        io.Copy<float>(h,{reinterpret_cast<uint64_t>(v.b.h0)+(uint64_t(sequence)*c.heads+v.head)*c.keys*c.values*4,width,1},height,width,!v.b.h0);Publish();
        for(uint32_t i=0;i<count;++i) {
            auto x=Saved::Resolve(seq.start,seq.length,seq.firstChunk,count-1-i);
            LoadChunk<DataT,BetaT,B>{vector.OperandScratch(),v,x,true}();
            rv.template GateAndFactors<GateT>(v,x);Publish();
            const uint64_t record=v.base+v.plan.records.Record(x.scan);
            vector.template Prepare<DataT>(v.plan.finalize,v.base+v.plan.finalizeOffset,x.rows,
                {record+r.Offset(Saved::Key::Khat),r.paddedK,1},v.Derived(v.b.G,x.token,c.keys,v.plan.rebuildG),
                {reinterpret_cast<uint64_t>(v.b.v)+v.Input(x.token,c.values,c.timeMajor)*sizeof(DataT),c.timeMajor?c.heads*c.values:c.values,1},record+r.small,c.useExp2);
            Product p[4];Products(p,v,x);RebuildVectorStage(vector,p,2);RebuildVectorStage(vector,p+2,1);
            rv.Difference(p[2].out,p[1].out,x.rows,c.values);Publish();RebuildVectorStage(vector,p+3,1);
            Matrix next{v.base+v.plan.terminal,c.stateVFirst?1U:r.paddedV,c.stateVFirst?r.paddedK:1U};
            if(i+1<count)next=v.H(Saved::Resolve(seq.start,seq.length,seq.firstChunk,count-2-i));
            rv.State(v.H(x),p[3].out,next,v.Derived(v.b.G,x.token,c.keys,v.plan.rebuildG),x.rows,c.keys,c.values,c.stateVFirst,c.useExp2);Publish();
        }
    }
};
template<class DataT,class GateT,class BetaT,class B>
__aicore__ inline void RunRecompute(const B&b,const Config&c,const Plan&p,uint32_t blocks) {
    RunSaved<DataT,GateT,BetaT>(b,c,p,blocks,RebuildSequence<DataT,GateT,BetaT>{});
}
} // namespace KDA::Arch22::Fused32::BackwardPipeline
