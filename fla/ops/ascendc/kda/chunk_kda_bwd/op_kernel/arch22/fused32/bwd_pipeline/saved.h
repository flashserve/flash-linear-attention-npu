// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "layout.h"
#include "io.h"
#include "dhu.h"
#include "finalize_stages.h"

namespace KDA::Arch22::Fused32::BackwardPipeline {
template<class B>
__aicore__ inline void StageStamp(const B &b,const Config &c,uint32_t head,
                                 const Saved::Chunk &x,uint32_t stage) {
#ifdef C32_STAGE_TIMING
    if(AscendC::GetSubBlockIdx()==0 && b.o) {
        AscendC::GlobalTensor<uint64_t> stamps;
        stamps.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(b.o));
        const uint64_t index=(uint64_t(head)*c.chunks+x.globalChunk)*16+stage;
        stamps.SetValue(index,uint64_t(AscendC::GetSystemCycle()));
        AscendC::DataCacheCleanAndInvalid<uint64_t,AscendC::CacheLine::SINGLE_CACHE_LINE>(stamps[index]);
    }
#else
    (void)b;(void)c;(void)head;(void)x;(void)stage;
#endif
}
template<class B>
struct PhaseClock {
    const B &b; const Config &c; uint32_t head; Saved::Chunk chunk;
    __aicore__ inline void operator()(uint32_t stage) const {StageStamp(b,c,head,chunk,stage);}
};
template<class Buffers>
struct Views {
    Buffers b;
    Config c;
    Plan plan;
    uint64_t base;
    uint32_t head;
    __aicore__ inline uint64_t Cache(uint64_t token,uint32_t width) const {
        const uint64_t batch=c.packed?0:token/c.tokens,t=c.packed?token:token%c.tokens;
        return ((batch*c.heads+head)*c.tokens+t)*width;
    }
    __aicore__ inline uint64_t Input(uint64_t token,uint32_t width,bool timeMajor) const {
        return timeMajor?(token*c.heads+head)*width:Cache(token,width);
    }
    __aicore__ inline Matrix CacheView(GM_ADDR address,uint64_t token,uint32_t width) const {
        return {reinterpret_cast<uint64_t>(address)+Cache(token,width)*4,width,1};
    }
    __aicore__ inline Matrix Derived(GM_ADDR address,uint64_t token,uint32_t width,uint64_t offset) const {
        return c.recompute?Matrix{base+offset+token*width*4,width,1}:CacheView(address,token,width);
    }
    __aicore__ inline Matrix State(uint32_t scan) const {
        const auto &r=plan.records.record;
        return {base+plan.records.Record(scan)+r.Offset(Saved::State::Dnext),
                 c.stateVFirst?1U:r.paddedV,c.stateVFirst?r.paddedK:1U};
    }
    __aicore__ inline Matrix H(const Saved::Chunk &x) const {
        if(c.recompute)return {base+plan.tape+x.globalChunk*plan.records.record.stateBytes,
            c.stateVFirst?1U:plan.records.record.paddedV,c.stateVFirst?plan.records.record.paddedK:1U};
        return {reinterpret_cast<uint64_t>(b.h)+(x.globalChunk*c.heads+head)*c.keys*c.values*4,
                 c.stateVFirst?1U:c.values,c.stateVFirst?c.keys:1U};
    }
    template<class DataT>
    __aicore__ inline PrepareInputs Prepare(const Saved::Chunk &x) const {
        return {CacheView(b.aqk,x.token,32),Derived(b.vn,x.token,c.values,plan.rebuildVn),
            {reinterpret_cast<uint64_t>(b.dO)+(x.token*c.heads+head)*c.values*sizeof(DataT),c.heads*c.values,1},
            H(x),x.rows,c.keys,c.values,x.scan,c.scale,PaddedSingle(x.rows,c.keys,c.values)};
    }
    __aicore__ inline DhuInputs Dhu(const Saved::Chunk &x,uint32_t count) const {
        const auto &g=plan.records;const auto &r=g.record;
        const uint64_t record=base+g.Record(x.scan);
        const Matrix grad{record+r.Offset(Saved::Value::Do),r.paddedV,1};
        const Matrix local{record+r.Offset(Saved::Value::Du),r.paddedV,1};
        Matrix dest=State(x.scan+1);
        if(x.scan+1==count)dest={base+plan.terminal,c.stateVFirst?1U:r.paddedV,c.stateVFirst?r.paddedK:1U};
        return {Derived(b.kg,x.token,c.keys,plan.rebuildKg),Derived(b.qg,x.token,c.keys,plan.rebuildQg),Derived(b.w,x.token,c.keys,plan.rebuildW),
            Derived(b.G,x.token,c.keys,plan.rebuildG),grad,local,State(x.scan),dest,x.rows,c.keys,c.values,x.scan,
            c.scale,bool(c.useExp2),bool(c.stateVFirst),PaddedSingle(x.rows,c.keys,c.values)};
    }
    template<class DataT,class GateT,class BetaT>
    __aicore__ inline FinalizeWorkInputs Finalize(const Saved::Chunk &x) const {
        const auto &r=plan.records.record;const uint64_t record=base+plan.records.Record(x.scan);
        const Matrix q{record+r.Offset(Saved::Key::Qhat),r.paddedK,1};
        const Matrix k{record+r.Offset(Saved::Key::Khat),r.paddedK,1};
        const Matrix gate=Derived(b.G,x.token,c.keys,plan.rebuildG),h=H(x),next=State(x.scan);
        const uint64_t beta=record+r.small;
        const Matrix value{reinterpret_cast<uint64_t>(b.v)+Input(x.token,c.values,c.timeMajor)*sizeof(DataT),
                           c.timeMajor?c.heads*c.values:c.values,1};
        FinalizeWorkInputs f{};
        f.products={{record+r.Offset(Saved::Value::Du),r.paddedV,1},h,next,
                    Derived(b.vn,x.token,c.values,plan.rebuildVn),CacheView(b.akk,x.token,32)};
        f.direct={q,k,gate,{record+r.Offset(Saved::Key::Dq),r.paddedK,1},value,h,next,
            {reinterpret_cast<uint64_t>(b.dv)+Input(x.token,c.values,c.timeMajor)*sizeof(DataT),value.rowStride,1},
            beta,base+plan.betaPartial,x.rows,c.scale,c.useExp2?.6931471805599453f:1.f};
        const uint32_t ks=c.timeMajor?c.heads*c.keys:c.keys;
        const uint32_t gs=c.gateTimeMajor?c.heads*c.keys:c.keys;
        const uint32_t bs=c.betaTimeMajor?c.heads:1;
        f.tail={q,k,gate,
            {reinterpret_cast<uint64_t>(b.g)+Input(x.token,c.keys,c.gateTimeMajor)*sizeof(GateT),gs,1},
            {beta,1,1},CacheView(b.qr,x.token,1),CacheView(b.kr,x.token,1),
            {reinterpret_cast<uint64_t>(b.dq)+Input(x.token,c.keys,c.timeMajor)*sizeof(DataT),ks,1},
            {reinterpret_cast<uint64_t>(b.dk)+Input(x.token,c.keys,c.timeMajor)*sizeof(DataT),ks,1},
            {reinterpret_cast<uint64_t>(b.dg)+Input(x.token,c.keys,c.gateTimeMajor)*sizeof(GateT),gs,1},
            {reinterpret_cast<uint64_t>(b.db)+Input(x.token,1,c.betaTimeMajor)*sizeof(BetaT),bs,1},
            b.bias?reinterpret_cast<uint64_t>(b.bias)+uint64_t(head)*c.keys*4:0,
            b.aLog?reinterpret_cast<uint64_t>(b.aLog)+head*4:0,
            base+plan.betaPartial,base+plan.exchange,base+plan.parameter,
            x.rows,c.normalize,c.gateMode,c.betaMode,c.useExp2,c.lowerBound};
        f.ds={record+r.Offset(Saved::Score::Ds),32,1};return f;
    }
};

template<class DataT,class BetaT,class B>
struct LoadChunk {
    static constexpr bool ACTIVE=true;
    AscendC::LocalTensor<float> scratch;
    Views<B> view;
    Saved::Chunk chunk;
    bool rebuilding=false;
    __aicore__ inline void operator()() {
        const auto &c=view.c;const auto &r=view.plan.records.record;
        const uint64_t record=view.base+view.plan.records.Record(chunk.scan);
        IO io;io.Init(scratch);
        const Matrix q{record+r.Offset(Saved::Key::Qhat),r.paddedK,1};
        const Matrix k{record+r.Offset(Saved::Key::Khat),r.paddedK,1};
        if(c.normalize) {
            io.Copy<float>(q,view.CacheView(view.b.qhat,chunk.token,c.keys),chunk.rows,c.keys);
            io.Copy<float>(k,view.CacheView(view.b.khat,chunk.token,c.keys),chunk.rows,c.keys);
        } else {
            const uint64_t offset=view.Input(chunk.token,c.keys,c.timeMajor)*sizeof(DataT);
            const uint32_t stride=c.timeMajor?c.heads*c.keys:c.keys;
            io.Copy<DataT>(q,{reinterpret_cast<uint64_t>(view.b.q)+offset,stride,1},chunk.rows,c.keys);
            io.Copy<DataT>(k,{reinterpret_cast<uint64_t>(view.b.k)+offset,stride,1},chunk.rows,c.keys);
        }
        const Matrix be{record+r.small,1,1};
        if(c.betaMode)io.Copy<float>(be,view.CacheView(view.b.be,chunk.token,1),chunk.rows,1);
        else io.Copy<BetaT>(be,{reinterpret_cast<uint64_t>(view.b.beta)+
            view.Input(chunk.token,1,c.betaTimeMajor)*sizeof(BetaT),c.betaTimeMajor?c.heads:1,1},chunk.rows,1);
        PromoteGradient<DataT>(scratch,view.base,view.plan.records,view.template Prepare<DataT>(chunk));
        if(!rebuilding && PaddedSingle(chunk.rows,c.keys,c.values)) {
            io.Copy<float>({record+r.Offset(Saved::Value::Do)+r.paddedV*4,r.paddedV,1},{},15,c.values,true);
            const Matrix aqk{record+r.Offset(Saved::Score::Aqk),32,1};
            io.Copy<float>(aqk,{},16,8,true);
            io.Copy<float>(aqk,view.CacheView(view.b.aqk,chunk.token,32),1,1);
            const Matrix kg{record+r.Offset(Saved::Key::Kg),r.paddedK,1};
            io.Copy<float>({kg.address+r.paddedK*4,r.paddedK,1},{},15,c.keys,true);
            io.Copy<float>(kg,view.Derived(view.b.kg,chunk.token,c.keys,view.plan.rebuildKg),1,c.keys);
        }
    }
};
struct UpdateStateCallback {
    static constexpr bool ACTIVE=true;
    AscendC::LocalTensor<float> scratch;
    uint64_t base;
    Saved::GroupLayout group;
    DhuInputs inputs;
    __aicore__ inline void operator()() {
        StateUpdate update;update.Init(scratch);update.Run(base,group,inputs);
    }
};
template<class DataT>
struct FactorCallback {
    static constexpr bool ACTIVE=true;
    MatrixVector *vector;
    KDA::Arch22::Pipeline64::Layout layout;
    uint64_t record;
    FinalizeWorkInputs x;
    __aicore__ inline void operator()() {
        if(x.direct.rows==1) {
            if(SingleRowDirect(layout))PrepareSingleRow(*vector,layout,record,x);
            return;
        }
        vector->template Prepare<DataT,false>(layout,record,x.direct.rows,x.direct.k,x.direct.g,
            x.direct.value,x.direct.beta,x.tail.useExp2);
    }
};
__aicore__ inline void CubeStage(Cube &cube,const Product *p,uint32_t count,uint64_t base,uint64_t bytes) {
    cube.InvalidateScratch(base,bytes);
    for(uint32_t i=0;i<count;++i)for(uint32_t j=0;j<Tiles(p[i]);++j) {
        const auto t=GetTile(p[i],j);
        cube.Multiply(t.mp,t.np,Pad8(p[i].k),p[i].a.rowStride==1,p[i].b.rowStride==1,
                      DirectOperand(p[i])?&p[i]:nullptr,t.row,t.col);
    }
    cube.RetireRecord();
}
__aicore__ inline void Publish() {
    AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(Saved::RETIRE_READY);
    AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(Saved::RETIRE_ACK);
}
__aicore__ inline Sequence Metadata(GM_ADDR data,uint32_t seq,uint32_t deviceCuMode=0) {
    const __gm__ int64_t *p=reinterpret_cast<__gm__ int64_t*>(data);
    if(!deviceCuMode) {
        p+=uint64_t(seq)*3;
        return {p[0],p[1],p[2]};
    }
    int64_t firstChunk=0;
    for(uint32_t k=0;k<seq;++k) {
        const int64_t len=p[k+1]-p[k];
        if(len>0)firstChunk+=(len+31)/32;
    }
    const int64_t start=p[seq];
    const int64_t len=p[seq+1]-start;
    return {start,len,firstChunk};
}

// Persistent head owner: each head's sequence and parameter reduction stays in
// one workgroup. No cross-workgroup barrier, atomic sum or extra launch.
struct NoRebuild {
    template<class... T> __aicore__ inline void CubeSequence(T&&...) const {}
    template<class... T> __aicore__ inline void VectorSequence(T&&...) const {}
};
template<class DataT,class GateT,class BetaT,class B,class Rebuilder=NoRebuild>
__aicore__ inline void RunSaved(const B &b,const Config &c,const Plan &plan,uint32_t blocks,Rebuilder rebuild={}) {
    using namespace AscendC;
    uint32_t block=GetBlockIdx();if ASCEND_IS_AIV {block/=GetSubBlockNum();}
    GM_ADDR workspace=b.workspace+uint64_t(block)*plan.bytes;
    const uint64_t base=reinterpret_cast<uint64_t>(workspace);
    const auto &g=plan.records;const auto &r=g.record;
    if ASCEND_IS_AIC {
        Cube cube;cube.Init(workspace+g.inputs,workspace+g.results,0,0,true);
        for(uint32_t head=block;head<c.heads;head+=blocks) {
            Views<B> view{b,c,plan,base,head};cube.RetireRecord(); // parameter zero
            for(uint32_t s=0;s<c.sequences;++s) {
                const auto seq=Metadata(b.sequenceMetadata,s,c.deviceCuMode);const uint32_t count=Saved::ChunkCount(seq.length);
                rebuild.CubeSequence(cube,view,seq,s);
                cube.RetireRecord(); // terminal initialization, including empty sequence
                if(count) {
                    auto x=Saved::Resolve(seq.start,seq.length,seq.firstChunk,0);
                    cube.RetireRecord();Product p[4];PrepareProducts(*reinterpret_cast<Product(*)[3]>(p),base,g,view.template Prepare<DataT>(x));
                    CubeStage(cube,p,3,base,plan.bytes);
                    for(uint32_t scan=0;scan<count;++scan) {
                        x=Saved::Resolve(seq.start,seq.length,seq.firstChunk,scan);
                        Product d[3];DhuProducts(d,base,g,view.Dhu(x,count));
                        CubeStage(cube,d,1,base,plan.bytes); // next Load callback finishes at this boundary
                        uint32_t n=0;
                        if(scan+1<count) {
                            auto next=Saved::Resolve(seq.start,seq.length,seq.firstChunk,scan+1);
                            PrepareProducts(*reinterpret_cast<Product(*)[3]>(p),base,g,view.template Prepare<DataT>(next));n=3;
                        }
                        if(x.rows!=1)p[n++]=d[1];CubeStage(cube,p,n,base,plan.bytes);
                        CubeStage(cube,d+2,x.rows==1?0:1,base,plan.bytes); // previous F factor callback finishes
                        if(scan) {
                            auto old=Saved::Resolve(seq.start,seq.length,seq.firstChunk,scan-1);
                            auto f=view.template Finalize<DataT,GateT,BetaT>(old);
                            FinalizeCube<true>(cube,workspace+plan.finalizeOffset,plan.finalize,f);
                        }
                        cube.RetireRecord(); // state update or F parameter accumulation
                    }
                    auto last=Saved::Resolve(seq.start,seq.length,seq.firstChunk,count-1);
                    auto f=view.template Finalize<DataT,GateT,BetaT>(last);
                    FinalizeCube(cube,workspace+plan.finalizeOffset,plan.finalize,f);
                    cube.RetireRecord();
                }
                cube.RetireRecord(); // dh0 write
            }
            cube.RetireRecord(); // final parameter outputs
        }
        cube.End();
    }
    if ASCEND_IS_AIV {
        MatrixVector vector;vector.Init(workspace+g.inputs,workspace+g.results,0,true);
        TBuf<TPosition::VECCALC> arena;vector.Pipe().InitBuffer(arena,DirectContributions::FLOATS*4);
        auto scratch=arena.Get<float>();IO io;io.Init(vector.OperandScratch());
        for(uint32_t head=block;head<c.heads;head+=blocks) {
            Views<B> view{b,c,plan,base,head};
            io.Copy<float>({base+plan.accumulator,r.paddedK+1,1},{},1,r.paddedK+1,true);Publish();
            for(uint32_t s=0;s<c.sequences;++s) {
                const auto seq=Metadata(b.sequenceMetadata,s,c.deviceCuMode);const uint32_t count=Saved::ChunkCount(seq.length);
                rebuild.VectorSequence(vector,scratch,view,seq,s);
                const uint32_t height=c.stateVFirst?c.values:c.keys,width=c.stateVFirst?c.keys:c.values;
                const uint32_t pitch=c.stateVFirst?r.paddedK:r.paddedV;
                const uint64_t stateOffset=(uint64_t(s)*c.heads+head)*c.keys*c.values*4;
                const uint64_t first=count?view.State(0).address:base+plan.terminal;
                io.Copy<float>({first,pitch,1},{reinterpret_cast<uint64_t>(b.dht)+stateOffset,width,1},height,width,!b.dht);Publish();
                if(count) {
                    auto x=Saved::Resolve(seq.start,seq.length,seq.firstChunk,0);
                    StageStamp(b,c,head,x,8);
                    LoadChunk<DataT,BetaT,B>{vector.OperandScratch(),view,x}();Publish();
                    StageStamp(b,c,head,x,9);
                    Product p[4];PrepareProducts(*reinterpret_cast<Product(*)[3]>(p),base,g,view.template Prepare<DataT>(x));vector.RunStage(p,3,true);
                    StageStamp(b,c,head,x,10);
                    for(uint32_t scan=0;scan<count;++scan) {
                        x=Saved::Resolve(seq.start,seq.length,seq.firstChunk,scan);
                        const auto di=view.Dhu(x,count);Product d[3];DhuProducts(d,base,g,di);
                        StageStamp(b,c,head,x,0);
                        if(scan+1<count) {
                            auto next=Saved::Resolve(seq.start,seq.length,seq.firstChunk,scan+1);
                            vector.RunStage(d,1,true,LoadChunk<DataT,BetaT,B>{vector.OperandScratch(),view,next});
                            StageStamp(b,c,head,x,1);
                            PrepareProducts(*reinterpret_cast<Product(*)[3]>(p),base,g,view.template Prepare<DataT>(next));
                            p[3]=d[1];vector.RunStage(p,x.rows==1?3:4,true);
                        } else {vector.RunStage(d,1,true);StageStamp(b,c,head,x,1);vector.RunStage(d+1,x.rows==1?0:1,true);}
                        StageStamp(b,c,head,x,2);
                        if(scan) {
                            auto old=Saved::Resolve(seq.start,seq.length,seq.firstChunk,scan-1);
                            auto f=view.template Finalize<DataT,GateT,BetaT>(old);
                            FactorCallback<DataT> factors{&vector,plan.finalize,base+plan.finalizeOffset,f};
                            vector.RunStage(d+2,1,true,factors);
                            StageStamp(b,c,head,x,3);
                            UpdateStateCallback update{scratch,base,g,di};
                            FinalizeVector<DataT,GateT,BetaT,true>(vector,scratch,workspace+plan.finalizeOffset,plan.finalize,f,update,PhaseClock<B>{b,c,head,old});
                            io.Accumulate(base+plan.accumulator,base+plan.parameter,r.paddedK+1);
                        } else {
                            vector.RunStage(d+2,x.rows==1?0:1,true);
                            StageStamp(b,c,head,x,3);
                            UpdateStateCallback{scratch,base,g,di}();
                        }
                        StageStamp(b,c,head,x,4);
                        Publish(); // F last consumer completes before its record can wrap
                        StageStamp(b,c,head,x,5);
                    }
                    auto last=Saved::Resolve(seq.start,seq.length,seq.firstChunk,count-1);
                    auto f=view.template Finalize<DataT,GateT,BetaT>(last);
                    FinalizeVector<DataT,GateT,BetaT>(vector,scratch,workspace+plan.finalizeOffset,plan.finalize,f,NoStageCallback{},PhaseClock<B>{b,c,head,last});
                    StageStamp(b,c,head,last,6);
                    io.Accumulate(base+plan.accumulator,base+plan.parameter,r.paddedK+1);Publish();
                    StageStamp(b,c,head,last,7);
                }
                if(b.dh0)io.Copy<float>({reinterpret_cast<uint64_t>(b.dh0)+stateOffset,width,1},
                                       {base+plan.terminal,pitch,1},height,width);
                Publish();
            }
            if(c.deviceCuMode) {
                const int64_t actualT=reinterpret_cast<const __gm__ int64_t*>(b.sequenceMetadata)[c.sequences];
                if(actualT>=0 && uint64_t(actualT)<c.tokens) {
                    const uint32_t padRows=uint32_t(c.tokens-uint64_t(actualT));
                    const uint32_t kStride=c.timeMajor?c.heads*c.keys:c.keys;
                    const uint32_t vStride=c.timeMajor?c.heads*c.values:c.values;
                    const uint32_t gStride=c.gateTimeMajor?c.heads*c.keys:c.keys;
                    const uint32_t bStride=c.betaTimeMajor?c.heads:1;
                    if(b.dq)io.template ZeroOut<DataT>(reinterpret_cast<uint64_t>(b.dq)+view.Input(uint64_t(actualT),c.keys,c.timeMajor)*sizeof(DataT),padRows,c.keys,kStride);
                    if(b.dk)io.template ZeroOut<DataT>(reinterpret_cast<uint64_t>(b.dk)+view.Input(uint64_t(actualT),c.keys,c.timeMajor)*sizeof(DataT),padRows,c.keys,kStride);
                    if(b.dv)io.template ZeroOut<DataT>(reinterpret_cast<uint64_t>(b.dv)+view.Input(uint64_t(actualT),c.values,c.timeMajor)*sizeof(DataT),padRows,c.values,vStride);
                    if(b.dg)io.template ZeroOut<GateT>(reinterpret_cast<uint64_t>(b.dg)+view.Input(uint64_t(actualT),c.keys,c.gateTimeMajor)*sizeof(GateT),padRows,c.keys,gStride);
                    if(b.db)io.template ZeroOut<BetaT>(reinterpret_cast<uint64_t>(b.db)+view.Input(uint64_t(actualT),1,c.betaTimeMajor)*sizeof(BetaT),padRows,1,bStride);
                }
            }
            if(b.dbias)io.Copy<float>({reinterpret_cast<uint64_t>(b.dbias)+uint64_t(head)*c.keys*4,c.keys,1},
                                     {base+plan.accumulator,r.paddedK+1,1},1,c.keys);
            if(b.dA)io.Copy<float>({reinterpret_cast<uint64_t>(b.dA)+head*4,1,1},
                                  {base+plan.accumulator+r.paddedK*4,1,1},1,1);
            Publish();
        }
        vector.End();
    }
}
} // namespace KDA::Arch22::Fused32::BackwardPipeline
