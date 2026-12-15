#pragma once
#include "parallel_rebuild.h"
namespace KDA::Arch22::Fused32::BackwardPipeline {
#ifndef C32_REBUILD_PANEL
#define C32_REBUILD_PANEL 32
#endif
template<class DataT,class GateT,class BetaT,uint32_t Panel=C32_REBUILD_PANEL>
struct ShardedRebuildSequence : ParallelRebuildSequence<DataT,GateT,BetaT> {
    static constexpr uint32_t PANEL=Panel;
    static_assert(PANEL==32 || PANEL==64);
    __aicore__ inline Matrix Columns(Matrix x,uint32_t col) const {
        x.address+=uint64_t(col)*x.colStride*4;return x;
    }
    template<class B>
    __aicore__ inline void StateProducts(Product (&p)[2],const Views<B>&local,const Views<B>&owner,
        const Saved::Chunk&x,uint32_t col,uint32_t n) const {
        const auto &c=owner.c;
        const auto w=owner.Derived(owner.b.w,x.token,c.keys,owner.plan.rebuildW);
        const auto kg=owner.Derived(owner.b.kg,x.token,c.keys,owner.plan.rebuildKg);
        const auto vn=Columns(owner.Derived(owner.b.vn,x.token,c.values,owner.plan.rebuildVn),col);
        Matrix term{local.base+local.plan.records.Record(0)+local.plan.records.record.Offset(Saved::State::TermQ),
                    c.stateVFirst?c.keys:n,1};
        p[0]={w,Columns(owner.H(x),col),{local.base+local.plan.rebuildU,n,1},x.rows,n,c.keys,Epilogue::Assign};
        if(c.stateVFirst)p[1]={vn.T(),kg,term,n,c.keys,x.rows,Epilogue::Assign};
        else p[1]={kg.T(),vn,term,c.keys,n,x.rows,Epilogue::Assign};
    }
    template<class B>
    __aicore__ inline void ShardedCube(Cube &cube,const Views<B>&local,const Views<B>&owner,
        const Sequence&seq,uint32_t role,uint32_t groups) const {
        const uint32_t count=Saved::ChunkCount(seq.length);if(!count)return;
        const uint64_t first=local.base-uint64_t(role)*local.plan.bytes;
        for(uint32_t col=role*PANEL;col<owner.c.values;col+=groups*PANEL) {
            const uint32_t n=owner.c.values-col<PANEL?owner.c.values-col:PANEL;
            cube.RetireRecord();
            for(uint32_t i=0;i<count;++i) {
                const auto x=Saved::Resolve(seq.start,seq.length,seq.firstChunk,count-1-i);
                Product p[2];StateProducts(p,local,owner,x,col,n);
                CubeStage(cube,p,1,first,groups*local.plan.bytes);cube.RetireRecord();
                CubeStage(cube,p+1,1,first,groups*local.plan.bytes);cube.RetireRecord();
            }
        }
    }
    template<class B>
    __aicore__ inline void ShardedVector(MatrixVector &vector,AscendC::LocalTensor<float> scratch,
        const Views<B>&local,const Views<B>&owner,const Sequence&seq,uint32_t sequence,
        uint32_t role,uint32_t groups) const {
        const uint32_t count=Saved::ChunkCount(seq.length);if(!count)return;
        const auto &c=owner.c;const auto &r=owner.plan.records.record;
        IO io;io.Init(vector.OperandScratch());RebuildVector rv;rv.Init(scratch);
        const uint64_t initial=reinterpret_cast<uint64_t>(owner.b.h0)+
            (uint64_t(sequence)*c.heads+owner.head)*c.keys*c.values*4;
        for(uint32_t col=role*PANEL;col<c.values;col+=groups*PANEL) {
            const uint32_t n=c.values-col<PANEL?c.values-col:PANEL;
            auto h=Columns(owner.H(Saved::Resolve(seq.start,seq.length,seq.firstChunk,count-1)),col);
            if(c.stateVFirst) {
                h=h.T();io.Copy<float>(h,{initial+uint64_t(col)*c.keys*4,c.keys,1},n,c.keys,!owner.b.h0);
            } else io.Copy<float>(h,{initial+uint64_t(col)*4,c.values,1},c.keys,n,!owner.b.h0);
            Publish();
            for(uint32_t i=0;i<count;++i) {
                const auto x=Saved::Resolve(seq.start,seq.length,seq.firstChunk,count-1-i);
                Product p[2];StateProducts(p,local,owner,x,col,n);
                const auto vn=Columns(owner.Derived(owner.b.vn,x.token,c.values,owner.plan.rebuildVn),col);
                vector.RunStage(p,1,true);
                this->DifferenceTo(rv,scratch,vn,p[0].out,x.rows,n);Publish();
                vector.RunStage(p+1,1,true);
                Matrix next{owner.base+owner.plan.terminal,c.stateVFirst?1U:r.paddedV,c.stateVFirst?r.paddedK:1U};
                if(i+1<count)next=owner.H(Saved::Resolve(seq.start,seq.length,seq.firstChunk,count-2-i));
                next=Columns(next,col);
                rv.State(Columns(owner.H(x),col),p[1].out,next,
                    owner.Derived(owner.b.G,x.token,c.keys,owner.plan.rebuildG),x.rows,c.keys,n,c.stateVFirst,c.useExp2);
                Publish();
            }
        }
    }
};
}
