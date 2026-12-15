#pragma once
#include "recompute.h"
namespace KDA::Arch22::Fused32::BackwardPipeline {
template<class DataT,class GateT,class BetaT>
struct ParallelRebuildSequence : RebuildSequence<DataT,GateT,BetaT> {
    __aicore__ inline void DifferenceTo(RebuildVector &rv,AscendC::LocalTensor<float> s,
                                       Matrix out,Matrix wh,uint32_t rows,uint32_t width) const {
        using namespace AscendC;
        for(uint32_t col=GetSubBlockIdx()*32;col<width;col+=64) {
            const uint32_t n=width-col<32?width-col:32;rv.Free();
            rv.Read<float>(s,out,0,col,rows,n);rv.Read<float>(s[1024],wh,0,col,rows,n);
            Sub(s,s,s[1024],rows*32);PipeBarrier<PIPE_V>();
            rv.Write(s,out,0,col,rows,n);rv.Free();
        }
    }
    template<class B>
    __aicore__ inline void PrepareCube(Cube &cube,const Views<B>&v,const Sequence&seq,
                                      uint32_t role,uint32_t groups) const {
        const uint32_t count=Saved::ChunkCount(seq.length);
        for(uint32_t i=role;i<count;i+=groups) {
            const auto x=Saved::Resolve(seq.start,seq.length,seq.firstChunk,count-1-i);
            cube.RetireRecord();cube.RetireRecord();
            Product p[4];this->Products(p,v,x);
            p[1].out=v.Derived(v.b.vn,x.token,v.c.values,v.plan.rebuildVn);
            RebuildCubeStage(cube,p,2,v.base,v.plan.bytes);
        }
    }
    template<class B>
    __aicore__ inline void PrepareVector(MatrixVector &vector,AscendC::LocalTensor<float> scratch,
        const Views<B>&v,const Sequence&seq,uint32_t role,uint32_t groups) const {
        const uint32_t count=Saved::ChunkCount(seq.length);
        const auto &c=v.c;const auto &r=v.plan.records.record;
        RebuildVector rv;rv.Init(scratch);
        for(uint32_t i=role;i<count;i+=groups) {
            const auto x=Saved::Resolve(seq.start,seq.length,seq.firstChunk,count-1-i);
            LoadChunk<DataT,BetaT,B>{vector.OperandScratch(),v,x,true}();
            rv.template GateAndFactors<GateT>(v,x);Publish();
            const uint64_t record=v.base+v.plan.records.Record(x.scan);
            vector.template Prepare<DataT>(v.plan.finalize,v.base+v.plan.finalizeOffset,x.rows,
                {record+r.Offset(Saved::Key::Khat),r.paddedK,1},v.Derived(v.b.G,x.token,c.keys,v.plan.rebuildG),
                {reinterpret_cast<uint64_t>(v.b.v)+v.Input(x.token,c.values,c.timeMajor)*sizeof(DataT),
                 c.timeMajor?c.heads*c.values:c.values,1},record+r.small,c.useExp2);
            Product p[4];this->Products(p,v,x);
            p[1].out=v.Derived(v.b.vn,x.token,c.values,v.plan.rebuildVn);
            RebuildVectorStage(vector,p,2);
        }
    }
    template<class B>
    __aicore__ inline void CubeSequence(Cube &cube,const Views<B>&v,const Sequence&seq,uint32_t) const {
        const uint32_t count=Saved::ChunkCount(seq.length);if(!count)return;
        cube.RetireRecord(); // initial hTape entry
        for(uint32_t i=0;i<count;++i) {
            const auto x=Saved::Resolve(seq.start,seq.length,seq.firstChunk,count-1-i);
            Product p[4];this->Products(p,v,x);
            p[2].out={v.base+v.plan.rebuildU,v.c.values,1};
            RebuildCubeStage(cube,p+2,1,v.base,v.plan.bytes);cube.RetireRecord();
            RebuildCubeStage(cube,p+3,1,v.base,v.plan.bytes);cube.RetireRecord();
        }
    }
    template<class B>
    __aicore__ inline void VectorSequence(MatrixVector &vector,AscendC::LocalTensor<float> scratch,
        const Views<B>&v,const Sequence&seq,uint32_t sequence) const {
        const uint32_t count=Saved::ChunkCount(seq.length);if(!count)return;
        const auto &c=v.c;const auto &r=v.plan.records.record;
        IO io;io.Init(vector.OperandScratch());RebuildVector rv;rv.Init(scratch);
        auto first=Saved::Resolve(seq.start,seq.length,seq.firstChunk,count-1);
        Matrix h=v.H(first);if(c.stateVFirst)h=h.T();
        const uint32_t height=c.stateVFirst?c.values:c.keys,width=c.stateVFirst?c.keys:c.values;
        io.Copy<float>(h,{reinterpret_cast<uint64_t>(v.b.h0)+(uint64_t(sequence)*c.heads+v.head)*c.keys*c.values*4,width,1},height,width,!v.b.h0);Publish();
        for(uint32_t i=0;i<count;++i) {
            const auto x=Saved::Resolve(seq.start,seq.length,seq.firstChunk,count-1-i);
            Product p[4];this->Products(p,v,x);
            const auto vn=v.Derived(v.b.vn,x.token,c.values,v.plan.rebuildVn);
            p[2].out={v.base+v.plan.rebuildU,c.values,1};
            RebuildVectorStage(vector,p+2,1);
            // Each lane reads and overwrites its own U columns only. A flat
            // copy here would read the other lane before its writes retire.
            DifferenceTo(rv,scratch,vn,p[2].out,x.rows,c.values);Publish();
            RebuildVectorStage(vector,p+3,1);
            Matrix next{v.base+v.plan.terminal,c.stateVFirst?1U:r.paddedV,c.stateVFirst?r.paddedK:1U};
            if(i+1<count)next=v.H(Saved::Resolve(seq.start,seq.length,seq.firstChunk,count-2-i));
            rv.State(v.H(x),p[3].out,next,v.Derived(v.b.G,x.token,c.keys,v.plan.rebuildG),
                     x.rows,c.keys,c.values,c.stateVFirst,c.useExp2);Publish();
        }
    }
};
}
