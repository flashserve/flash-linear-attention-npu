#pragma once
#include "cooperative_saved.h"
#include "dhu_panel.h"
#include "team_clock.h"
namespace KDA::Arch22::Fused32::BackwardPipeline {
#ifndef C32_TEAM_WORKERS
#define C32_TEAM_WORKERS 6
#endif
#ifndef C32_TEAM_DHU
#define C32_TEAM_DHU 4
#endif
constexpr uint32_t TEAM_WORKERS=C32_TEAM_WORKERS,TEAM_DHU=C32_TEAM_DHU,TEAM_GROUPS=TEAM_WORKERS+TEAM_DHU;
static_assert(TEAM_GROUPS<=16 && (TEAM_DHU==2 || TEAM_DHU==4));
__aicore__ inline Matrix PanelColumns(Matrix x,uint32_t col) {
    x.address+=uint64_t(col)*x.colStride*4;return x;
}
template<class B>
__aicore__ inline Matrix TeamState(const Views<B>&v,uint32_t scan,uint32_t width) {
    auto x=v.State(scan%2);
    x.rowStride=v.c.stateVFirst?1:width;
    x.colStride=v.c.stateVFirst?v.plan.records.record.paddedK:1;
    return x;
}
template<class B>
__aicore__ inline DhuPanel TeamPanel(const Views<B>&worker,const Views<B>&owner,
                                    const Saved::Chunk&x,uint32_t count,uint32_t column,uint32_t width) {
    const uint32_t col=column*width;
    const auto d=worker.Dhu(x,count);const auto&r=worker.plan.records.record;
    Matrix term{worker.base+worker.plan.records.Record(x.scan)+r.Offset(Saved::State::TermQ),
                worker.c.stateVFirst?1U:r.paddedV,worker.c.stateVFirst?r.paddedK:1U};
    const auto du=PanelColumns(d.local,col);
    return {d.kg,d.w,d.gate,TeamState(owner,x.scan,width),TeamState(owner,x.scan+1,width),
        du,du,PanelColumns(term,col),PanelColumns(worker.State(x.scan),col),
        x.rows,d.keys,width,d.scale,d.vFirst,d.exp2};
}
template<class DataT,class B>
__aicore__ inline uint32_t TeamPrepare(Product (&p)[4],const Views<B>&v,
                                      const Saved::Chunk&x,uint32_t count) {
    CooperativePrepare<DataT>(p,v,x,count);
    // Column Dhu consumes the complete TermQ matrix even for M=1. The older
    // single-owner path computes that outer product inside StateUpdate instead.
    return 4;
}
// Resident column team; each chunk retains one complete P/F/Tail owner.
template<class DataT,class GateT,class BetaT,class B,class Rebuilder=NoRebuild,
         bool Recompute=false,uint32_t Workers=TEAM_WORKERS,uint32_t Dhu=TEAM_DHU>
__aicore__ inline void RunColumnTeam(const B&b,const Config&c,const Plan&plan,
                                    uint32_t groups,Rebuilder rebuild={}) {
    using namespace AscendC;
    constexpr uint32_t TEAM_WORKERS=Workers,TEAM_DHU=Dhu,TEAM_GROUPS=Workers+Dhu;
    static_assert(TEAM_GROUPS<=16 && (Dhu==2 || Dhu==4));
    uint32_t group=GetBlockIdx();if ASCEND_IS_AIV {group/=GetSubBlockNum();}
    const uint32_t slot=group/TEAM_GROUPS,role=group%TEAM_GROUPS,slots=groups/TEAM_GROUPS,first=slot*TEAM_GROUPS;
    const uint64_t root=reinterpret_cast<uint64_t>(b.workspace),base=root+uint64_t(group)*plan.bytes;
    const uint64_t cacheBase=root+uint64_t(first+TEAM_WORKERS)*plan.bytes;
    const auto localPlan=WorkerPlan(plan,base,cacheBase,c.recompute);
    const auto&g=plan.records;const auto&r=g.record;
    const uint32_t batches=(c.heads+slots-1)/slots,width=c.values/TEAM_DHU;
    if ASCEND_IS_AIC {
        Cube cube;cube.Init(reinterpret_cast<GM_ADDR>(base+g.inputs),reinterpret_cast<GM_ADDR>(base+g.results),0,0,true);
        for(uint32_t batch=0;batch<batches;++batch) {
            const uint32_t head=batch*slots+slot;const bool active=head<c.heads;
            Views<B> view{b,c,localPlan,base,head},cache{b,c,plan,cacheBase,head};
            cube.InvalidateScratch(root+uint64_t(first)*plan.bytes,TEAM_GROUPS*plan.bytes);
            cube.RetireRecord();SyncAll<false>();
            for(uint32_t s=0;s<c.sequences;++s) {
                const auto seq=Metadata(b.sequenceMetadata,s);const uint32_t count=Saved::ChunkCount(seq.length);
                if constexpr(Recompute) {
                    if(active)rebuild.PrepareCube(cube,view,seq,role,TEAM_GROUPS);
                    SyncAll<false>();
                    if(active)rebuild.ShardedCube(cube,view,cache,seq,role,TEAM_GROUPS);
                }
                SyncAll<false>();
                if(active) {
                    if(role<TEAM_WORKERS)for(uint32_t scan=role;scan<count;scan+=TEAM_WORKERS) {
                        const auto x=Saved::Resolve(seq.start,seq.length,seq.firstChunk,scan);
                        cube.RetireRecord();Product p[4];const auto n=TeamPrepare<DataT>(p,view,x,count);
                        CubeStage(cube,p,n,base,plan.bytes);cube.RetireRecord();
                        auto f=view.template Finalize<DataT,GateT,BetaT>(x);
                        FinalizeCube(cube,reinterpret_cast<GM_ADDR>(base+plan.finalizeOffset),plan.finalize,f);
                        cube.RetireRecord();
                    } else {
                        cube.RetireRecord(); // panel terminal dht
                        for(uint32_t scan=0;scan<count;++scan) {
                            const auto x=Saved::Resolve(seq.start,seq.length,seq.firstChunk,scan);
                            const uint64_t wb=root+uint64_t(first+scan%TEAM_WORKERS)*plan.bytes;
                            Views<B> worker{b,c,WorkerPlan(plan,wb,cacheBase,c.recompute),wb,head};
                            cube.RetireRecord();Product p[2];DhuPanelProducts(p,TeamPanel(worker,view,x,count,role-TEAM_WORKERS,width));
                            CubeStage(cube,p,1,root+uint64_t(first)*plan.bytes,TEAM_GROUPS*plan.bytes);
                            CubeStage(cube,p+1,1,root+uint64_t(first)*plan.bytes,TEAM_GROUPS*plan.bytes);
                            cube.RetireRecord();
                        }
                        cube.RetireRecord(); // panel dh0
                    }
                }
                SyncAll<false>();
            }
            if(active && role==TEAM_WORKERS)cube.RetireRecord();
            SyncAll<false>();
        }
        cube.End();
    }
    if ASCEND_IS_AIV {
        const uint32_t lane=GetSubBlockIdx();
        MatrixVector vector;vector.Init(reinterpret_cast<GM_ADDR>(base+g.inputs),reinterpret_cast<GM_ADDR>(base+g.results),0,true);
        TBuf<TPosition::VECCALC> arena,control;
        vector.Pipe().InitBuffer(arena,DirectContributions::FLOATS*4);vector.Pipe().InitBuffer(control,32);
        auto scratch=arena.Get<float>();IO io;io.Init(vector.OperandScratch());
        TBuf<TPosition::VECCALC> timingBuffer;
#ifdef C32_TEAM_TIMING
        vector.Pipe().InitBuffer(timingBuffer,32);
        auto timingScratch=timingBuffer.Get<uint64_t>();
#else
        auto timingScratch=control.Get<uint64_t>();
#endif
        RecordSignals signals;signals.Init(b.workspace+uint64_t(groups)*plan.bytes,control.Get<int32_t>());
        for(uint32_t batch=0;batch<batches;++batch) {
            const uint32_t head=batch*slots+slot;const bool active=head<c.heads;
            Views<B> view{b,c,localPlan,base,head},cache{b,c,plan,cacheBase,head};
            signals.Clear(groups,TEAM_GROUPS);
            io.Copy<float>({base+plan.accumulator,r.paddedK+1,1},{},1,r.paddedK+1,true);Publish();
            SyncAll<false>();
            for(uint32_t s=0;s<c.sequences;++s) {
                const auto seq=Metadata(b.sequenceMetadata,s);const uint32_t count=Saved::ChunkCount(seq.length);
                TeamClock rebuildClock{active && count?reinterpret_cast<uint64_t>(b.o):0,
                    uint64_t(head)*c.chunks+seq.firstChunk,timingScratch};
                if constexpr(Recompute) {
                    rebuildClock.Stamp(32+role*3);
                    if(active)rebuild.PrepareVector(vector,scratch,view,seq,role,TEAM_GROUPS);
                    SyncAll<false>();
                    rebuildClock.Stamp(33+role*3);
                    if(active)rebuild.ShardedVector(vector,scratch,view,cache,seq,s,role,TEAM_GROUPS);
                }
                SyncAll<false>();
                if constexpr(Recompute)rebuildClock.Stamp(34+role*3);
                if(active) {
                    if(role<TEAM_WORKERS)for(uint32_t scan=role;scan<count;scan+=TEAM_WORKERS) {
                        const auto x=Saved::Resolve(seq.start,seq.length,seq.firstChunk,scan);
                        TeamClock clock{reinterpret_cast<uint64_t>(b.o),uint64_t(head)*c.chunks+x.globalChunk,timingScratch};
                        clock.Stamp(0);
                        LoadChunk<DataT,BetaT,B>{vector.OperandScratch(),view,x}();Publish();
                        Product p[4];const auto n=TeamPrepare<DataT>(p,view,x,count);vector.RunStage(p,n,true);
                        for(uint32_t j=0;j<TEAM_DHU;++j)signals.Set(group*2+lane,j);
                        clock.Stamp(1);
                        for(uint32_t j=0;j<TEAM_DHU;++j)signals.Wait((first+TEAM_WORKERS+j)*2+lane,TEAM_DHU+role);
                        clock.Stamp(2);
                        Publish();auto f=view.template Finalize<DataT,GateT,BetaT>(x);
                        FinalizeVector<DataT,GateT,BetaT>(vector,scratch,reinterpret_cast<GM_ADDR>(base+plan.finalizeOffset),plan.finalize,f,NoStageCallback{},clock);
                        clock.Stamp(3);
                        io.Accumulate(base+plan.accumulator,base+plan.parameter,r.paddedK+1);Publish();
                        clock.Stamp(4);
                    } else {
                        const uint32_t column=role-TEAM_WORKERS,col=column*width;
                        const uint64_t offset=(uint64_t(s)*c.heads+head)*c.keys*c.values*4;
                        Matrix external{reinterpret_cast<uint64_t>(b.dht)+offset,c.stateVFirst?1U:c.values,c.stateVFirst?c.keys:1U};
                        external=PanelColumns(external,col);auto initial=TeamState(view,0,width);
                        if(c.stateVFirst){external=external.T();initial=initial.T();}
                        io.Copy<float>(initial,external,c.stateVFirst?width:c.keys,c.stateVFirst?c.keys:width,!b.dht);Publish();
                        for(uint32_t scan=0;scan<count;++scan) {
                            const auto x=Saved::Resolve(seq.start,seq.length,seq.firstChunk,scan);
                            const uint64_t wb=root+uint64_t(first+scan%TEAM_WORKERS)*plan.bytes;
                            Views<B> worker{b,c,WorkerPlan(plan,wb,cacheBase,c.recompute),wb,head};
                            TeamClock clock{reinterpret_cast<uint64_t>(b.o),uint64_t(head)*c.chunks+x.globalChunk,timingScratch};
                            clock.Stamp(8+column*3);
                            signals.Wait((first+scan%TEAM_WORKERS)*2+lane,column);Publish();
                            clock.Stamp(9+column*3);
                            const auto di=TeamPanel(worker,view,x,count,column,width);Product p[2];DhuPanelProducts(p,di);
                            vector.RunStage(p,1,true,SnapshotCallback{vector.OperandScratch(),
                                di.vFirst?di.snapshot.T():di.snapshot,di.vFirst?di.next.T():di.next,
                                di.vFirst?width:c.keys,di.vFirst?c.keys:width});
                            vector.RunStage(p+1,1,true);DhuPanelUpdate(scratch,di);Publish();
                            signals.Set(group*2+lane,TEAM_DHU+scan%TEAM_WORKERS);
                            clock.Stamp(10+column*3);
                        }
                        Matrix output{reinterpret_cast<uint64_t>(b.dh0)+offset,c.stateVFirst?1U:c.values,c.stateVFirst?c.keys:1U};
                        output=PanelColumns(output,col);auto last=TeamState(view,count,width);
                        if(c.stateVFirst){output=output.T();last=last.T();}
                        if(b.dh0)io.Copy<float>(output,last,c.stateVFirst?width:c.keys,c.stateVFirst?c.keys:width);
                        Publish();
                    }
                }
                SyncAll<false>();
            }
            if(active && role==TEAM_WORKERS) {
                for(uint32_t i=0;i<TEAM_WORKERS;++i)io.Accumulate(base+plan.accumulator,
                    root+uint64_t(first+i)*plan.bytes+plan.accumulator,r.paddedK+1);
                if(b.dbias)io.Copy<float>({reinterpret_cast<uint64_t>(b.dbias)+uint64_t(head)*c.keys*4,c.keys,1},
                    {base+plan.accumulator,r.paddedK+1,1},1,c.keys);
                if(b.dA)io.Copy<float>({reinterpret_cast<uint64_t>(b.dA)+head*4,1,1},
                    {base+plan.accumulator+r.paddedK*4,1,1},1,1);
                Publish();
            }
            SyncAll<false>();
        }
        vector.End();
    }
}
}
