#pragma once
#include "recompute.h"
namespace KDA::Arch22::Fused32::BackwardPipeline {
#ifndef C32_COOPERATIVE_WORKERS
#define C32_COOPERATIVE_WORKERS 3
#endif
constexpr uint32_t COOPERATIVE_WORKERS=C32_COOPERATIVE_WORKERS;
constexpr uint32_t COOPERATIVE_GROUP_SIZE=COOPERATIVE_WORKERS+1;
static_assert(COOPERATIVE_WORKERS>=3 && COOPERATIVE_WORKERS<=5);
#ifdef C32_PARALLEL_REBUILD
constexpr bool DEFAULT_PARALLEL_REBUILD=true;
#else
constexpr bool DEFAULT_PARALLEL_REBUILD=false;
#endif
#ifdef C32_SHARDED_STATE
constexpr bool DEFAULT_SHARDED_STATE=true;
#else
constexpr bool DEFAULT_SHARDED_STATE=false;
#endif
template<class B>
__aicore__ inline void CooperativeStamp(const B&b,const Config&c,uint32_t head,const Saved::Chunk&x,
                                       uint32_t phase,AscendC::LocalTensor<float> scratch) {
#ifdef C32_COOPERATIVE_TIMING
    using namespace AscendC;
    if(GetSubBlockIdx()==0 && b.o) {
        auto local=scratch.template ReinterpretCast<uint64_t>();
        local.SetValue(0,uint64_t(GetSystemCycle()));
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        GlobalTensor<uint64_t> out;out.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(b.o));
        out.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        // Separate 32B DMA records, never cached scalar writes from two groups
        // into the same cache line. Each logical timestamp has one writer.
        DataCopy(out[(uint64_t(head)*c.chunks+x.globalChunk)*32+phase*4],local,4);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }
#else
    (void)b;(void)c;(void)head;(void)x;(void)phase;(void)scratch;
#endif
}
// Experimental fixed-resident batch launch only. Three worker groups own the
// three reverse-scan records; the fourth group owns the state recurrence.
// Public routing is restricted to the host-validated A3 resident batch.
__aicore__ inline Plan WorkerPlan(Plan p,uint64_t worker,uint64_t owner,bool recompute) {
    if(recompute) {
        const uint64_t shift=owner-worker;
        p.tape+=shift;p.rebuildG+=shift;p.rebuildW+=shift;p.rebuildQg+=shift;
        p.rebuildKg+=shift;p.rebuildVn+=shift;
    }
    return p;
}
template<class B>
__aicore__ inline DhuInputs CooperativeDhu(const Views<B>&v,const Saved::Chunk&x,
                                          uint32_t count,const Views<B>&owner) {
    auto d=v.Dhu(x,count);
    d.next=owner.State(x.scan%2); // immutable until this chunk's state update
    d.previous=owner.State((x.scan+1)%2);
    return d;
}
struct SnapshotCallback {
    static constexpr bool ACTIVE=true;
    AscendC::LocalTensor<float> scratch;
    Matrix destination,source;
    uint32_t height,width;
    __aicore__ inline void operator()() {
        IO io;io.Init(scratch);io.Copy<float>(destination,source,height,width);
    }
};
template<class DataT,class B>
__aicore__ inline uint32_t CooperativePrepare(Product (&out)[4],const Views<B>&v,
                                             const Saved::Chunk&x,uint32_t count) {
    Product p[3],d[3];PrepareProducts(p,v.base,v.plan.records,v.template Prepare<DataT>(x));
    DhuProducts(d,v.base,v.plan.records,v.Dhu(x,count));
    for(uint32_t i=0;i<3;++i)out[i]=p[i];
    out[3]=d[1]; // independent TermQ, same record publication boundary
    return x.rows==1?3:4;
}
class RecordSignals {
    AscendC::GlobalTensor<int32_t> flags_;
    AscendC::LocalTensor<int32_t> scratch_;
public:
    __aicore__ inline void Init(GM_ADDR address,AscendC::LocalTensor<int32_t> scratch) {
        flags_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(address));
        flags_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);scratch_=scratch;
    }
    __aicore__ inline void Clear(uint32_t groups,uint32_t events) {
        using namespace AscendC;
        Duplicate(scratch_,0,8);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        for(uint32_t e=0;e<events;++e)DataCopy(flags_[(e*groups*2+GetBlockIdx())*8],scratch_,8);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Set(uint32_t producer,uint32_t event) {AscendC::IBSet<false>(flags_,scratch_,producer,event);}
    __aicore__ inline void Wait(uint32_t producer,uint32_t event) {AscendC::IBWait<false>(flags_,scratch_,producer,event);}
};
template<class DataT,class GateT,class BetaT,class B,class Rebuilder=NoRebuild,
         uint32_t Workers=COOPERATIVE_WORKERS,bool Parallel=DEFAULT_PARALLEL_REBUILD,
         bool Sharded=DEFAULT_SHARDED_STATE>
__aicore__ inline void RunCooperative(const B&b,const Config&c,const Plan&plan,uint32_t groups,Rebuilder rebuild={}) {
    using namespace AscendC;
    static_assert(Workers>=3 && Workers<=5);
    static_assert(!Sharded || Parallel);
    constexpr uint32_t COOPERATIVE_WORKERS=Workers,COOPERATIVE_GROUP_SIZE=Workers+1;
    uint32_t group=GetBlockIdx();if ASCEND_IS_AIV {group/=GetSubBlockNum();}
    const uint32_t slot=group/COOPERATIVE_GROUP_SIZE,role=group%COOPERATIVE_GROUP_SIZE,slots=groups/COOPERATIVE_GROUP_SIZE,first=slot*COOPERATIVE_GROUP_SIZE;
    const uint64_t root=reinterpret_cast<uint64_t>(b.workspace);
    const uint64_t base=root+uint64_t(group)*plan.bytes,ownerBase=root+uint64_t(first+COOPERATIVE_WORKERS)*plan.bytes;
    const auto localPlan=WorkerPlan(plan,base,ownerBase,c.recompute);
    const auto &g=plan.records;const auto &r=g.record;
    const uint32_t batches=(c.heads+slots-1)/slots;
    if ASCEND_IS_AIC {
        Cube cube;cube.Init(reinterpret_cast<GM_ADDR>(base+g.inputs),reinterpret_cast<GM_ADDR>(base+g.results),0,0,true);
        for(uint32_t batch=0;batch<batches;++batch) {
            const uint32_t head=batch*slots+slot;const bool active=head<c.heads;
            Views<B> view{b,c,localPlan,base,head},owner{b,c,plan,ownerBase,head};
            // Owner-derived caches reuse these addresses in a later head batch.
            // Local-only stage invalidation cannot retire another group's tags.
            cube.InvalidateScratch(root+uint64_t(first)*plan.bytes,COOPERATIVE_GROUP_SIZE*plan.bytes);
            cube.RetireRecord();SyncAll<false>();
            for(uint32_t s=0;s<c.sequences;++s) {
                const auto seq=Metadata(b.sequenceMetadata,s);const uint32_t count=Saved::ChunkCount(seq.length);
                if constexpr(Parallel) {
                if(active)rebuild.PrepareCube(cube,view,seq,role,COOPERATIVE_GROUP_SIZE);
                SyncAll<false>(); // every launch group, including empty/tail heads
                }
                if constexpr(Sharded) {
                if(active)rebuild.ShardedCube(cube,view,owner,seq,role,COOPERATIVE_GROUP_SIZE);
                } else {
                if(active && role==COOPERATIVE_WORKERS)rebuild.CubeSequence(cube,owner,seq,s);
                }
                SyncAll<false>();
                if(active) {
                    if(role<COOPERATIVE_WORKERS)for(uint32_t scan=role;scan<count;scan+=COOPERATIVE_WORKERS) {
                        const auto x=Saved::Resolve(seq.start,seq.length,seq.firstChunk,scan);
                        cube.RetireRecord();Product p[4];const auto n=CooperativePrepare<DataT>(p,view,x,count);
                        CubeStage(cube,p,n,base,plan.bytes);
                        cube.RetireRecord(); // both lanes received D-ready
                        auto f=view.template Finalize<DataT,GateT,BetaT>(x);
                        FinalizeCube(cube,reinterpret_cast<GM_ADDR>(base+plan.finalizeOffset),plan.finalize,f);
                        cube.RetireRecord(); // final consumers and parameter partial
                    }
                    else {
                        cube.RetireRecord(); // terminal state
                        for(uint32_t scan=0;scan<count;++scan) {
                            const auto x=Saved::Resolve(seq.start,seq.length,seq.firstChunk,scan);
                            const uint64_t wb=root+uint64_t(first+scan%COOPERATIVE_WORKERS)*plan.bytes;
                            Views<B> worker{b,c,WorkerPlan(plan,wb,ownerBase,c.recompute),wb,head};
                            cube.RetireRecord(); // P-ready; snapshot copies overlap the first Dhu product
                            Product d[3];DhuProducts(d,wb,g,CooperativeDhu(worker,x,count,owner));
                            CubeStage(cube,d,1,root+uint64_t(first)*plan.bytes,COOPERATIVE_GROUP_SIZE*plan.bytes);
                            CubeStage(cube,d+2,x.rows==1?0:1,root+uint64_t(first)*plan.bytes,COOPERATIVE_GROUP_SIZE*plan.bytes);
                            cube.RetireRecord(); // updated state; last payload read
                        }
                        cube.RetireRecord(); // dh0
                    }
                }
                SyncAll<false>();
            }
            if(active && role==COOPERATIVE_WORKERS)cube.RetireRecord(); // parameter reduction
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
        RecordSignals signals;signals.Init(b.workspace+uint64_t(groups)*plan.bytes,control.Get<int32_t>());
        const uint32_t height=c.stateVFirst?c.values:c.keys,width=c.stateVFirst?c.keys:c.values;
        const uint32_t pitch=c.stateVFirst?r.paddedK:r.paddedV;
        for(uint32_t batch=0;batch<batches;++batch) {
            const uint32_t head=batch*slots+slot;const bool active=head<c.heads;
            Views<B> view{b,c,localPlan,base,head},owner{b,c,plan,ownerBase,head};
            signals.Clear(groups,COOPERATIVE_GROUP_SIZE);
            io.Copy<float>({base+plan.accumulator,r.paddedK+1,1},{},1,r.paddedK+1,true);Publish();
            SyncAll<false>();
            for(uint32_t s=0;s<c.sequences;++s) {
                const auto seq=Metadata(b.sequenceMetadata,s);const uint32_t count=Saved::ChunkCount(seq.length);
                if constexpr(Parallel) {
                if(active && role==COOPERATIVE_WORKERS && count)
                    CooperativeStamp(b,c,head,Saved::Resolve(seq.start,seq.length,seq.firstChunk,count-1),6,vector.OperandScratch());
                if(active)rebuild.PrepareVector(vector,scratch,view,seq,role,COOPERATIVE_GROUP_SIZE);
                SyncAll<false>(); // shared U/G/W caches are complete before H recurrence
                }
                if constexpr(Sharded) {
                if(active)rebuild.ShardedVector(vector,scratch,view,owner,seq,s,role,COOPERATIVE_GROUP_SIZE);
                } else {
                if(active && role==COOPERATIVE_WORKERS) {
                    if constexpr(!Parallel) {
                    if(count)CooperativeStamp(b,c,head,Saved::Resolve(seq.start,seq.length,seq.firstChunk,count-1),6,vector.OperandScratch());
                    }
                    rebuild.VectorSequence(vector,scratch,owner,seq,s);
                    if(count)CooperativeStamp(b,c,head,Saved::Resolve(seq.start,seq.length,seq.firstChunk,count-1),7,vector.OperandScratch());
                }
                }
                SyncAll<false>();
                if(active) {
                    if(role<COOPERATIVE_WORKERS)for(uint32_t scan=role;scan<count;scan+=COOPERATIVE_WORKERS) {
                        const auto x=Saved::Resolve(seq.start,seq.length,seq.firstChunk,scan);
                        CooperativeStamp(b,c,head,x,0,vector.OperandScratch());
                        LoadChunk<DataT,BetaT,B>{vector.OperandScratch(),view,x}();Publish();
                        Product p[4];const auto n=CooperativePrepare<DataT>(p,view,x,count);
                        vector.RunStage(p,n,true);
                        CooperativeStamp(b,c,head,x,1,vector.OperandScratch());
                        signals.Set(group*2+lane,0);
                        signals.Wait((first+COOPERATIVE_WORKERS)*2+lane,1+role);Publish();
                        CooperativeStamp(b,c,head,x,4,vector.OperandScratch());
                        auto f=view.template Finalize<DataT,GateT,BetaT>(x);
                        FinalizeVector<DataT,GateT,BetaT>(vector,scratch,reinterpret_cast<GM_ADDR>(base+plan.finalizeOffset),plan.finalize,f);
                        io.Accumulate(base+plan.accumulator,base+plan.parameter,r.paddedK+1);Publish();
                        CooperativeStamp(b,c,head,x,5,vector.OperandScratch());
                    }
                    else {
                        const uint64_t stateOffset=(uint64_t(s)*c.heads+head)*c.keys*c.values*4;
                        auto current=owner.State(0);if(c.stateVFirst)current=current.T();
                        io.Copy<float>(current,{reinterpret_cast<uint64_t>(b.dht)+stateOffset,width,1},height,width,!b.dht);Publish();
                        for(uint32_t scan=0;scan<count;++scan) {
                            const auto x=Saved::Resolve(seq.start,seq.length,seq.firstChunk,scan);
                            const uint64_t wb=root+uint64_t(first+scan%COOPERATIVE_WORKERS)*plan.bytes;
                            Views<B> worker{b,c,WorkerPlan(plan,wb,ownerBase,c.recompute),wb,head};
                            signals.Wait((first+scan%COOPERATIVE_WORKERS)*2+lane,0);
                            auto snapshot=worker.State(scan),source=owner.State(scan%2);
                            if(c.stateVFirst){snapshot=snapshot.T();source=source.T();}
                            Publish(); // Cube reads immutable owner Dnext while AIV copies its snapshot
                            CooperativeStamp(b,c,head,x,2,vector.OperandScratch());
                            const auto di=CooperativeDhu(worker,x,count,owner);
                            Product d[3];DhuProducts(d,wb,g,di);
                            vector.RunStage(d,1,true,SnapshotCallback{vector.OperandScratch(),snapshot,source,height,width});
                            vector.RunStage(d+2,x.rows==1?0:1,true);
                            UpdateStateCallback{scratch,wb,g,di}();Publish();
                            CooperativeStamp(b,c,head,x,3,vector.OperandScratch());
                            signals.Set(group*2+lane,1+scan%COOPERATIVE_WORKERS);
                        }
                        auto last=owner.State(count%2);if(c.stateVFirst)last=last.T();
                        if(b.dh0)io.Copy<float>({reinterpret_cast<uint64_t>(b.dh0)+stateOffset,width,1},last,height,width);
                        Publish();
                    }
                }
                SyncAll<false>();
            }
            if(active && role==COOPERATIVE_WORKERS) {
                for(uint32_t worker=0;worker<COOPERATIVE_WORKERS;++worker)
                    io.Accumulate(base+plan.accumulator,root+uint64_t(first+worker)*plan.bytes+plan.accumulator,r.paddedK+1);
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
} // namespace KDA::Arch22::Fused32::BackwardPipeline
