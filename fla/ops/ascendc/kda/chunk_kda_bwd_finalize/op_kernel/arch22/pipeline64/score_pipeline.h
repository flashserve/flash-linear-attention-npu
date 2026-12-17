// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "finalize_work.h"
namespace KDA::Arch22::Pipeline64 {
// A2/A3 expose cross-core IDs 0..10. F6 native publication uses 10; the
// fallback F7 row exchange reuses retired descriptor IDs 8/9 later in time.
constexpr uint16_t SCORE_NATIVE_READY=10;
__aicore__ inline bool CacheScoreScalars(const Layout &l,uint32_t rows) {return l.vp>=128 && rows>=16;}
__aicore__ inline ScoreInputs PipelineBandProducts(const Layout &l,uint64_t record,const Band &b,
                                                   uint64_t base,uint32_t rows,uint32_t slot,bool compact) {
    auto x=compact?CompactBandProducts(l,record,b,slot):BandProducts(l,record,b);
    if(CacheScoreScalars(l,rows)) {
        const uint64_t offset=4*(uint64_t(b.query)*C+b.key);
        x.ds={base+l.Offset(Value::Do)+offset,C,1};
        x.dlBeta={base+l.Offset(Value::Do)+C*C*4+offset,C,1};
    }
    return x;
}
__aicore__ inline bool NativeScoreBand(const Band &b) {
    return b.m>=16 && b.n>=16 && b.d>=16 && b.m%8==0 && b.n%8==0 && b.d%8==0;
}
__aicore__ inline bool MonotoneRectangle(const FinalizeWorkInputs &x,const Band &b) {
    // Both raw activations produce non-positive log steps. With all keys
    // before the first query, both centered exponential arguments are <=0.
    return b.query>=b.key+b.n &&
        (x.tail.gateMode==1 || (x.tail.gateMode==2 && x.tail.lowerBound<=0.f));
}
__aicore__ inline uint32_t ColumnBands(Band *bands,uint32_t rows,uint32_t bandRows,uint32_t col,uint32_t width) {
    uint32_t count=0;
    for(uint32_t qi=0;qi<rows;qi+=bandRows) {
        const uint32_t m=rows-qi<bandRows?rows-qi:bandRows;
        // The strictly earlier keys share the same first-query gate
        // reference. Coalesce that rectangle; keep diagonal safety unchanged.
        if(qi)bands[count++]={qi,0,col,m,qi,width};
        bands[count++]={qi,qi,col,m,m,width};
    }
    return count;
}
// Each record is free after its F7 last read. Preparing i+1 precedes F7(i):
// the AIC can execute the next band's two result credits during that F7.
// dL and the gradient accumulator remain in record zero, never in the ring.
// Single-slot 16-row subdivision when a 64x64 gateMode==0 band fails DiagonalSafe.
// Uses only record=base (slot=0) so futureGeneration is never touched.
__aicore__ inline void ScorePipelineSub16Cube(Cube &cube,const Layout &l,uint64_t base,uint64_t groupBase,
                                              const FinalizeWorkInputs &x,uint32_t col,uint32_t width) {
    const bool compact=l.k==256 && l.v==256 && l.cg==2 && CacheScoreScalars(l,x.direct.rows);
    Band sub[8];const uint32_t subCount=ColumnBands(sub,64,16,col,width);
    for(uint32_t index=0;index<subCount;++index) {
        bool safe=MonotoneRectangle(x,sub[index]);
        if(!safe) {
            cube.RetireRecord();safe=cube.BandSafe(x.tail.exchange);
            if(sub[index].query!=sub[index].key)cube.RetireRecord();
        } else cube.RetireRecord();
        cube.InvalidateScratch(groupBase,l.inputs);
        const bool native=safe && NativeScoreBand(sub[index]);
        if(safe)for(uint32_t order=0;order<5;++order) {
            const uint32_t i=native?(order==1?2:order==2?1:order):order;
            const auto operands=PipelineBandProducts(l,base,sub[index],base,64,0,compact);
            auto p=DescribeScore(static_cast<ScoreProduct>(i),l,base,operands);
            if(native && i==3)p.out=operands.key;
            for(uint32_t j=0;j<Tiles(p);++j) {
                auto t=GetTile(p,j);cube.Multiply(t.mp,t.np,Pad8(p.k),p.a.rowStride==1,p.b.rowStride==1,
                    DirectOperand(p)?&p:nullptr,t.row,t.col,native,native && i==3,!(native && i==1));
            }
        }
        if(native)AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(SCORE_NATIVE_READY);
        cube.RetireRecord(); // Cube done
        cube.RetireRecord(); // AIV merge done, slot 0 free
    }
}
__aicore__ inline void ScorePipelineCube(Cube &cube,const Layout &l,uint64_t base,uint64_t groupBase,
                                         const FinalizeWorkInputs &x,uint32_t bandRows,uint32_t owner) {
    const bool compact=l.k==256 && l.v==256 && l.cg==2 && CacheScoreScalars(l,x.direct.rows);
    for(uint32_t col=0;col<l.k;col+=64) {
        const uint32_t width=l.k-col<64?l.k-col:64;
        Band bands[8];const uint32_t count=ColumnBands(bands,x.direct.rows,bandRows,col,width);
        for(uint32_t index=0;index<count;++index) {
            const uint32_t slot=index%2;
            const uint64_t record=compact?base:base+l.Record(slot,0);
            bool safe=MonotoneRectangle(x,bands[index]);
            if(!safe) {
                cube.RetireRecord();safe=cube.BandSafe(x.tail.exchange);
                if(bands[index].query!=bands[index].key)cube.RetireRecord();
            } else cube.RetireRecord();
            cube.InvalidateScratch(groupBase,l.inputs);
            const bool native=safe && NativeScoreBand(bands[index]);
            if(safe)for(uint32_t order=0;order<5;++order) {
                const uint32_t i=native?(order==1?2:order==2?1:order):order;
                const auto operands=PipelineBandProducts(l,record,bands[index],base,x.direct.rows,slot,compact);
                auto p=DescribeScore(static_cast<ScoreProduct>(i),l,record,operands);
                if(native && i==3)p.out=operands.key;
                for(uint32_t j=0;j<Tiles(p);++j) {
                    auto t=GetTile(p,j);cube.Multiply(t.mp,t.np,Pad8(p.k),p.a.rowStride==1,p.b.rowStride==1,
                        DirectOperand(p)?&p:nullptr,t.row,t.col,native,native && i==3,!(native && i==1));
                }
            }
            if(native)AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(SCORE_NATIVE_READY);
            cube.RetireRecord();
            if(!safe && bandRows==64 && x.direct.rows==64 && count==1) {
                ScorePipelineSub16Cube(cube,l,base,groupBase,x,col,width);
            }
        }
        cube.RetireRecord(); // final F7 and gradient column writeback
    }
}
__aicore__ inline void ScorePipelineSub16Vector(MatrixVector &vector,ScoreBand &band,ScoreMerge &merge,DirectScore &score,
    AscendC::LocalTensor<float> scratch,const Layout &l,uint64_t base,const FinalizeWorkInputs &x,uint32_t col,uint32_t width) {
    using namespace AscendC;
    const bool kv256=(l.k==256 && l.v==256);
    const bool compact=kv256 && l.cg==2 && CacheScoreScalars(l,64);
    Band sub[8];const uint32_t subCount=ColumnBands(sub,64,16,col,width);
    for(uint32_t index=0;index<subCount;++index) {
        const auto sb=sub[index];
        const bool safe=band.Prepare(l,base,sb,x.direct.q,x.direct.k,x.direct.g,x.ds,
            x.direct.beta,x.tail.exchange,x.direct.exponentDerivative,base,
            MonotoneRectangle(x,sb),CacheScoreScalars(l,64),sb.query==sb.key,false,compact,0,true,false);
        Product stage[5];
        for(uint32_t i=0;i<5;++i)stage[i]=DescribeScore(static_cast<ScoreProduct>(i),l,base,
            PipelineBandProducts(l,base,sb,base,64,0,compact));
        if(safe && NativeScoreBand(sb)) {
            CrossCoreWaitFlag<0x2,PIPE_MTE2>(SCORE_NATIVE_READY);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            CrossCoreSetFlag<0x2,PIPE_MTE3>(RETIRE_READY);CrossCoreWaitFlag<0x2,PIPE_MTE2>(RETIRE_ACK);
        } else vector.RunStage(stage,safe?5:0,true);
        if(safe) {
            auto args=BandMerge(l,base,sb,x.direct.exponentDerivative,0,compact);
            args.dq={base+l.Offset(Key::Dq),l.kp,1};args.dk={base+l.Offset(Key::Dk),l.kp,1};args.dg={base+l.Offset(Key::Dg),l.kp,1};
            merge.RunBand(l,base,args,true,NativeScoreBand(sb));
            band.Beta(l,base,sb,x.direct.betaPartial,base,compact,0);
        } else if(sb.query==sb.key && sb.m<=16 && sb.n==sb.m) {
            DirectScoreInputs s{x.direct.q,x.direct.k,x.direct.g,x.ds,
                {base+l.Offset(Score::Dl),C,1},{base+l.Offset(Key::Dq),l.kp,1},
                {base+l.Offset(Key::Dk),l.kp,1},{base+l.Offset(Key::Dg),l.kp,1},
                x.direct.beta,x.direct.betaPartial,64,sb.d,col,x.direct.exponentDerivative,true,
                sb.query,sb.m,sb.key,sb.n};
            score.RunResident16(s,scratch,scratch[2048],scratch[4096]);
        } else {
            merge.Column(l,base,64,col,width,true);
            band.DisableSources();merge.DisableCachedExp();
            DirectScoreInputs s{x.direct.q,x.direct.k,x.direct.g,x.ds,
                {base+l.Offset(Score::Dl),C,1},{base+l.Offset(Key::Dq),l.kp,1},
                {base+l.Offset(Key::Dk),l.kp,1},{base+l.Offset(Key::Dg),l.kp,1},
                x.direct.beta,x.direct.betaPartial,64,sb.d,col,x.direct.exponentDerivative,true,
                sb.query,sb.m,sb.key,sb.n};
            score.Run(s);merge.Column(l,base,64,col,width,false);
        }
        CrossCoreSetFlag<0x2,PIPE_MTE3>(RETIRE_READY);CrossCoreWaitFlag<0x2,PIPE_MTE2>(RETIRE_ACK);
    }
}
__aicore__ inline void ScorePipelineVector(MatrixVector &vector,AscendC::LocalTensor<float> scratch,
    AscendC::LocalTensor<float> cache,
    const Layout &l,uint64_t base,uint64_t groupBase,const FinalizeWorkInputs &x,uint32_t bandRows,uint32_t owner) {
    using namespace AscendC;
    const bool kv256=(l.k==256 && l.v==256);
    const bool compact=kv256 && l.cg==2 && CacheScoreScalars(l,x.direct.rows);
    ScoreBand band;band.Init(vector.OperandScratch(),kv256);
    ScoreMerge merge;merge.Init(scratch);DirectScore score;score.Init(scratch);
    for(uint32_t col=0;col<l.k;col+=64) {
        const uint32_t width=l.k-col<64?l.k-col:64;
        band.CacheSources(cache,x.direct.q,x.direct.k,x.direct.g,x.direct.rows,col,width);
        bool cacheMergeExp=x.tail.gateMode==0 && x.direct.rows==64 && bandRows==64 && width==64;
        if(cacheMergeExp)merge.UseCachedExp(cache[4096]);
        else merge.DisableCachedExp();
        Band bands[8];const uint32_t count=ColumnBands(bands,x.direct.rows,bandRows,col,width);
        merge.Column(l,base,x.direct.rows,col,width,false);
        bool safe=band.Prepare(l,base,bands[0],x.direct.q,x.direct.k,x.direct.g,x.ds,
            x.direct.beta,x.tail.exchange,x.direct.exponentDerivative,base,MonotoneRectangle(x,bands[0]),CacheScoreScalars(l,x.direct.rows),true,cacheMergeExp,
            compact,0,true,false);
        for(uint32_t index=0;index<count;++index) {
            const auto b=bands[index];const uint32_t slot=index%2;
            const uint64_t record=compact?base:base+l.Record(slot,0);
            Product stage[5];
            for(uint32_t i=0;i<5;++i)stage[i]=DescribeScore(static_cast<ScoreProduct>(i),l,record,
                PipelineBandProducts(l,record,b,base,x.direct.rows,slot,compact));
            if(safe && NativeScoreBand(b)) {
                // Fixpipe publishes the final FP32 planes directly. No AIV
                // result repacking and no result-slot credit is needed here.
                CrossCoreWaitFlag<0x2,PIPE_MTE2>(SCORE_NATIVE_READY);
                SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                CrossCoreSetFlag<0x2,PIPE_MTE3>(RETIRE_READY);CrossCoreWaitFlag<0x2,PIPE_MTE2>(RETIRE_ACK);
            } else vector.RunStage(stage,safe?5:0,true);
            bool nextSafe=false;
            if(index+1<count)nextSafe=band.Prepare(l,
                compact?base:base+l.Record((index+1)%2,0),bands[index+1],
                x.direct.q,x.direct.k,x.direct.g,x.ds,x.direct.beta,x.tail.exchange,x.direct.exponentDerivative,base,
                MonotoneRectangle(x,bands[index+1]),CacheScoreScalars(l,x.direct.rows),bands[index+1].query==bands[index+1].key,cacheMergeExp,
                compact,(index+1)%2,true,false);
            if(safe) {
                auto args=BandMerge(l,record,b,x.direct.exponentDerivative,slot,compact);
                args.dq={base+l.Offset(Key::Dq),l.kp,1};args.dk={base+l.Offset(Key::Dk),l.kp,1};args.dg={base+l.Offset(Key::Dg),l.kp,1};
                merge.RunBand(l,record,args,true,NativeScoreBand(b));
                band.Beta(l,record,b,x.direct.betaPartial,base,compact,slot);
            } else if(bandRows==64 && x.direct.rows==64 && count==1) {
                cacheMergeExp=false;merge.DisableCachedExp();
                ScorePipelineSub16Vector(vector,band,merge,score,scratch,l,base,x,col,width);
            } else if(b.query==b.key && b.m<=16 && b.n==b.m) {
                DirectScoreInputs s{x.direct.q,x.direct.k,x.direct.g,x.ds,
                    {base+l.Offset(Score::Dl),C,1},{base+l.Offset(Key::Dq),l.kp,1},
                    {base+l.Offset(Key::Dk),l.kp,1},{base+l.Offset(Key::Dg),l.kp,1},
                    x.direct.beta,x.direct.betaPartial,x.direct.rows,b.d,col,x.direct.exponentDerivative,true,
                    b.query,b.m,b.key,b.n};
                score.RunResident16(s,scratch,scratch[2048],scratch[4096]);
            } else {
                merge.Column(l,base,x.direct.rows,col,width,true);
                // DirectScore may reuse the arena tail occupied by the
                // source cache; later bands fall back to GM source reads.
                band.DisableSources();cacheMergeExp=false;merge.DisableCachedExp();
                DirectScoreInputs s{x.direct.q,x.direct.k,x.direct.g,x.ds,
                    {base+l.Offset(Score::Dl),C,1},{base+l.Offset(Key::Dq),l.kp,1},
                    {base+l.Offset(Key::Dk),l.kp,1},{base+l.Offset(Key::Dg),l.kp,1},
                    x.direct.beta,x.direct.betaPartial,x.direct.rows,0,0,x.direct.exponentDerivative,true};
                s.columns=b.d;s.columnStart=col;s.queryStart=b.query;s.queryRows=b.m;s.keyStart=b.key;s.keyRows=b.n;
                score.Run(s);merge.Column(l,base,x.direct.rows,col,width,false);
            }
            safe=nextSafe;
        }
        merge.Column(l,base,x.direct.rows,col,width,true);
        CrossCoreSetFlag<0x2,PIPE_MTE3>(RETIRE_READY);CrossCoreWaitFlag<0x2,PIPE_MTE2>(RETIRE_ACK);
    }
}
// Normal full-C64 owner route. Both AIVs prepare/merge different heads while
// the AIC issues each score product over the two records stage-major.
__aicore__ inline bool ScoreOwnerProbeCube(Cube &cube,const Layout &l,
                                           const FinalizeWorkInputs *x,uint32_t heads) {
    cube.RetireRecord();
    bool allSafe=true;
    for(uint32_t h=0;h<heads;++h)
        allSafe=allSafe && cube.BandSafe(x[h].tail.exchange);
    return allSafe;
}
__aicore__ inline bool ScoreOwnerProbeVector(MatrixVector &vector,const Layout &l,
                                             const FinalizeWorkInputs *x,uint32_t heads) {
    using namespace AscendC;
    ScoreBand probe;probe.Init(vector.OperandScratch());
    const uint32_t physical=GetSubBlockIdx();
    bool localSafe=true;
    if(physical<heads) {
        for(uint32_t col=0;col<l.k;col+=64) {
            const Band b{0,0,col,64,64,64};
            localSafe=localSafe && probe.ProbeFull(b,x[physical].direct.g,
                x[physical].direct.exponentDerivative,x[physical].tail.exchange,false);
        }
        probe.PublishSafe(localSafe,x[physical].tail.exchange);
    } else {
        vector.RetireDummy();
    }
    bool allSafe=true;
    for(uint32_t h=0;h<heads;++h) {
        GlobalTensor<float> flags;
        flags.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x[h].tail.exchange));
        DataCacheCleanAndInvalid<float,CacheLine::SINGLE_CACHE_LINE>(flags);
        allSafe=allSafe && flags.GetValue(0)!=0.f && flags.GetValue(8)!=0.f;
    }
    return allSafe;
}
__aicore__ inline void ScoreOwnerCube(Cube &cube,const Layout &l,uint64_t recordBase,
                                      uint64_t groupBase,const FinalizeWorkInputs *x,uint32_t heads) {
    using namespace AscendC;
    cube.RetireRecord(); // initial column factors from both AIV owners
    for(uint32_t col=0;col<l.k;col+=64) {
        const uint32_t slot=(col/64)%2;
        const Band b{0,0,col,64,64,64};
        cube.InvalidateScratch(groupBase,l.inputs);
        for(uint32_t h=0;h<heads;++h) {
            const uint64_t record=recordBase+h*l.recordBytes;
            const auto operands=PipelineBandProducts(l,record,b,record,64,slot,true);
            // The slot is reused at c+2. Its prior L1 resident tag must not
            // identify freshly published factors as the old column's bytes.
            cube.InvalidateScratch(operands.qPlus.address,64*64*4);
            cube.InvalidateScratch(operands.kPlus.address,64*64*4);
            cube.InvalidateScratch(operands.kMinus.address,64*64*4);
        }
        // Four stage units: query, key-plus, paired key-side sum, Rkk.
        // The pair must stay adjacent for each owner to keep its FP32
        // QkMinusGrad accumulator in the one live L0C slot.
        for(uint32_t phase=0;phase<4;++phase)for(uint32_t h=0;h<heads;++h) {
            const uint64_t record=recordBase+h*l.recordBytes;
            const auto operands=PipelineBandProducts(l,record,b,record,64,slot,true);
            const uint32_t count=phase==2?2:1;
            for(uint32_t part=0;part<count;++part) {
                const uint32_t kind=phase==0?0:phase==1?2:phase==3?4:(part==0?1:3);
                auto p=DescribeScore(static_cast<ScoreProduct>(kind),l,record,operands);
                const bool hold=phase==2 && part==0,accumulate=phase==2 && part==1;
                if(accumulate)p.out=operands.key;
                for(uint32_t j=0;j<Tiles(p);++j) {
                    const auto t=GetTile(p,j);
                    cube.Multiply(t.mp,t.np,Pad8(p.k),p.a.rowStride==1,p.b.rowStride==1,
                                  &p,t.row,t.col,true,accumulate,!hold);
                }
            }
        }
        CrossCoreSetFlag<0x2,PIPE_FIX>(SCORE_NATIVE_READY);
        if(col)cube.RetireRecord(); // previous slot's merge has retired
        if(col+64<l.k)cube.RetireRecord(); // next slot's factors are published
        cube.RetireRecord(); // both AIVs observed this native result
    }
    cube.RetireRecord(); // final column and beta are committed
}
__aicore__ inline void ScoreOwnerPrepareColumn(MatrixVector &vector,ScoreBand &band,
    const Layout &l,uint64_t recordBase,const FinalizeWorkInputs *x,uint32_t heads,
    uint32_t col,uint32_t slot) {
    const uint32_t physical=AscendC::GetSubBlockIdx();
    if(physical<heads) {
        const Band b{0,0,col,64,64,64};
        const uint64_t record=recordBase+physical*l.recordBytes;
        for(uint32_t half=0;half<2;++half) {
            band.SetVirtualHalf(half);
            band.Prepare(l,record,b,x[physical].direct.q,x[physical].direct.k,
                         x[physical].direct.g,x[physical].ds,x[physical].direct.beta,
                         x[physical].tail.exchange,x[physical].direct.exponentDerivative,
                         record,true,CacheScoreScalars(l,x[physical].direct.rows),
                         false,false,true,slot,false);
        }
    }
    vector.RetireDummy(); // one collective publication covers both owner factors
}
__aicore__ inline void ScoreOwnerVector(MatrixVector &vector,AscendC::LocalTensor<float> scratch,
                                        const Layout &l,uint64_t recordBase,
                                        const FinalizeWorkInputs *x,uint32_t heads) {
    using namespace AscendC;
    const uint32_t physical=GetSubBlockIdx();
    ScoreBand band;band.Init(vector.OperandScratch(),true);
    ScoreMerge merge;merge.Init(scratch);
    ScoreOwnerPrepareColumn(vector,band,l,recordBase,x,heads,0,0);
    for(uint32_t col=0;col<l.k;col+=64) {
        const uint32_t slot=(col/64)%2;
        const Band b{0,0,col,64,64,64};
        if(col+64<l.k)
            ScoreOwnerPrepareColumn(vector,band,l,recordBase,x,heads,col+64,slot^1);
        CrossCoreWaitFlag<0x2,PIPE_MTE2>(SCORE_NATIVE_READY);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        vector.RetireDummy(); // native result is now observable on both AIVs
        if(physical<heads) {
            const uint64_t record=recordBase+physical*l.recordBytes;
            for(uint32_t half=0;half<2;++half) {
                merge.SetVirtualHalf(half);
                merge.Column(l,record,64,col,64,false);
                merge.RunBand(l,record,BandMerge(l,record,b,
                    x[physical].direct.exponentDerivative,slot,true),true,true);
                band.SetVirtualHalf(half);
                band.Beta(l,record,b,x[physical].direct.betaPartial,record,true,slot);
                merge.Column(l,record,64,col,64,true);
            }
        }
        vector.RetireDummy(); // this slot is free for column c+2
    }
}

// G02 safe full-C64 consumer. The two score result slots and two factor slots
// are disjoint inside each owner record. No source still needed by F5 is used.
__aicore__ inline ScoreInputs PanelPipelineProducts(const Layout &l,uint64_t record,
                                                    const Band &b,uint32_t slot) {
    auto x=PanelBandProducts(l,record,b,slot);
    const uint64_t offset=4*(uint64_t(b.query)*C+b.key);
    x.ds={record+l.Offset(Value::Do)+offset,C,1};
    x.dlBeta={record+l.Offset(Value::Do)+C*C*4+offset,C,1};
    return x;
}
// Read pre-published F0 safety predicates from exchange without re-reading g or
// adding a cross-core barrier (F0 already retired both AIV owners' exchange words).
__aicore__ inline bool ScoreOwnerReadSafeCube(Cube &cube,const FinalizeWorkInputs *x,uint32_t heads) {
    bool allSafe=true;
    for(uint32_t h=0;h<heads;++h)allSafe=allSafe && cube.BandSafe(x[h].tail.exchange);
    return allSafe;
}
__aicore__ inline bool ScoreOwnerReadSafeVector(const FinalizeWorkInputs *x,uint32_t heads) {
    using namespace AscendC;
    bool allSafe=true;
    for(uint32_t h=0;h<heads;++h) {
        GlobalTensor<float> flags;
        flags.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x[h].tail.exchange));
        DataCacheCleanAndInvalid<float,CacheLine::SINGLE_CACHE_LINE>(flags);
        allSafe=allSafe && flags.GetValue(0)!=0.f && flags.GetValue(8)!=0.f;
    }
    return allSafe;
}
__aicore__ inline uint32_t ScoreOwnerReadModeCube(Cube &cube,const FinalizeWorkInputs *x,uint32_t heads) {
    using namespace AscendC;
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    uint32_t mode=2;
    for(uint32_t h=0;h<heads;++h) {
        GlobalTensor<float> flags;flags.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x[h].tail.exchange));
        DataCacheCleanAndInvalid<float,CacheLine::SINGLE_CACHE_LINE>(flags);
        const float v=flags.GetValue(0);
        const uint32_t m=(v>=1.5f)?2U:((v>=0.5f)?1U:0U);
        if(m<mode)mode=m;
    }
    return mode;
}
__aicore__ inline uint32_t ScoreOwnerReadModeVector(const FinalizeWorkInputs *x,uint32_t heads) {
    using namespace AscendC;
    uint32_t mode=2;
    for(uint32_t h=0;h<heads;++h) {
        GlobalTensor<float> flags;
        flags.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x[h].tail.exchange));
        DataCacheCleanAndInvalid<float,CacheLine::SINGLE_CACHE_LINE>(flags);
        const float v=flags.GetValue(0);
        const uint32_t m=(v>=1.5f)?2U:((v>=0.5f)?1U:0U);
        if(m<mode)mode=m;
    }
    return mode;
}
__aicore__ inline void ScoreOwnerPanelCube(Cube &cube,const Layout &l,uint64_t recordBase,
    uint64_t groupBase,const FinalizeWorkInputs *x) {
    using namespace AscendC;
    cube.RetireRecord(); // Factor0, both owner AIVs
    cube.InvalidateScratch(groupBase,l.inputs);
    for(uint32_t ci=0;ci<4;++ci) {
        const uint32_t col=ci*64,slot=ci%2;
        const Band b{0,0,col,64,64,64};
        if(ci>0) {
            for(uint32_t h=0;h<2;++h) {
                const uint64_t record=recordBase+h*l.recordBytes;
                const auto operands=PanelPipelineProducts(l,record,b,slot);
                // Keep dS and dLBeta pinned in L1 resident cache across all 4 columns;
                // only invalidate the reused qPlus/kPlus/kMinus factor planes.
                cube.InvalidateScratch(operands.qPlus.address,64*64*4);
                cube.InvalidateScratch(operands.kPlus.address,64*64*4);
                cube.InvalidateScratch(operands.kMinus.address,64*64*4);
            }
        }
        for(uint32_t phase=0;phase<4;++phase)for(uint32_t h=0;h<2;++h) {
            const uint64_t record=recordBase+h*l.recordBytes;
            const auto operands=PanelPipelineProducts(l,record,b,slot);
            const uint32_t count=phase==2?2:1;
            for(uint32_t part=0;part<count;++part) {
                const uint32_t kind=phase==0?0:phase==1?2:phase==3?4:(part==0?1:3);
                auto p=DescribeScore(static_cast<ScoreProduct>(kind),l,record,operands);
                const bool hold=phase==2 && part==0,accumulate=phase==2 && part==1;
                if(accumulate)p.out=operands.key;
                for(uint32_t j=0;j<Tiles(p);++j) {
                    const auto t=GetTile(p,j);
                    cube.Multiply(t.mp,t.np,Pad8(p.k),p.a.rowStride==1,p.b.rowStride==1,
                                  &p,t.row,t.col,true,accumulate,!hold,true,true);
                }
            }
        }
        CrossCoreSetFlag<0x2,PIPE_FIX>(SCORE_NATIVE_READY);
        if(ci)cube.RetireRecord(); // Free(ci-1), both halves written
        if(ci<3)cube.RetireRecord(); // Factor(ci+1), prepublished once
        cube.RetireRecord(); // Seen(ci), both AIVs consumed ID10
    }
    cube.RetireRecord(); // Free3
    cube.RetireRecord(); // F5 value and beta fold finished
}
__aicore__ inline void ScoreOwnerPanelPrepare(MatrixVector &vector,ScoreBand &band,
    const Layout &l,uint64_t recordBase,const FinalizeWorkInputs *x,uint32_t ci) {
    const uint32_t h=AscendC::GetSubBlockIdx(),col=ci*64;
    const uint64_t record=recordBase+h*l.recordBytes;
    const Band b{0,0,col,64,64,64};
    for(uint32_t half=0;half<2;++half) {
        band.SetVirtualHalf(half);
        band.PreparePanel(l,record,b,x[h].direct.q,x[h].direct.k,x[h].direct.g,
                          x[h].direct.exponentDerivative,ci%2);
    }
    vector.RetireDummy(); // Factor(ci), one two-AIV collective
}
template<class InputT,class GateT>
__aicore__ inline void ScoreOwnerPanelVector(MatrixVector &vector,
    AscendC::LocalTensor<float> scratch,const Layout &l,uint64_t recordBase,
    const FinalizeWorkInputs *x,bool negateDrk=false) {
    using namespace AscendC;
    const uint32_t h=GetSubBlockIdx();
    const uint64_t record=recordBase+h*l.recordBytes;
    ScoreBand band;band.Init(vector.OperandScratch(),true);
    DirectContributions direct;direct.Init(scratch,true);
    auto stash=vector.ScoreBetaScratch();
    auto projQ=stash[512],projK=stash[576];
    Duplicate(stash,0.f,640);PipeBarrier<PIPE_V>();
    direct.InitPanelBeta(x[h].direct);
    ScoreOwnerPanelPrepare(vector,band,l,recordBase,x,0);
    for(uint32_t ci=0;ci<4;++ci) {
        const uint32_t col=ci*64;
        const Band b{0,0,col,64,64,64};
        if(ci<3)ScoreOwnerPanelPrepare(vector,band,l,recordBase,x,ci+1);
        CrossCoreWaitFlag<0x2,PIPE_MTE2>(SCORE_NATIVE_READY);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        vector.RetireDummy(); // Seen(ci)
        const auto sc=PanelBandProducts(l,record,b,ci%2);
        for(uint32_t half=0;half<2;++half) {
            direct.RunKeyPanelMerged<GateT>(l,record,x[h].direct,
                sc.query,sc.da,sc.key,x[h].tail.dg,col,half,
                vector.OperandScratch(),projQ,projK,
                x[h].tail.useExp2!=0,negateDrk);
            band.SetVirtualHalf(half);
            band.BetaStash(l,record,b,stash,ci,ci%2);
            // Drain MTE3 writes from RunKeyPanelMerged after overlapping with BetaStash.
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        vector.RetireDummy(); // Free(ci), gradient GM and last factor read
    }
    for(uint32_t half=0;half<2;++half) {
        direct.RunValuePanels<InputT>(l,record,x[h].direct,half);
        direct.CommitPanelBeta(x[h].direct,stash,half);
    }
    vector.RetireDummy(); // F5 value and beta fold
}
// Owner-parallel B=16 banded score route for KV256 gate-on.
// Both AIVs own separate heads in parallel; AIC executes all 7 bands x 2 heads
// in one continuous Cube burst per 64-col panel with full 2-slot double buffering.
__aicore__ inline void ScoreOwnerBanded16Cube(Cube &cube,const Layout &l,uint64_t recordBase,
    uint64_t groupBase,const FinalizeWorkInputs *x) {
    using namespace AscendC;
    cube.RetireRecord(); // Factor0 (and ValuePanels/ExtractRhDiag finished on both AIVs)
    cube.InvalidateScratch(groupBase,l.inputs);
    for(uint32_t ci=0;ci<4;++ci) {
        const uint32_t slot=ci%2;
        if(ci>0) {
            for(uint32_t h=0;h<2;++h) {
                const uint64_t record=recordBase+h*l.recordBytes;
                if(slot==0) {
                    cube.InvalidateScratch(record+l.Offset(Key::Rk),56*1024);
                    cube.InvalidateScratch(record+l.Offset(Key::Band),40*1024);
                } else {
                    cube.InvalidateScratch(record+l.Offset(Key::Dw),56*1024);
                    cube.InvalidateScratch(record+l.Offset(Value::Drv),40*1024);
                }
            }
        }
        for(uint32_t h=0;h<2;++h)for(uint32_t bi=0;bi<7;++bi) {
            const uint64_t record=recordBase+h*l.recordBytes;
            const auto operands=Banded16Products(l,record,bi,slot);
            for(uint32_t phase=0;phase<4;++phase) {
                const uint32_t count=phase==2?2:1;
                for(uint32_t part=0;part<count;++part) {
                    const uint32_t kind=phase==0?0:phase==1?2:phase==3?4:(part==0?1:3);
                    auto p=DescribeScore(static_cast<ScoreProduct>(kind),l,record,operands);
                    const bool hold=phase==2 && part==0,accumulate=phase==2 && part==1;
                    if(accumulate)p.out=operands.key;
                    for(uint32_t j=0;j<Tiles(p);++j) {
                        const auto t=GetTile(p,j);
                        cube.Multiply(t.mp,t.np,Pad8(p.k),p.a.rowStride==1,p.b.rowStride==1,
                                      &p,t.row,t.col,true,accumulate,!hold,true,true);
                    }
                }
            }
        }
        CrossCoreSetFlag<0x2,PIPE_FIX>(SCORE_NATIVE_READY);
        if(ci)cube.RetireRecord(); // Free(ci-1)
        if(ci<3)cube.RetireRecord(); // Factor(ci+1)
        cube.RetireRecord(); // Seen(ci)
    }
    cube.RetireRecord(); // Free3 + beta/param commit
}
__aicore__ inline void ScoreOwnerBanded16Prepare(MatrixVector &vector,ScoreBand &band,
    const Layout &l,uint64_t recordBase,const FinalizeWorkInputs *x,uint32_t ci) {
    const uint32_t h=AscendC::GetSubBlockIdx(),col=ci*64;
    const uint64_t record=recordBase+h*l.recordBytes;
    for(uint32_t half=0;half<2;++half) {
        band.SetVirtualHalf(half);
        band.PrepareBanded16(l,record,col,x[h].direct.q,x[h].direct.k,x[h].direct.g,
                             x[h].direct.exponentDerivative,ci%2);
    }
    vector.RetireDummy(); // Factor(ci)
}
template<class InputT,class GateT>
__aicore__ inline void ScoreOwnerBanded16Vector(MatrixVector &vector,
    AscendC::LocalTensor<float> scratch,const Layout &l,uint64_t recordBase,
    const FinalizeWorkInputs *x,bool negateDrk=false) {
    using namespace AscendC;
    const uint32_t h=GetSubBlockIdx();
    const uint64_t record=recordBase+h*l.recordBytes;
    ScoreBand band;band.Init(vector.OperandScratch(),true);
    DirectContributions direct;direct.Init(scratch,true);
    auto stash=vector.ScoreBetaScratch();
    auto projQ=stash[512],projK=stash[576],rhDiag=stash[640];
    Duplicate(stash,0.f,640);PipeBarrier<PIPE_V>();
    direct.InitPanelBeta(x[h].direct);
    // Free Value::Drv (64 KiB) and Key::Band (64 KiB) before Factor0 writes into them.
    for(uint32_t half=0;half<2;++half) {
        direct.RunValuePanels<InputT>(l,record,x[h].direct,half);
    }
    direct.ExtractRhDiag(l,record,rhDiag);
    float aExp=1.f;
    if(x[h].tail.aLog) {
        auto aBuf=vector.OperandScratch();
        GlobalTensor<float> aGm;aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x[h].tail.aLog));
        DataCopyExtParams acp{1,4,0,0,0};
        DataCopyPadExtParams<float> apad{true,0,7,0.f};
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        DataCopyPad(aBuf,aGm,acp,apad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Exp(aBuf,aBuf,8);
        SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
        aExp=aBuf.GetValue(0);
    }
    ScoreOwnerBanded16Prepare(vector,band,l,recordBase,x,0);
    float totalA=0.f;
    for(uint32_t ci=0;ci<4;++ci) {
        const uint32_t col=ci*64,slot=ci%2;
        if(ci<3)ScoreOwnerBanded16Prepare(vector,band,l,recordBase,x,ci+1);
        CrossCoreWaitFlag<0x2,PIPE_MTE2>(SCORE_NATIVE_READY);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        vector.RetireDummy(); // Seen(ci)
        ScoreInputs bandOut[7];
        for(uint32_t bi=0;bi<7;++bi)bandOut[bi]=Banded16Products(l,record,bi,slot);
        for(uint32_t half=0;half<2;++half) {
            totalA+=direct.RunKeyPanelBanded16<GateT>(l,record,x[h].direct,bandOut,
                x[h].tail.raw,x[h].tail.bias,x[h].tail.dg,x[h].tail.parameterPartial,
                col,half,vector.OperandScratch(),projQ,projK,rhDiag,
                aExp,x[h].tail.lowerBound,x[h].tail.gateMode,x[h].tail.useExp2!=0,negateDrk);
            band.SetVirtualHalf(half);
            band.BetaStashBanded16(l,record,stash,ci,slot);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        if(ci<3)vector.RetireDummy(); // Free(ci)
    }
    for(uint32_t half=0;half<2;++half)direct.CommitPanelBeta(x[h].direct,stash,half);
    // Write scalar totalA to parameterPartial[l.kp]
    {
        auto aBuf=vector.OperandScratch();
        Duplicate(aBuf,totalA,8);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        GlobalTensor<float> pGm;
        pGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x[h].tail.parameterPartial));
        DataCopyExtParams cp{1,4,0,0,0};
        DataCopyPad(pGm[l.kp],aBuf,cp);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    vector.RetireDummy(); // Free3 + beta/param commit
}
// Owner-parallel B=32 banded score route for KV256 gate-on (3 uniform 32x32 bands,
// head-outer band-inner 100% L1 resident cache hit rate, batched 96x32 AIV DMAs).
__aicore__ inline void ScoreOwnerBanded32Cube(Cube &cube,const Layout &l,uint64_t recordBase,
    uint64_t groupBase,const FinalizeWorkInputs *x) {
    using namespace AscendC;
    cube.RetireRecord(); // Factor0 (and ValuePanels finished on both AIVs)
    cube.InvalidateScratch(groupBase,l.inputs);
    for(uint32_t ci=0;ci<4;++ci) {
        const uint32_t slot=ci%2;
        if(ci>0) {
            for(uint32_t h=0;h<2;++h) {
                const uint64_t record=recordBase+h*l.recordBytes;
                if(slot==0) {
                    cube.InvalidateScratch(record+l.Offset(Key::Rk),48*1024);
                    cube.InvalidateScratch(record+l.Offset(Value::Drv),24*1024);
                } else {
                    cube.InvalidateScratch(record+l.Offset(Key::Dw),48*1024);
                    cube.InvalidateScratch(record+l.Offset(Value::Drv)+24576ULL,24*1024);
                }
            }
        }
        // Head-outer, band-inner: all 5 operands of one 32x32 band fit simultaneously
        // in the 8-slot L1 resident cache with 100% reuse across phases 0..3.
        for(uint32_t h=0;h<2;++h)for(uint32_t bi=0;bi<3;++bi) {
            const uint64_t record=recordBase+h*l.recordBytes;
            const auto operands=Banded32Products(l,record,bi,slot);
            for(uint32_t phase=0;phase<4;++phase) {
                const uint32_t count=phase==2?2:1;
                for(uint32_t part=0;part<count;++part) {
                    const uint32_t kind=phase==0?0:phase==1?2:phase==3?4:(part==0?1:3);
                    auto p=DescribeScore(static_cast<ScoreProduct>(kind),l,record,operands);
                    const bool hold=phase==2 && part==0,accumulate=phase==2 && part==1;
                    if(accumulate)p.out=operands.key;
                    for(uint32_t j=0;j<Tiles(p);++j) {
                        const auto t=GetTile(p,j);
                        cube.Multiply(t.mp,t.np,Pad8(p.k),p.a.rowStride==1,p.b.rowStride==1,
                                      &p,t.row,t.col,true,accumulate,!hold,true,true);
                    }
                }
            }
        }
        CrossCoreSetFlag<0x2,PIPE_FIX>(SCORE_NATIVE_READY);
        if(ci)cube.RetireRecord(); // Free(ci-1)
        if(ci<3)cube.RetireRecord(); // Factor(ci+1)
        cube.RetireRecord(); // Seen(ci)
    }
    cube.RetireRecord(); // Free3 + beta/param commit
}
__aicore__ inline void ScoreOwnerBanded32Prepare(MatrixVector &vector,ScoreBand &band,
    const Layout &l,uint64_t recordBase,const FinalizeWorkInputs *x,uint32_t ci) {
    const uint32_t h=AscendC::GetSubBlockIdx(),col=ci*64;
    const uint64_t record=recordBase+h*l.recordBytes;
    for(uint32_t half=0;half<2;++half) {
        band.SetVirtualHalf(half);
        band.PrepareBanded32(l,record,col,x[h].direct.q,x[h].direct.k,x[h].direct.g,
                             x[h].direct.exponentDerivative,ci%2);
    }
    vector.RetireDummy(); // Factor(ci)
}
template<class InputT,class GateT>
__aicore__ inline void ScoreOwnerBanded32Vector(MatrixVector &vector,
    AscendC::LocalTensor<float> scratch,const Layout &l,uint64_t recordBase,
    const FinalizeWorkInputs *x,bool negateDrk=false) {
    using namespace AscendC;
    const uint32_t h=GetSubBlockIdx();
    const uint64_t record=recordBase+h*l.recordBytes;
    ScoreBand band;band.Init(vector.OperandScratch(),true);
    DirectContributions direct;direct.Init(scratch,true);
    auto stash=vector.ScoreBetaScratch();
    auto projQ=stash[512],projK=stash[576];
    Duplicate(stash,0.f,640);PipeBarrier<PIPE_V>();
    direct.InitPanelBeta(x[h].direct);
    // Free Value::Drv (64 KiB) for kMinus0/kMinus1; Key::Band[0..32K) stays live for CUBE_RH.
    for(uint32_t half=0;half<2;++half) {
        direct.RunValuePanels<InputT>(l,record,x[h].direct,half);
    }
    float aExp=1.f;
    if(x[h].tail.aLog) {
        auto aBuf=vector.OperandScratch();
        GlobalTensor<float> aGm;aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x[h].tail.aLog));
        DataCopyExtParams acp{1,4,0,0,0};
        DataCopyPadExtParams<float> apad{true,0,7,0.f};
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        DataCopyPad(aBuf,aGm,acp,apad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Exp(aBuf,aBuf,8);
        SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
        aExp=aBuf.GetValue(0);
    }
    ScoreOwnerBanded32Prepare(vector,band,l,recordBase,x,0);
    float totalA=0.f;
    for(uint32_t ci=0;ci<4;++ci) {
        const uint32_t col=ci*64,slot=ci%2;
        if(ci<3)ScoreOwnerBanded32Prepare(vector,band,l,recordBase,x,ci+1);
        CrossCoreWaitFlag<0x2,PIPE_MTE2>(SCORE_NATIVE_READY);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        vector.RetireDummy(); // Seen(ci)
        const auto sc0=Banded32Products(l,record,0,slot);
        for(uint32_t half=0;half<2;++half) {
            totalA+=direct.RunKeyPanelBanded32<GateT>(l,record,x[h].direct,
                sc0.query,sc0.da,sc0.key,
                x[h].tail.raw,x[h].tail.bias,x[h].tail.dg,x[h].tail.parameterPartial,
                col,half,vector.OperandScratch(),projQ,projK,
                aExp,x[h].tail.lowerBound,x[h].tail.gateMode,x[h].tail.useExp2!=0,negateDrk);
            band.SetVirtualHalf(half);
            band.BetaStashBanded32(l,record,stash,ci,slot);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        if(ci<3)vector.RetireDummy(); // Free(ci)
    }
    for(uint32_t half=0;half<2;++half)direct.CommitPanelBeta(x[h].direct,stash,half);
    {
        auto aBuf=vector.OperandScratch();
        Duplicate(aBuf,totalA,8);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        GlobalTensor<float> pGm;
        pGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x[h].tail.parameterPartial));
        DataCopyExtParams cp{1,4,0,0,0};
        DataCopyPad(pGm[l.kp],aBuf,cp);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    vector.RetireDummy(); // Free3 + beta/param commit
}
// Owner-parallel B=32 (mode=2) / B=16 (mode=1) banded score route for K in {64, 128}, V>=64, heads==2, rows==64.
// Also outputs per-head modes so mixed pairs (e.g. head 0 B32-safe, head 1 unsafe) can
// still use bandRows=32 on the safe head during ScorePipeline fallback.
__aicore__ inline uint32_t ScoreOwnerSmallBandedProbeCube(Cube &cube,const FinalizeWorkInputs *x,uint32_t *headModes) {
    using namespace AscendC;
    cube.RetireRecord();
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    uint32_t mode=2;
    for(uint32_t h=0;h<2;++h) {
        GlobalTensor<float> flags;flags.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x[h].tail.exchange));
        DataCacheCleanAndInvalid<float,CacheLine::SINGLE_CACHE_LINE>(flags);
        const float v=flags.GetValue(0);
        const uint32_t m=(v>=1.5f)?2U:((v>=0.5f)?1U:0U);
        headModes[h]=m;
        if(m<mode)mode=m;
    }
    return mode;
}
__aicore__ inline uint32_t ScoreOwnerSmallBandedProbeVector(MatrixVector &vector,const Layout &l,
                                                            const FinalizeWorkInputs *x,uint32_t *headModes) {
    using namespace AscendC;
    ScoreBand probe;probe.Init(vector.OperandScratch());
    const uint32_t h=GetSubBlockIdx();
    bool safe32=true;
    for(uint32_t col=0;col<l.k && safe32;col+=64) {
        const Band b0{0,0,col,32,32,64},b1{32,32,col,32,32,64};
        safe32=safe32 && probe.DiagonalSafe(b0,x[h].direct.g,x[h].direct.exponentDerivative)
                      && probe.DiagonalSafe(b1,x[h].direct.g,x[h].direct.exponentDerivative);
    }
    uint32_t localMode=safe32?2U:0U;
    if(!safe32) {
        bool safe16=true;
        for(uint32_t col=0;col<l.k && safe16;col+=64) {
            for(uint32_t q=0;q<64 && safe16;q+=16) {
                const Band b{q,q,col,16,16,64};
                safe16=safe16 && probe.DiagonalSafe(b,x[h].direct.g,x[h].direct.exponentDerivative);
            }
        }
        localMode=safe16?1U:0U;
    }
    auto words=vector.OperandScratch()[10432];
    Duplicate(words,static_cast<float>(localMode),16);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    GlobalTensor<float> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x[h].tail.exchange));
    DataCopyExtParams cp{1,16*4,0,0,0};
    DataCopyPad(gm,words,cp);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    vector.RetireDummy();
    uint32_t mode=2;
    for(uint32_t i=0;i<2;++i) {
        GlobalTensor<float> flags;flags.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x[i].tail.exchange));
        DataCacheCleanAndInvalid<float,CacheLine::SINGLE_CACHE_LINE>(flags);
        const float v=flags.GetValue(0);
        const uint32_t m=(v>=1.5f)?2U:((v>=0.5f)?1U:0U);
        headModes[i]=m;
        if(m<mode)mode=m;
    }
    return mode;
}
__aicore__ inline void ScoreOwnerSmallBanded32Cube(Cube &cube,const Layout &l,uint64_t recordBase,
    uint64_t groupBase,const FinalizeWorkInputs *x) {
    using namespace AscendC;
    for(uint32_t col=0;col<l.k;col+=64) {
        cube.RetireRecord(); // AIVs finished preparing scalars (col==0) + factors for col
        cube.InvalidateScratch(groupBase,l.inputs);
        for(uint32_t h=0;h<2;++h) {
            const uint64_t record=recordBase+h*l.recordBytes;
            const uint64_t scratchBase=groupBase+l.Record(1,h);
            for(uint32_t bi=0;bi<3;++bi) {
                const auto operands=SmallBanded32Products(scratchBase,bi);
                for(uint32_t phase=0;phase<4;++phase) {
                    const uint32_t count=phase==2?2:1;
                    for(uint32_t part=0;part<count;++part) {
                        const uint32_t kind=phase==0?0:phase==1?2:phase==3?4:(part==0?1:3);
                        auto p=DescribeScore(static_cast<ScoreProduct>(kind),l,record,operands);
                        const bool hold=phase==2 && part==0,accumulate=phase==2 && part==1;
                        if(accumulate)p.out=operands.key;
                        for(uint32_t j=0;j<Tiles(p);++j) {
                            const auto t=GetTile(p,j);
                            cube.Multiply(t.mp,t.np,Pad8(p.k),p.a.rowStride==1,p.b.rowStride==1,
                                          &p,t.row,t.col,true,accumulate,!hold);
                        }
                    }
                }
            }
        }
        CrossCoreSetFlag<0x2,PIPE_FIX>(SCORE_NATIVE_READY);
        cube.RetireRecord(); // Seen(col)
        cube.RetireRecord(); // Done(col)
    }
}
__aicore__ inline void ScoreOwnerSmallBanded32Vector(MatrixVector &vector,
    AscendC::LocalTensor<float> scratch,const Layout &l,uint64_t recordBase,
    uint64_t groupBase,const FinalizeWorkInputs *x) {
    using namespace AscendC;
    const uint32_t h=GetSubBlockIdx();
    const uint64_t record=recordBase+h*l.recordBytes;
    const uint64_t scratchBase=groupBase+l.Record(1,h);
    ScoreBand band;band.Init(vector.OperandScratch());
    ScoreMerge merge;merge.Init(scratch);
    for(uint32_t half=0;half<2;++half) {
        band.SetVirtualHalf(half);
        band.PrepareSmallScalars(l,record,scratchBase,x[h].ds,x[h].direct.beta);
    }
    for(uint32_t col=0;col<l.k;col+=64) {
        for(uint32_t half=0;half<2;++half) {
            band.SetVirtualHalf(half);
            band.PrepareSmallBanded32(scratchBase,col,x[h].direct.q,x[h].direct.k,
                                      x[h].direct.g,x[h].direct.exponentDerivative);
        }
        vector.RetireDummy(); // Factors ready for col
        CrossCoreWaitFlag<0x2,PIPE_MTE2>(SCORE_NATIVE_READY);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        vector.RetireDummy(); // Seen(col)
        for(uint32_t half=0;half<2;++half) {
            merge.SetVirtualHalf(half);
            merge.Column(l,record,64,col,64,false);
            merge.RunSmallBanded32(scratchBase,col,x[h].direct.g,x[h].direct.exponentDerivative);
            merge.Column(l,record,64,col,64,true);
        }
        band.BetaSmallBanded32(l,record,scratchBase,x[h].direct.betaPartial);
        vector.RetireDummy(); // Done(col)
    }
}
__aicore__ inline void ScoreOwnerSmallBanded16Cube(Cube &cube,const Layout &l,uint64_t recordBase,
    uint64_t groupBase,const FinalizeWorkInputs *x) {
    using namespace AscendC;
    for(uint32_t col=0;col<l.k;col+=64) {
        cube.RetireRecord(); // AIVs finished preparing scalars (col==0) + factors for col
        cube.InvalidateScratch(groupBase,l.inputs);
        for(uint32_t h=0;h<2;++h) {
            const uint64_t record=recordBase+h*l.recordBytes;
            const uint64_t scratchBase=groupBase+l.Record(1,h);
            for(uint32_t bi=0;bi<7;++bi) {
                const auto operands=SmallBanded16Products(scratchBase,bi);
                for(uint32_t phase=0;phase<4;++phase) {
                    const uint32_t count=phase==2?2:1;
                    for(uint32_t part=0;part<count;++part) {
                        const uint32_t kind=phase==0?0:phase==1?2:phase==3?4:(part==0?1:3);
                        auto p=DescribeScore(static_cast<ScoreProduct>(kind),l,record,operands);
                        const bool hold=phase==2 && part==0,accumulate=phase==2 && part==1;
                        if(accumulate)p.out=operands.key;
                        for(uint32_t j=0;j<Tiles(p);++j) {
                            const auto t=GetTile(p,j);
                            cube.Multiply(t.mp,t.np,Pad8(p.k),p.a.rowStride==1,p.b.rowStride==1,
                                          &p,t.row,t.col,true,accumulate,!hold);
                        }
                    }
                }
            }
        }
        CrossCoreSetFlag<0x2,PIPE_FIX>(SCORE_NATIVE_READY);
        cube.RetireRecord(); // Seen(col)
        cube.RetireRecord(); // Done(col)
    }
}
__aicore__ inline void ScoreOwnerSmallBanded16Vector(MatrixVector &vector,
    AscendC::LocalTensor<float> scratch,const Layout &l,uint64_t recordBase,
    uint64_t groupBase,const FinalizeWorkInputs *x) {
    using namespace AscendC;
    const uint32_t h=GetSubBlockIdx();
    const uint64_t record=recordBase+h*l.recordBytes;
    const uint64_t scratchBase=groupBase+l.Record(1,h);
    ScoreBand band;band.Init(vector.OperandScratch());
    ScoreMerge merge;merge.Init(scratch);
    for(uint32_t half=0;half<2;++half) {
        band.SetVirtualHalf(half);
        band.PrepareSmallScalars(l,record,scratchBase,x[h].ds,x[h].direct.beta);
    }
    for(uint32_t col=0;col<l.k;col+=64) {
        for(uint32_t half=0;half<2;++half) {
            band.SetVirtualHalf(half);
            band.PrepareSmallBanded16(scratchBase,col,x[h].direct.q,x[h].direct.k,
                                      x[h].direct.g,x[h].direct.exponentDerivative);
        }
        vector.RetireDummy(); // Factors ready for col
        CrossCoreWaitFlag<0x2,PIPE_MTE2>(SCORE_NATIVE_READY);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        vector.RetireDummy(); // Seen(col)
        for(uint32_t half=0;half<2;++half) {
            merge.SetVirtualHalf(half);
            merge.Column(l,record,64,col,64,false);
            merge.RunSmallBanded16(scratchBase,col,x[h].direct.g,x[h].direct.exponentDerivative);
            merge.Column(l,record,64,col,64,true);
        }
        band.BetaSmallBanded16(l,record,scratchBase,x[h].direct.betaPartial);
        vector.RetireDummy(); // Done(col)
    }
}
} // namespace KDA::Arch22::Pipeline64
