// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "tail.h"
#include "../p64/finalize_pair.h"
#include "single_row.h"
#include "score_wide.h"
// C32 scheduling adapters derived from the fixed baseline FinalizeHeads. The
// owning executor supplies persistent engines; these functions never allocate
// a pipe, reset counters, end credits, or launch a kernel. C64 remains unchanged.
namespace KDA::Arch22::Fused32::BackwardPipeline {
using namespace KDA::Arch22::Pipeline64;
__aicore__ inline bool CombineDa(const Layout &l,uint64_t base,uint32_t rows,const Inputs &x) {
    return DirectOperand(Describe(ProductKind::DaKey,l,base,rows,x)) &&
           DirectOperand(Describe(ProductKind::DaValue,l,base,rows,x));
}
template<bool FactorsPrepared=false>
__aicore__ inline void FinalizeCube(Cube &cube,GM_ADDR workspace,const Layout &l,
                                    const FinalizeWorkInputs &input) {
    using namespace AscendC;
    const auto *x=&input;
    constexpr uint32_t heads=1;
    const uint64_t base=reinterpret_cast<uint64_t>(workspace);
    const uint32_t rows=input.direct.rows;
    const uint32_t bandRows=input.tail.gateMode==0 && l.vp>=64?64:24;
        if constexpr(!FactorsPrepared)if(rows!=1 || SingleRowDirect(l))for(uint32_t h=0;h<heads;++h)cube.RetireRecord();
        const bool combineDa=CombineDa(l,base,rows,x[0].products);
        for(uint32_t i=0;i<(rows==1?2U:8U);++i) {
            if(i==4 && combineDa)continue;
            cube.InvalidateScratch(base,l.inputs);
            if(i==3 && combineDa) {
                const auto a=Describe(ProductKind::DaKey,l,base,rows,x[0].products);
                const auto b=Describe(ProductKind::DaValue,l,base,rows,x[0].products);
                for(uint32_t j=0;j<Tiles(a);++j) {
                    const auto t=GetTile(a,j);
                    cube.Multiply(t.mp,t.np,Pad8(a.k),a.a.rowStride==1,a.b.rowStride==1,&a,t.row,t.col,true,false,false);
                    cube.Multiply(t.mp,t.np,Pad8(b.k),b.a.rowStride==1,b.b.rowStride==1,&b,t.row,t.col,true,true,true);
                }
                CrossCoreSetFlag<0x2,PIPE_FIX>(SCORE_NATIVE_READY);cube.RetireRecord();continue;
            }
            bool native=true;
            for(uint32_t h=0;h<heads;++h) {
                const auto p=FinalizeProduct(static_cast<ProductKind>(i),l,base+h*l.recordBytes,rows,x[h].products);
                native=native && DirectOperand(p) && p.epilogue==Epilogue::Assign;
            }
            for(uint32_t h=0;h<heads;++h) {
                const auto p=FinalizeProduct(static_cast<ProductKind>(i),l,base+h*l.recordBytes,rows,x[h].products);
                for(uint32_t j=0;j<Tiles(p);++j) {
                    auto t=GetTile(p,j);cube.Multiply(t.mp,t.np,Pad8(p.k),p.a.rowStride==1,p.b.rowStride==1,
                        DirectOperand(p)?&p:nullptr,t.row,t.col,native);
                }
            }
            if(native)CrossCoreSetFlag<0x2,PIPE_FIX>(SCORE_NATIVE_READY);
            cube.RetireRecord();
        }
        cube.RetireRecord();
        if(rows==1)cube.RetireRecord();
        else if(l.k==64 && l.v==64)cube.RetireRecord();
        else if(rows==32 && l.k%64==0)WideScoreCube(cube,l,base,x[0]);
        else if(heads==1)ScorePipelineCube(cube,l,base,x[0],bandRows);
        else {
        for(uint32_t col=0;col<l.k;col+=64)
        for(uint32_t qi=0;qi<rows;qi+=bandRows)for(uint32_t kj=0;kj<=qi;kj+=bandRows) {
            Band b{qi,kj,col,rows-qi<bandRows?rows-qi:bandRows,rows-kj<bandRows?rows-kj:bandRows,l.k-col<64?l.k-col:64};
            bool safe[2];
            cube.InvalidateScratch(base,l.inputs);
            for(uint32_t h=0;h<heads;++h) {
                cube.RetireRecord();safe[h]=cube.BandSafe(x[h].tail.exchange);cube.RetireRecord();
            }
            for(uint32_t i=0;i<5;++i)for(uint32_t h=0;h<heads;++h) {
                if(!safe[h])continue;
                const uint64_t record=base+h*l.recordBytes;
                const auto p=DescribeScore(static_cast<ScoreProduct>(i),l,record,BandProducts(l,record,b));
                for(uint32_t j=0;j<Tiles(p);++j) {
                    auto t=GetTile(p,j);cube.Multiply(t.mp,t.np,Pad8(p.k),p.a.rowStride==1,p.b.rowStride==1,
                        DirectOperand(p)?&p:nullptr,t.row,t.col);
                }
            }
            cube.RetireRecord();cube.RetireRecord();
        }
        }
        for(uint32_t h=0;h<heads;++h) {
            TailExchangeCube(rows,x[h].tail.normalize);cube.RetireRecord();
        }
}
struct NoPhaseClock { __aicore__ inline void operator()(uint32_t) const {} };
template<class InputT,class GateT,class BetaT,bool FactorsPrepared=false,class Callback=NoStageCallback,class Clock=NoPhaseClock>
__aicore__ inline void FinalizeVector(MatrixVector &vector,AscendC::LocalTensor<float> scratch,
    GM_ADDR workspace,const Layout &l,const FinalizeWorkInputs &input,Callback callback=Callback{},Clock clock=Clock{}) {
    using namespace AscendC;
    const auto *x=&input;
    constexpr uint32_t heads=1;
    const uint64_t base=reinterpret_cast<uint64_t>(workspace);
    const uint32_t rows=input.direct.rows;
    const uint32_t bandRows=input.tail.gateMode==0 && l.vp>=64?64:24;
        clock(11);
        if constexpr(!FactorsPrepared) {
            if(rows==1 && SingleRowDirect(l)) {
                PrepareSingleRow(vector,l,base,x[0]);
                CrossCoreSetFlag<0x2,PIPE_MTE3>(RETIRE_READY);CrossCoreWaitFlag<0x2,PIPE_MTE2>(RETIRE_ACK);
            } else if(rows!=1)for(uint32_t h=0;h<heads;++h)
                vector.Prepare<InputT>(l,base+h*l.recordBytes,rows,x[h].direct.k,x[h].direct.g,
                    x[h].direct.value,x[h].direct.beta,x[h].tail.useExp2);
        }
        const bool combineDa=CombineDa(l,base,rows,x[0].products);
        for(uint32_t i=0;i<(rows==1?2U:8U);++i) {
            if(i==4 && combineDa)continue;
            Product stage[2];bool native=true;
            for(uint32_t h=0;h<heads;++h) {
                stage[h]=FinalizeProduct(static_cast<ProductKind>(i),l,base+h*l.recordBytes,rows,x[h].products);
                native=native && DirectOperand(stage[h]) && stage[h].epilogue==Epilogue::Assign;
            }
            if(native) {
                CrossCoreWaitFlag<0x2,PIPE_MTE2>(SCORE_NATIVE_READY);
                CrossCoreSetFlag<0x2,PIPE_MTE3>(RETIRE_READY);CrossCoreWaitFlag<0x2,PIPE_MTE2>(RETIRE_ACK);
            } else {
                if(i==0)vector.RunStage(stage,heads,true,callback);
                else vector.RunStage(stage,heads,true);
            }
        }
        if(rows==1) {
            IO io;io.Init(vector.OperandScratch());
            io.Copy<float>({base+l.Offset(Key::Drk),l.kp,1},{base+l.Offset(Key::Dw),l.kp,1},1,l.k);
            io.Copy<float>({base+l.Offset(Value::Drv),l.vp,1},x[0].products.du,1,l.v);
            io.Copy<float>({base+l.Offset(Score::Dl),64,1},{},1,32,true);
        }
        clock(12);
        DirectContributions direct;direct.Init(scratch);
        for(uint32_t h=0;h<heads;++h)direct.Run<InputT>(l,base+h*l.recordBytes,x[h].direct);
        if(heads==1 && CacheScoreScalars(l,rows)) {
            ScoreBand scalar;scalar.Init(vector.OperandScratch());
            scalar.PrepareScalars(l,base,rows,x[0].ds,x[0].direct.beta);
        }
        CrossCoreSetFlag<0x2,PIPE_MTE3>(RETIRE_READY);CrossCoreWaitFlag<0x2,PIPE_MTE2>(RETIRE_ACK);
        clock(13);
        if(rows==1) {
            SingleRowScore(scratch,l,base,x[0]);
            CrossCoreSetFlag<0x2,PIPE_MTE3>(RETIRE_READY);CrossCoreWaitFlag<0x2,PIPE_MTE2>(RETIRE_ACK);
        } else if(l.k==64 && l.v==64) {
            DirectScore score;score.Init(scratch);
            DirectScoreInputs s{x[0].direct.q,x[0].direct.k,x[0].direct.g,x[0].ds,
                {base+l.Offset(Score::Dl),64,1},{base+l.Offset(Key::Dq),l.kp,1},
                {base+l.Offset(Key::Dk),l.kp,1},{base+l.Offset(Key::Dg),l.kp,1},
                x[0].direct.beta,x[0].direct.betaPartial,rows,64,0,x[0].direct.exponentDerivative,true};
            score.Run(s);
            CrossCoreSetFlag<0x2,PIPE_MTE3>(RETIRE_READY);CrossCoreWaitFlag<0x2,PIPE_MTE2>(RETIRE_ACK);
        } else if(rows==32 && l.k%64==0)WideScoreVector(vector,scratch,l,base,x[0]);
        else if(heads==1)ScorePipelineVector(vector,scratch,l,base,x[0],bandRows);
        else {
        ScoreBand band;band.Init(vector.OperandScratch());ScoreMerge merge;merge.Init(scratch);DirectScore score;score.Init(scratch);
        for(uint32_t col=0;col<l.k;col+=64) {
        const bool resident=heads==1;
        const uint32_t width=l.k-col<64?l.k-col:64;
        if(resident)merge.Column(l,base,rows,col,width,false);
        for(uint32_t qi=0;qi<rows;qi+=bandRows)for(uint32_t kj=0;kj<=qi;kj+=bandRows) {
            Band b{qi,kj,col,rows-qi<bandRows?rows-qi:bandRows,rows-kj<bandRows?rows-kj:bandRows,l.k-col<64?l.k-col:64};
            bool safe[2];Product stage[10];
            for(uint32_t h=0;h<heads;++h) {
                const uint64_t record=base+h*l.recordBytes;
                safe[h]=band.Prepare(l,record,b,x[h].direct.q,x[h].direct.k,x[h].direct.g,x[h].ds,
                    x[h].direct.beta,x[h].tail.exchange,x[h].direct.exponentDerivative);
                for(uint32_t i=0;i<5;++i)
                    stage[i*heads+h]=DescribeScore(static_cast<ScoreProduct>(i),l,record,BandProducts(l,record,b));
            }
            Product active[10];uint32_t count=0;
            for(uint32_t i=0;i<5;++i)for(uint32_t h=0;h<heads;++h)
                if(safe[h])active[count++]=stage[i*heads+h];
            vector.RunStage(active,count,true);
            for(uint32_t h=0;h<heads;++h) {
                const uint64_t record=base+h*l.recordBytes;
                if(safe[h]) {
                    merge.RunBand(l,record,BandMerge(l,record,b,x[h].direct.exponentDerivative),resident);
                    band.Beta(l,record,b,x[h].direct.betaPartial);
                } else {
                    if(resident)merge.Column(l,base,rows,col,width,true);
                    DirectScoreInputs s{x[h].direct.q,x[h].direct.k,x[h].direct.g,x[h].ds,
                        {record+l.Offset(Score::Dl),C,1},{record+l.Offset(Key::Dq),l.kp,1},
                        {record+l.Offset(Key::Dk),l.kp,1},{record+l.Offset(Key::Dg),l.kp,1},
                        x[h].direct.beta,x[h].direct.betaPartial,rows,0,0,x[h].direct.exponentDerivative,true};
                    s.columns=b.d;s.columnStart=col;
                    s.queryStart=qi;s.queryRows=b.m;s.keyStart=kj;s.keyRows=b.n;score.Run(s);
                    if(resident)merge.Column(l,base,rows,col,width,false);
                }
            }
            CrossCoreSetFlag<0x2,PIPE_MTE3>(RETIRE_READY);CrossCoreWaitFlag<0x2,PIPE_MTE2>(RETIRE_ACK);
        }
        if(resident)merge.Column(l,base,rows,col,width,true);
        }
        }
        clock(14);
        C32Tail tail;tail.Init(scratch);
        for(uint32_t h=0;h<heads;++h) {
            tail.Run<InputT,GateT,BetaT>(l,base+h*l.recordBytes,x[h].tail);
            CrossCoreSetFlag<0x2,PIPE_MTE3>(RETIRE_READY);CrossCoreWaitFlag<0x2,PIPE_MTE2>(RETIRE_ACK);
        }
        clock(15);
}
} // namespace KDA::Arch22::Fused32::BackwardPipeline
