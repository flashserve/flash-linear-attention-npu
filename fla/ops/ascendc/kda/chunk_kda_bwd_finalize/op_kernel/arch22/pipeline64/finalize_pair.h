// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "finalize_work.h"
#include "score_pipeline.h"
namespace KDA::Arch22::Pipeline64 {
constexpr uint32_t FUTURE_F0_READY=1U<<8;
__aicore__ inline void RunCubeProduct(Cube &cube,const Product &p,bool native,bool cacheA=true,bool cacheB=true) {
    if(native && p.m==64 && p.n==256 && (p.k==256 || p.k==64) && DirectOperand(p)) {
        cube.Multiply(64,128,p.k,p.a.rowStride==1,p.b.rowStride==1,&p,0,0,true,false,true,cacheA,cacheB);
        cube.Multiply(64,128,p.k,p.a.rowStride==1,p.b.rowStride==1,&p,0,128,true,false,true,cacheA,cacheB);
        return;
    }
    for(uint32_t j=0;j<Tiles(p);++j) {
        auto t=GetTile(p,j);
        cube.Multiply(t.mp,t.np,Pad8(p.k),p.a.rowStride==1,p.b.rowStride==1,
                      DirectOperand(p)?&p:nullptr,t.row,t.col,native,false,true,cacheA,cacheB);
    }
}
__aicore__ inline void RunCubeRh(Cube &cube,const Layout &l,uint64_t record,const Inputs &inp) {
    for(uint32_t b=0;b<8;++b) {
        const uint32_t kb=b*32;
        Product rhP{};
        rhP.a=inp.h;
        rhP.a.address+=4ULL*uint64_t(kb)*inp.h.rowStride;
        rhP.b=inp.dnext.T();
        rhP.b.address+=4ULL*uint64_t(kb)*inp.dnext.rowStride;
        rhP.out={record+l.Offset(Key::Band)+uint64_t(b)*4096ULL,32,1};
        rhP.m=32;rhP.n=32;rhP.k=256;
        cube.Multiply(32,32,256,rhP.a.rowStride==1,rhP.b.rowStride==1,
                      &rhP,0,0,true,false,true,false,false);
    }
}
// Two independent head records advance stage-major. All producers of a stage
// finish before its dependent consumers, but independent GEMMs share credits.
template<class InputT,class GateT,class BetaT>
__aicore__ inline void RunFinalizeHeads(GM_ADDR workspace,const Layout &l,
    const FinalizeWorkInputs *x,uint32_t heads,uint32_t generation,
    Cube *cubeContext,MatrixVector *vectorContext,AscendC::LocalTensor<float> scratch,
    const FinalizeWorkInputs *future,uint32_t futureHeads,uint32_t futureGeneration,
    uint32_t precomputed,uint32_t *nextPrecomputed) {
    using namespace AscendC;
    const uint64_t base=reinterpret_cast<uint64_t>(workspace);
    const uint64_t recordBase=base+l.Record(generation,0);
    const uint32_t rows=x[0].direct.rows;
    const bool kv256=(l.k==256 && l.v==256);
    const uint32_t bandRows=(x[0].tail.gateMode==0 && l.vp>=64)?64:16;
    const uint32_t futureF0Stage=(precomputed & (1U<<2))?3:1;
    // Full-head F7 + fused panel path covers both norm-on and norm-off KV256.
    const bool panelEligible=kv256 && heads==2 && rows==64 &&
        x[0].tail.gateMode==0;
    const bool monotoneOk=(x[0].tail.gateMode==1 ||
        (x[0].tail.gateMode==2 && x[0].tail.lowerBound<=0.f));
    const bool bandedEligible=kv256 && heads==2 && rows==64 &&
        x[0].tail.gateMode!=0 && monotoneOk;
    const bool smallBandedEligible=!kv256 && (l.k==64 || l.k==128) && l.v>=64 &&
        heads==2 && rows==64 && x[0].tail.gateMode!=0 && monotoneOk && l.depth==2;
    const bool tailOwner=(heads==2) || (kv256 && heads<=2 && (x[0].tail.normalize || panelEligible || bandedEligible));
    if ASCEND_IS_AIC {
        Cube &cube=*cubeContext;
        if(!(precomputed & FUTURE_F0_READY))
            for(uint32_t h=0;h<heads;++h)cube.RetireRecord();
        for(uint32_t i=0;i<8;++i) {
            // AIVs publish the next generation's F0 before retiring the
            // current stage. This join must run even when the current Cube
            // product was precomputed by the previous generation.
            if(future && i==futureF0Stage) {
                for(uint32_t h=0;h<futureHeads;++h)cube.RetireRecord();
                *nextPrecomputed |= FUTURE_F0_READY;
            }
            if(precomputed & (1U<<i)) {
                // Skip empty round-trip barriers on precomputed stages where AIV
                // has no GM write dependency before the next AIC stage (i=0,1,2,3,7).
                // Keep the barrier on i=4 (SubOwnerDa -> Middle) and any non-fused stage.
                const bool skipRetire = kv256 && ((i==1) || (i==2) || (i==7) ||
                    (i==0 && (precomputed & (1U<<3)) && (precomputed & (1U<<7))) ||
                    (i==3 && (precomputed & (1U<<4))));
                if(!skipRetire)cube.RetireRecord();
                continue;
            }
            cube.InvalidateScratch(base,l.inputs);
            bool native=true;
            for(uint32_t h=0;h<heads;++h) {
                const auto p=Describe(static_cast<ProductKind>(i),l,recordBase+h*l.recordBytes,rows,x[h].products);
                native=native && DirectOperand(p) && p.epilogue==Epilogue::Assign;
            }
            for(uint32_t h=0;h<heads;++h) {
                const auto p=Describe(static_cast<ProductKind>(i),l,recordBase+h*l.recordBytes,rows,x[h].products);
                if(kv256) {
                    const bool cacheB=(i!=0 && i!=1 && i!=2 && i!=7);
                    RunCubeProduct(cube,p,native,true,cacheB);
                    if(i==1 && (panelEligible || bandedEligible))RunCubeRh(cube,l,recordBase+h*l.recordBytes,x[h].products);
                } else {
                    for(uint32_t j=0;j<Tiles(p);++j) {
                        auto t=GetTile(p,j);cube.Multiply(t.mp,t.np,Pad8(p.k),p.a.rowStride==1,p.b.rowStride==1,
                            DirectOperand(p)?&p:nullptr,t.row,t.col,native);
                    }
                }
            }
            if(native)CrossCoreSetFlag<0x2,PIPE_FIX>(SCORE_NATIVE_READY);
            cube.RetireRecord();
        }
        if(future && tailOwner) {
            // F0 of the alternate generation has retired. Compute two
            // independent native products while the current AIVs execute F5.
            cube.InvalidateScratch(base,l.inputs);
            const bool futurePanel=l.k==256 && l.v==256 && futureHeads==2 &&
                future[0].direct.rows==64 && x[0].tail.gateMode==0;
            const bool futureBanded=l.k==256 && l.v==256 && futureHeads==2 &&
                future[0].direct.rows==64 && x[0].tail.gateMode!=0 && monotoneOk;
            for(uint32_t i=1;i<=2;++i)for(uint32_t h=0;h<futureHeads;++h) {
                const uint64_t rec=base+l.Record(futureGeneration,h);
                const auto p=Describe(static_cast<ProductKind>(i),l,
                    rec,future[h].direct.rows,future[h].products);
                RunCubeProduct(cube,p,true,true,false);
                if(i==1 && (futurePanel || futureBanded))RunCubeRh(cube,l,rec,future[h].products);
            }
            *nextPrecomputed |= (1U<<1)|(1U<<2);
        }
        const bool panelSafe=panelEligible && ScoreOwnerReadSafeCube(cube,x,heads);
        const uint32_t bandedMode=bandedEligible?ScoreOwnerReadModeCube(cube,x,heads):0U;
        if(!panelSafe && !bandedMode)cube.RetireRecord(); // old F5 retirement
        if(panelSafe) {
            ScoreOwnerPanelCube(cube,l,recordBase,base,x);
        } else if(bandedMode==2U) {
            ScoreOwnerBanded32Cube(cube,l,recordBase,base,x);
        } else if(bandedMode==1U) {
            ScoreOwnerBanded16Cube(cube,l,recordBase,base,x);
        } else if(!panelEligible && !bandedEligible && heads==2 && rows==64 && l.k==256 && l.v==256 &&
           ScoreOwnerProbeCube(cube,l,x,heads)) {
            ScoreOwnerCube(cube,l,recordBase,base,x,heads);
        } else if(smallBandedEligible) {
            uint32_t headModes[2]={0U,0U};
            const uint32_t smallMode=ScoreOwnerSmallBandedProbeCube(cube,x,headModes);
            if(smallMode==2U) ScoreOwnerSmallBanded32Cube(cube,l,recordBase,base,x);
            else if(smallMode==1U) ScoreOwnerSmallBanded16Cube(cube,l,recordBase,base,x);
            else for(uint32_t h=0;h<heads;++h)
                ScorePipelineCube(cube,l,recordBase+h*l.recordBytes,base,x[h],headModes[h]==2U?32U:bandRows,h);
        } else if(heads==1 || heads==2) {
            for(uint32_t h=0;h<heads;++h)
                ScorePipelineCube(cube,l,recordBase+h*l.recordBytes,base,x[h],bandRows,h);
        }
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
                const uint64_t record=recordBase+h*l.recordBytes;
                const auto p=DescribeScore(static_cast<ScoreProduct>(i),l,record,BandProducts(l,record,b));
                for(uint32_t j=0;j<Tiles(p);++j) {
                    auto t=GetTile(p,j);cube.Multiply(t.mp,t.np,Pad8(p.k),p.a.rowStride==1,p.b.rowStride==1,
                        DirectOperand(p)?&p:nullptr,t.row,t.col);
                }
            }
            cube.RetireRecord();cube.RetireRecord();
        }
        }
        // Current F7 is AIV-owned. Advance the alternate generation's
        // independent FP32 Cube work. The owner AIV completes signs/addition
        // at the next F0/F3/F4/F7 before dependent stage consumers run.
        if(future && tailOwner) {
            cube.InvalidateScratch(base,l.inputs);
            for(uint32_t h=0;h<futureHeads;++h) {
                const auto p=Describe(ProductKind::Dw,l,
                    base+l.Record(futureGeneration,h),future[h].direct.rows,future[h].products);
                RunCubeProduct(cube,p,true,true,false);
            }
            // The next direct product rereads raw Dw through MTE2 on this
            // AIC. Wait for its Fixpipe GM write without consuming FIX_M's
            // C-slot reuse credit, then invalidate the resident L1 tag.
            cube.WaitFixToMte2();
            cube.InvalidateScratch(base,l.inputs);
            for(uint32_t i=0;i<3;++i)for(uint32_t h=0;h<futureHeads;++h) {
                const uint64_t record=base+l.Record(futureGeneration,h);
                const ProductKind kind=i==0?ProductKind::DaKey:
                    i==1?ProductKind::DaValue:ProductKind::Drk;
                auto p=Describe(kind,l,record,future[h].direct.rows,future[h].products);
                if(i==1) {
                    // Score::Middle is free until F5. Keep F4's positive
                    // term separate so its AIV can add after negating F3.
                    p.out={record+l.Offset(Score::Middle),C,1};
                    p.epilogue=Epilogue::Assign;
                }
                RunCubeProduct(cube,p,true,true,i!=2);
            }
            *nextPrecomputed |= 1U|(1U<<3)|(1U<<4)|(1U<<7);
            // One ID10 publication covers all future native products.
            CrossCoreSetFlag<0x2,PIPE_FIX>(SCORE_NATIVE_READY);
        }
        if(tailOwner) {
            cube.RetireRecord();
        } else {
            for(uint32_t h=0;h<heads;++h) {
                TailExchangeCube(rows,x[h].tail.normalize);
                cube.RetireRecord();
            }
        }
    }
    if ASCEND_IS_AIV {
        // F5 uses the whole arena; the F6 tail holds the q/k/G source cache.
        MatrixVector &vector=*vectorContext;
        auto sourceCache=scratch[15552];
        const uint32_t physical=GetSubBlockIdx();
        if(!(precomputed & FUTURE_F0_READY))
            for(uint32_t h=0;h<heads;++h) {
                if(physical==h)
                    vector.PrepareOwner<InputT>(l,recordBase+h*l.recordBytes,rows,x[h].direct.k,x[h].direct.g,
                        x[h].direct.value,x[h].direct.beta,x[h].tail.useExp2,
                        (panelEligible || bandedEligible)?x[h].tail.exchange:0,
                        panelEligible?1U:(bandedEligible?2U:0U));
                else vector.RetireDummy();
            }
        for(uint32_t i=0;i<8;++i) {
            Product stage[2];bool native=true;
            for(uint32_t h=0;h<heads;++h) {
                stage[h]=Describe(static_cast<ProductKind>(i),l,recordBase+h*l.recordBytes,rows,x[h].products);
                native=native && DirectOperand(stage[h]) && stage[h].epilogue==Epilogue::Assign;
            }
            if(future && i==futureF0Stage) {
                const bool futurePanel=l.k==256 && l.v==256 && futureHeads==2 &&
                    future[0].direct.rows==64 && x[0].tail.gateMode==0;
                const bool futureBanded=l.k==256 && l.v==256 && futureHeads==2 &&
                    future[0].direct.rows==64 && x[0].tail.gateMode!=0 && monotoneOk;
                for(uint32_t h=0;h<futureHeads;++h) {
                    if(physical==h)
                        vector.PrepareOwner<InputT>(l,base+l.Record(futureGeneration,h),
                            future[h].direct.rows,future[h].direct.k,future[h].direct.g,
                            future[h].direct.value,future[h].direct.beta,future[h].tail.useExp2,
                            (futurePanel || futureBanded)?future[h].tail.exchange:0,
                            futurePanel?1U:(futureBanded?2U:0U));
                    else vector.RetireDummy();
                }
                *nextPrecomputed |= FUTURE_F0_READY;
            }
            if(precomputed & (1U<<i)) {
                const bool skipRetire = kv256 && ((i==1) || (i==2) || (i==7) ||
                    (i==0 && (precomputed & (1U<<3)) && (precomputed & (1U<<7))) ||
                    (i==3 && (precomputed & (1U<<4))));
                if(i==0) {
                    CrossCoreWaitFlag<0x2,PIPE_MTE2>(SCORE_NATIVE_READY);
                    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                    // Dw is dead once DaKey (bit 3) and Drk (bit 7) are both precomputed!
                    if(physical<heads && !((precomputed & (1U<<3)) && (precomputed & (1U<<7))))
                        vector.NegateOwnerDw(recordBase+physical*l.recordBytes+
                            l.Offset(Key::Dw),rows,l.kp);
                } else if(physical<heads && i==3) {
                    if(!(precomputed & (1U<<4)))
                        vector.NegateOwnerDw(recordBase+physical*l.recordBytes+
                            l.Offset(Score::Da),rows,C);
                } else if(physical<heads && i==4) {
                    const uint64_t record=recordBase+physical*l.recordBytes;
                    if(precomputed & (1U<<3))
                        vector.SubOwnerDa(record+l.Offset(Score::Da),
                                          record+l.Offset(Score::Middle),rows);
                    else
                        vector.AddOwnerDa(record+l.Offset(Score::Da),
                                          record+l.Offset(Score::Middle),rows);
                }
                // Drk sign (i==7) is applied in-UB inside RunKeyPanelMerged / direct.Run!
                if(!skipRetire)vector.RetireDummy();
            } else if(native) {
                // A prior F5 publishes one credit for both precomputed stages.
                CrossCoreWaitFlag<0x2,PIPE_MTE2>(SCORE_NATIVE_READY);
                SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                CrossCoreSetFlag<0x2,PIPE_MTE3>(RETIRE_READY);CrossCoreWaitFlag<0x2,PIPE_MTE2>(RETIRE_ACK);
            } else vector.RunStageOwner(stage,heads,true);
        }
        const bool negateDrk=kv256 && (precomputed & (1U<<7))!=0;
        if(panelEligible || bandedEligible) {
            ScoreBand scalar;scalar.Init(vector.OperandScratch(),kv256);
            for(uint32_t h=0;h<heads;++h)
                scalar.PrepareScalars(l,recordBase+h*l.recordBytes,rows,x[h].ds,x[h].direct.beta);
        }
        const bool panelSafe=panelEligible && ScoreOwnerReadSafeVector(x,heads);
        const uint32_t bandedMode=bandedEligible?ScoreOwnerReadModeVector(x,heads):0U;
        if(!panelSafe && !bandedMode) {
            DirectContributions direct;direct.Init(scratch,kv256);
            if(heads==2 && rows==64 && l.k==256 && l.v==256) {
                for(uint32_t half=0;half<2;++half) {
                    direct.SetVirtualHalf(half);
                    direct.Run<InputT>(l,recordBase+physical*l.recordBytes,x[physical].direct,negateDrk);
                }
            } else {
                for(uint32_t h=0;h<heads;++h)
                    direct.Run<InputT>(l,recordBase+h*l.recordBytes,x[h].direct,negateDrk);
            }
            if(!panelEligible && !bandedEligible && CacheScoreScalars(l,rows)) {
                ScoreBand scalar;scalar.Init(vector.OperandScratch(),kv256);
                for(uint32_t h=0;h<heads;++h)
                    scalar.PrepareScalars(l,recordBase+h*l.recordBytes,rows,x[h].ds,x[h].direct.beta);
            }
            CrossCoreSetFlag<0x2,PIPE_MTE3>(RETIRE_READY);CrossCoreWaitFlag<0x2,PIPE_MTE2>(RETIRE_ACK);
        }
        if(future && tailOwner)
            *nextPrecomputed |= 1U|(1U<<1)|(1U<<2)|(1U<<3)|(1U<<4)|(1U<<7);
        if(panelSafe) {
            ScoreOwnerPanelVector<InputT,GateT>(vector,scratch,l,recordBase,x,negateDrk);
        } else if(bandedMode==2U) {
            ScoreOwnerBanded32Vector<InputT,GateT>(vector,scratch,l,recordBase,x,negateDrk);
        } else if(bandedMode==1U) {
            ScoreOwnerBanded16Vector<InputT,GateT>(vector,scratch,l,recordBase,x,negateDrk);
        } else if(!panelEligible && !bandedEligible && heads==2 && rows==64 && l.k==256 && l.v==256 &&
           ScoreOwnerProbeVector(vector,l,x,heads)) {
            ScoreOwnerVector(vector,scratch,l,recordBase,x,heads);
        } else if(smallBandedEligible) {
            uint32_t headModes[2]={0U,0U};
            const uint32_t smallMode=ScoreOwnerSmallBandedProbeVector(vector,l,x,headModes);
            if(smallMode==2U) ScoreOwnerSmallBanded32Vector(vector,scratch,l,recordBase,base,x);
            else if(smallMode==1U) ScoreOwnerSmallBanded16Vector(vector,scratch,l,recordBase,base,x);
            else for(uint32_t h=0;h<heads;++h)
                ScorePipelineVector(vector,scratch,sourceCache,l,recordBase+h*l.recordBytes,base,x[h],headModes[h]==2U?32U:bandRows,h);
        } else if(heads==1 || heads==2) {
            for(uint32_t h=0;h<heads;++h)
                ScorePipelineVector(vector,scratch,sourceCache,l,recordBase+h*l.recordBytes,base,x[h],bandRows,h);
        }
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
                const uint64_t record=recordBase+h*l.recordBytes;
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
                const uint64_t record=recordBase+h*l.recordBytes;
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
        Tail tail;tail.Init(scratch,vector.OperandScratch(),kv256);
        if(tailOwner) {
            if(physical<heads)
                tail.RunOwner<InputT,GateT,BetaT>(l,recordBase+physical*l.recordBytes,x[physical].tail,
                                                  panelSafe || (bandedMode!=0U),vector.ScoreBetaScratch()[512]);
            CrossCoreSetFlag<0x2,PIPE_MTE3>(RETIRE_READY);CrossCoreWaitFlag<0x2,PIPE_MTE2>(RETIRE_ACK);
        } else {
            for(uint32_t h=0;h<heads;++h) {
                tail.Run<InputT,GateT,BetaT>(l,recordBase+h*l.recordBytes,x[h].tail);
                CrossCoreSetFlag<0x2,PIPE_MTE3>(RETIRE_READY);CrossCoreWaitFlag<0x2,PIPE_MTE2>(RETIRE_ACK);
            }
        }
    }
}
} // namespace KDA::Arch22::Pipeline64
