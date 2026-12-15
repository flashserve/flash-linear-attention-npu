// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#if defined(KDA_PIPELINE64_DHU_CUBE_V48)
#include "cube_dhu_v48.h"
#else
#include "cube.h"
#endif
#include "products.h"
namespace KDA::Arch22::Pipeline64 {
__aicore__ inline uint32_t Pad16(uint32_t x) { return (x+15)&~15U; }
__aicore__ inline uint32_t Pad8(uint32_t x) { return (x+7)&~7U; }
struct Tile { uint32_t row,col,m,n,mp,np; };
__aicore__ inline uint32_t Tiles(const Product &p) { return ((p.m+63)/64)*((p.n+63)/64); }
__aicore__ inline Tile GetTile(const Product &p,uint32_t i) {
    const uint32_t cols=(p.n+63)/64, row=i/cols*64,col=i%cols*64;
    const uint32_t m=p.m-row<64?p.m-row:64,n=p.n-col<64?p.n-col:64;
    return {row,col,m,n,Pad16(m),Pad16(n)};
}

// F1--F4 component. Both AIVs process every output tile, each its contiguous
// column half. Product boundaries retire their GM writes before the next
// dependent product. Cross-work scheduling is layered above this component.
class MatrixVector {
    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> input_, result_, previous_;
    AscendC::LocalTensor<float> prepare_;
    AscendC::GlobalTensor<float> inputs_,results_;
    uint64_t packet_=0,output_=0,outputs_=0;
    uint32_t lane_=0;
    bool dynamic_=false;
    bool kv256_=false;
    struct CachedOperand {
        Matrix view;uint32_t row,col,rows,cols,pr,pc;bool transpose,valid;
    } cached_[4]{};
    uint32_t cacheVictim_=0;
    __aicore__ inline void LoadCached(AscendC::LocalTensor<float> dst,Matrix view,
        uint32_t row,uint32_t col,uint32_t rows,uint32_t cols,uint32_t pr,uint32_t pc,bool transpose) {
        using namespace AscendC;
        const uint32_t size=pr*pc/2;
        if(size>2048) {Load(dst,view,row,col,rows,cols,pr,pc,transpose);return;}
        for(uint32_t i=0;i<4;++i) {
            const auto &c=cached_[i];
            if(c.valid && c.view.address==view.address && c.view.rowStride==view.rowStride &&
               c.view.colStride==view.colStride && c.row==row && c.col==col &&
               c.rows==rows && c.cols==cols && c.pr==pr && c.pc==pc && c.transpose==transpose) {
                Adds(dst,prepare_[i*2048],0.f,size);PipeBarrier<PIPE_V>();return;
            }
        }
        Load(dst,view,row,col,rows,cols,pr,pc,transpose);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        const uint32_t slot=cacheVictim_++%4;
        Adds(prepare_[slot*2048],dst,0.f,size);PipeBarrier<PIPE_V>();
        cached_[slot]={view,row,col,rows,cols,pr,pc,transpose,true};
    }
    __aicore__ inline void Load(AscendC::LocalTensor<float> dst,Matrix view,
            uint32_t row,uint32_t col,uint32_t rows,uint32_t cols,
            uint32_t pr,uint32_t pc,bool transpose) {
        using namespace AscendC;
        if(transpose) {
            uint32_t t=row;row=col;col=t;t=rows;rows=cols;cols=t;t=pr;pr=pc;pc=t;
        }
        uint32_t half=pr/2,begin=lane_*half;
        rows=rows>begin?(rows-begin<half?rows-begin:half):0;
        const uint32_t stride=transpose?view.colStride:view.rowStride;
        Duplicate(dst,0.0f,half*pc);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        if(rows && cols) {
            GlobalTensor<float> src;src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(view.address));
            if(!kv256_)src.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            DataCopyExtParams cp{uint16_t(rows),cols*4,(stride-cols)*4,(pc-Pad8(cols))/8,0};
            DataCopyPadExtParams<float> pad{true,0,uint8_t(Pad8(cols)-cols),0.0f};
            DataCopyPad(dst,src[uint64_t(row+begin)*stride+col],cp,pad);
        }
    }
public:
    __aicore__ inline AscendC::TPipe &Pipe() { return pipe_; }
    // F6 factors are published before matrix transport can reuse this arena.
    __aicore__ inline AscendC::LocalTensor<float> OperandScratch() {return input_.Get<float>();}
    // F1-F4's Add scratch is dead by full-C64 F6; reserve only 512 floats
    // for four columns x two row owners x 64 beta partials.
    __aicore__ inline AscendC::LocalTensor<float> ScoreBetaScratch() {return previous_.Get<float>();}
    __aicore__ inline void Init(GM_ADDR input,GM_ADDR result,uint64_t outputs,bool dynamic=false,bool kv256=false) {
        pipe_.InitBuffer(input_,64*1024+1024);pipe_.InitBuffer(result_,16*1024);
        pipe_.InitBuffer(previous_,16*1024);
        prepare_=input_.Get<float>()[8192];
        inputs_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
        results_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(result));
        if(!kv256) {
            inputs_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            results_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        lane_=AscendC::GetSubBlockIdx();outputs_=outputs;
        dynamic_=dynamic;
        kv256_=kv256;
    }
    // Saved FP32 khat/G and effective beta are already activated. F0 must not
    // apply norm/sigmoid/cumsum a second time. v is promoted by the input load.
    template<class InputT>
    __aicore__ inline void Prepare(const Layout &l,uint64_t record,uint32_t rows,
                                  Matrix khat,Matrix gate,Matrix value,uint64_t beta,bool exp2,
                                  bool retire=true,bool *safeOut=nullptr,bool skipBetaLoad=false,
                                  uint32_t probeMode=1,bool *safe32Out=nullptr) {
        using namespace AscendC;
        auto buf=prepare_;
        auto x=buf, g=buf[2048], transfer=buf[4096], effectiveBeta=buf[8192];
        auto betaBroadcast=buf[6144];
        if(!skipBetaLoad) {
            GlobalTensor<float> bg;bg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));
            DataCopyExtParams bc{1,rows*4,0,0,0};
            DataCopyPadExtParams<float> bp{true,0,uint8_t(Pad8(rows)-rows),0.0f};
            DataCopyPad(effectiveBeta,bg,bc,bp);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Brcb(betaBroadcast,effectiveBeta,uint8_t((rows+7)/8),{1,8});PipeBarrier<PIPE_V>();
        }
        const float base=exp2?0.6931471805599453f:1.f;
        for(uint32_t which=0;which<2;++which) {
            const uint32_t width=which?l.v:l.k,stride=which?l.vp:l.kp;
            GlobalTensor<float> dst;dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
                record+(which?l.Offset(Value::Rv):l.Offset(Key::Rk))));
            for(uint32_t tile=0;tile<width;tile+=64) {
                const uint32_t begin=tile+lane_*32;
                const uint32_t valid=width>begin?(width-begin<32?width-begin:32):0;
                if(!valid)continue;
                if(valid<32) {Duplicate(x,0.0f,rows*32);Duplicate(g,0.0f,rows*32);}
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                DataCopyPadExtParams<float> fp{true,0,uint8_t(Pad8(valid)-valid),0.0f};
                if(!which) {
                    GlobalTensor<float> kg,gg;
                    kg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(khat.address));
                    gg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gate.address));
                    DataCopyExtParams kc{uint16_t(rows),valid*4,(khat.rowStride-valid)*4,(32-Pad8(valid))/8,0};
                    DataCopyPad(x,kg[begin],kc,fp);
                    kc.srcStride=(gate.rowStride-valid)*4;
                    DataCopyPad(g,gg[begin],kc,fp);
                } else {
                    GlobalTensor<InputT> vg;vg.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(value.address));
                    auto raw=transfer.ReinterpretCast<InputT>();
                    constexpr uint32_t block=32/sizeof(InputT);
                    const uint32_t aligned=(valid+block-1)/block*block;
                    DataCopyExtParams vc{uint16_t(rows),uint32_t(valid*sizeof(InputT)),
                        uint32_t((value.rowStride-valid)*sizeof(InputT)),uint32_t((32-aligned)/block),0};
                    DataCopyPadExtParams<InputT> vp{true,0,uint8_t(aligned-valid),InputT(0)};
                    DataCopyPad(raw,vg[begin],vc,vp);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                if(!which) {
                    if(safeOut && rows==64 && valid==32 && (*safeOut || (safe32Out && *safe32Out))) {
                        auto diff=transfer;
                        auto maxVal=effectiveBeta[64],red=effectiveBeta[128];
                        if(probeMode==2) {
                            if(safe32Out && *safe32Out) {
                                Sub(diff,g,g[16*32],uint64_t(32),uint8_t(32),{1,1,1,4,4,0});
                                Sub(diff[32*32],g[32*32],g[48*32],uint64_t(32),uint8_t(32),{1,1,1,4,4,0});
                                PipeBarrier<PIPE_V>();
                                if(exp2) {Muls(diff,diff,base,2048);PipeBarrier<PIPE_V>();}
                                Abs(diff,diff,2048);PipeBarrier<PIPE_V>();
                                ReduceMax(maxVal,diff,red,2048,false);
                                SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
                                const float largest32=maxVal.GetValue(0);
                                if(!(largest32==largest32 && largest32<=42.f))*safe32Out=false;
                            }
                            if(*safeOut && !(safe32Out && *safe32Out)) {
                                for(uint32_t bi=0;bi<4;++bi) {
                                    const uint32_t r0=bi*16;
                                    Sub(diff[r0*32],g[r0*32],g[(r0+8)*32],uint64_t(32),uint8_t(16),{1,1,1,4,4,0});
                                }
                                PipeBarrier<PIPE_V>();
                                if(exp2) {Muls(diff,diff,base,2048);PipeBarrier<PIPE_V>();}
                                Abs(diff,diff,2048);PipeBarrier<PIPE_V>();
                                ReduceMax(maxVal,diff,red,2048,false);
                                SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
                                const float largest16=maxVal.GetValue(0);
                                if(!(largest16==largest16 && largest16<=42.f))*safeOut=false;
                            }
                        } else {
                            Sub(diff,g,g[32*32],uint64_t(32),uint8_t(64),{1,1,1,4,4,0});PipeBarrier<PIPE_V>();
                            if(exp2) {Muls(diff,diff,base,2048);PipeBarrier<PIPE_V>();}
                            Abs(diff,diff,2048);PipeBarrier<PIPE_V>();
                            ReduceMax(maxVal,diff,red,2048,false);
                            SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
                            const float largest=maxVal.GetValue(0);
                            if(!(largest==largest && largest<=32.f))*safeOut=false;
                        }
                    }
                    if(exp2){Muls(g,g,base,rows*32);PipeBarrier<PIPE_V>();}
                    Exp(g,g,rows*32);PipeBarrier<PIPE_V>();
                    Mul(x,x,g,rows*32);
                } else {
                    if constexpr(sizeof(InputT)==4)Adds(x,transfer,0.0f,rows*32);
                    else Cast(x,transfer.ReinterpretCast<InputT>(),RoundMode::CAST_NONE,rows*32);
                }
                PipeBarrier<PIPE_V>();
                Mul(x,x,betaBroadcast,uint64_t(32),uint8_t(rows),{1,1,0,4,4,1});
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopyExtParams wr{uint16_t(rows),valid*4,(32-Pad8(valid))/8,(stride-valid)*4,0};
                DataCopyPad(dst[begin],x,wr);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
        if(retire) {
            CrossCoreSetFlag<0x2,PIPE_MTE3>(RETIRE_READY);
            CrossCoreWaitFlag<0x2,PIPE_MTE2>(RETIRE_ACK);
        }
    }
    // One physical AIV owns both 32-column halves of an F0 record. The other
    // physical AIV still joins the one shared retirement handshake.
    template<class InputT>
    __aicore__ inline void PrepareOwner(const Layout &l,uint64_t record,uint32_t rows,
                                  Matrix khat,Matrix gate,Matrix value,uint64_t beta,bool exp2,
                                  uint64_t safeExchange=0,uint32_t probeMode=1) {
        using namespace AscendC;
        const uint32_t physical=GetSubBlockIdx();
        const bool probe=safeExchange!=0 && probeMode!=0 && rows==64 && l.k==256;
        bool allSafe=true,allSafe32=(probeMode==2);
        lane_=0;Prepare<InputT>(l,record,rows,khat,gate,value,beta,exp2,false,probe?&allSafe:nullptr,false,probeMode,probe?&allSafe32:nullptr);
        lane_=1;Prepare<InputT>(l,record,rows,khat,gate,value,beta,exp2,false,probe?&allSafe:nullptr,true,probeMode,probe?&allSafe32:nullptr);
        lane_=physical;
        if(probe) {
            auto words=prepare_[8192];
            const float code=(probeMode==2)?(allSafe32?2.f:(allSafe?1.f:0.f)):(allSafe?1.f:0.f);
            Duplicate(words,code,16);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            GlobalTensor<float> ex;ex.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(safeExchange));
            DataCopy(ex,words,16);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        CrossCoreSetFlag<0x2,PIPE_MTE3>(RETIRE_READY);
        CrossCoreWaitFlag<0x2,PIPE_MTE2>(RETIRE_ACK);
    }
    __aicore__ inline void RetireDummy() {
        AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(RETIRE_READY);
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(RETIRE_ACK);
    }
    __aicore__ inline void Consume(const Product &p,Tile t,uint64_t index,
                                   bool waitReady=true,bool freeResult=true) {
        using namespace AscendC;
        if(waitReady)CrossCoreWaitFlag<0x2,PIPE_MTE2>(ResultReady(index));
        const uint32_t half=t.np/2,start=lane_*half;
        auto x=result_.Get<float>();
        DataCopyExtParams cp{uint16_t(t.mp),half*4,(t.np-half)*4,0,0};
        DataCopyPadExtParams<float> pad{false,0,0,0.0f};
        DataCopyPad(x,results_[(index%2)*RESULT_BANK_BYTES/4+start],cp,pad);
        if(freeResult && (dynamic_ || index+2<outputs_))CrossCoreSetFlag<0x2,PIPE_MTE2>(ResultFree(index));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        const uint32_t valid=t.n>start?(t.n-start<half?t.n-start:half):0;
        if(p.epilogue==Epilogue::Negate || p.epilogue==Epilogue::NegateStrictLower)
            Muls(x,x,-1.0f,t.mp*half);
        if(p.epilogue==Epilogue::ScaleLower)Muls(x,x,p.scale,t.mp*half);
        PipeBarrier<PIPE_V>();
        GlobalTensor<float> dst;dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.out.address));
        if(!kv256_)dst.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        if(p.epilogue==Epilogue::Add && valid) {
            GlobalTensor<float> priorSource;
            priorSource.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.addSource?p.addSource:p.out.address));
            if(!kv256_)priorSource.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            auto old=previous_.Get<float>();
            DataCopyExtParams rd{uint16_t(t.m),valid*4,(p.out.rowStride-valid)*4,(half-Pad8(valid))/8,0};
            DataCopyPadExtParams<float> tail{true,0,uint8_t(Pad8(valid)-valid),0.0f};
            DataCopyPad(old,priorSource[uint64_t(t.row)*p.out.rowStride+t.col+start],rd,tail);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Add(x,x,old,t.m*half);PipeBarrier<PIPE_V>();
        }
        if(p.epilogue==Epilogue::NegateStrictLower || p.epilogue==Epilogue::ScaleLower) {
            for(uint32_t row=0;row<t.m;++row) {
                const uint32_t globalRow=t.row+row+(p.epilogue==Epilogue::ScaleLower?1:0),globalCol=t.col+start;
                const uint32_t lower=globalRow>globalCol?(globalRow-globalCol<half?globalRow-globalCol:half):0;
                if(lower<half) {
                    uint64_t mask[2]={((1ULL<<half)-1)^((1ULL<<lower)-1),0};
                    Duplicate(x[row*half],0.0f,mask,1,1,8);
                }
            }
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if(valid) {
            DataCopyExtParams wr{uint16_t(t.m),valid*4,(half-Pad8(valid))/8,(p.out.rowStride-valid)*4,0};
            DataCopyPad(dst[uint64_t(t.row)*p.out.rowStride+t.col+start],x,wr);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    // F1--F4 owner mode: both AIVs follow the same product/credit sequence,
    // but only the matching owner fills the complete transport and consumes
    // both output halves. Dummy acknowledgements keep CrossCore<0x2> balanced.
    __aicore__ inline void ConsumeOwner(const Product &p,Tile t,uint64_t index,uint32_t physical) {
        using namespace AscendC;
        CrossCoreWaitFlag<0x2,PIPE_MTE2>(ResultReady(index));
        if(physical==GetSubBlockIdx()) {
            lane_=0;Consume(p,t,index,false,false);
            lane_=1;Consume(p,t,index,false,false);
        }
        CrossCoreSetFlag<0x2,PIPE_MTE2>(ResultFree(index));
        lane_=GetSubBlockIdx();
    }
    // Future Dw was written by a direct FP32 Fixpipe as +dU*H^T. Complete
    // the original Negate epilogue before the next stage reads this record.
    __aicore__ inline void NegateOwnerDw(uint64_t address,uint32_t rows,uint32_t pitch) {
        using namespace AscendC;
        GlobalTensor<float> dw;dw.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(address));
        if(!kv256_)dw.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        auto tile=result_.Get<float>();
        const DataCopyExtParams rd{uint16_t(rows),64*4,(pitch-64)*4,0,0};
        const DataCopyPadExtParams<float> pad{true,0,0,0.f};
        const DataCopyExtParams wr{uint16_t(rows),64*4,0,(pitch-64)*4,0};
        for(uint32_t col=0;col<pitch;col+=64) {
            DataCopyPad(tile,dw[col],rd,pad);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Muls(tile,tile,-1.f,rows*64);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(dw[col],tile,wr);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
    }
    // Future F4 was produced independently into Score::Middle while the
    // previous generation's AIVs finished F7. Complete Da in the same FP32
    // add order as the ordinary F4 epilogue before F5 consumes either plane.
    __aicore__ inline void AddOwnerDa(uint64_t daAddress,uint64_t valueAddress,uint32_t rows) {
        using namespace AscendC;
        GlobalTensor<float> da,value;
        da.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(daAddress));
        value.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(valueAddress));
        if(!kv256_) {
            da.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            value.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        auto lhs=result_.Get<float>(),rhs=previous_.Get<float>();
        const DataCopyExtParams rd{uint16_t(rows),64*4,0,0,0};
        const DataCopyPadExtParams<float> pad{true,0,0,0.f};
        DataCopyPad(lhs,da,rd,pad);
        DataCopyPad(rhs,value,rd,pad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Add(lhs,lhs,rhs,rows*64);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(da,lhs,rd);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
    // Fused Da = value - da_pos (eliminates separate NegateOwnerDw on Score::Da).
    __aicore__ inline void SubOwnerDa(uint64_t daAddress,uint64_t valueAddress,uint32_t rows) {
        using namespace AscendC;
        GlobalTensor<float> da,value;
        da.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(daAddress));
        value.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(valueAddress));
        auto lhs=result_.Get<float>(),rhs=previous_.Get<float>();
        const DataCopyExtParams rd{uint16_t(rows),64*4,0,0,0};
        const DataCopyPadExtParams<float> pad{true,0,0,0.f};
        DataCopyPad(lhs,da,rd,pad);
        DataCopyPad(rhs,value,rd,pad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Sub(rhs,rhs,lhs,rows*64);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(da,rhs,rd);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
    __aicore__ inline void RunStageOwner(const Product *products,uint32_t count,bool direct=false) {
        using namespace AscendC;
        const uint32_t physical=GetSubBlockIdx();
        Product pending[2];Tile pendingTile[2];uint32_t pendingOwner[2];
        const uint64_t first=output_;
        for(uint32_t product=0;product<count;++product) {
            const Product &p=products[product];
            for(uint32_t i=0;i<Tiles(p);++i) {
                if(output_>=first+2)
                    ConsumeOwner(pending[output_%2],pendingTile[output_%2],output_-2,pendingOwner[output_%2]);
                const Tile t=GetTile(p,i);
                for(uint32_t begin=0;!(direct && DirectOperand(p)) && begin<p.k;begin+=128) {
                    const uint32_t k=p.k-begin<128?p.k-begin:128,kp=Pad8(k);
                    if(packet_>=2)CrossCoreWaitFlag<0x2,PIPE_MTE3>(InputFree(packet_));
                    if(product==physical) {
                        auto x=input_.Get<float>();
                        lane_=0;Load(x,p.a,t.row,begin,t.m,k,t.mp,kp,p.a.rowStride==1);
                        lane_=1;Load(x[4096],p.a,t.row,begin,t.m,k,t.mp,kp,p.a.rowStride==1);
                        lane_=0;Load(x[8192],p.b,begin,t.col,k,t.n,kp,t.np,p.b.rowStride==1);
                        lane_=1;Load(x[12288],p.b,begin,t.col,k,t.n,kp,t.np,p.b.rowStride==1);
                        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        const uint64_t base=(packet_%2)*INPUT_BANK_BYTES/4;
                        DataCopy(inputs_[base],x,t.mp*kp/2);
                        DataCopy(inputs_[base+t.mp*kp/2],x[4096],t.mp*kp/2);
                        DataCopy(inputs_[base+8192],x[8192],kp*t.np/2);
                        DataCopy(inputs_[base+8192+kp*t.np/2],x[12288],kp*t.np/2);
                        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    }
                    CrossCoreSetFlag<0x2,PIPE_MTE3>(InputReady(packet_));
                    ++packet_;
                }
                pending[output_%2]=p;pendingTile[output_%2]=t;pendingOwner[output_%2]=product;
                ++output_;
            }
        }
        for(uint64_t i=output_>first+2?output_-2:first;i<output_;++i)
            ConsumeOwner(pending[i%2],pendingTile[i%2],i,pendingOwner[i%2]);
        lane_=physical;
        CrossCoreSetFlag<0x2,PIPE_MTE3>(RETIRE_READY);
        CrossCoreWaitFlag<0x2,PIPE_MTE2>(RETIRE_ACK);
    }
    // Independent products share the two outstanding result slots. Drain at
    // the stage dependency boundary, not after every matrix multiplication.
    __aicore__ inline void RunStage(const Product *products,uint32_t count,bool direct=false,
                                    uint32_t directMask=~0u,bool retire=true) {
        using namespace AscendC;
        Product pending[2];Tile pendingTile[2];
        for(uint32_t i=0;i<4;++i)cached_[i].valid=false;
        cacheVictim_=0; // F0 arena is now reused; never cache across producers.
        const uint64_t first=output_;
        for(uint32_t product=0;product<count;++product) {
        const Product &p=products[product];const uint32_t nt=Tiles(p);
        for(uint32_t i=0;i<nt;++i) {
            if(output_>=first+2)Consume(pending[output_%2],pendingTile[output_%2],output_-2);
            const auto t=GetTile(p,i);
            pending[output_%2]=p;pendingTile[output_%2]=t;
            for(uint32_t begin=0;!(direct && (directMask & (1u<<product)) && DirectOperand(p)) && begin<p.k;begin+=128) {
                const uint32_t k=p.k-begin<128?p.k-begin:128,kp=Pad8(k);
                if(packet_>=2)CrossCoreWaitFlag<0x2,PIPE_MTE3>(InputFree(packet_));
                auto x=input_.Get<float>();
                if(count>1) {
                    LoadCached(x,p.a,t.row,begin,t.m,k,t.mp,kp,p.a.rowStride==1);
                    LoadCached(x[4096],p.b,begin,t.col,k,t.n,kp,t.np,p.b.rowStride==1);
                } else {
                    Load(x,p.a,t.row,begin,t.m,k,t.mp,kp,p.a.rowStride==1);
                    Load(x[4096],p.b,begin,t.col,k,t.n,kp,t.np,p.b.rowStride==1);
                }
                SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                const uint64_t base=(packet_%2)*INPUT_BANK_BYTES/4;
                DataCopy(inputs_[base+lane_*t.mp*kp/2],x,t.mp*kp/2);
                DataCopy(inputs_[base+8192+lane_*kp*t.np/2],x[4096],kp*t.np/2);
                CrossCoreSetFlag<0x2,PIPE_MTE3>(InputReady(packet_));
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                ++packet_;
            }
            ++output_;
        }
        }
        for(uint64_t i=output_>first+2?output_-2:first;i<output_;++i)
            Consume(pending[i%2],pendingTile[i%2],i);
        if(retire) {
            CrossCoreSetFlag<0x2,PIPE_MTE3>(RETIRE_READY);
            CrossCoreWaitFlag<0x2,PIPE_MTE2>(RETIRE_ACK);
        }
    }
    __aicore__ inline void Run(const Product &p) { RunStage(&p,1); }
    __aicore__ inline void End() {
        if(dynamic_)for(uint64_t i=packet_>2?packet_-2:0;i<packet_;++i)
            AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE3>(InputFree(i));
    }
};
} // namespace KDA::Arch22::Pipeline64
