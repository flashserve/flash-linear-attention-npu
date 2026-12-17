// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "matrix_stages.h"
namespace KDA::Arch22::Pipeline64 {
struct ScoreMergeInputs {
    Matrix qPlus,kPlus,kMinus,expPlus,expMinus;
    Matrix dq,dk,dg;
    Matrix query,key,da,middle;
    uint32_t queryStart,keyStart,keyColumn,queryRows,keyRows,columns;
    float exponentDerivative;
};
// Safe-band F7: explicit gradient targets permit overlapping diagonal bands.
// Query contribution is committed before key contribution reads the same row.
// Every column has exactly one AIV writer; no atomic or cross-AIV vector read.
class ScoreMerge {
    AscendC::TBuf<AscendC::TPosition::VECCALC> buffer_;
    AscendC::LocalTensor<float> storage_;
    uint32_t lane_;
    using F=AscendC::LocalTensor<float>;
    F cachedGate_;
    bool cachedExp_=false;
    __aicore__ inline void Read(F x,Matrix m,uint32_t row,uint32_t col,uint32_t n) {
        using namespace AscendC;
        GlobalTensor<float> g;g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(m.address));
        DataCopyExtParams cp{1,n*4,0,0,0};
        DataCopyPadExtParams<float> pad{true,0,uint8_t(Pad8(n)-n),0.0f};
        DataCopyPad(x,g[uint64_t(row)*m.rowStride+col],cp,pad);
    }
    __aicore__ inline void Commit(Matrix m,uint32_t row,uint32_t col,F delta,F prior,uint32_t n) {
        using namespace AscendC;
        Read(prior,m,row,col,n);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Add(prior,prior,delta,n);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        GlobalTensor<float> g;g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(m.address));
        DataCopyExtParams cp{1,n*4,0,0,0};DataCopyPad(g[uint64_t(row)*m.rowStride+col],prior,cp);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
public:
    __aicore__ inline void UseCachedExp(F gate) {cachedGate_=gate;cachedExp_=true;}
    __aicore__ inline void DisableCachedExp() {cachedExp_=false;}
    __aicore__ inline void Column(const Layout &l,uint64_t record,uint32_t rows,uint32_t column,uint32_t columns,bool write) {
        using namespace AscendC;
        const uint32_t half=Pad16(columns)/2,start=lane_*half;
        const uint32_t n=columns>start?(columns-start<half?columns-start:half):0;
        if(!n)return;
        if(!write) {
            if(n<32 || rows<64)Duplicate(storage_,0.f,6144);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            ReadRows(storage_,{record+l.Offset(Key::Dq),l.kp,1},rows,column+start,n);
            ReadRows(storage_[2048],{record+l.Offset(Key::Dk),l.kp,1},rows,column+start,n);
            ReadRows(storage_[4096],{record+l.Offset(Key::Dg),l.kp,1},rows,column+start,n);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        } else {
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WriteRows(storage_,{record+l.Offset(Key::Dq),l.kp,1},rows,column+start,n);
            WriteRows(storage_[2048],{record+l.Offset(Key::Dk),l.kp,1},rows,column+start,n);
            WriteRows(storage_[4096],{record+l.Offset(Key::Dg),l.kp,1},rows,column+start,n);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
    // F6 uses <=64-row bands. Keep all three destination planes resident
    // while both sides of the band contribute, then issue three 2-D stores.
    // Factors/score gradients stream in 32-row strips. Uses 15552 floats.
    __aicore__ inline void RunBand(const Layout &l,uint64_t record,const ScoreMergeInputs &in,bool resident=false,bool combined=false) {
        using namespace AscendC;
        const uint32_t half=Pad16(in.columns)/2,start=lane_*half;
        const uint32_t n=in.columns>start?(in.columns-start<half?in.columns-start:half):0;
        if(!n)return;
        const uint32_t qend=in.queryStart+in.queryRows,kend=in.keyStart+in.keyRows;
        const uint32_t rows=qend>kend?qend:kend;
        auto dq=storage_,dk=dq[2048],dg=dq[4096];
        auto qp=dq[6144],kp=dq[7168],km=dq[8192],ep=dq[9216],em=dq[10240];
        auto qa=dq[11264],ka=dq[12288],qb=dq[13312],kb=dq[14336];
        auto tmp=dq[15360],delta=dq[15424],gate=dq[15488];
        if(n<32) {
            if(resident)Duplicate(storage_[6144],0.f,15552-6144);
            else Duplicate(storage_,0.f,15552);
        }
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        if(!resident) {
            ReadRows(dq,in.dq,rows,in.keyColumn+start,n);
            ReadRows(dk,in.dk,rows,in.keyColumn+start,n);
            ReadRows(dg,in.dg,rows,in.keyColumn+start,n);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for(uint32_t begin=0;begin<in.queryRows;begin+=32) {
          const uint32_t count=in.queryRows-begin<32?in.queryRows-begin:32;
          SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
          ReadRows(qp,in.qPlus,count,start,n,begin);ReadRows(kp,in.kPlus,count,start,n,begin);
          if(!cachedExp_)ReadRows(ep,in.expPlus,count,start,n,begin);
          ReadRows(qa,in.query,count,start,n,begin);
          ReadRows(ka,in.da,count,start,n,begin);
          SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
          const uint32_t r=(in.queryStart+begin)*32,elements=count*32;
          if(cachedExp_) {
              auto gate=cachedGate_[(in.queryStart+begin)*32];
              auto ref=cachedGate_[32*32];
              Sub(ep,gate,ref,uint64_t(32),uint8_t(count),{1,1,1,4,4,0});
              PipeBarrier<PIPE_V>();Muls(ep,ep,in.exponentDerivative,elements);
              PipeBarrier<PIPE_V>();Exp(ep,ep,elements);PipeBarrier<PIPE_V>();
          }
          // The key-side result buffers are dead during the query-side stage.
          // Operate on the complete contiguous strip, not one row at a time.
          Mul(qb,qa,ep,elements);Mul(kb,ka,ep,elements);PipeBarrier<PIPE_V>();
          Add(dq[r],dq[r],qb,elements);Add(dk[r],dk[r],kb,elements);PipeBarrier<PIPE_V>();
          Mul(qb,qa,qp,elements);Mul(kb,ka,kp,elements);PipeBarrier<PIPE_V>();
          Add(qb,qb,kb,elements);PipeBarrier<PIPE_V>();
          Muls(qb,qb,in.exponentDerivative,elements);PipeBarrier<PIPE_V>();
          Add(dg[r],dg[r],qb,elements);PipeBarrier<PIPE_V>();
        }
        for(uint32_t begin=0;begin<in.keyRows;begin+=32) {
          const uint32_t count=in.keyRows-begin<32?in.keyRows-begin:32;
          SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
          ReadRows(km,in.kMinus,count,start,n,begin);
          if(!cachedExp_)ReadRows(em,in.expMinus,count,start,n,begin);
          ReadRows(qb,in.key,count,start,n,begin);
          if(!combined)ReadRows(kb,in.middle,count,start,n,begin);
          SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
          const uint32_t r=(in.keyStart+begin)*32,elements=count*32;
          if(cachedExp_) {
              auto gate=cachedGate_[(in.keyStart+begin)*32];
              auto ref=cachedGate_[32*32];
              Sub(em,ref,gate,uint64_t(32),uint8_t(count),{1,1,1,4,0,4});
              PipeBarrier<PIPE_V>();Muls(em,em,in.exponentDerivative,elements);
              PipeBarrier<PIPE_V>();Exp(em,em,elements);PipeBarrier<PIPE_V>();
          }
          if(!combined)Add(qb,qb,kb,elements);
          PipeBarrier<PIPE_V>();
          Mul(qa,qb,em,elements);Mul(ka,qb,km,elements);PipeBarrier<PIPE_V>();
          Muls(ka,ka,-in.exponentDerivative,elements);Add(dk[r],dk[r],qa,elements);PipeBarrier<PIPE_V>();
          Add(dg[r],dg[r],ka,elements);PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if(!resident) {
            WriteRows(dq,in.dq,rows,in.keyColumn+start,n);
            WriteRows(dk,in.dk,rows,in.keyColumn+start,n);
            WriteRows(dg,in.dg,rows,in.keyColumn+start,n);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    // Merge all 3 B=32 bands into resident dq/dk/dg[0..6143] for one 32-col half.
    __aicore__ inline void RunSmallBanded32(uint64_t scratchBase,uint32_t col,
                                            Matrix g,float exponentDerivative) {
        using namespace AscendC;
        const uint32_t start=lane_*32U;
        auto dq=storage_,dk=dq[2048],dg=dq[4096],gv=dq[6144];
        auto qp=dq[8192],kp=dq[9216],ep=dq[10240],qa=dq[11264],ka=dq[12288],qb=dq[13312],kb=dq[14336];
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        ReadRows(gv,g,64,col+start,32,0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for(uint32_t bi=0;bi<3;++bi) {
            const uint32_t query=(bi==0)?0U:32U,key=(bi==2)?32U:0U;
            const uint32_t refRow=(bi==0)?16U:((bi==1)?32U:48U);
            const uint64_t off=uint64_t(bi)*8192ULL;
            const Matrix qPlus{scratchBase+off,64,1};
            const Matrix kPlus{scratchBase+24576ULL+off,64,1};
            const Matrix kMinus{scratchBase+49152ULL+off,64,1};
            const Matrix qRes{scratchBase+73728ULL+off,64,1};
            const Matrix daRes{scratchBase+98304ULL+off,64,1};
            const Matrix kRes{scratchBase+122880ULL+off,64,1};
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            ReadRows(qp,qPlus,32,start,32,0);
            ReadRows(kp,kPlus,32,start,32,0);
            ReadRows(qa,qRes,32,start,32,0);
            ReadRows(ka,daRes,32,start,32,0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Sub(ep,gv[query*32U],gv[refRow*32U],uint64_t(32),uint8_t(32),{1,1,1,4,4,0});PipeBarrier<PIPE_V>();
            Muls(ep,ep,exponentDerivative,1024);PipeBarrier<PIPE_V>();
            Exp(ep,ep,1024);PipeBarrier<PIPE_V>();
            Mul(qb,qa,ep,1024);Mul(kb,ka,ep,1024);PipeBarrier<PIPE_V>();
            Add(dq[query*32U],dq[query*32U],qb,1024);Add(dk[query*32U],dk[query*32U],kb,1024);PipeBarrier<PIPE_V>();
            Mul(qb,qa,qp,1024);Mul(kb,ka,kp,1024);PipeBarrier<PIPE_V>();
            Add(qb,qb,kb,1024);PipeBarrier<PIPE_V>();
            Muls(qb,qb,exponentDerivative,1024);PipeBarrier<PIPE_V>();
            Add(dg[query*32U],dg[query*32U],qb,1024);PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            ReadRows(qp,kMinus,32,start,32,0);
            ReadRows(qb,kRes,32,start,32,0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Sub(ep,gv[refRow*32U],gv[key*32U],uint64_t(32),uint8_t(32),{1,1,1,4,0,4});PipeBarrier<PIPE_V>();
            Muls(ep,ep,exponentDerivative,1024);PipeBarrier<PIPE_V>();
            Exp(ep,ep,1024);PipeBarrier<PIPE_V>();
            Mul(qa,qb,ep,1024);Mul(ka,qb,qp,1024);PipeBarrier<PIPE_V>();
            Muls(ka,ka,-exponentDerivative,1024);Add(dk[key*32U],dk[key*32U],qa,1024);PipeBarrier<PIPE_V>();
            Add(dg[key*32U],dg[key*32U],ka,1024);PipeBarrier<PIPE_V>();
        }
    }
    // Merge all 7 B=16 bands into resident dq/dk/dg[0..6143] for one 32-col half,
    // recomputing expPlus/expMinus on the fly from UB-resident g[6144..8191].
    __aicore__ inline void RunSmallBanded16(uint64_t scratchBase,uint32_t col,
                                            Matrix g,float exponentDerivative) {
        using namespace AscendC;
        const uint32_t start=lane_*32U;
        auto dq=storage_,dk=dq[2048],dg=dq[4096],gv=dq[6144];
        auto qp=dq[8192],kp=dq[8704],ep=dq[9216],qa=dq[9728],ka=dq[10240],qb=dq[10752],kb=dq[11264];
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        ReadRows(gv,g,64,col+start,32,0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for(uint32_t bi=0;bi<7;++bi) {
            const uint32_t query=(bi==0)?0U:(bi<=2?16U:(bi<=4?32U:48U));
            const uint32_t key=(bi==0 || bi==1 || bi==3 || bi==5)?0U:query;
            const uint32_t keyRows=(bi==3)?32U:((bi==5)?48U:16U);
            const uint32_t qOff=bi*16U;
            const uint32_t kOff=(bi==0)?0U:(bi==1?16U:(bi==2?32U:(bi==3?48U:(bi==4?80U:(bi==5?96U:144U)))));
            const bool isDiag=(query==key);
            auto ref=dq[11776];
            const uint64_t qBytes=uint64_t(qOff)*256ULL,kBytes=uint64_t(kOff)*256ULL;
            const Matrix qPlus{scratchBase+qBytes,64,1};
            const Matrix kPlus{scratchBase+28672ULL+qBytes,64,1};
            const Matrix kMinus{scratchBase+57344ULL+kBytes,64,1};
            const Matrix qRes{scratchBase+98304ULL+qBytes,64,1};
            const Matrix daRes{scratchBase+126976ULL+qBytes,64,1};
            const Matrix kRes{scratchBase+155648ULL+kBytes,64,1};
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            ReadRows(qp,qPlus,16,start,32,0);
            ReadRows(kp,kPlus,16,start,32,0);
            ReadRows(qa,qRes,16,start,32,0);
            ReadRows(ka,daRes,16,start,32,0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if(isDiag) {
                Add(ref,gv[query*32U],gv[(query+15U)*32U],32);PipeBarrier<PIPE_V>();
                Muls(ref,ref,0.5f,32);PipeBarrier<PIPE_V>();
                Sub(ep,gv[query*32U],ref,uint64_t(32),uint8_t(16),{1,1,1,4,4,0});PipeBarrier<PIPE_V>();
            } else {
                Sub(ep,gv[query*32U],gv[query*32U],uint64_t(32),uint8_t(16),{1,1,1,4,4,0});PipeBarrier<PIPE_V>();
            }
            Muls(ep,ep,exponentDerivative,512);PipeBarrier<PIPE_V>();
            Exp(ep,ep,512);PipeBarrier<PIPE_V>();
            Mul(qb,qa,ep,512);Mul(kb,ka,ep,512);PipeBarrier<PIPE_V>();
            Add(dq[query*32U],dq[query*32U],qb,512);Add(dk[query*32U],dk[query*32U],kb,512);PipeBarrier<PIPE_V>();
            Mul(qb,qa,qp,512);Mul(kb,ka,kp,512);PipeBarrier<PIPE_V>();
            Add(qb,qb,kb,512);PipeBarrier<PIPE_V>();
            Muls(qb,qb,exponentDerivative,512);PipeBarrier<PIPE_V>();
            Add(dg[query*32U],dg[query*32U],qb,512);PipeBarrier<PIPE_V>();
            for(uint32_t begin=0;begin<keyRows;begin+=16U) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                ReadRows(qp,kMinus,16,start,32,begin);
                ReadRows(qb,kRes,16,start,32,begin);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                if(isDiag) {
                    Sub(ep,ref,gv[(key+begin)*32U],uint64_t(32),uint8_t(16),{1,1,1,4,0,4});PipeBarrier<PIPE_V>();
                } else {
                    Sub(ep,gv[query*32U],gv[(key+begin)*32U],uint64_t(32),uint8_t(16),{1,1,1,4,0,4});PipeBarrier<PIPE_V>();
                }
                Muls(ep,ep,exponentDerivative,512);PipeBarrier<PIPE_V>();
                Exp(ep,ep,512);PipeBarrier<PIPE_V>();
                Mul(qa,qb,ep,512);Mul(ka,qb,qp,512);PipeBarrier<PIPE_V>();
                Muls(ka,ka,-exponentDerivative,512);Add(dk[(key+begin)*32U],dk[(key+begin)*32U],qa,512);PipeBarrier<PIPE_V>();
                Add(dg[(key+begin)*32U],dg[(key+begin)*32U],ka,512);PipeBarrier<PIPE_V>();
            }
        }
    }
    __aicore__ inline void Init(AscendC::TPipe &pipe) {
        pipe.InitBuffer(buffer_,8*256);Init(buffer_.Get<float>());
    }
    __aicore__ inline void Init(F scratch) { storage_=scratch;lane_=AscendC::GetSubBlockIdx(); }
    __aicore__ inline void SetVirtualHalf(uint32_t half) {lane_=half;}
    // F5's three 64x32 panes occupy [12288,18432) in this same arena.
    // Copy only inside UB; the resident RunBand must skip its GM first read.
    __aicore__ inline void SeedDirectPane(F direct) {
        AscendC::Adds(storage_,direct,0.f,2048);
        AscendC::Adds(storage_[2048],direct[2048],0.f,2048);
        AscendC::Adds(storage_[4096],direct[4096],0.f,2048);
        AscendC::PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void Run(const Layout &l,uint64_t record,const ScoreMergeInputs &in) {
        using namespace AscendC;
        const uint32_t half=Pad16(in.columns)/2,start=lane_*half;
        const uint32_t n=in.columns>start?(in.columns-start<half?in.columns-start:half):0;
        if(!n)return;
        auto a=storage_,b=a[64],q=a[128],k=a[192],e=a[256];
        auto delta=a[320],gate=a[384],prior=a[448];
        const Matrix qgrad=in.query;
        const Matrix kpgrad=in.da;
        const Matrix qkmgrad=in.key;
        const Matrix kkmgrad=in.middle;
        for(uint32_t i=0;i<in.queryRows;++i) {
            Read(a,qgrad,i,start,n);Read(b,kpgrad,i,start,n);
            Read(q,in.qPlus,i,start,n);Read(k,in.kPlus,i,start,n);Read(e,in.expPlus,i,start,n);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Mul(gate,a,q,n);Mul(delta,b,k,n);PipeBarrier<PIPE_V>();
            Add(gate,gate,delta,n);PipeBarrier<PIPE_V>();
            Muls(gate,gate,in.exponentDerivative,n);
            Mul(delta,a,e,n);PipeBarrier<PIPE_V>();
            Commit(in.dq,in.queryStart+i,in.keyColumn+start,delta,prior,n);
            Mul(delta,b,e,n);PipeBarrier<PIPE_V>();
            Commit(in.dk,in.queryStart+i,in.keyColumn+start,delta,prior,n);
            Commit(in.dg,in.queryStart+i,in.keyColumn+start,gate,prior,n);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        for(uint32_t j=0;j<in.keyRows;++j) {
            Read(a,qkmgrad,j,start,n);Read(b,kkmgrad,j,start,n);
            Read(k,in.kMinus,j,start,n);Read(e,in.expMinus,j,start,n);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Add(a,a,b,n);PipeBarrier<PIPE_V>();
            Mul(gate,a,k,n);PipeBarrier<PIPE_V>();Muls(gate,gate,-in.exponentDerivative,n);
            Mul(delta,a,e,n);PipeBarrier<PIPE_V>();
            Commit(in.dk,in.keyStart+j,in.keyColumn+start,delta,prior,n);
            Commit(in.dg,in.keyStart+j,in.keyColumn+start,gate,prior,n);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
    }
private:
    __aicore__ inline void ReadRows(F dst,Matrix m,uint32_t rows,uint32_t col,uint32_t n,uint32_t begin=0) {
        using namespace AscendC;
        GlobalTensor<float> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(m.address));
        DataCopyExtParams cp{uint16_t(rows),n*4,(m.rowStride-n)*4,(32-Pad8(n))/8,0};
        DataCopyPadExtParams<float> pad{true,0,uint8_t(Pad8(n)-n),0.f};
        DataCopyPad(dst,gm[uint64_t(begin)*m.rowStride+col],cp,pad);
    }
    __aicore__ inline void WriteRows(F src,Matrix m,uint32_t rows,uint32_t col,uint32_t n) {
        using namespace AscendC;
        GlobalTensor<float> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(m.address));
        DataCopyExtParams cp{uint16_t(rows),n*4,(32-Pad8(n))/8,(m.rowStride-n)*4,0};DataCopyPad(gm[col],src,cp);
    }
};
} // namespace KDA::Arch22::Pipeline64
