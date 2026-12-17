// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "matrix_stages.h"
namespace KDA::Arch22::Pipeline64 {
struct DirectScoreInputs {
    Matrix q,k,g,ds,dl,dq,dk,dg;
    uint64_t beta,betaPartial;
    uint32_t rows,columns,columnStart;
    float exponentDerivative;
    bool accumulateBeta = false;
    uint32_t queryStart=0,queryRows=0,keyStart=0,keyRows=0;
};
// Numerically protected score-gradient path. The complete valid causal domain
// of one K64 panel is computed in UB; no per-(i,j) GM access. This component is
// reserved for unsafe exponent factorizations, not the common Cube path.
class DirectScore {
    using F=AscendC::LocalTensor<float>;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buffer_;
    F storage_;
    uint32_t lane_;
    __aicore__ inline void Read(F dst,Matrix src,uint32_t rowStart,uint32_t rows,uint32_t col,uint32_t n,uint32_t pitch) {
        using namespace AscendC;
        GlobalTensor<float> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(src.address));
        DataCopyExtParams cp{uint16_t(rows),n*4,(src.rowStride-n)*4,(pitch-Pad8(n))/8,0};
        DataCopyPadExtParams<float> pad{true,0,uint8_t(Pad8(n)-n),0.0f};
        DataCopyPad(dst,gm[uint64_t(rowStart)*src.rowStride+col],cp,pad);
    }
    __aicore__ inline void Write(Matrix dst,F src,uint32_t rowStart,uint32_t rows,uint32_t col,uint32_t n,uint32_t pitch) {
        using namespace AscendC;
        GlobalTensor<float> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dst.address));
        DataCopyExtParams cp{uint16_t(rows),n*4,(pitch-Pad8(n))/8,(dst.rowStride-n)*4,0};
        DataCopyPad(gm[uint64_t(rowStart)*dst.rowStride+col],src,cp);
    }
public:
    static constexpr uint32_t FLOATS=21056;
    __aicore__ inline void Init(AscendC::TPipe &pipe) {
        pipe.InitBuffer(buffer_,FLOATS*4);Init(buffer_.Get<float>());
    }
    __aicore__ inline void Init(F scratch) { storage_=scratch;lane_=AscendC::GetSubBlockIdx(); }
    // In-UB 16x16 diagonal band fast path: uses scratch[6144..14015] (< 15552 sourceCache)
    // and updates ScoreMerge's resident dq/dk/dg[0..6143] directly without GM round-trips.
    __aicore__ inline void RunResident16(const DirectScoreInputs &in,F residentDq,F residentDk,F residentDg) {
        using namespace AscendC;
        const uint32_t half=Pad16(in.columns)/2,start=lane_*half;
        const uint32_t n=in.columns>start?(in.columns-start<half?in.columns-start:half):0;
        const uint32_t rowBase=in.queryStart,rowCnt=in.queryRows;
        auto base=storage_[6144];
        auto q=base,k=base[512],g=base[1024];
        auto ds=base[1536],dl=base[2560];
        auto ex=base[3584],a=base[4096],b=base[4608],z=base[5120],bl=base[5632],qa=base[6144],kb=base[6656],betaMat=base[7168];
        auto beta=base[7680],db=base[7744],exBeta=base[7808],tmp8=base[7872],tmp8l=base[8000];
        Duplicate(db,0.0f,64);
        if(n) {
            if(n < 32) {
                Duplicate(q,0.0f,rowCnt*32);Duplicate(k,0.0f,rowCnt*32);Duplicate(g,0.0f,rowCnt*32);
            }
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            const uint32_t col=in.columnStart+start;
            Read(q,in.q,rowBase,rowCnt,col,n,32);Read(k,in.k,rowBase,rowCnt,col,n,32);Read(g,in.g,rowBase,rowCnt,col,n,32);
            Read(ds,in.ds,rowBase,rowCnt,rowBase,rowCnt,64);Read(dl,in.dl,rowBase,rowCnt,rowBase,rowCnt,64);
            Read(beta,{in.beta,64,1},0,1,rowBase,rowCnt,64);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            for(uint32_t r=0;r<rowCnt;++r) dl.SetValue(r*64+r,0.0f);
            SetFlag<HardEvent::S_V>(EVENT_ID0);WaitFlag<HardEvent::S_V>(EVENT_ID0);
            auto dqBand=residentDq[rowBase*32],dkBand=residentDk[rowBase*32],dgBand=residentDg[rowBase*32];
            for(uint32_t i=0;i<rowCnt;++i) {
                const uint32_t cnt=i+1,elems=cnt*32;
                const uint8_t brcbRep=static_cast<uint8_t>((cnt+7)/8);
                const float be=beta.GetValue(i);
                Sub(ex,g[i*32],g,uint64_t(32),uint8_t(cnt),{1,1,1,4,0,4});
                Brcb(tmp8,ds[i*64],brcbRep,{1,8});
                Brcb(tmp8l,dl[i*64],brcbRep,{1,8});
                PipeBarrier<PIPE_V>();
                Muls(ex,ex,in.exponentDerivative,elems);
                Adds(b[0],tmp8,0.f,uint64_t(8),uint8_t(cnt),{1,1,4,1});
                Adds(b[8],tmp8,0.f,uint64_t(8),uint8_t(cnt),{1,1,4,1});
                Adds(b[16],tmp8,0.f,uint64_t(8),uint8_t(cnt),{1,1,4,1});
                Adds(b[24],tmp8,0.f,uint64_t(8),uint8_t(cnt),{1,1,4,1});
                Adds(bl[0],tmp8l,0.f,uint64_t(8),uint8_t(cnt),{1,1,4,1});
                Adds(bl[8],tmp8l,0.f,uint64_t(8),uint8_t(cnt),{1,1,4,1});
                Adds(bl[16],tmp8l,0.f,uint64_t(8),uint8_t(cnt),{1,1,4,1});
                Adds(bl[24],tmp8l,0.f,uint64_t(8),uint8_t(cnt),{1,1,4,1});
                PipeBarrier<PIPE_V>();
                Exp(ex,ex,elems);
                Muls(z,bl,be,elems);
                PipeBarrier<PIPE_V>();
                Mul(a,k,ex,elems);
                Mul(qa,q[i*32],b,uint64_t(32),uint8_t(cnt),{1,1,1,4,0,4});
                Mul(kb,k[i*32],z,uint64_t(32),uint8_t(cnt),{1,1,1,4,0,4});
                PipeBarrier<PIPE_V>();
                Mul(b,a,b,elems);
                Mul(z,a,z,elems);
                Mul(bl,a,bl,elems);
                Add(qa,qa,kb,elems);
                PipeBarrier<PIPE_V>();
                Mul(qa,qa,ex,elems);PipeBarrier<PIPE_V>();
                Add(dkBand,dkBand,qa,elems);
                Mul(kb,qa,k,elems);PipeBarrier<PIPE_V>();
                Muls(kb,kb,in.exponentDerivative,elems);PipeBarrier<PIPE_V>();
                Sub(dgBand,dgBand,kb,elems);PipeBarrier<PIPE_V>();
                uint32_t rem=cnt;
                while(rem>1) {
                    const uint32_t halfRem=rem/2;
                    const uint32_t off=(rem-halfRem)*32;
                    const uint32_t len=halfRem*32;
                    Add(b,b,b[off],len);
                    Add(z,z,z[off],len);
                    Add(bl,bl,bl[off],len);
                    Add(kb,kb,kb[off],len);
                    PipeBarrier<PIPE_V>();
                    rem-=halfRem;
                }
                Add(dqBand[i*32],dqBand[i*32],b,32);
                Add(dkBand[i*32],dkBand[i*32],z,32);
                Add(dgBand[i*32],dgBand[i*32],kb,32);
                Mul(betaMat[i*32],bl,k[i*32],32);
                PipeBarrier<PIPE_V>();
            }
            WholeReduceSum(db[rowBase],betaMat,n,rowCnt,1,1,4);
            PipeBarrier<PIPE_V>();
        }
        if(in.accumulateBeta) {
            Duplicate(exBeta,0.0f,64);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            Read(exBeta,{in.betaPartial+lane_*64*4,64,1},0,1,0,in.rows,64);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Add(db,db,exBeta,64);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        Write({in.betaPartial+lane_*64*4,64,1},db,0,1,0,in.rows,64);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    __aicore__ inline void Run(const DirectScoreInputs &in) {
        using namespace AscendC;
        // Match the safe-band/retained-gradient owner for a short K panel.
        const uint32_t half=Pad16(in.columns)/2,start=lane_*half;
        const uint32_t n=in.columns>start?(in.columns-start<half?in.columns-start:half):0;
        const bool isDiagBand = (in.queryRows > 0 && in.queryStart == in.keyStart && in.queryRows == in.keyRows);
        if(isDiagBand && in.queryRows <= 16) {
            const uint32_t rowBase = in.queryStart;
            const uint32_t rowCnt = in.queryRows;
            auto q=storage_,k=q[512],g=q[1024],dq=q[1536],dk=q[2048],dg=q[2560];
            auto ds=q[3072],dl=q[4096];
            auto ex=q[5120],a=q[5632],b=q[6144],z=q[6656],bl=q[7168],qa=q[7680],kb=q[8192];
            auto betaRow=q[8704],reduce=q[8768],sum=q[8832],beta=q[8896],db=q[8960];
            Duplicate(db,0.0f,64);
            if(n) {
                if(n < 32) {
                    Duplicate(q,0.0f,rowCnt*32);Duplicate(k,0.0f,rowCnt*32);Duplicate(g,0.0f,rowCnt*32);
                    Duplicate(dq,0.0f,rowCnt*32);Duplicate(dk,0.0f,rowCnt*32);Duplicate(dg,0.0f,rowCnt*32);
                }
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                const uint32_t col=in.columnStart+start;
                Read(q,in.q,rowBase,rowCnt,col,n,32);Read(k,in.k,rowBase,rowCnt,col,n,32);Read(g,in.g,rowBase,rowCnt,col,n,32);
                Read(dq,in.dq,rowBase,rowCnt,col,n,32);Read(dk,in.dk,rowBase,rowCnt,col,n,32);Read(dg,in.dg,rowBase,rowCnt,col,n,32);
                Read(ds,in.ds,rowBase,rowCnt,rowBase,rowCnt,64);Read(dl,in.dl,rowBase,rowCnt,rowBase,rowCnt,64);
                Read(beta,{in.beta,64,1},0,1,rowBase,rowCnt,64);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                for(uint32_t i=0;i<rowCnt;++i) {
                    const uint32_t cnt=i+1,elems=cnt*32;
                    const float be=beta.GetValue(i);
                    Sub(ex,g[i*32],g,uint64_t(32),uint8_t(cnt),{1,1,1,4,0,4});PipeBarrier<PIPE_V>();
                    Muls(ex,ex,in.exponentDerivative,elems);PipeBarrier<PIPE_V>();
                    Exp(ex,ex,elems);PipeBarrier<PIPE_V>();
                    Mul(a,k,ex,elems);PipeBarrier<PIPE_V>();
                    for(uint32_t j=0;j<cnt;++j) {
                        const float sj=ds.GetValue(i*64+j);
                        const float lj=(j<i)?dl.GetValue(i*64+j):0.0f;
                        const float lbj=lj*be;
                        Muls(b[j*32],a[j*32],sj,32);
                        Muls(z[j*32],a[j*32],lbj,32);
                        Muls(bl[j*32],a[j*32],lj,32);
                        Muls(qa[j*32],q[i*32],sj,32);
                        Muls(kb[j*32],k[i*32],lbj,32);
                    }
                    PipeBarrier<PIPE_V>();
                    Add(qa,qa,kb,elems);PipeBarrier<PIPE_V>();
                    Mul(qa,qa,ex,elems);PipeBarrier<PIPE_V>();
                    Add(dk,dk,qa,elems);
                    Mul(kb,qa,k,elems);PipeBarrier<PIPE_V>();
                    Muls(kb,kb,in.exponentDerivative,elems);PipeBarrier<PIPE_V>();
                    Sub(dg,dg,kb,elems);PipeBarrier<PIPE_V>();
                    uint32_t rem=cnt;
                    while(rem>1) {
                        const uint32_t halfRem=rem/2;
                        const uint32_t off=(rem-halfRem)*32;
                        const uint32_t len=halfRem*32;
                        Add(b,b,b[off],len);
                        Add(z,z,z[off],len);
                        Add(bl,bl,bl[off],len);
                        Add(kb,kb,kb[off],len);
                        PipeBarrier<PIPE_V>();
                        rem-=halfRem;
                    }
                    Add(dq[i*32],dq[i*32],b,32);
                    Add(dk[i*32],dk[i*32],z,32);
                    Add(dg[i*32],dg[i*32],kb,32);
                    Mul(betaRow,bl,k[i*32],32);PipeBarrier<PIPE_V>();
                    ReduceSum(sum,betaRow,reduce,n);
                    SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
                    db.SetValue(rowBase+i,sum.GetValue(0));
                }
                SetFlag<HardEvent::S_MTE3>(EVENT_ID0);WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                Write(in.dq,dq,rowBase,rowCnt,col,n,32);Write(in.dk,dk,rowBase,rowCnt,col,n,32);Write(in.dg,dg,rowBase,rowCnt,col,n,32);
            }
            if(in.accumulateBeta) {
                Duplicate(ex,0.0f,64);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                Read(ex,{in.betaPartial+lane_*64*4,64,1},0,1,0,in.rows,64);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                SetFlag<HardEvent::S_V>(EVENT_ID0);WaitFlag<HardEvent::S_V>(EVENT_ID0);
                Add(db,db,ex,64);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            Write({in.betaPartial+lane_*64*4,64,1},db,0,1,0,in.rows,64);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            return;
        }
        auto q=storage_,k=q[2048],g=q[4096],dq=q[6144],dk=q[8192],dg=q[10240];
        auto ds=q[12288],dl=q[16384],ex=q[20480],a=ex[64],b=ex[128],z=ex[192];
        auto betaRow=ex[256],reduce=ex[320],sum=ex[384],beta=ex[448],db=ex[512];
        Duplicate(db,0.0f,64);
        if(n) {
            const uint32_t rowBase = isDiagBand ? in.queryStart : 0;
            const uint32_t rowCnt = isDiagBand ? in.queryRows : in.rows;
            if(n < 32) {
                Duplicate(q,0.0f,rowCnt*32);Duplicate(k,0.0f,rowCnt*32);Duplicate(g,0.0f,rowCnt*32);
                Duplicate(dq,0.0f,rowCnt*32);Duplicate(dk,0.0f,rowCnt*32);Duplicate(dg,0.0f,rowCnt*32);
            }
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            const uint32_t col=in.columnStart+start;
            Read(q,in.q,rowBase,rowCnt,col,n,32);Read(k,in.k,rowBase,rowCnt,col,n,32);Read(g,in.g,rowBase,rowCnt,col,n,32);
            Read(dq,in.dq,rowBase,rowCnt,col,n,32);Read(dk,in.dk,rowBase,rowCnt,col,n,32);Read(dg,in.dg,rowBase,rowCnt,col,n,32);
            Read(ds,in.ds,rowBase,rowCnt,rowBase,rowCnt,64);Read(dl,in.dl,rowBase,rowCnt,rowBase,rowCnt,64);
            Read(beta,{in.beta,64,1},0,1,rowBase,rowCnt,64);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            const uint32_t qStartLoc = isDiagBand ? 0 : in.queryStart;
            const uint32_t qEndLoc = isDiagBand ? rowCnt : (in.queryRows ? in.queryStart + in.queryRows : in.rows);
            const uint32_t kStartLoc = isDiagBand ? 0 : in.keyStart;
            const uint32_t kEndLoc = isDiagBand ? rowCnt : (in.keyRows ? in.keyStart + in.keyRows : in.rows);
            for(uint32_t i=qStartLoc;i<qEndLoc;++i) {
                Duplicate(betaRow,0.0f,32);PipeBarrier<PIPE_V>();
                const float be=beta.GetValue(i);
                uint32_t j=kStartLoc;
                const uint32_t jLimit=(i+1<kEndLoc)?(i+1):kEndLoc;
                for(;j+1<jLimit;j+=2) {
                    const float s0=ds.GetValue(i*64+j), l0=j<i?dl.GetValue(i*64+j):0.0f;
                    const float s1=ds.GetValue(i*64+j+1), l1=(j+1)<i?dl.GetValue(i*64+j+1):0.0f;
                    if(s0==0.0f && l0==0.0f && s1==0.0f && l1==0.0f) continue;
                    Sub(ex,g[i*32],g[j*32],32);Sub(ex[32],g[i*32],g[(j+1)*32],32);PipeBarrier<PIPE_V>();
                    Muls(ex,ex,in.exponentDerivative,64);PipeBarrier<PIPE_V>();Exp(ex,ex,64);PipeBarrier<PIPE_V>();
                    Mul(a,k[j*32],ex,64);PipeBarrier<PIPE_V>();
                    Muls(b,a,s0,32);Muls(b[32],a[32],s1,32);
                    Muls(z,a,l0*be,32);Muls(z[32],a[32],l1*be,32);PipeBarrier<PIPE_V>();
                    Add(b,b,b[32],32);Add(z,z,z[32],32);PipeBarrier<PIPE_V>();
                    Add(dq[i*32],dq[i*32],b,32);Add(dk[i*32],dk[i*32],z,32);
                    Muls(b,a,l0,32);Muls(b[32],a[32],l1,32);PipeBarrier<PIPE_V>();
                    Add(b,b,b[32],32);PipeBarrier<PIPE_V>();Mul(b,b,k[i*32],32);PipeBarrier<PIPE_V>();
                    Add(betaRow,betaRow,b,32);
                    Muls(a,q[i*32],s0,32);Muls(a[32],q[i*32],s1,32);
                    Muls(b,k[i*32],l0*be,32);Muls(b[32],k[i*32],l1*be,32);PipeBarrier<PIPE_V>();
                    Add(a,a,b,64);PipeBarrier<PIPE_V>();Mul(a,a,ex,64);PipeBarrier<PIPE_V>();
                    Add(dk[j*32],dk[j*32],a,64);
                    Mul(z,a,k[j*32],64);PipeBarrier<PIPE_V>();Muls(z,z,in.exponentDerivative,64);PipeBarrier<PIPE_V>();
                    Sub(dg[j*32],dg[j*32],z,64);PipeBarrier<PIPE_V>();
                    Add(z,z,z[32],32);PipeBarrier<PIPE_V>();
                    Add(dg[i*32],dg[i*32],z,32);PipeBarrier<PIPE_V>();
                }
                for(;j<jLimit;++j) {
                    const float s=ds.GetValue(i*64+j), l=j<i?dl.GetValue(i*64+j):0.0f;
                    if(s==0.0f && l==0.0f) continue;
                    Sub(ex,g[i*32],g[j*32],32);PipeBarrier<PIPE_V>();
                    Muls(ex,ex,in.exponentDerivative,32);PipeBarrier<PIPE_V>();Exp(ex,ex,32);PipeBarrier<PIPE_V>();
                    Mul(a,k[j*32],ex,32);PipeBarrier<PIPE_V>();
                    Muls(b,a,s,32);PipeBarrier<PIPE_V>();Add(dq[i*32],dq[i*32],b,32);PipeBarrier<PIPE_V>();
                    Muls(b,a,l*be,32);PipeBarrier<PIPE_V>();Add(dk[i*32],dk[i*32],b,32);PipeBarrier<PIPE_V>();
                    // beta derivative uses l directly, including beta==0.
                    Mul(b,a,k[i*32],32);PipeBarrier<PIPE_V>();Muls(b,b,l,32);PipeBarrier<PIPE_V>();
                    Add(betaRow,betaRow,b,32);PipeBarrier<PIPE_V>();
                    Muls(a,q[i*32],s,32);Muls(b,k[i*32],l*be,32);PipeBarrier<PIPE_V>();
                    Add(a,a,b,32);PipeBarrier<PIPE_V>();Mul(a,a,ex,32);PipeBarrier<PIPE_V>();
                    Add(dk[j*32],dk[j*32],a,32);
                    Mul(z,a,k[j*32],32);PipeBarrier<PIPE_V>();Muls(z,z,in.exponentDerivative,32);PipeBarrier<PIPE_V>();
                    Add(dg[i*32],dg[i*32],z,32);PipeBarrier<PIPE_V>();Sub(dg[j*32],dg[j*32],z,32);
                    PipeBarrier<PIPE_V>();
                }
                ReduceSum(sum,betaRow,reduce,n);
                SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
                db.SetValue(rowBase+i,sum.GetValue(0));
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            Write(in.dq,dq,rowBase,rowCnt,col,n,32);Write(in.dk,dk,rowBase,rowCnt,col,n,32);Write(in.dg,dg,rowBase,rowCnt,col,n,32);
        }
        if(in.accumulateBeta) {
            // F5 initializes this lane's partial; every subsequent K panel
            // adds its strictly-lower score contribution exactly once.
            Duplicate(ex,0.0f,64);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            Read(ex,{in.betaPartial+lane_*64*4,64,1},0,1,0,in.rows,64);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            SetFlag<HardEvent::S_V>(EVENT_ID0);WaitFlag<HardEvent::S_V>(EVENT_ID0);
            Add(db,db,ex,64);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        Write({in.betaPartial+lane_*64*4,64,1},db,0,1,0,in.rows,64);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
};
} // namespace KDA::Arch22::Pipeline64
