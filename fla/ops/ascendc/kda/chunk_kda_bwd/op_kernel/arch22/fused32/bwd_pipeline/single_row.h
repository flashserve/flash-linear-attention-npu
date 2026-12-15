#pragma once
#include "io.h"
namespace KDA::Arch22::Fused32::BackwardPipeline {
__aicore__ inline bool SingleRowDirect(const KDA::Arch22::Pipeline64::Layout &l) {
    return l.k>=16 && l.v>=16 && l.k%8==0 && l.v%8==0;
}
__aicore__ inline void PrepareSingleRow(MatrixEngine::MatrixVector &vector,
    const KDA::Arch22::Pipeline64::Layout &l,uint64_t record,
    const KDA::Arch22::Pipeline64::FinalizeWorkInputs &x) {
    using namespace KDA::Arch22::Pipeline64;
    IO io;io.Init(vector.OperandScratch());
    const Matrix du{record+l.Offset(Value::Rv),l.vp,1},vn{record+l.Offset(Value::Do),l.vp,1};
    io.Copy<float>({du.address+l.vp*4,l.vp,1},{},15,l.v,true);
    io.Copy<float>({vn.address+l.vp*4,l.vp,1},{},15,l.v,true);
    io.Copy<float>(du,x.products.du,1,l.v);io.Copy<float>(vn,x.products.vnew,1,l.v);
}
__aicore__ inline MatrixEngine::Product FinalizeProduct(KDA::Arch22::Pipeline64::ProductKind kind,
    const KDA::Arch22::Pipeline64::Layout &l,uint64_t record,uint32_t rows,
    const KDA::Arch22::Pipeline64::Inputs &x) {
    using namespace KDA::Arch22::Pipeline64;
    auto p=Describe(kind,l,record,rows,x);
    if(rows==1 && SingleRowDirect(l) && (kind==ProductKind::Dw || kind==ProductKind::Dkg)) {
        p.a={record+l.Offset(kind==ProductKind::Dw?Value::Rv:Value::Do),l.vp,1};
        p.m=16; // Same minimum MMAD M as the packing path; rows 1..15 are zero.
    }
    return p;
}
// M=1: Akk=I and the strict-lower dL is exactly zero. The diagonal score's
// two gate derivatives cancel, and its dBetaEff contribution is zero.
__aicore__ inline void SingleRowScore(AscendC::LocalTensor<float> scratch,
    const KDA::Arch22::Pipeline64::Layout &l,uint64_t record,
    const KDA::Arch22::Pipeline64::FinalizeWorkInputs &x) {
    using namespace AscendC;
    using namespace KDA::Arch22::Pipeline64;
    auto q=scratch,k=scratch[32],dq=scratch[64],dk=scratch[96],scalar=scratch[128];
    GlobalTensor<float> ds;ds.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x.ds.address));
    DataCopyExtParams one{1,4,0,0,0};DataCopyPadExtParams<float> padding{true,0,0,0.f};
    DataCopyPad(scalar,ds,one,padding);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    const float scale=scalar.GetValue(0);
    GlobalTensor<float> qg,kg,oq,ok;
    qg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x.direct.q.address));
    kg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x.direct.k.address));
    oq.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(record+l.Offset(Key::Dq)));
    ok.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(record+l.Offset(Key::Dk)));
    for(uint32_t col=GetSubBlockIdx()*32;col<l.k;col+=64) {
        const uint32_t n=l.k-col<32?l.k-col:32;
        DataCopyExtParams cp{1,n*4,0,0,0};
        DataCopyPad(q,qg[col],cp,padding);DataCopyPad(k,kg[col],cp,padding);
        DataCopyPad(dq,oq[col],cp,padding);DataCopyPad(dk,ok[col],cp,padding);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Muls(q,q,scale,n);Muls(k,k,scale,n);PipeBarrier<PIPE_V>();
        Add(dq,dq,k,n);Add(dk,dk,q,n);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(oq[col],dq,cp);DataCopyPad(ok[col],dk,cp);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}
} // namespace KDA::Arch22::Fused32::BackwardPipeline
