#pragma once
#include "saved.h"
namespace KDA::Arch22::Fused32::BackwardPipeline {
// Logical K-by-V views, including state and TermQ; physical strides are explicit.
// One panel never produces dq/dk/dG/dBeta. Its complete Du/snapshot is consumed
// only after all panel producers have retired (the caller owns that protocol).
struct DhuPanel {
    Matrix kg,w,gate,next,previous,du,local,term,snapshot;
    uint32_t rows,keys,values;
    float scale;
    bool vFirst,exp2;
};
__aicore__ inline void DhuPanelProducts(Product (&p)[2],const DhuPanel&x) {
    p[0]={x.kg,x.next,x.du,x.rows,x.values,x.keys,Epilogue::Add,1.f,x.local.address};
    if(x.vFirst)p[1]={x.du.T(),x.w,x.previous.T(),x.values,x.keys,x.rows,Epilogue::Assign};
    else p[1]={x.w.T(),x.du,x.previous,x.keys,x.values,x.rows,Epilogue::Assign};
}
__aicore__ inline void DhuPanelUpdate(AscendC::LocalTensor<float> scratch,const DhuPanel&x) {
    WideStateMerge merge;merge.Init(scratch);
    merge.Run<true>(x.vFirst?x.next.T():x.next,x.vFirst?x.term.T():x.term,
        x.vFirst?x.previous.T():x.previous,x.vFirst?x.previous.T():x.previous,
        x.gate,x.rows,x.keys,x.values,x.vFirst,x.exp2,x.scale);
}
}
