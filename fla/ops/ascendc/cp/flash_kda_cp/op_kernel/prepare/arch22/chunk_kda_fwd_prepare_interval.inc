// SPDX-License-Identifier: BSD-3-Clause
// Included in Vector. The normal path retains the Cube panel products.
// A panel extends at most eight rows on either side of its anchor. With
// nonpositive steps no smaller than -8 the positive factor is at most
// exp(64). Earlier keys can only attenuate. A signed gate can also amplify
// earlier keys, so use the interval path if any positive step is present.
__aicore__ __attribute__((noinline)) bool NeedsIntervals() {
    const uint32_t rows=w_.rows;
    auto lo=work_,hi=work_[128];
    WholeReduceMin(lo,g_,64,2*rows,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
    WholeReduceMax(hi,g_,64,2*rows,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
    VBarrier();
    const uint32_t n=rows>32?64:2*rows;
    if(rows>32) {
        Min(lo,lo,lo[64],2*rows-64);
        Max(hi,hi,hi[64],2*rows-64);
        VBarrier();
    }
    WholeReduceMin(work_[256],lo,n,1,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
    WholeReduceMax(work_[264],hi,n,1,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
    VBarrier();VToS();
    const float mn=work_.GetValue(256),mx=work_.GetValue(264);
    SToV();
#ifdef FLA_CP_IO
    // Leave room for a complete C64 prefix and its rounding correction.
    // Avoid Inf - Inf when the public FP32 prefix really exceeds its range.
    boundedPrefix_ = mn >= -1.0e36F && mx <= 1.0e36F;
#endif
    return !(mn>=-8.0F && mx<=0.0F);
}

// Preserve natural log steps in g_ through both RHS and score construction.
// The public prefix is consumed before work_[0:8192] becomes the RHS factor.
__aicore__ __attribute__((noinline)) void IntervalPrefix() {
    Adds(work_,g_,0.0F,128);VBarrier();
#ifdef FLA_CP_IO
    if (boundedPrefix_ && a_.io && a_.io->gk) {
        // Upper Work is free until IntervalPayload. Keep g_ unchanged for
        // the causal decay and exclusive suffix, including underflowed keys.
        auto correction=work_[8192],step=work_[8320];
        Duplicate(correction,0.0F,128);VBarrier();
        for(uint32_t i=128;i<w_.rows*128;i+=128) {
            Sub(step,g_[i],correction,128);VBarrier();
            Add(work_[i],work_[i-128],step,128);VBarrier();
            Sub(correction,work_[i],work_[i-128],128);VBarrier();
            Sub(correction,correction,step,128);VBarrier();
        }
    } else
#endif
    {
        for(uint32_t i=128;i<w_.rows*128;i+=128) {
            Add(work_[i],work_[i-128],g_[i],128);VBarrier();
        }
    }
    if(a_.tiling.useExp2) {
        Muls(work_,work_,1.4426950408889634F,w_.rows*128);VBarrier();
    }
}

// Both lanes must still publish the same Cube slots and early notification.
// Unscaled operands keep the speculative score task finite. Its result is
// replaced after the usual Raw handoff, before any inverse or cache store.
__aicore__ __attribute__((noinline)) void IntervalPayload(uint32_t slot) {
    const uint32_t bands=(w_.rows+15)/16;
    VToMte3();
    Store(a_.workspace+base_+Payload,0,q_,bands*2048);
    Store(a_.workspace+base_+Payload+0x4000,0,k_,bands*2048);
    for(uint32_t b=0;b<bands;++b)
        Store(a_.workspace+base_+Payload+MinusOffset(b),0,k_,(b+1)*2048);
#ifdef FLA_CP_OVERLAP
    if(w_.rows==64 && w_.active[1])
        CrossCoreSetFlag<0x2,PIPE_MTE3>(ScoreEarlyBase+slot);
    Cast(work_[8192],k_,RoundMode::CAST_NONE,w_.rows*128);VBarrier();
#endif
    DrainStores();
}

__aicore__ __attribute__((noinline)) void IntervalSuffix() {
    uint32_t last=(w_.rows-1)*128;
    Duplicate(work_[last],0.0F,128);VBarrier();
    for(uint32_t i=last;i>0;i-=128) {
        Add(work_[i-128],work_[i],g_[i],128);VBarrier();
    }
    Exp(work_,work_,w_.rows*128);VBarrier();
}

// Accumulate both products in parallel. The two FP32 temporaries use
// only the upper halves of Q/K after the score and RHS DMAs drain.
// Each sum uses the matching row of 64 lower and 64 upper channels.
__aicore__ inline void IntervalDots(LocalTensor<float> aq, LocalTensor<float> ak,
                                    LocalTensor<float> query, LocalTensor<float> key,
                                    LocalTensor<float> live, uint32_t n) {
    auto qdot=q_[8192].template ReinterpretCast<float>();
    auto kdot=k_[8192].template ReinterpretCast<float>();
    BinaryRepeatParams broadcast{1,1,1,8,16,0};
    Mul(qdot,live,query,64,n,broadcast);
    Mul(kdot,live,key,64,n,broadcast);
    VBarrier();
    MulAddDst(qdot,live[64],query[64],64,n,broadcast);
    MulAddDst(kdot,live[64],key[64],64,n,broadcast);
    VBarrier();
    WholeReduceSum(aq,qdot,64,n,1,1,8);
    WholeReduceSum(ak,kdot,64,n,1,1,8);
    VBarrier();
}

// Each live key sees precisely steps j+1..i, never a difference of saturated
// prefixes. Work[8192:16384] holds 64 keys. The upper halves of Q and K are
// free after DrainStores. Raw rows retain the Cube band packing and masks.
__aicore__ __attribute__((noinline)) void IntervalScores() {
    auto live=work_[8192],query=v_.template ReinterpretCast<float>();
    Exp(g_,g_,w_.rows*128);
    Duplicate(work_,0.0F,5120);VBarrier();
    for(uint32_t i=0;i<w_.rows;++i) {
        uint32_t b=i/16,n=(b+1)*16,pack=256*b*(b+1)+(i%16)*n;
        if(i) {
            BinaryRepeatParams broadcast{1,1,1,16,16,0};
            Mul(live,live,g_[i*128],64,i,broadcast);
            Mul(live[64],live[64],g_[i*128+64],64,i,broadcast);
        }
        Cast(live[i*128],k_[i*128],RoundMode::CAST_NONE,128);
        Cast(query,q_[i*128],RoundMode::CAST_NONE,128);VBarrier();
        IntervalDots(work_[pack],work_[pack+16*n],query,live[i*128],live,i+1);
    }
}
