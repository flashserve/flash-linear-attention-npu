// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "kernel_operator.h"

namespace KdaPrepare::Arch22::Small {
using namespace AscendC;

// Nonregistered component helper; production GateScan is unchanged.
// G is a full 64xKp FP32 UB matrix of *steps*. For exp2 the caller must
// multiply each step by log2(e) before calling Run. This class never moves
// that conversion after cumsum. The 38 KiB scratch aliases the Q/Khat/V
// regions, which are not live until the scan completes.
class GateScanPairRepeat {
    LocalTensor<float> hi_, lo_, sum_, virtualB_, error_;

    __aicore__ inline void Barrier() { PipeBarrier<PIPE_V>(); }

    __aicore__ inline void Pair(uint32_t dst, uint32_t lhs, uint32_t rhs) {
        // Direct FP32 translation of the mainline PrefixPair residual path.
        Add(sum_,hi_[lhs],hi_[rhs],64);Barrier();
        Sub(virtualB_,sum_,hi_[lhs],64);Barrier();
        Sub(error_,sum_,virtualB_,64);Barrier();
        Sub(error_,hi_[lhs],error_,64);Barrier();
        Sub(virtualB_,hi_[rhs],virtualB_,64);Barrier();
        Add(error_,error_,virtualB_,64);Barrier();
        Add(lo_[dst],lo_[lhs],lo_[rhs],64);Barrier();
        Add(lo_[dst],lo_[dst],error_,64);Barrier();
        Adds(hi_[dst],sum_,0.0F,64);Barrier();
    }

    __aicore__ inline void Fast() {
        // Eight independent 8-row local scans. Repeat strides are in 32-byte
        // units: 8 rows * 64 FP32 / 8 FP32 per unit = 64, within uint8_t.
        BinaryRepeatParams local{1,1,1,64,64,64};
        for(uint32_t r=1;r<8;++r) {
            Add(hi_[r*64],hi_[r*64],hi_[(r-1)*64],64,8,local);
            Barrier();
        }
        for(uint32_t b=1;b<8;++b) {
            const uint32_t last=(b+1)*8-1,previous=b*8-1;
            Add(hi_[last*64],hi_[last*64],hi_[previous*64],64);Barrier();
        }
        BinaryRepeatParams carry{1,1,1,8,8,0};
        for(uint32_t b=1;b<8;++b) {
            const uint32_t first=b*8,previous=first-1;
            Add(hi_[first*64],hi_[first*64],hi_[previous*64],64,7,carry);
            Barrier();
        }
    }

    // Independent row groups retain the original nine operations and every
    // PIPE_V retirement. Temporary repeats occupy separate 64-float rows.
    __aicore__ inline void PairBatch(uint32_t dst,uint32_t lhs,uint32_t rhs,
                                    uint8_t repeats,uint8_t rowStep,uint8_t rhsStep) {
        BinaryRepeatParams tt{1,1,1,8,8,8};
        BinaryRepeatParams th{1,1,1,8,8,rowStep};
        BinaryRepeatParams ht{1,1,1,8,rowStep,8};
        BinaryRepeatParams hh{1,1,1,8,rowStep,rhsStep};
        BinaryRepeatParams rh{1,1,1,8,rhsStep,8};
        BinaryRepeatParams ll{1,1,1,rowStep,rowStep,rhsStep};
        BinaryRepeatParams lt{1,1,1,rowStep,rowStep,8};
        UnaryRepeatParams copy{1,1,rowStep,8};
        Add(sum_,hi_[lhs],hi_[rhs],uint64_t(64),repeats,hh);Barrier();
        Sub(virtualB_,sum_,hi_[lhs],uint64_t(64),repeats,th);Barrier();
        Sub(error_,sum_,virtualB_,uint64_t(64),repeats,tt);Barrier();
        Sub(error_,hi_[lhs],error_,uint64_t(64),repeats,ht);
        Sub(virtualB_,hi_[rhs],virtualB_,uint64_t(64),repeats,rh);
        Add(lo_[dst],lo_[lhs],lo_[rhs],uint64_t(64),repeats,ll);Barrier();
        Add(error_,error_,virtualB_,uint64_t(64),repeats,tt);
        Adds(hi_[dst],sum_,0.0F,uint64_t(64),repeats,copy);Barrier();
        Add(lo_[dst],lo_[dst],error_,uint64_t(64),repeats,lt);Barrier();
    }

    __aicore__ inline void Compensated() {
        Duplicate(lo_,0.0F,4096);Barrier();
        for(uint32_t r=1;r<8;++r)
            PairBatch(r*64,r*64,(r-1)*64,8,64,64);
        // Block-last carry is dependent, and remains seven serial Pair calls.
        for(uint32_t b=1;b<8;++b)
            Pair(((b+1)*8-1)*64,((b+1)*8-1)*64,(b*8-1)*64);
        for(uint32_t b=1;b<8;++b)
            PairBatch(b*8*64,b*8*64,(b*8-1)*64,7,8,0);
        Add(hi_,hi_,lo_,4096);Barrier();
    }

public:
    // scratch starts with hi[4096], lo[4096], then three 512-float work
    // arrays. The caller reserves 38 KiB and keeps the source G disjoint.
    __aicore__ inline void Init(LocalTensor<float> scratch) {
        hi_=scratch;lo_=scratch[4096];
        sum_=scratch[8192];virtualB_=scratch[8704];error_=scratch[9216];
    }
    __aicore__ inline void Run(LocalTensor<float> g,bool compensated,
                               uint32_t paddedKeyDim) {
        const uint8_t rowBlocks=static_cast<uint8_t>(paddedKeyDim/8);
        for(uint32_t feature=0;feature<paddedKeyDim;feature+=64) {
            Copy(hi_.ReinterpretCast<uint32_t>(),g[feature].ReinterpretCast<uint32_t>(),
                 static_cast<uint64_t>(64),static_cast<uint8_t>(64),{1,1,8,rowBlocks});
            Barrier();
            if(compensated)Compensated(); else Fast();
            Copy(g[feature].ReinterpretCast<uint32_t>(),hi_.ReinterpretCast<uint32_t>(),
                 static_cast<uint64_t>(64),static_cast<uint8_t>(64),{1,1,rowBlocks,8});
            Barrier();
        }
    }
};
} // namespace KdaPrepare::Arch22::Small
