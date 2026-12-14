// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "kernel_operator.h"

namespace KdaPrepare::Arch22::Small {
using namespace AscendC;

// G is a full 64xKp FP32 UB matrix of *steps*. For exp2 the caller must
// multiply each step by log2(e) before calling Run. This class never moves
// that conversion after cumsum. The 38 KiB scratch aliases the Q/Khat/V
// regions, which are not live until the scan completes.
class GateScan {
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

    __aicore__ inline void FastInPlace(LocalTensor<float> g,uint32_t paddedKeyDim) {
        // Eight independent 8-row local scans directly on g (kp=64 or 128).
        const uint8_t rowBlocks=static_cast<uint8_t>(paddedKeyDim/8);
        const uint8_t block8=static_cast<uint8_t>(8U*rowBlocks);
        BinaryRepeatParams local{1,1,1,block8,block8,block8};
        for(uint32_t r=1;r<8;++r) {
            for(uint32_t f=0;f<paddedKeyDim;f+=64)
                Add(g[r*paddedKeyDim+f],g[r*paddedKeyDim+f],g[(r-1)*paddedKeyDim+f],64,8,local);
            Barrier();
        }
        for(uint32_t b=1;b<8;++b) {
            const uint32_t last=(b+1)*8-1,previous=b*8-1;
            Add(g[last*paddedKeyDim],g[last*paddedKeyDim],g[previous*paddedKeyDim],paddedKeyDim);
            Barrier();
        }
        BinaryRepeatParams carry{1,1,1,rowBlocks,rowBlocks,0};
        for(uint32_t b=1;b<8;++b) {
            const uint32_t first=b*8,previous=first-1;
            for(uint32_t f=0;f<paddedKeyDim;f+=64)
                Add(g[first*paddedKeyDim+f],g[first*paddedKeyDim+f],g[previous*paddedKeyDim+f],64,7,carry);
            Barrier();
        }
    }

    __aicore__ inline void Compensated() {
        Duplicate(lo_,0.0F,4096);Barrier();
        for(uint32_t r=1;r<8;++r)
            for(uint32_t b=0;b<8;++b)
                Pair((8*b+r)*64,(8*b+r)*64,(8*b+r-1)*64);
        for(uint32_t b=1;b<8;++b)
            Pair(((b+1)*8-1)*64,((b+1)*8-1)*64,(b*8-1)*64);
        for(uint32_t b=1;b<8;++b)
            for(uint32_t r=0;r<7;++r)
                Pair((8*b+r)*64,(8*b+r)*64,(8*b-1)*64);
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
        if(!compensated) {
            FastInPlace(g,paddedKeyDim);
            return;
        }
        const uint8_t rowBlocks=static_cast<uint8_t>(paddedKeyDim/8);
        for(uint32_t feature=0;feature<paddedKeyDim;feature+=64) {
            Copy(hi_.ReinterpretCast<uint32_t>(),g[feature].ReinterpretCast<uint32_t>(),
                 static_cast<uint64_t>(64),static_cast<uint8_t>(64),{1,1,8,rowBlocks});
            Barrier();
            Compensated();
            Copy(g[feature].ReinterpretCast<uint32_t>(),hi_.ReinterpretCast<uint32_t>(),
                 static_cast<uint64_t>(64),static_cast<uint8_t>(64),{1,1,rowBlocks,8});
            Barrier();
        }
    }
};
} // namespace KdaPrepare::Arch22::Small
