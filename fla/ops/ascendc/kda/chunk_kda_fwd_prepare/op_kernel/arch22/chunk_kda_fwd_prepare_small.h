#pragma once

#include "chunk_kda_fwd_prepare_small_layout.h"

// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#include "chunk_kda_fwd_prepare_common.h"
namespace KdaPrepare::Arch22::Prefix::MaskWords {
// Valid comparison words only. The mask dies after Cast's PIPE_V retirement.
__aicore__ inline bool All(LocalTensor<float> factor,LocalTensor<float> small,
                           uint32_t words,TEventID vs) {
    auto numeric=small;
    Cast(numeric,factor.ReinterpretCast<int32_t>(),RoundMode::CAST_RINT,words);
    PipeBarrier<PIPE_V>();
    Adds(numeric,numeric,1.0F,words);PipeBarrier<PIPE_V>();
    Abs(numeric,numeric,words);PipeBarrier<PIPE_V>();
    ReduceMax(small[128],numeric,factor,words);
    SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
    return small.GetValue(128)==0.0F;
}
}

// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#include "kernel_operator.h"

namespace KdaPrepare::Arch22::Bf128Norm {
using namespace AscendC;
// Exact legacy BF128 normalization arithmetic, with FP32 resident output.
// squares is a retired >=32KiB DMA bank; broadcast has >=512 floats.
// Caller initialized its rstd tail to1 and owns only real rows here.
__aicore__ inline void Normalize(LocalTensor<float> values,LocalTensor<float> rstd,
    LocalTensor<float> squares,LocalTensor<float> broadcast,uint32_t rows,
    uint8_t broadcastRepeats,float epsilon) {
    if(rows==0)return;
    const uint32_t count=rows*128;
    Mul(squares,values,values,count);PipeBarrier<PIPE_V>();
    BinaryRepeatParams halves{1,1,1,16,16,16};
    Add(squares,squares,squares[64],64,rows,halves);PipeBarrier<PIPE_V>();
    WholeReduceSum(rstd,squares,64,rows,1,1,16);PipeBarrier<PIPE_V>();
    Adds(rstd,rstd,epsilon,rows);PipeBarrier<PIPE_V>();
    Sqrt(rstd,rstd,rows);PipeBarrier<PIPE_V>();
    // WholeReduceSum has retired before its square storage is reused.
    auto denominator=squares.ReinterpretCast<bfloat16_t>();
    Cast(denominator,rstd,RoundMode::CAST_RINT,rows);PipeBarrier<PIPE_V>();
    Cast(rstd,denominator,RoundMode::CAST_NONE,rows);PipeBarrier<PIPE_V>();
    auto ones=squares[64];Duplicate(ones,1.0F,64);PipeBarrier<PIPE_V>();
    Div(rstd,ones,rstd,rows);PipeBarrier<PIPE_V>();
    Brcb(broadcast,rstd,broadcastRepeats,{1,8});PipeBarrier<PIPE_V>();
    BinaryRepeatParams scale{1,1,0,16,16,1};
    Mul(values,values,broadcast,64,rows,scale);
    Mul(values[64],values[64],broadcast,64,rows,scale);PipeBarrier<PIPE_V>();
    // Preserve legacy normalized BF bits, then promote exactly for FP32 Cube.
    auto rounded=squares.ReinterpretCast<bfloat16_t>();
    Cast(rounded,values,RoundMode::CAST_RINT,count);PipeBarrier<PIPE_V>();
    Cast(values,rounded,RoundMode::CAST_NONE,count);PipeBarrier<PIPE_V>();
}
}

// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#include "kernel_operator.h"

namespace KdaPrepare::Arch22::Small::AbsoluteQGBatch {
using namespace AscendC;

// Nonregistered helper. Caller qualification is exactly private BF128 norm.
// Only real rows: q/v/factor each reserve 16*128 FP32 values; G is disjoint.
// Existing prefix CopyBand and qHat source retirement precede this call.
// small_[0:128] old final-row Exp is dead scratch, intentionally not written.
__aicore__ inline void Compute(LocalTensor<float> v,LocalTensor<float> factor,
                              LocalTensor<float> q,LocalTensor<float> g,
                              uint32_t valid,uint32_t kp,bool exp2,float scale,
                              bool safeSplit=false) {
    if(!valid)return;
    const uint32_t count=valid*kp;
    Adds(factor,g,0.0F,count);PipeBarrier<PIPE_V>();
    if(exp2) {
        Muls(factor,factor,0.6931471805599453F,count);PipeBarrier<PIPE_V>();
    }
    if(!safeSplit) {
        Exp(factor,factor,count);PipeBarrier<PIPE_V>();
        Mul(v,q,factor,count);PipeBarrier<PIPE_V>();
    } else {
        Mins(factor,factor,320.0F,count);PipeBarrier<PIPE_V>();
        Maxs(factor,factor,-320.0F,count);PipeBarrier<PIPE_V>();
        Muls(factor,factor,0.25F,count);PipeBarrier<PIPE_V>();
        Exp(factor,factor,count);PipeBarrier<PIPE_V>();
        Mul(v,q,factor,count);PipeBarrier<PIPE_V>();
        Mul(v,v,factor,count);PipeBarrier<PIPE_V>();
        Mul(v,v,factor,count);PipeBarrier<PIPE_V>();
        Mul(v,v,factor,count);PipeBarrier<PIPE_V>();
    }
    // Mul's factor read retires before the same bank becomes scaled QG.
    Muls(factor,v,scale,count);PipeBarrier<PIPE_V>();
}
} // namespace KdaPrepare::Arch22::Small::AbsoluteQGBatch

// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#include "kernel_operator.h"

namespace KdaPrepare::Arch22::Small::AdaptiveQKPlusBatch {
using namespace AscendC;
// Component-shared helper. Caller: exact private BF128, an accepted group,
// count in1/2/4/8/16 and local+count<=16; all sources disjoint except q==qdst.
// Anchor's last Vector/Scalar consumer has retired. DMA owns >=8KiB.
__aicore__ inline void Compute(LocalTensor<float> q,LocalTensor<float> v,
    LocalTensor<float> g,LocalTensor<float> kh,LocalTensor<float> anchor,
    LocalTensor<float> dma,uint32_t count,uint32_t kp,bool exp2,
    bool safeSplit=false) {
    if(!count)return;
    // All block strides1 preserve64 distinct features. Only anchor's
    // repeat stride is0; dst/G advance kp floats (kp/8 blocks) per row.
    const uint8_t rowStep=static_cast<uint8_t>(kp/8);
    BinaryRepeatParams rows{1,1,1,rowStep,rowStep,0};
    Sub(dma,g,anchor,uint64_t(64),static_cast<uint8_t>(count),rows);
    if(kp==128)Sub(dma[64],g[64],anchor[64],uint64_t(64),static_cast<uint8_t>(count),rows);
    PipeBarrier<PIPE_V>();
    const uint32_t real=count*kp;
    if(exp2){Muls(dma,dma,0.6931471805599453F,real);PipeBarrier<PIPE_V>();}
    if(!safeSplit) {
        Exp(dma,dma,real);PipeBarrier<PIPE_V>();
        Mul(q,q,dma,real);PipeBarrier<PIPE_V>();
        Mul(v,kh,dma,real);PipeBarrier<PIPE_V>();
    } else {
        Mins(dma,dma,320.0F,real);PipeBarrier<PIPE_V>();
        Maxs(dma,dma,-320.0F,real);PipeBarrier<PIPE_V>();
        Muls(dma,dma,0.25F,real);PipeBarrier<PIPE_V>();
        Exp(dma,dma,real);PipeBarrier<PIPE_V>();
        Mul(q,q,dma,real);PipeBarrier<PIPE_V>();
        Mul(q,q,dma,real);PipeBarrier<PIPE_V>();
        Mul(q,q,dma,real);PipeBarrier<PIPE_V>();
        Mul(q,q,dma,real);PipeBarrier<PIPE_V>();
        Mul(v,kh,dma,real);PipeBarrier<PIPE_V>();
        Mul(v,v,dma,real);PipeBarrier<PIPE_V>();
        Mul(v,v,dma,real);PipeBarrier<PIPE_V>();
        Mul(v,v,dma,real);PipeBarrier<PIPE_V>();
    }
    // Both DMA factor reads retire before the existing Kminus overwrite.
}
} // namespace KdaPrepare::Arch22::Small::AdaptiveQKPlusBatch

// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#include "kernel_operator.h"
namespace KdaPrepare::Arch22::Small::BetaPacked {
using namespace AscendC;
// Component-only. Matches Small Gm<T>: SetGlobalBuffer/default cache, no policy change.
__aicore__ inline void GatherFloat(LocalTensor<float> effective,LocalTensor<float> packed,
 LocalTensor<uint32_t> offsets,GM_ADDR beta,uint64_t base,uint32_t rows,uint32_t stride,
 TEventID m2v,TEventID vm2,TEventID vs,TEventID sv) {
 SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
 for(uint32_t i=0;i<64;++i)offsets.SetValue(i,i<rows?i*32:0);
 SetFlag<HardEvent::S_V>(sv);WaitFlag<HardEvent::S_V>(sv);
 if(rows){
  GlobalTensor<float> gm;gm.SetGlobalBuffer((__gm__ float*)beta);
  DataCopyExtParams cp{static_cast<uint16_t>(rows),4,static_cast<uint32_t>((stride-1)*4),0,0};
  DataCopyPadExtParams<float> pad{false,0,0,0};
  SetFlag<HardEvent::V_MTE2>(vm2);WaitFlag<HardEvent::V_MTE2>(vm2);
  DataCopyPad(packed,gm[base],cp,pad);
  SetFlag<HardEvent::MTE2_V>(m2v);WaitFlag<HardEvent::MTE2_V>(m2v);
  Gather(effective,packed,offsets,uint32_t(0),rows);PipeBarrier<PIPE_V>();
  // Original BF-input Read<float> adds +0 before returning scalar raw beta.
  Adds(effective,effective,0.0F,rows);PipeBarrier<PIPE_V>();
 }
 SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
}
}

// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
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

// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#include "chunk_kda_fwd_prepare_common.h"

namespace KdaPrepare::Arch22::Prefix {
using namespace AscendC;

// Private BF128 only. The caller owns v_[64,128] until its band is copied
// to raw_[16,128] BEFORE absolute QG overwrites the first 16 rows of v_.
// GateScan must have fully retired before constructing this resident table.
class Resident128Bounds {
    static constexpr uint32_t K = 128;
    static constexpr uint32_t Tile = 4096;
    LocalTensor<float> g_,cache_,dma_,small_,factor_;
    bool exp2_;
    TEventID vs_;

    __aicore__ inline void V() { PipeBarrier<PIPE_V>(); }
    __aicore__ inline void Ready() {
        SetFlag<HardEvent::V_S>(vs_);
        WaitFlag<HardEvent::V_S>(vs_);
    }
    __aicore__ inline void CopyBits(LocalTensor<float> dst,
                                    LocalTensor<float> src,uint32_t count) {
        Copy(dst.ReinterpretCast<uint32_t>(),src.ReinterpretCast<uint32_t>(),
             static_cast<uint64_t>(64),static_cast<uint8_t>(count/64),{1,1,8,8});
        V();
    }
    __aicore__ inline bool AllNaturalRange(uint32_t total,float upper) {
        const uint32_t first=total<Tile?total:Tile;
        auto lo=factor_.ReinterpretCast<uint32_t>();
        auto hi=factor_[128].ReinterpretCast<uint32_t>();
        Duplicate(lo,uint32_t(0),256);V();
        Compares(lo.ReinterpretCast<uint8_t>(),dma_,-4096.0F,CMPMODE::GE,first);
        Compares(hi.ReinterpretCast<uint8_t>(),dma_,upper,CMPMODE::LE,first);V();
        And(lo.ReinterpretCast<uint16_t>(),lo.ReinterpretCast<uint16_t>(),
            hi.ReinterpretCast<uint16_t>(),int32_t(first/16));V();
        if(total>Tile) {
            const uint32_t rem=total-Tile;
            auto lo1=factor_[256].ReinterpretCast<uint32_t>();
            auto hi1=factor_[384].ReinterpretCast<uint32_t>();
            Duplicate(lo1,uint32_t(0),256);V();
            Compares(lo1.ReinterpretCast<uint8_t>(),dma_[Tile],-4096.0F,CMPMODE::GE,rem);
            Compares(hi1.ReinterpretCast<uint8_t>(),dma_[Tile],upper,CMPMODE::LE,rem);V();
            And(lo1.ReinterpretCast<uint16_t>(),lo1.ReinterpretCast<uint16_t>(),
                hi1.ReinterpretCast<uint16_t>(),int32_t(rem/16));V();
            And(lo.ReinterpretCast<uint16_t>(),lo.ReinterpretCast<uint16_t>(),
                lo1.ReinterpretCast<uint16_t>(),int32_t(rem/16));V();
        }
        return MaskWords::All(factor_,small_,first/32,vs_);
    }
    __aicore__ inline float MaxValue(LocalTensor<float> src,uint32_t count) {
        ReduceMax(small_[128],src,factor_,count);
        Ready();return small_.GetValue(128);
    }

public:
    __aicore__ inline Resident128Bounds(LocalTensor<float> g,
        LocalTensor<float> cache,LocalTensor<float> dma,LocalTensor<float> small,
        LocalTensor<float> factor,bool exp2,TEventID vs)
        :g_(g),cache_(cache),dma_(dma),small_(small),factor_(factor),
         exp2_(exp2),vs_(vs) {}

    __aicore__ inline void BuildPrefix(uint32_t rows) {
        if(rows==0)return;
        if(rows==64) {
            CopyBits(cache_,g_,64*K);
            BinaryRepeatParams local{1,1,1,128,128,128};
            for(uint32_t r=1;r<8;++r) {
                Min(cache_[r*K],cache_[r*K],cache_[(r-1)*K],64,8,local);
                Min(cache_[r*K+64],cache_[r*K+64],cache_[(r-1)*K+64],64,8,local);
                V();
            }
            for(uint32_t b=1;b<8;++b) {
                const uint32_t last=(b+1)*8-1,prev=b*8-1;
                Min(cache_[last*K],cache_[last*K],cache_[prev*K],K);V();
            }
            BinaryRepeatParams carry{1,1,1,16,16,0};
            for(uint32_t b=1;b<8;++b) {
                const uint32_t first=b*8,prev=first-1;
                Min(cache_[first*K],cache_[first*K],cache_[prev*K],64,7,carry);
                Min(cache_[first*K+64],cache_[first*K+64],cache_[prev*K+64],64,7,carry);
                V();
            }
        } else {
            CopyBits(cache_,g_,K);
            for(uint32_t row=1;row<rows;++row) {
                Min(cache_[row*K],cache_[(row-1)*K],g_[row*K],K);V();
            }
        }
    }

    // Precondition: one real work with 1..64 rows and the exact private
    // BF128 metadata predicate. Only a successful result makes cache live.
    __aicore__ inline bool Eligible(uint32_t rows,float upper=80.0F,float recovery=84.0F) {
        const uint32_t total=rows*K;
        Muls(dma_,g_,exp2_?0.6931471805599453F:1.0F,total);V();
        if(!AllNaturalRange(total,upper))return false;
        BuildPrefix(rows);
        Sub(dma_,g_,cache_,total);V();
        if(exp2_) { Muls(dma_,dma_,0.6931471805599453F,total);V(); }
        const uint32_t blocks=total/64;
        WholeReduceMax(small_,dma_,64,blocks,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);V();
        if(!(MaxValue(small_,blocks)<=recovery))return false;
        V();return true;
    }

    __aicore__ inline void CopyBand(LocalTensor<float> raw,
                                     uint32_t bandBegin,uint32_t valid) {
        if(valid)CopyBits(raw,cache_[bandBegin*K],valid*K);
    }

    // raw contains only this band's prefixMin rows. Do not use an absolute
    // end index here: later bands deliberately reuse the same 8 KiB bank.
    __aicore__ inline float Anchor(LocalTensor<float> raw,uint32_t bandBegin,
                                    uint32_t begin,uint32_t count) {
        const uint32_t end=begin+count;
        auto prefix=raw[(end-1-bandBegin)*K];
        LocalTensor<float> query=g_[begin*K];
        if(count>1) {
            uint32_t half=count>>1;
            Max(dma_,g_[begin*K],g_[(begin+half)*K],half*K);V();
            for(half>>=1;half>=1;half>>=1) {
                Max(dma_,dma_,dma_[half*K],half*K);V();
            }
            query=dma_;
        }
        auto temporary=dma_[K];
        Sub(temporary,query,prefix,K);V();
        if(exp2_) { Muls(temporary,temporary,0.6931471805599453F,K);V(); }
        const float span=MaxValue(temporary,K);
        Muls(small_[512],query,0.5F,K);
        Muls(temporary,prefix,0.5F,K);V();
        Add(small_[512],small_[512],temporary,K);V();
        // The prefix-band read has retired before Kminus's DMA reuse and
        // the later original Tail/RHS path may replace raw_.
        return span;
    }
};
}

// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#include "kernel_operator.h"
namespace KdaPrepare::Arch22::Small::RhsBatch128 {
using namespace AscendC;
// Only after complete Prepare/PIPE_ALL. kh is already normalized (or raw
// norm-off BF promoted exactly). Small800:816 and640:768 anchors are dead;
// beta384, rstd256/Q1024 and real Header1280 remain live and unmodified.
__aicore__ inline void RowScale(LocalTensor<float> dst,LocalTensor<float> src,
 LocalTensor<float> coefficients,uint32_t valid,uint32_t width) {
 const uint8_t step=static_cast<uint8_t>(width/8);
 const uint64_t mask=width<64?width:64;
 Mul(dst,src,coefficients,mask,uint8_t(valid),{1,1,0,step,step,1});
 if(width==128)Mul(dst[64],src[64],coefficients,uint64_t(64),uint8_t(valid),{1,1,0,step,step,1});
 PipeBarrier<PIPE_V>();
}
__aicore__ inline void MulExpSafe(LocalTensor<float> dst,LocalTensor<float> x,
 LocalTensor<float> d,uint32_t count,bool exp2,bool safeSplit) {
 if(exp2){Muls(d,d,0.6931471805599453F,count);PipeBarrier<PIPE_V>();}
 if(!safeSplit) {
  Exp(d,d,count);PipeBarrier<PIPE_V>();
  Mul(dst,x,d,count);PipeBarrier<PIPE_V>();
  return;
 }
 // Exact IEEE-754 FP32 range-safe evaluation of dst = x * exp(d):
 // For any finite float x and finite float d, d > 320 forces |x|*exp(d) > FLT_MAX
 // (or 0 if x==0) and d < -320 forces |x|*exp(d) < FLT_TRUE_MIN (0). Splitting
 // clamp(d, -320, 320) by exact power-of-two 0.25 puts d_step in [-80, 80] so
 // e = exp(d_step) is strictly finite and normal, avoiding premature overflow,
 // premature underflow, and 0 * inf = NaN. Requires dst disjoint from d.
 Mins(d,d,320.0F,count);PipeBarrier<PIPE_V>();
 Maxs(d,d,-320.0F,count);PipeBarrier<PIPE_V>();
 Muls(d,d,0.25F,count);PipeBarrier<PIPE_V>();
 Exp(d,d,count);PipeBarrier<PIPE_V>();
 Mul(dst,x,d,count);PipeBarrier<PIPE_V>();
 Mul(dst,dst,d,count);PipeBarrier<PIPE_V>();
 Mul(dst,dst,d,count);PipeBarrier<PIPE_V>();
 Mul(dst,dst,d,count);PipeBarrier<PIPE_V>();
}
__aicore__ inline void Compute(LocalTensor<float> q,LocalTensor<float> kg,
 LocalTensor<float> rhsV,LocalTensor<float> rawV,LocalTensor<float> kh,
 LocalTensor<float> g,LocalTensor<float> small,LocalTensor<float> tmp,
 uint32_t begin,uint32_t valid,uint32_t rows,uint32_t kp,uint32_t vp,
 bool exp2,bool safeSplit) {
 if(!valid)return;
 auto staging=small[800],coefficients=small[640];
 Duplicate(staging,0.0F,16);PipeBarrier<PIPE_V>();
 Copy(staging.ReinterpretCast<uint32_t>(),small[384+begin].ReinterpretCast<uint32_t>(),
      uint64_t(valid),1,{1,1,8,8});PipeBarrier<PIPE_V>();
 Brcb(coefficients,staging,2,{1,8});PipeBarrier<PIPE_V>();
 const uint32_t kCount=valid*kp;
 Adds(tmp,g[begin*kp],0.0F,kCount);PipeBarrier<PIPE_V>();
 MulExpSafe(q,kh[begin*kp],tmp,kCount,exp2,safeSplit);
 RowScale(q,q,coefficients,valid,kp);
 // Exactly lastG - currentG, feature block strides all1; anchor repeat0.
 const uint8_t kStep=static_cast<uint8_t>(kp/8);
 Sub(tmp,g[(rows-1)*kp],g[begin*kp],uint64_t(64),uint8_t(valid),{1,1,1,kStep,0,kStep});
 if(kp==128)Sub(tmp[64],g[(rows-1)*kp+64],g[begin*kp+64],uint64_t(64),uint8_t(valid),{1,1,1,kStep,0,kStep});
 PipeBarrier<PIPE_V>();
 MulExpSafe(kg,kh[begin*kp],tmp,kCount,exp2,safeSplit);
 RowScale(rhsV,rawV,coefficients,valid,vp);
}
}

// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#include "kernel_operator.h"

namespace KdaPrepare::Arch22::Small::KminusBatch {
using namespace AscendC;
// Component-first helper, not yet called by the registered operator.
// dst owns the retired DMA first32KiB; anchor/G/Khat are disjoint live banks.
// 1<=end<=64, end<=paddedRows<=64, kp=64/128. All counts are FP32 elements.
__aicore__ inline void Compute(LocalTensor<float> dst,LocalTensor<float> anchor,
    LocalTensor<float> g,LocalTensor<float> kh,uint32_t end,
    uint32_t paddedRows,uint32_t kp,bool exp2,
    bool safeSplit=false,LocalTensor<float> scratch={}) {
    if(end==0)return;
    BinaryRepeatParams broadcast{1,1,1,static_cast<uint8_t>(kp/8),0,
                                 static_cast<uint8_t>(kp/8)};
    const uint32_t real=end*kp;
    if(!safeSplit) {
        Sub(dst,anchor,g,static_cast<uint64_t>(64),
            static_cast<uint8_t>(end),broadcast);
        if(kp==128)Sub(dst[64],anchor[64],g[64],static_cast<uint64_t>(64),
            static_cast<uint8_t>(end),broadcast);
        PipeBarrier<PIPE_V>();
        if(exp2){Muls(dst,dst,0.6931471805599453F,real);PipeBarrier<PIPE_V>();}
        Exp(dst,dst,real);PipeBarrier<PIPE_V>();
        Mul(dst,kh,dst,real);PipeBarrier<PIPE_V>();
    } else {
        // Process in <=16-row tiles using disjoint 16*kp scratch bank for exp(d/4).
        for(uint32_t r=0;r<end;r+=16) {
            const uint32_t rows=end-r<16?end-r:16;
            const uint32_t n=rows*kp;
            const uint32_t off=r*kp;
            Sub(scratch,anchor,g[off],static_cast<uint64_t>(64),
                static_cast<uint8_t>(rows),broadcast);
            if(kp==128)Sub(scratch[64],anchor[64],g[off+64],static_cast<uint64_t>(64),
                static_cast<uint8_t>(rows),broadcast);
            PipeBarrier<PIPE_V>();
            if(exp2){Muls(scratch,scratch,0.6931471805599453F,n);PipeBarrier<PIPE_V>();}
            Mins(scratch,scratch,320.0F,n);PipeBarrier<PIPE_V>();
            Maxs(scratch,scratch,-320.0F,n);PipeBarrier<PIPE_V>();
            Muls(scratch,scratch,0.25F,n);PipeBarrier<PIPE_V>();
            Exp(scratch,scratch,n);PipeBarrier<PIPE_V>();
            Mul(dst[off],kh[off],scratch,n);PipeBarrier<PIPE_V>();
            Mul(dst[off],dst[off],scratch,n);PipeBarrier<PIPE_V>();
            Mul(dst[off],dst[off],scratch,n);PipeBarrier<PIPE_V>();
            Mul(dst[off],dst[off],scratch,n);PipeBarrier<PIPE_V>();
        }
    }
    // Never evaluate Exp/Mul for a fake padded G/Khat row (which may be NaN).
    if(paddedRows>end){Duplicate(dst[real],0.0F,(paddedRows-end)*kp);PipeBarrier<PIPE_V>();}
}
}

// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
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

// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#include "chunk_kda_fwd_prepare_common.h"
#include "chunk_kda_fwd_prepare_vector.h"

namespace KdaPrepare::Arch22::Small {
using namespace AscendC;

template<class InputT,class GateT,class BetaT>
class VectorStage {
    const PrepareKernelArgs &a_;
    TPipe &pipe_;
    const uint32_t key_,value_,kp_,vp_;
    const RecordLayout record_;
    TBuf<TPosition::VECCALC> ub_;
    LocalTensor<float> g_,q_,kh_,factor_,v_,raw_,dma_,small_;
    TEventID vmte2_,mte2v_,vmte3_,mte3v_,vs_,sv_,smte3_;
    bool safeExp_[2]{false,false};
    __aicore__ inline bool WantOut(uint32_t bit) const {
        return (a_.tiling.pipelineVariant & 0x80U)
            ? ((a_.tiling.pipelineVariant & bit) != 0U)
            : true;
    }
    __aicore__ inline void Barrier() { PipeBarrier<PIPE_V>(); }
    __aicore__ inline void ReadReady() {
        SetFlag<HardEvent::MTE2_V>(mte2v_);WaitFlag<HardEvent::MTE2_V>(mte2v_);
    }
    __aicore__ inline void WriteReady() {
        SetFlag<HardEvent::V_MTE3>(vmte3_);WaitFlag<HardEvent::V_MTE3>(vmte3_);
    }
    __aicore__ inline void DrainStores() {
        SetFlag<HardEvent::MTE3_V>(mte3v_);WaitFlag<HardEvent::MTE3_V>(mte3v_);
    }
    __aicore__ inline void ScalarReady() {
        SetFlag<HardEvent::V_S>(vs_);WaitFlag<HardEvent::V_S>(vs_);
    }
    __aicore__ inline void VectorAfterScalar() {
        SetFlag<HardEvent::S_V>(sv_);WaitFlag<HardEvent::S_V>(sv_);
    }
    __aicore__ inline void StoreAfterScalar() {
        SetFlag<HardEvent::S_MTE3>(smte3_);WaitFlag<HardEvent::S_MTE3>(smte3_);
    }
    template<class T> __aicore__ inline void Read(LocalTensor<float> dst,
                                                   GM_ADDR ptr,uint64_t off,uint32_t count) {
        auto gm=Gm<T>(ptr);
        // MTE2 must not replace a UB destination until its last Vector
        // consumer retires. This also protects the shared conversion bank
        // used by the 16-bit input variants.
        SetFlag<HardEvent::V_MTE2>(vmte2_);
        WaitFlag<HardEvent::V_MTE2>(vmte2_);
        DataCopyExtParams cp{1,static_cast<uint32_t>(count*sizeof(T)),0,0,0};
        DataCopyPadExtParams<T> pad{true,0,0,0};
        if constexpr(sizeof(T)==sizeof(float)) {
            if ((count & 7U) == 0) {
                DataCopyPad(dst,gm[off],cp,pad);ReadReady();
            } else {
                DataCopyPad(dma_,gm[off],cp,pad);ReadReady();
                Adds(dst,dma_,0.0F,count);Barrier();
            }
        } else {
            auto transfer=dma_.ReinterpretCast<T>();
            DataCopyPad(transfer,gm[off],cp,pad);ReadReady();
            Cast(dst,transfer,RoundMode::CAST_NONE,count);
            Barrier();
        }
    }
    __aicore__ inline void Write(GM_ADDR ptr,uint64_t off,
                                  LocalTensor<float> src,uint32_t count,bool drain=true) {
        if(ptr==nullptr || count==0)return;
        auto gm=Gm<float>(ptr);
        WriteReady();
        DataCopyExtParams cp{1,static_cast<uint32_t>(count*4),0,0,0};
        DataCopyPad(gm[off],src,cp);
        if(drain)DrainStores();
    }
    // Public caches have the exact logical row width; local factors and
    // operands have Kp/Vp. DataCopyPad stores only blockLen bytes per GM row,
    // including on the last row of the tensor.
    __aicore__ inline void WriteRows(GM_ADDR ptr,uint64_t off,
                                     LocalTensor<float> src,uint32_t rows,
                                     uint32_t logical,uint32_t padded) {
        if(ptr==nullptr || rows==0)return;
        // Aligned public rows are contiguous in both UB and GM. One MTE3
        // transaction also retires the source after its final VEC writer;
        // the short K60/K100 rows keep their exact per-row bound.
        if(logical==padded) {
            Write(ptr,off,src,rows*logical);
            return;
        }
        // UB advances by padded*4 bytes. MTE3 rounds each source blockLen
        // up to a 32-byte data block before applying srcStride, whereas GM
        // advances by the exact logical*4 bytes (dstStride is byte-based).
        // K60: 240 -> 256 UB bytes, gap 0 blocks. K100: 400 -> 416 UB
        // bytes, then gap 3 blocks to the next 512-byte padded row.
        const uint32_t blockBytes=logical*4;
        const uint32_t roundedBytes=(blockBytes+31U)&~31U;
        const uint32_t gapBlocks=(padded*4-roundedBytes)/32;
        DataCopyExtParams cp{static_cast<uint16_t>(rows),blockBytes,
            gapBlocks,0,0};
        WriteReady();
        DataCopyPad(Gm<float>(ptr)[off],src,cp);
        SetFlag<HardEvent::MTE3_V>(mte3v_);
        WaitFlag<HardEvent::MTE3_V>(mte3v_);
    }
    template<class T> __aicore__ inline void ReadPadded(
        LocalTensor<float> dst,GM_ADDR ptr,uint64_t off,
        uint32_t logical,uint32_t padded) {
        // VEC destinations must start on a 32-byte boundary. Clearing only
        // dst[logical] faults for K60/K100; clear the aligned whole row first.
        if(padded>logical) {Duplicate(dst,0.0F,padded);Barrier();}
        Read<T>(dst,ptr,off,logical);
    }
    template<class T> __aicore__ inline void ReadAlignedRows(
        LocalTensor<float> dst,GM_ADDR ptr,uint64_t off,
        uint32_t rows,uint32_t width,uint32_t headCount) {
        if(rows==0)return;
        // This path is only called when the logical width already fills its
        // 32-byte UB row. GM tokens can be interleaved by head, while UB rows
        // remain contiguous. The source stride is measured in bytes.
        const uint32_t count=rows*width;
        const uint32_t gap=(headCount-1)*width*sizeof(T);
        DataCopyExtParams cp{static_cast<uint16_t>(rows),
            static_cast<uint32_t>(width*sizeof(T)),gap,0,0};
        DataCopyPadExtParams<T> pad{true,0,0,0};
        SetFlag<HardEvent::V_MTE2>(vmte2_);
        WaitFlag<HardEvent::V_MTE2>(vmte2_);
        if constexpr(sizeof(T)==sizeof(float)) {
            DataCopyPad(dst,Gm<T>(ptr)[off],cp,pad);
            ReadReady();
        } else {
            auto transfer=dma_.ReinterpretCast<T>();
            DataCopyPad(transfer,Gm<T>(ptr)[off],cp,pad);
            ReadReady();
            Cast(dst,transfer,RoundMode::CAST_NONE,count);
            Barrier();
        }
    }
    template<class T> __aicore__ inline void ReadPaddedRows(
        LocalTensor<float> dst,GM_ADDR ptr,uint64_t off,
        uint32_t rows,uint32_t logical,uint32_t padded,
        uint32_t headCount) {
        if(rows==0)return;
        // Copy each exact GM row. A2 DataCopyPad permits at most 32 bytes of
        // left+right padding: K60 fits, but K100 needs a zeroed UB bank and
        // a destination stride over its remaining padded tail.
        const uint32_t count=rows*padded;
        const uint32_t gap=(headCount-1)*logical*sizeof(T);
        const uint32_t tailBytes=(padded-logical)*sizeof(T);
        const bool directPad=tailBytes<=32;
        const uint32_t roundedBytes=(logical*sizeof(T)+31U)&~31U;
        const uint32_t dstGapBlocks=directPad?0:
            (padded*sizeof(T)-roundedBytes)/32;
        DataCopyExtParams cp{static_cast<uint16_t>(rows),
            static_cast<uint32_t>(logical*sizeof(T)),gap,dstGapBlocks,0};
        // The copied row must explicitly zero the final partial 32-byte
        // block. A pre-zeroed UB destination alone does not establish the
        // values of bytes written by DataCopyPad in that block.
        const uint32_t rightElems=directPad?padded-logical:
            (roundedBytes-logical*sizeof(T))/sizeof(T);
        DataCopyPadExtParams<T> pad{true,0,
            static_cast<uint8_t>(rightElems),0};
        if(!directPad) {
            if constexpr(sizeof(T)==sizeof(float))
                Duplicate(dst,0.0F,count);
            else
                Duplicate(dma_,0.0F,count*sizeof(T)/4);
            Barrier();
        }
        SetFlag<HardEvent::V_MTE2>(vmte2_);
        WaitFlag<HardEvent::V_MTE2>(vmte2_);
        if constexpr(sizeof(T)==sizeof(float)) {
            DataCopyPad(dst,Gm<T>(ptr)[off],cp,pad);
            ReadReady();
        } else {
            auto transfer=dma_.ReinterpretCast<T>();
            DataCopyPad(transfer,Gm<T>(ptr)[off],cp,pad);
            ReadReady();
            Cast(dst,transfer,RoundMode::CAST_NONE,count);
            Barrier();
        }
    }
    __aicore__ inline void RefinedRsqrt(LocalTensor<float> rstd,uint32_t rows) {
        // The square bank's last consumer (WholeReduceSum) has retired.
        // Keep S after epsilon; original rstd is the exact fallback source.
        auto saved=dma_,temp=dma_[64],refined=dma_[128];
        Duplicate(saved,1.0F,64);Barrier();
        Adds(saved,rstd,0.0F,rows);Barrier();
        Rsqrt(rstd,rstd,rows);Barrier();
        // Preserve (S*r)*r: r*r alone can underflow at large finite S.
        Mul(temp,saved,rstd,rows);Barrier();
        Mul(temp,temp,rstd,rows);Barrier();
        Muls(temp,temp,-0.5F,rows);Barrier();
        Adds(temp,temp,1.5F,rows);Barrier();
        Mul(refined,rstd,temp,rows);Barrier();
        auto masks=factor_.ReinterpretCast<uint16_t>();
        auto m0=masks,m1=masks[16];
        Duplicate(masks,static_cast<uint16_t>(0),32);Barrier();
        Compares(m0.ReinterpretCast<uint8_t>(),saved,1.1754943508222875e-38F,CMPMODE::GE,64);
        Barrier();
        Compares(m1.ReinterpretCast<uint8_t>(),saved,3.4028234663852886e38F,CMPMODE::LE,64);
        Barrier();
        And(m0,m0,m1,static_cast<int32_t>(16));Barrier();
        // Disjoint Select and raw vcopy avoid a Select alias assumption.
        // Only real rows are written: Q owns one 16-row rstd band.
        Select(temp,m0.ReinterpretCast<uint8_t>(),refined,rstd,SELMODE::VSEL_CMPMASK_SPR,rows);
        Barrier();
        Copy(rstd.ReinterpretCast<uint32_t>(),temp.ReinterpretCast<uint32_t>(),
             static_cast<uint64_t>(rows),1,{1,1,8,8});
        // Select's mask reads retire before the caller reuses factor_ in Brcb.
        Barrier();
    }
    __aicore__ inline bool PrivateBf128Compute() const {
        if constexpr(IsSameType<InputT,bfloat16_t>::value) {
            const auto &t=a_.tiling;
            return key_==128 && value_==128 && t.gateMode==0;
        }
        return false;
    }
    __aicore__ inline bool LegacyBf128Normalize() const {
        return PrivateBf128Compute() && a_.tiling.normMode==1;
    }
    __aicore__ static inline int32_t CeilLog2Pos(float value) {
        if(!(value>0.0F))return -127;
        uint32_t bits=0;
        __builtin_memcpy(&bits,&value,sizeof(bits));
        const uint32_t expBits=(bits>>23)&0xffU;
        if(expBits==0xffU)return 128; // Inf or NaN
        const int32_t e=static_cast<int32_t>(expBits)-127;
        return (bits&0x7fffffU)?(e+1):e;
    }
    __aicore__ inline float CausalSpanLimit(float maxQ,float maxK,bool midpoint) const {
        constexpr float kLn2=0.6931471805599453F;
        const int32_t eq=CeilLog2Pos(maxQ);
        const int32_t ek=CeilLog2Pos(maxK);
        if(eq>=128 || ek>=128)return 0.0F;
        const int32_t em=eq>ek?eq:ek;
        const int32_t ekp=kp_==128?7:6;
        // Keep kp_ * max(|q|,|k|) * |k| * exp(span) <= 2^122 < FLT_MAX.
        float limit=static_cast<float>(122-ekp-em-ek)*kLn2;
        if(midpoint) {
            const float fBound=static_cast<float>(2*(122-em))*kLn2;
            if(fBound<limit)limit=fBound;
            if(limit>84.0F)limit=84.0F;
        } else {
            const float kBound=static_cast<float>(122-ek)*kLn2;
            if(kBound<limit)limit=kBound;
            if(limit>60.0F)limit=60.0F;
        }
        return limit>0.0F?limit:0.0F;
    }
    __aicore__ inline void ComputeRowAbsMax(LocalTensor<float> dst,
                                            LocalTensor<float> src,uint32_t rows) {
        if(rows==0)return;
        Abs(dma_,src,rows*kp_);Barrier();
        if(kp_==128) {
            BinaryRepeatParams half{1,1,1,16,16,16};
            Max(dma_,dma_,dma_[64],64,rows,half);Barrier();
        }
        WholeReduceMax(dst,dma_,64,rows,1,1,kp_/8,ReduceOrder::ORDER_ONLY_VALUE);Barrier();
    }
    __aicore__ inline void NormalizeQ(uint32_t begin,uint32_t rows,bool enabled) {
        auto rstd=small_[1024+begin];
        Duplicate(rstd,1.0F,16);Barrier();
        if(!enabled || rows==0)return;
        if(LegacyBf128Normalize()) {
            Bf128Norm::Normalize(q_,rstd,dma_,factor_,rows,2,a_.tiling.epsilon);
            return;
        }
        // Q is a 16-row band. Its input conversion has retired, so dma_
        // can hold all FP32 squares without displacing the resident K/G.
        Mul(dma_,q_,q_,rows*kp_);Barrier();
        if(kp_==128) {
            BinaryRepeatParams half{1,1,1,16,16,16};
            Add(dma_,dma_,dma_[64],64,rows,half);Barrier();
        }
        WholeReduceSum(rstd,dma_,64,rows,1,1,kp_/8);Barrier();
        Adds(rstd,rstd,a_.tiling.epsilon,rows);Barrier();
        RefinedRsqrt(rstd,rows);
        Brcb(factor_,rstd,2,{1,8});Barrier();
        BinaryRepeatParams rowScale{1,1,0,
            static_cast<uint8_t>(kp_/8),static_cast<uint8_t>(kp_/8),1};
        Mul(q_,q_,factor_,64,rows,rowScale);
        if(kp_==128)Mul(q_[64],q_[64],factor_,64,rows,rowScale);
        Barrier();
    }
    __aicore__ inline void NormalizeK(uint32_t rows,bool enabled) {
        auto rstd=small_[256];
        Duplicate(rstd,1.0F,64);Barrier();
        if(!enabled)return;
        if(LegacyBf128Normalize()) {
            Bf128Norm::Normalize(kh_,rstd,dma_,factor_,rows,8,a_.tiling.epsilon);
            return;
        }
        // The input conversion has retired. Its DMA bank is now a 64xKp
        // FP32 square bank, independent of gate and normalized-K residency.
        Mul(dma_,kh_,kh_,rows*kp_);Barrier();
        if(kp_==128) {
            BinaryRepeatParams half{1,1,1,16,16,16};
            Add(dma_,dma_,dma_[64],64,rows,half);Barrier();
        }
        WholeReduceSum(rstd,dma_,64,rows,1,1,kp_/8);Barrier();
        Adds(rstd,rstd,a_.tiling.epsilon,rows);Barrier();
        RefinedRsqrt(rstd,rows);
        // Each scalar is expanded to eight FP32 lanes. The source matrix
        // remains in kh_; factor_ is free until score-factor generation.
        Brcb(factor_,rstd,8,{1,8});Barrier();
        BinaryRepeatParams rowScale{1,1,0,
            static_cast<uint8_t>(kp_/8),static_cast<uint8_t>(kp_/8),1};
        Mul(kh_,kh_,factor_,64,rows,rowScale);
        if(kp_==128)Mul(kh_[64],kh_[64],factor_,64,rows,rowScale);
        Barrier();
    }
    __aicore__ inline void LoadBatchBeta(const Work &w,uint32_t lane) {
        const auto &t=a_.tiling;
        const uint32_t h=w.head[lane];
        auto betaDst=small_[384];
        if(w.rows<64) {Duplicate(betaDst,0.0F,64);Barrier();}
        if(w.rows==0)return;
        SetFlag<HardEvent::V_MTE2>(vmte2_);WaitFlag<HardEvent::V_MTE2>(vmte2_);
        DataCopyPadExtParams<BetaT> pad{false,0,0,0};
        if(!t.inputSequenceMajor) {
            DataCopyExtParams cp{1,static_cast<uint32_t>(w.rows*sizeof(BetaT)),0,0,0};
            if constexpr(sizeof(BetaT)==sizeof(float)) {
                DataCopyPad(betaDst,Gm<float>(a_.beta)[BetaInputOffset(t,w,h)],cp,pad);
                ReadReady();
            } else {
                auto rawB=dma_.ReinterpretCast<BetaT>();
                DataCopyPad(rawB,Gm<BetaT>(a_.beta)[BetaInputOffset(t,w,h)],cp,pad);
                ReadReady();
                Cast(betaDst,rawB,RoundMode::CAST_NONE,w.rows);Barrier();
            }
        } else {
            constexpr uint32_t BetaTileHeads=8;
            const uint32_t heads=t.valueHeadNum;
            auto rawB=raw_.ReinterpretCast<BetaT>();
            if(heads<=BetaTileHeads) {
                DataCopyExtParams cp{1,static_cast<uint32_t>(w.rows*heads*sizeof(BetaT)),0,0,0};
                DataCopyPad(rawB,Gm<BetaT>(a_.beta)[BetaInputOffset(t,w,0)],cp,pad);
            } else {
                const uint32_t first=(h/BetaTileHeads)*BetaTileHeads;
                const uint32_t cols=heads-first<BetaTileHeads?heads-first:BetaTileHeads;
                DataCopyExtParams cp{static_cast<uint16_t>(w.rows),
                    static_cast<uint32_t>(cols*sizeof(BetaT)),
                    static_cast<uint32_t>((heads-cols)*sizeof(BetaT)),0,0};
                DataCopyPad(rawB,Gm<BetaT>(a_.beta)[BetaInputOffset(t,w,first)],cp,pad);
            }
            ReadReady();
            auto offsets=small_[1408].ReinterpretCast<uint32_t>();
            const uint32_t headOff=(heads<=BetaTileHeads?h:h%BetaTileHeads)*sizeof(BetaT);
            if constexpr(sizeof(BetaT)==sizeof(float)) {
                Gather(betaDst,raw_,offsets,headOff,w.rows);Barrier();
            } else {
                auto packed=dma_.ReinterpretCast<BetaT>();
                Gather(packed.template ReinterpretCast<uint16_t>(),
                       rawB.template ReinterpretCast<uint16_t>(),offsets,headOff,w.rows);
                Barrier();
                Cast(betaDst,packed,RoundMode::CAST_NONE,w.rows);Barrier();
            }
        }
        if(t.betaMode!=0) {
            Abs(dma_,betaDst,w.rows);Barrier();
            Muls(dma_,dma_,-1.0F,w.rows);Barrier();
            Exp(dma_,dma_,w.rows);Barrier();
            Adds(dma_,dma_,1.0F,w.rows);Barrier();
            Mins(betaDst,betaDst,0.0F,w.rows);Barrier();
            Exp(betaDst,betaDst,w.rows);Barrier();
            Div(betaDst,betaDst,dma_,w.rows);Barrier();
            if(t.betaMode==2) {Muls(betaDst,betaDst,2.0F,w.rows);Barrier();}
        }
    }
    __aicore__ inline void ActivateGateAll(const Work &w,uint32_t lane) {
        const auto &t=a_.tiling;
        if(t.gateMode==0) {
            if(t.useExp2 && w.rows) {
                Muls(g_,g_,1.4426950408889634F,w.rows*kp_);Barrier();
            }
            if(w.rows<64) {Duplicate(g_[w.rows*kp_],0.0F,(64-w.rows)*kp_);Barrier();}
            return;
        }
        const uint32_t head=w.head[lane];
        if(t.hasDtBias && w.rows) {
            ReadPadded<float>(factor_,a_.dtBias,
                              static_cast<uint64_t>(head)*key_,key_,kp_);
            const uint8_t step=static_cast<uint8_t>(kp_/8);
            Add(g_,g_,factor_,uint64_t(64),static_cast<uint8_t>(w.rows),{1,1,1,step,step,0});
            if(kp_==128)Add(g_[64],g_[64],factor_[64],uint64_t(64),static_cast<uint8_t>(w.rows),{1,1,1,step,step,0});
            Barrier();
        }
        float a=1.0F;
        if(a_.aLog!=nullptr) {
            Read<float>(small_,a_.aLog,head,1);
            ScalarReady();
            const float raw=small_.GetValue(0);
            VectorAfterScalar();
            Duplicate(small_,raw,8);Barrier();
            Exp(small_,small_,8);ScalarReady();a=small_.GetValue(0);
            VectorAfterScalar();
        }
        for(uint32_t begin=0;begin<w.rows;begin+=16) {
            const uint32_t rows=w.rows-begin<16?w.rows-begin:16;
            const uint32_t n=rows*kp_;
            auto x=g_[begin*kp_];
            if(t.gateMode==2) {
                Muls(x,x,a,n);Barrier();
                Abs(factor_,x,n);Barrier();Muls(factor_,factor_,-1.0F,n);Barrier();
                Exp(factor_,factor_,n);Barrier();Adds(factor_,factor_,1.0F,n);Barrier();
                Mins(x,x,0.0F,n);Barrier();Exp(x,x,n);Barrier();
                Div(x,x,factor_,n);Barrier();
                Muls(x,x,t.lowerBound,n);Barrier();
            } else {
                Abs(factor_,x,n);Barrier();Muls(factor_,factor_,-1.0F,n);Barrier();
                Exp(factor_,factor_,n);Barrier();
                Adds(raw_,factor_,1.0F,n);Barrier();
                Adds(dma_,raw_,-1.0F,n);Barrier();
                Sub(dma_,factor_,dma_,n);Barrier();
                Div(dma_,dma_,raw_,n);Barrier();
                Ln(v_,raw_,n);Barrier();
                Add(v_,v_,dma_,n);Barrier();
                Maxs(x,x,0.0F,n);Barrier();Add(x,x,v_,n);Barrier();
                Muls(x,x,-a,n);Barrier();
            }
        }
        if(key_!=kp_ && w.rows) {
            Duplicate(factor_,1.0F,kp_);Barrier();ScalarReady();
            for(uint32_t c=key_;c<kp_;++c)factor_.SetValue(c,0.0F);
            VectorAfterScalar();
            const uint8_t step=static_cast<uint8_t>(kp_/8);
            const uint32_t colOff=kp_==128?64U:0U;
            Mul(g_[colOff],g_[colOff],factor_[colOff],uint64_t(64),
                static_cast<uint8_t>(w.rows),{1,1,1,step,step,0});
            Barrier();
        }
        if(t.useExp2 && w.rows) {
            Muls(g_,g_,1.4426950408889634F,w.rows*kp_);Barrier();
        }
        if(w.rows<64) {Duplicate(g_[w.rows*kp_],0.0F,(64-w.rows)*kp_);Barrier();}
    }
    __aicore__ inline uint64_t RecordBase(uint32_t slot,uint32_t lane) {
        return Small::RecordBase(GetBlockIdx()/GetSubBlockNum(),
                                 slot,lane,record_);
    }
    __aicore__ static inline float GroupMaxQ(const float *qRowMax,uint32_t localStart,uint32_t count) {
        float m=0.0F;
        for(uint32_t i=0;i<count;++i) {
            const float val=qRowMax[localStart+i];
            if(!(val<=m))m=val;
        }
        return m;
    }
    // Adaptive per-group splitting: valid rows are compact in Q/K storage;
    // only KMinus prefixes need the separately bounded arena. Every decision
    // for [begin, end) depends strictly on causal rows [0, end).
    __aicore__ inline void AdaptiveBand(const Work &w,uint32_t lane,uint32_t slot,
        uint32_t band,uint32_t valid,uint64_t record,uint64_t &mask,uint64_t &minusRows,
        bool usePrefixAnchor,bool residentPrefix,const float *kPrefMax,const float *qRowMax) {
        const auto &t=a_.tiling;
        const uint32_t bandBegin=band*16,bandEnd=bandBegin+valid;
        const uint64_t arena=AdaptiveBase(GetBlockIdx()/GetSubBlockNum(),slot,lane,
            t.usedCoreNum,t.smallAdaptiveRows,key_,value_);
        uint32_t begin=bandBegin;
        while(begin<bandEnd) {
            uint32_t count=16;
            while(count>bandEnd-begin)count/=2;
            if(usePrefixAnchor) {
                if(residentPrefix) {
                    Prefix::Resident128Bounds bounds(g_,v_,dma_,small_,factor_,t.useExp2,vs_);
                    while(true) {
                        const float span=bounds.Anchor(raw_,bandBegin,begin,count);
                        const float limit=t.normMode?84.0F:
                            CausalSpanLimit(GroupMaxQ(qRowMax,begin-bandBegin,count),kPrefMax[begin+count-1],true);
                        if(span<=limit || count==1)break;
                        count/=2;
                    }
                } else {
                    Prefix::Bounds bounds(g_,dma_,small_,factor_,kp_,t.useExp2,vs_);
                    while(true) {
                        const float span=bounds.Anchor(begin,count);
                        const float limit=t.normMode?84.0F:
                            CausalSpanLimit(GroupMaxQ(qRowMax,begin-bandBegin,count),kPrefMax[begin+count-1],true);
                        if(span<=limit || count==1)break;
                        count/=2;
                    }
                }
            } else {
                while(count>1) {
                    Sub(small_,g_[begin*kp_],g_[(begin+count-1)*kp_],kp_);Barrier();
                    if(t.useExp2) { Muls(small_,small_,0.6931471805599453F,kp_);Barrier(); }
                    ReduceMax(small_[128],small_,factor_,kp_);ScalarReady();
                    const float limit=t.normMode?86.0F:
                        CausalSpanLimit(GroupMaxQ(qRowMax,begin-bandBegin,count),kPrefMax[begin+count-1],false);
                    if(small_.GetValue(128)<=limit)break;
                    count/=2;
                }
            }
            const uint32_t end=begin+count;
            mask|=uint64_t{1}<<(end-1);
            if(!usePrefixAnchor) {
                if(t.normMode) {
                    Muls(small_[512],g_[begin*kp_],0.5F,kp_);Barrier();
                    Muls(small_[768],g_[(end-1)*kp_],0.5F,kp_);Barrier();
                    Add(small_[512],small_[512],small_[768],kp_);Barrier();
                } else {
                    Adds(small_[512],g_[begin*kp_],0.0F,kp_);Barrier();
                }
            }
            AdaptiveQKPlusBatch::Compute(q_[(begin-bandBegin)*kp_],
                v_[(begin-bandBegin)*kp_],g_[begin*kp_],kh_[begin*kp_],
                small_[512],dma_,count,kp_,t.useExp2,safeExp_[lane]);
            const uint32_t local=begin-bandBegin;
            Write(a_.workspace+record+record_.qPlus,static_cast<uint64_t>(begin)*kp_,q_[local*kp_],count*kp_,false);
            Write(a_.workspace+record+record_.kPlus,static_cast<uint64_t>(begin)*kp_,v_[local*kp_],count*kp_,false);
            const uint32_t n=((end+15)/16)*16;
            KminusBatch::Compute(dma_,small_[512],g_,kh_,end,n,kp_,t.useExp2,safeExp_[lane],factor_);
            Write(a_.workspace+arena,minusRows*kp_,dma_,n*kp_);
            minusRows+=n;begin=end;
        }
        (void)w;
    }
    __aicore__ inline void Header(uint64_t record,uint64_t mask) {
        ScalarReady();
        auto bits=small_.ReinterpretCast<uint32_t>()[1280];
        for(uint32_t i=0;i<16;++i)bits.SetValue(i,0);
        bits.SetValue(0,static_cast<uint32_t>(mask));
        bits.SetValue(1,static_cast<uint32_t>(mask>>32));
        StoreAfterScalar();
        DataCopy(Gm<uint32_t>(a_.workspace+record+record_.control),bits,16);
        DrainStores();
    }
public:
    __aicore__ inline VectorStage(const PrepareKernelArgs &a,TPipe &pipe)
        :a_(a),pipe_(pipe),key_(a.tiling.keyDim),value_(a.tiling.valueDim),
         kp_(Pad(key_)),vp_(PadValue(value_)),record_(RecordFor(key_,value_)) {}
    __aicore__ inline void Init() {
        pipe_.InitBuffer(ub_,180*1024);
        auto bytes=ub_.Get<uint8_t>();
        g_=bytes[0].ReinterpretCast<float>();
        kh_=bytes[32*1024].ReinterpretCast<float>();
        q_=bytes[64*1024].ReinterpretCast<float>();
        factor_=bytes[72*1024].ReinterpretCast<float>();
        v_=bytes[80*1024].ReinterpretCast<float>();
        raw_=bytes[112*1024].ReinterpretCast<float>();
        dma_=bytes[120*1024].ReinterpretCast<float>();
        small_=bytes[168*1024].ReinterpretCast<float>();
        vmte2_=pipe_.AllocEventID<HardEvent::V_MTE2>();
        mte2v_=pipe_.AllocEventID<HardEvent::MTE2_V>();
        vmte3_=pipe_.AllocEventID<HardEvent::V_MTE3>();
        mte3v_=pipe_.AllocEventID<HardEvent::MTE3_V>();
        vs_=pipe_.AllocEventID<HardEvent::V_S>();
        sv_=pipe_.AllocEventID<HardEvent::S_V>();
        smte3_=pipe_.AllocEventID<HardEvent::S_MTE3>();
        auto invIdx=small_[1600].ReinterpretCast<int32_t>();
        Duplicate(invIdx,int32_t(0),64);
        if(a_.tiling.inputSequenceMajor) {
            Duplicate(small_[1408].ReinterpretCast<uint32_t>(),uint32_t(0),64);
        }
        Barrier();ScalarReady();
        for(uint32_t row=0;row<64;++row)invIdx.SetValue(row,static_cast<int32_t>(row*64*4));
        if(a_.tiling.inputSequenceMajor) {
            auto offsets=small_[1408].ReinterpretCast<uint32_t>();
            const uint32_t stride=a_.tiling.valueHeadNum<=8?
                a_.tiling.valueHeadNum*sizeof(BetaT):32;
            for(uint32_t row=0;row<64;++row)offsets.SetValue(row,row*stride);
        }
        VectorAfterScalar();
    }
    __aicore__ inline void Prepare(const Work &w,uint32_t lane,uint32_t slot) {
        const auto &t=a_.tiling;
        const uint32_t h=w.head[lane],qh=w.qh[lane];
        const uint32_t qkHeads=t.inputSequenceMajor?t.qkHeadNum:1;
        const uint64_t keyIn=QkvInputOffset(t,w,qh,t.qkHeadNum,key_);
        const uint64_t gateIn=GateInputOffset(t,w,h,key_);
        const uint64_t cache=Out(t,w,h,t.valueHeadNum,key_);
        const uint64_t qkCache=Out(t,w,qh,t.qkHeadNum,key_);
        const uint64_t qkStride=static_cast<uint64_t>(qkHeads)*key_;
        const uint64_t record=RecordBase(slot,lane);

        // G and Khat stay in separate UB banks through RHS. The public
        // k_hat output is optional and is never used as internal scratch.
        if(key_==kp_)
            ReadAlignedRows<GateT>(g_,a_.rawGate,gateIn,w.rows,key_,
                                   t.inputSequenceMajor?t.valueHeadNum:1);
        else
            ReadPaddedRows<GateT>(g_,a_.rawGate,gateIn,w.rows,key_,kp_,
                                  t.inputSequenceMajor?t.valueHeadNum:1);
        ActivateGateAll(w,lane);
        const bool mayCompensate=t.gateMode==0 && sizeof(GateT)==sizeof(float);
        bool compensated=false,nonIncreasing=true,mild=t.normMode!=0;
        if(mayCompensate || t.smallAdaptiveMode) {
            const uint32_t blocks=kp_; // 64*kp_/64
            WholeReduceMax(small_,g_,64,blocks,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
            if(t.smallAdaptiveMode && mild) {
                WholeReduceMin(small_[640],g_,64,blocks,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
            }
            Barrier();
            ReduceMax(small_[128],small_,factor_,blocks);
            if(t.smallAdaptiveMode && mild) {
                ReduceMin(small_[768],small_[640],factor_[256],blocks);
            }
            ScalarReady();
            if(small_.GetValue(128)>0.0F) {
                if(mayCompensate)compensated=true;
                nonIncreasing=false;
            }
            if(t.smallAdaptiveMode && mild) {
                const float bound=t.useExp2?-7.213475204444817F:-5.0F;
                if(small_.GetValue(768)<bound)mild=false;
            }
        }
        if(compensated) {
            GateScanPairRepeat scan;scan.Init(q_);scan.Run(g_,true,kp_);
        } else {
            GateScan scan;scan.Init(q_);scan.Run(g_,false,kp_);
        }
        // Only norm-on mild non-increasing chunks can safely use the fixed
        // 16-row midpoint path. All non-monotonic, strong-negative, or norm-off
        // chunks stay on adaptive causal splitting without whole-chunk bailout.
        const bool usePrefixAnchor=t.smallAdaptiveMode && !nonIncreasing;
        const bool adaptive=t.smallAdaptiveMode && !(nonIncreasing && mild && t.normMode);
        safeExp_[lane]=!nonIncreasing || !t.normMode;
        const bool residentPrefix=usePrefixAnchor && (kp_==128);
        if(residentPrefix && w.rows) {
            Prefix::Resident128Bounds(g_,v_,dma_,small_,factor_,t.useExp2,vs_)
                .BuildPrefix(w.rows);
        }
        uint64_t endMask=0,minusRows=0;
        if(key_==kp_)
            Write(a_.gk,cache,g_,w.rows*key_,false);
        else
            WriteRows(a_.gk,cache,g_,w.rows,key_,kp_);

        if(key_==kp_)
            ReadAlignedRows<InputT>(kh_,a_.k,keyIn,w.rows,key_,qkHeads);
        else
            ReadPaddedRows<InputT>(kh_,a_.k,keyIn,w.rows,key_,kp_,qkHeads);
        NormalizeK(w.rows,t.normMode!=0);
        float kPrefMax[64];
        if(!t.normMode && adaptive && w.rows) {
            ComputeRowAbsMax(small_[2176],kh_,w.rows);
            ScalarReady();
            float cur=0.0F;
            for(uint32_t r=0;r<w.rows;++r) {
                const float val=small_[2176].GetValue(r);
                if(!(val<=cur))cur=val;
                kPrefMax[r]=cur;
            }
        }
        LoadBatchBeta(w,lane);
        for(uint32_t row=w.rows;row<64;++row)
            Duplicate(kh_[row*kp_],0.0F,kp_);
        Barrier();
        if(WantOut(8U) && w.owner[lane])WriteRows(a_.kHat,qkCache,kh_,w.rows,key_,kp_);

        const uint32_t maxBands=(t.chunkSize?t.chunkSize:64U)/16U;
        for(uint32_t band=0;band<maxBands;++band) {
            const uint32_t begin=band*16,end=begin+16;
            const uint32_t valid=begin<w.rows?
                (w.rows-begin<16?w.rows-begin:16):0;
            if(key_==kp_)
                ReadAlignedRows<InputT>(q_,a_.q,
                    keyIn+static_cast<uint64_t>(begin)*qkStride,valid,key_,qkHeads);
            else
                ReadPaddedRows<InputT>(q_,a_.q,
                    keyIn+static_cast<uint64_t>(begin)*qkStride,valid,key_,kp_,qkHeads);
            NormalizeQ(begin,valid,t.normMode!=0);
            float qRowMax[16];
            if(!t.normMode && adaptive && valid) {
                ComputeRowAbsMax(small_[2240],q_,valid);
                ScalarReady();
                for(uint32_t i=0;i<valid;++i)qRowMax[i]=small_[2240].GetValue(i);
            }
            for(uint32_t i=valid;i<16;++i)
                Duplicate(q_[i*kp_],0.0F,kp_);
            Barrier();
            if(WantOut(4U) && w.owner[lane])
                WriteRows(a_.qHat,qkCache+static_cast<uint64_t>(begin)*key_,
                          q_,valid,key_,kp_);
            if(residentPrefix && valid) {
                // Absolute QG below overwrites v_[0..8KiB). Preserve this
                // band's real prefix rows before that first overwrite;
                // future bands remain in v_[8..32KiB) until copied.
                Prefix::Resident128Bounds(g_,v_,dma_,small_,factor_,t.useExp2,vs_)
                    .CopyBand(raw_,begin,valid);
            }
            if(!adaptive) {
                const uint32_t last=w.rows<end?w.rows-1:end-1;
                Muls(small_[512],g_[begin*kp_],0.5F,kp_);Barrier();
                Muls(small_[768],g_[last*kp_],0.5F,kp_);Barrier();
                Add(small_[512],small_[512],small_[768],kp_);Barrier();
            }

            AbsoluteQGBatch::Compute(v_,factor_,q_,g_[begin*kp_],
                                     valid,kp_,t.useExp2,t.scale,safeExp_[lane]);
            if(WantOut(2U)) {
                if(key_==kp_)
                    Write(a_.qg,cache+static_cast<uint64_t>(begin)*key_,v_,valid*key_,false);
                else
                    WriteRows(a_.qg,cache+static_cast<uint64_t>(begin)*key_,v_,valid,key_,kp_);
            }
            WriteRows(a_.qgScaled,cache+static_cast<uint64_t>(begin)*key_,
                      factor_,valid,key_,kp_);

            if(adaptive) {
                if(valid)AdaptiveBand(w,lane,slot,band,valid,record,endMask,minusRows,
                    usePrefixAnchor,residentPrefix,kPrefMax,qRowMax);
                continue;
            }

            if(valid) {
                AdaptiveQKPlusBatch::Compute(q_,v_,g_[begin*kp_],kh_[begin*kp_],
                                             small_[512],dma_,valid,kp_,t.useExp2);
            }
            if(valid<16) {Duplicate(v_[valid*kp_],0.0F,(16-valid)*kp_);Barrier();}
            Write(a_.workspace+record+record_.qPlus,
                  static_cast<uint64_t>(begin)*kp_,q_,16*kp_,false);
            Write(a_.workspace+record+record_.kPlus,
                  static_cast<uint64_t>(begin)*kp_,v_,16*kp_,false);

            const uint64_t minus=record_.kMinus+KMinusBand(band,kp_);
            const uint32_t paddedMinusRows=(band+1)*16;
            const uint32_t realMinusRows=w.rows<paddedMinusRows?w.rows:paddedMinusRows;
            KminusBatch::Compute(dma_,small_[512],g_,kh_,realMinusRows,
                                 paddedMinusRows,kp_,t.useExp2);
            Write(a_.workspace+record+minus,0,dma_,paddedMinusRows*kp_);
        }
        if(adaptive) {
            // Old KMinus is retired in this branch: reuse its first 32 rows
            // as the zero source for AIC L1 padding, without another arena.
            Duplicate(factor_,0.0F,16*kp_);Barrier();
            Write(a_.workspace+record+record_.kMinus,0,factor_,16*kp_,false);
            Write(a_.workspace+record+record_.kMinus,16*kp_,factor_,16*kp_,true);
        }
        if(t.smallAdaptiveMode)Header(record,endMask);
        const uint64_t scalarCache=Out(t,w,h,t.valueHeadNum,1);
        const uint64_t qkScalarCache=Out(t,w,qh,t.qkHeadNum,1);
        if(WantOut(16U) && w.owner[lane])Write(a_.qRstd,qkScalarCache,small_[1024],w.rows,false);
        if(WantOut(32U) && w.owner[lane])Write(a_.kRstd,qkScalarCache,small_[256],w.rows,false);
        if(WantOut(64U))Write(a_.betaEff,scalarCache,small_[384],w.rows,false);
        DrainStores();
    }

    __aicore__ inline void Rhs(const Work &w,uint32_t lane,uint32_t slot) {
        const auto &t=a_.tiling;
        const uint32_t h=w.head[lane];
        const uint64_t record=RecordBase(slot,lane);
        const uint64_t keyCache=Out(t,w,h,t.valueHeadNum,key_);
        const uint64_t valueIn=QkvInputOffset(t,w,h,t.valueHeadNum,value_);
        const uint64_t valueStride=static_cast<uint64_t>(
            t.inputSequenceMajor?t.valueHeadNum:1)*value_;
        for(uint32_t band=0;band<4;++band) {
            const uint32_t begin=band*16;
            const uint32_t valid=begin<w.rows?
                (w.rows-begin<16?w.rows-begin:16):0;
            if(valid<16) {
                Duplicate(q_,0.0F,16*kp_);
                Duplicate(factor_,0.0F,16*vp_);
                Barrier();
            }
            if(value_==vp_)
                ReadAlignedRows<InputT>(raw_,a_.v,
                    valueIn+static_cast<uint64_t>(begin)*valueStride,
                    valid,value_,t.inputSequenceMajor?t.valueHeadNum:1);
            else
                ReadPaddedRows<InputT>(raw_,a_.v,
                    valueIn+static_cast<uint64_t>(begin)*valueStride,
                    valid,value_,vp_,
                    t.inputSequenceMajor?t.valueHeadNum:1);
            if(valid) {
                RhsBatch128::Compute(q_,v_,factor_,raw_,kh_,g_,small_,dma_,
                                     begin,valid,w.rows,kp_,vp_,t.useExp2,safeExp_[lane]);
            }
            Write(a_.workspace+record+record_.rhsK,
                  static_cast<uint64_t>(begin)*kp_,q_,16*kp_,false);
            Write(a_.workspace+record+record_.rhsV,
                  static_cast<uint64_t>(begin)*vp_,factor_,16*vp_,false);
            if(valid)
                WriteRows(a_.kg,keyCache+static_cast<uint64_t>(begin)*key_,
                          v_,valid,key_,kp_);
            else
                DrainStores();
        }
    }

    __aicore__ inline void TailStore(const Work &w,uint32_t lane,uint32_t slot) {
        const auto &t=a_.tiling;
        const uint32_t h=w.head[lane];
        const uint64_t record=RecordBase(slot,lane);
        if(key_!=kp_) {
            const uint64_t out=Out(t,w,h,t.valueHeadNum,key_);
            for(uint32_t begin=0;begin<w.rows;begin+=16) {
                const uint32_t valid=w.rows-begin<16?w.rows-begin:16;
                Read<float>(raw_,a_.workspace+record+record_.qPlus,
                            static_cast<uint64_t>(begin)*kp_,valid*kp_);
                WriteRows(a_.w,out+static_cast<uint64_t>(begin)*key_,
                          raw_,valid,key_,kp_);
            }
        }
        if(value_!=vp_) {
            const uint64_t out=Out(t,w,h,t.valueHeadNum,value_);
            for(uint32_t begin=0;begin<w.rows;begin+=16) {
                const uint32_t valid=w.rows-begin<16?w.rows-begin:16;
                Read<float>(raw_,a_.workspace+record+record_.kPlus,
                            static_cast<uint64_t>(begin)*vp_,valid*vp_);
                WriteRows(a_.u,out+static_cast<uint64_t>(begin)*value_,
                          raw_,valid,value_,vp_);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Lower(const Work &w,uint32_t lane,uint32_t slot) {
        const auto &t=a_.tiling;const uint32_t h=w.head[lane];
        const uint32_t bt=t.chunkSize?t.chunkSize:64U;
        const uint64_t record=RecordBase(slot,lane);
        const uint64_t score=Out(t,w,h,t.valueHeadNum,bt);
        // g_[0..4096)=p, g_[4096..8192)=x, kh_[0..4096)=aqk, v_[0..8192)=coefficients.
        auto p=g_,x=g_[4096],aqk=kh_,coefficients=v_;
        auto batchIndices=kh_[4096].ReinterpretCast<int32_t>();
        auto gathered=kh_[5120];
        auto invIndices=small_[1600].ReinterpretCast<int32_t>();
        auto negBetaBrc=kh_[6272];

        Duplicate(p,0.0F,4096);
        Duplicate(x,0.0F,4096);
        Duplicate(aqk,0.0F,4096);
        Muls(small_[1536],small_[384],-1.0F,64);Barrier();
        Brcb(negBetaBrc,small_[1536],8,{1,8});Barrier();
        ScalarReady();
        for(uint32_t i=0;i<64;++i)x.SetValue(i*64+i,1.0F);
        VectorAfterScalar();

        const uint32_t bands=(w.rows+15)/16;
        for(uint32_t band=0;band<bands;++band) {
            const uint32_t begin=band*16;
            const uint64_t bandRaw=record_.raw+RawBand(band);
            Read<float>(q_,a_.workspace+record+bandRaw,0,2048);
            const uint32_t end=w.rows<begin+16?w.rows:begin+16;
            const uint32_t rows=end-begin;
            Muls(q_,q_,t.scale,rows*64);
            Mul(q_[1024],q_[1024],negBetaBrc[begin*8],64,rows,{1,1,0,8,8,1});Barrier();
            for(uint32_t i=begin;i<end;++i) {
                const uint32_t local=i-begin;
                Adds(aqk[i*64],q_[local*64],0.0F,i+1);
                if(i)Adds(p[i*64],q_[1024+local*64],0.0F,i);
            }
            Barrier();
        }
        // Write Aqk asynchronously while running exact FP32 LeafInverse64 in UB.
        if(bt==64U) Write(a_.aqk,score,aqk,w.rows*64,false);
        else WriteRows(a_.aqk,score,aqk,w.rows,bt,64);

        const uint32_t steps=w.rows>1?w.rows-1:0;
        for(uint32_t begin=0;begin<steps;begin+=16) {
            const uint32_t count=steps-begin<16?steps-begin:16;
            for(uint32_t s=0;s<count;++s)
                Adds(batchIndices[s*64],invIndices,static_cast<int32_t>((begin+s)*4),64);
            Barrier();
            Gather(gathered,p,batchIndices.ReinterpretCast<uint32_t>(),0,64*count);Barrier();
            Brcb(coefficients,gathered,static_cast<uint8_t>(8*count),{1,8});Barrier();
            for(uint32_t s=0;s<count;++s) {
                const uint32_t k=begin+s,first=k+1;
                MulAddDst(x[first*64],x[k*64],coefficients[s*512+first*8],
                          64,static_cast<uint8_t>(w.rows-first),{1,1,0,8,0,1});
                Barrier();
            }
        }
        Write(a_.workspace+record+record_.x,0,x,4096,false);
        if(t.outputMode!=0 && WantOut(1U) && a_.akk!=nullptr) {
            if(bt==64U) Write(a_.akk,score,x,w.rows*64,false);
            else WriteRows(a_.akk,score,x,w.rows,bt,64);
        }
        DrainStores();
    }
    __aicore__ inline void Drain() {
        PipeBarrier<PIPE_ALL>();
        pipe_.ReleaseEventID<HardEvent::V_MTE2>(vmte2_);
        pipe_.ReleaseEventID<HardEvent::MTE2_V>(mte2v_);
        pipe_.ReleaseEventID<HardEvent::V_MTE3>(vmte3_);
        pipe_.ReleaseEventID<HardEvent::MTE3_V>(mte3v_);
        pipe_.ReleaseEventID<HardEvent::V_S>(vs_);
        pipe_.ReleaseEventID<HardEvent::S_V>(sv_);
        pipe_.ReleaseEventID<HardEvent::S_MTE3>(smte3_);
    }
};
} // namespace KdaPrepare::Arch22::Small

// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#include "chunk_kda_fwd_prepare_common.h"

namespace KdaPrepare::Arch22::Small {
using namespace AscendC;

class CubeStage {
    const PrepareKernelArgs &a_;
    TPipe &pipe_;
    const uint32_t key_,value_,kp_,vp_;
    const RecordLayout record_;
    const L1Layout l1Layout_;
    TBuf<TPosition::A1> l1_;
    TBuf<TPosition::A2> la_;
    TBuf<TPosition::B2> lb_;
    TBuf<TPosition::CO1> lc_;
    TEventID copyReady_[2],loadReady_,matrixReady_,cFree_,abFree_[2],adaptiveL1Free_;
    __aicore__ inline uint64_t Base(uint32_t slot,uint32_t lane) {
        return Small::RecordBase(GetBlockIdx(),slot,lane,record_);
    }
    __aicore__ inline LocalTensor<float> L1(uint32_t lane,uint32_t bytes) {
        return l1_.Get<uint8_t>()[lane*l1Layout_.bytes+bytes].ReinterpretCast<float>();
    }
    __aicore__ inline void CopiesReady(uint32_t bank) {
        SetFlag<HardEvent::MTE2_MTE1>(copyReady_[bank]);
        WaitFlag<HardEvent::MTE2_MTE1>(copyReady_[bank]);
    }
    __aicore__ inline void LoadsReady() {
        SetFlag<HardEvent::MTE1_M>(loadReady_);WaitFlag<HardEvent::MTE1_M>(loadReady_);
    }
    __aicore__ inline void MatrixReady() {
        SetFlag<HardEvent::M_FIX>(matrixReady_);WaitFlag<HardEvent::M_FIX>(matrixReady_);
    }
    __aicore__ inline void CopyNz(LocalTensor<float> dst,GlobalTensor<float> src,
                                  uint32_t rows,uint32_t cols,uint32_t sourcePitch) {
        Nd2NzParams p{};p.ndNum=1;p.nValue=rows;p.dValue=cols;
        p.srcDValue=sourcePitch;p.dstNzNStride=1;p.dstNzC0Stride=rows;
        DataCopy(dst,src,p);
    }
    __aicore__ inline void LoadA64(LocalTensor<float> dst,LocalTensor<float> src) {
        LoadData2DParams p{};p.repeatTimes=8;p.srcStride=4;
        for(uint32_t block=0;block<4;++block)
            LoadData(dst[block*1024],src[block*128],p);
    }
    __aicore__ inline void LoadWuB(LocalTensor<float> dst,LocalTensor<float> src,
                                   uint32_t columns) {
        LoadData3DParamsV2<float> p{};
        p.l1H=1;p.l1W=64;p.channelSize=columns;
        p.kExtension=columns;p.mExtension=64;
        p.kStartPt=0;p.mStartPt=0;
        p.strideW=1;p.strideH=1;p.filterW=1;p.filterH=1;
        p.dilationFilterW=1;p.dilationFilterH=1;p.enTranspose=true;
        LoadData(dst,src,p);
    }
    __aicore__ inline void AdaptiveScores(uint32_t lane,uint32_t slot,uint64_t mask) {
        const auto &t=a_.tiling;
        const uint64_t base=Base(slot,lane);
        const uint64_t arena=AdaptiveBase(GetBlockIdx(),slot,lane,t.usedCoreNum,
            t.smallAdaptiveRows,key_,value_);
        auto q=Gm<float>(a_.workspace+base+record_.qPlus);
        auto k=Gm<float>(a_.workspace+base+record_.kPlus);
        auto zero=Gm<float>(a_.workspace+base+record_.kMinus);
        auto l1a=L1(lane,l1Layout_.scoreA),l1b=L1(lane,l1Layout_.scoreB);
        uint32_t begin=0;uint64_t minusRows=0;
        for(uint32_t last=0;last<64;++last) {
            if(!(mask&(uint64_t{1}<<last)))continue;
            const uint32_t end=last+1,len=end-begin,n=((end+15)/16)*16;
            WaitFlag<HardEvent::MTE1_MTE2>(adaptiveL1Free_);
            // Only zero L1A when the adaptive group has fewer than 16 rows.
            if(len<16) { CopyNz(l1a,zero,32,kp_,kp_);PipeBarrier<PIPE_MTE2>(); }
            Nd2NzParams pack{};pack.ndNum=1;pack.nValue=len;pack.dValue=kp_;
            pack.srcDValue=kp_;pack.dstNzNStride=1;pack.dstNzC0Stride=32;
            const uint64_t src=static_cast<uint64_t>(begin)*kp_;
            DataCopy(l1a,q[src],pack);
            DataCopy(l1a[128],k[src],pack);
            CopyNz(l1b,Gm<float>(a_.workspace+arena+minusRows*kp_*4),n,kp_,kp_);
            CopiesReady(0);
            WaitFlag<HardEvent::FIX_M>(cFree_);
            WaitFlag<HardEvent::M_MTE1>(abFree_[0]);
            WaitFlag<HardEvent::M_MTE1>(abFree_[1]);
            LoadData2DParams ap{};ap.repeatTimes=kp_/8;ap.srcStride=2;
            auto A=la_.Get<float>();auto B=lb_.Get<float>();auto C=lc_.Get<float>();
            LoadData(A,l1a,ap);LoadData(A[16*kp_],l1a[128],ap);
            LoadData2DParams bp{};bp.repeatTimes=n*kp_/128;bp.srcStride=1;
            LoadData(B,l1b,bp);
            // L1 is a source of MTE1, independent of the MMAD L0 operand
            // lifetime. The next group's zero/partial MTE2 writes must wait
            // for these reads, including when scalar dispatch runs ahead.
            SetFlag<HardEvent::MTE1_MTE2>(adaptiveL1Free_);
            LoadsReady();
            MmadParams mm{};mm.m=32;mm.n=n;mm.k=kp_;mm.cmatrixInitVal=true;
            Mmad(C,A,B,mm);
            SetFlag<HardEvent::M_MTE1>(abFree_[0]);
            SetFlag<HardEvent::M_MTE1>(abFree_[1]);
            MatrixReady();
            const uint64_t raw=base+record_.raw+RawBand(begin/16)+
                static_cast<uint64_t>(begin%16)*64*4;
            auto fp=FixpipeParamsV220(n,len,32,64,false);fp.quantPre=QuantMode_t::NoQuant;
            Fixpipe<float,float,CFG_ROW_MAJOR>(Gm<float>(a_.workspace+raw),C,fp);
            Fixpipe<float,float,CFG_ROW_MAJOR>(Gm<float>(a_.workspace+raw+16*64*4),C[256],fp);
            SetFlag<HardEvent::FIX_M>(cFree_);
            minusRows+=n;begin=end;
        }
    }
public:
    __aicore__ inline CubeStage(const PrepareKernelArgs &a,TPipe &pipe)
        :a_(a),pipe_(pipe),key_(a.tiling.keyDim),value_(a.tiling.valueDim),
         kp_(Pad(key_)),vp_(PadValue(value_)),
         record_(RecordFor(key_,value_)),l1Layout_(L1For(key_,value_)) {}
    __aicore__ inline void Init() {
        SetHF32Mode(HF32Mode::DISABLE);
        pipe_.InitBuffer(l1_,static_cast<uint32_t>(2*l1Layout_.bytes));
        pipe_.InitBuffer(la_,32*KiB);
        pipe_.InitBuffer(lb_,64*KiB);
        pipe_.InitBuffer(lc_,64*KiB);
        for(uint32_t i=0;i<2;++i) {
            copyReady_[i]=pipe_.AllocEventID<HardEvent::MTE2_MTE1>();
            abFree_[i]=pipe_.AllocEventID<HardEvent::M_MTE1>();
            SetFlag<HardEvent::M_MTE1>(abFree_[i]);
        }
        loadReady_=pipe_.AllocEventID<HardEvent::MTE1_M>();
        adaptiveL1Free_=pipe_.AllocEventID<HardEvent::MTE1_MTE2>();
        SetFlag<HardEvent::MTE1_MTE2>(adaptiveL1Free_);
        matrixReady_=pipe_.AllocEventID<HardEvent::M_FIX>();
        cFree_=pipe_.AllocEventID<HardEvent::FIX_M>();
        SetFlag<HardEvent::FIX_M>(cFree_);
    }
    __aicore__ inline void Scores(const Work &work,uint32_t lane,uint32_t slot) {
        const uint64_t base=Base(slot,lane);
        if(a_.tiling.smallAdaptiveMode) {
            // Prototype-only control exception: exactly 8B/head/work after
            // payload-ready. No GM matrix values use scalar reads.
            auto control=Gm<uint32_t>(a_.workspace+base+record_.control);
            DataCacheCleanAndInvalid<uint32_t,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(control);
            const uint32_t lo=control.GetValue(0),hi=control.GetValue(1);
            const uint64_t mask=(static_cast<uint64_t>(hi)<<32)|lo;
            if(mask) { AdaptiveScores(lane,slot,mask);return; }
        }
        PublishCache(Gm<uint8_t>(a_.workspace+base));
        auto q=Gm<float>(a_.workspace+base+record_.qPlus);
        auto k=Gm<float>(a_.workspace+base+record_.kPlus);
        auto l1a=L1(lane,l1Layout_.scoreA);
        auto l1b=L1(lane,l1Layout_.scoreB);
        const uint32_t maxBands=(a_.tiling.chunkSize?a_.tiling.chunkSize:64U)/16U;
        for(uint32_t band=0;band<maxBands;++band) {
            const uint32_t n=16*(band+1);
            // The complete Kp reduction remains in one L0C product. Only
            // valid K features have nonzero factors; K60/K100 padding is
            // written as zero by Vector before this payload is published.
            // L1 source lifetime is independent of L0AB/MMAD ownership.
            WaitFlag<HardEvent::MTE1_MTE2>(adaptiveL1Free_);
            Nd2NzParams pack{};
            pack.ndNum=1;pack.nValue=16;pack.dValue=kp_;
            pack.srcDValue=kp_;pack.dstNzNStride=1;pack.dstNzC0Stride=32;
            const uint64_t src=static_cast<uint64_t>(band)*16*kp_;
            DataCopy(l1a,q[src],pack);
            DataCopy(l1a[128],k[src],pack);
            const uint64_t minus=record_.kMinus+KMinusBand(band,kp_);
            CopyNz(l1b,Gm<float>(a_.workspace+base+minus),n,kp_,kp_);
            CopiesReady(0);
            WaitFlag<HardEvent::FIX_M>(cFree_);
            WaitFlag<HardEvent::M_MTE1>(abFree_[0]);
            WaitFlag<HardEvent::M_MTE1>(abFree_[1]);
            LoadData2DParams aPack{};
            aPack.repeatTimes=kp_/8;aPack.srcStride=2;
            auto A=la_.Get<float>();
            LoadData(A,l1a,aPack);
            LoadData(A[16*kp_],l1a[128],aPack);
            LoadData2DParams bPack{};
            bPack.repeatTimes=n*kp_/128;bPack.srcStride=1;
            auto B=lb_.Get<float>();
            LoadData(B,l1b,bPack);
            SetFlag<HardEvent::MTE1_MTE2>(adaptiveL1Free_);
            LoadsReady();
            MmadParams mm{};mm.m=32;mm.n=n;mm.k=kp_;
            mm.cmatrixInitVal=true;
            auto C=lc_.Get<float>();
            Mmad(C,A,B,mm);
            SetFlag<HardEvent::M_MTE1>(abFree_[0]);
            SetFlag<HardEvent::M_MTE1>(abFree_[1]);
            MatrixReady();
            auto fp=FixpipeParamsV220(n,32,32,64,false);
            fp.quantPre=QuantMode_t::NoQuant;
            auto raw=Gm<float>(a_.workspace+base+record_.raw+RawBand(band));
            Fixpipe<float,float,CFG_ROW_MAJOR>(raw,C,fp);
            SetFlag<HardEvent::FIX_M>(cFree_);
        }
        (void)work;
    }
    __aicore__ inline void InputFree() {
        // Consume Scores' MTE1->MTE2 flag before PreloadRhs writes L1.
        WaitFlag<HardEvent::MTE1_MTE2>(adaptiveL1Free_);
    }
    __aicore__ inline void PreloadRhs(const Work &work,uint32_t slot) {
        for(uint32_t lane=0;lane<2;++lane) {
            if(!work.active[lane])continue;
            const uint64_t base=Base(slot,lane);
            CopyNz(L1(lane,l1Layout_.rk),
                   Gm<float>(a_.workspace+base+record_.rhsK),64,kp_,kp_);
            CopyNz(L1(lane,l1Layout_.rv),
                   Gm<float>(a_.workspace+base+record_.rhsV),64,vp_,vp_);
        }
    }
    __aicore__ inline void Inverse(const Work &work,uint32_t slot) {
        // Exact FP32 inverse (I - P)^{-1} is solved in UB by Vector::Lower.
        // Only load record_.x into L1 alongside the in-flight PreloadRhs copies.
        for(uint32_t lane=0;lane<2;++lane) {
            if(!work.active[lane])continue;
            CopyNz(L1(lane,l1Layout_.x),
                   Gm<float>(a_.workspace+Base(slot,lane)+record_.x),64,64,64);
        }
        CopiesReady(0);
    }
    __aicore__ inline void Wu(const Work &work,uint32_t slot) {
        // X remains resident in L1 across both K and V products. Entry M_MTE1
        // retires prior Scores/Wu MMAD before LoadA64 and product 0's LoadWuB;
        // product 1 waits for product 0's Mmad before reusing L0B.
        for(uint32_t lane=0;lane<2;++lane) {
            if(!work.active[lane])continue;
            WaitFlag<HardEvent::M_MTE1>(abFree_[lane]);
            LoadA64(la_.Get<float>()[lane*4096],L1(lane,l1Layout_.x));
        }
        PipeBarrier<PIPE_MTE1>();
        for(uint32_t product=0;product<2;++product) {
            const bool value=product!=0;
            const uint32_t columns=value?vp_:kp_;
            const uint32_t logical=value?value_:key_;
            WaitFlag<HardEvent::FIX_M>(cFree_);
            for(uint32_t lane=0;lane<2;++lane) {
                if(!work.active[lane])continue;
                if(product>0)WaitFlag<HardEvent::M_MTE1>(abFree_[lane]);
                auto B=lb_.Get<float>()[lane*8192];
                LoadWuB(B,L1(lane,value?l1Layout_.rv:l1Layout_.rk),columns);
                LoadsReady();
                MmadParams mm{};mm.m=64;mm.n=columns;mm.k=64;
                mm.cmatrixInitVal=true;
                Mmad(lc_.Get<float>()[lane*8192],
                     la_.Get<float>()[lane*4096],B,mm);
                SetFlag<HardEvent::M_MTE1>(abFree_[lane]);
            }
            MatrixReady();
            for(uint32_t lane=0;lane<2;++lane) {
                if(!work.active[lane])continue;
                const bool tail=logical!=columns;
                const uint32_t pitch=tail?columns:logical;
                auto fp=FixpipeParamsV220(columns,work.rows,64,pitch,false);
                fp.quantPre=QuantMode_t::NoQuant;
                const uint64_t base=Base(slot,lane);
                GM_ADDR dst=tail?
                    a_.workspace+base+(value?record_.kPlus:record_.qPlus):
                    (value?a_.u:a_.w);
                const uint64_t off=tail?0:
                    Out(a_.tiling,work,work.head[lane],
                        a_.tiling.valueHeadNum,logical);
                Fixpipe<float,float,CFG_ROW_MAJOR>(Gm<float>(dst,off),
                    lc_.Get<float>()[lane*8192],fp);
            }
            SetFlag<HardEvent::FIX_M>(cFree_);
        }
    }
    __aicore__ inline void ResultReady() {}
    __aicore__ inline void RetireRecord() {
        // Publish Wu's final MTE1->MTE2 retirement (also balances empty work).
        SetFlag<HardEvent::MTE1_MTE2>(adaptiveL1Free_);
    }
    __aicore__ inline void Drain() {
        WaitFlag<HardEvent::FIX_M>(cFree_);
        WaitFlag<HardEvent::MTE1_MTE2>(adaptiveL1Free_);
        pipe_.ReleaseEventID<HardEvent::MTE1_MTE2>(adaptiveL1Free_);
        for(uint32_t i=0;i<2;++i) {
            WaitFlag<HardEvent::M_MTE1>(abFree_[i]);
            pipe_.ReleaseEventID<HardEvent::MTE2_MTE1>(copyReady_[i]);
            pipe_.ReleaseEventID<HardEvent::M_MTE1>(abFree_[i]);
        }
        pipe_.ReleaseEventID<HardEvent::MTE1_M>(loadReady_);
        pipe_.ReleaseEventID<HardEvent::M_FIX>(matrixReady_);
        pipe_.ReleaseEventID<HardEvent::FIX_M>(cFree_);
    }
};
} // namespace KdaPrepare::Arch22::Small

// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause

#include "chunk_kda_fwd_prepare_common.h"

namespace KdaPrepare::Arch22::Small {
using namespace AscendC;

// One MIX group owns a chunk and two adjacent heads. The two generations
// remain independent records. Flags 0..13 are cross-core flags, not TPipe
// HardEvent IDs. Both AIV lanes participate even when the second head is a
// dummy, so ready/consumed denotes the last real producer/consumer.
template<class VectorStage, class CubeStage>
class Pipeline {
    const PrepareKernelArgs &args_;
    VectorStage &vector_;
    CubeStage &cube_;
    const bool needsTail_;
public:
    __aicore__ inline Pipeline(const PrepareKernelArgs &args,
                               VectorStage &vector, CubeStage &cube)
        : args_(args), vector_(vector), cube_(cube),
          needsTail_(args.tiling.keyDim != Pad(args.tiling.keyDim) ||
                     args.tiling.valueDim != PadValue(args.tiling.valueDim)) {}

    __aicore__ inline void RunVector() {
        const uint32_t core = GetBlockIdx() / GetSubBlockNum();
        if (core >= args_.tiling.usedCoreNum) return;
        const uint32_t lane = GetSubBlockIdx();
        uint32_t generation = 0;
        for (uint64_t job = core; job < WorkCount(args_.tiling);
             job += args_.tiling.usedCoreNum, ++generation) {
            const uint32_t slot = generation & 1;
            const Work work = Describe(args_, job);
            CrossCoreWaitFlag<0x2, PIPE_MTE3>(6 + slot); // record free
            if (work.rows && work.active[lane]) vector_.Prepare(work, lane, slot);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(slot); // two-AIV payload join
            // The previous generation's W/U tail relay uses its own record.
            // Current Prepare is published. Retire the previous tail before
            // RHS so Cube can consume this payload while RHS is produced.
            // TailStore's raw/conversion scratch is refilled by RHS below.
            if (generation && needsTail_) {
                const uint32_t previous = (generation - 1) & 1;
                const Work old = Describe(args_, job - args_.tiling.usedCoreNum);
                CrossCoreWaitFlag<0x2, PIPE_MTE2>(10 + previous); // W/U ready
                if (old.rows && old.active[lane])
                    vector_.TailStore(old, lane, previous);
                CrossCoreSetFlag<0x2, PIPE_MTE3>(12 + previous); // consumed
            }

            if (work.rows && work.active[lane]) vector_.Rhs(work, lane, slot);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(8 + slot); // two-AIV RHS join

            CrossCoreWaitFlag<0x2, PIPE_MTE2>(2 + slot); // score raw ready
            if (work.rows && work.active[lane]) vector_.Lower(work, lane, slot);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(4 + slot); // lower ready
        }
        if (generation && needsTail_) {
            const uint32_t last = (generation - 1) & 1;
            const uint64_t lastJob = core +
                static_cast<uint64_t>(generation - 1) * args_.tiling.usedCoreNum;
            const Work work = Describe(args_, lastJob);
            CrossCoreWaitFlag<0x2, PIPE_MTE2>(10 + last);
            if (work.rows && work.active[lane]) vector_.TailStore(work, lane, last);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(12 + last);
        }
        // Consume returned or unused seeds for both slots before exit.
        CrossCoreWaitFlag<0x2, PIPE_MTE3>(6);
        CrossCoreWaitFlag<0x2, PIPE_MTE3>(7);
        vector_.Drain();
    }

    __aicore__ inline void RunCube() {
        const uint32_t core = GetBlockIdx();
        if (core >= args_.tiling.usedCoreNum) return;
        CrossCoreSetFlag<0x2, PIPE_FIX>(6);
        CrossCoreSetFlag<0x2, PIPE_FIX>(7);
        uint32_t generation = 0;
        for (uint64_t job = core; job < WorkCount(args_.tiling);
             job += args_.tiling.usedCoreNum, ++generation) {
            const uint32_t slot = generation & 1;
            const Work work = Describe(args_, job);
            CrossCoreWaitFlag<0x2, PIPE_MTE2>(slot); // both payloads
            if (work.rows) {
                if (work.active[0]) cube_.Scores(work, 0, slot);
                if (work.active[1]) cube_.Scores(work, 1, slot);
            }
            cube_.InputFree();
            CrossCoreSetFlag<0x2, PIPE_FIX>(2 + slot);
            CrossCoreWaitFlag<0x2, PIPE_MTE2>(8 + slot); // RHS ready
            if (work.rows) cube_.PreloadRhs(work, slot);
            CrossCoreWaitFlag<0x2, PIPE_MTE2>(4 + slot); // Lower ready
            if (work.rows) {
                cube_.Inverse(work, slot);
                cube_.Wu(work, slot);
            }
            cube_.ResultReady();
            if (needsTail_) {
                CrossCoreSetFlag<0x2, PIPE_FIX>(10 + slot); // W/U relay ready
                CrossCoreWaitFlag<0x2, PIPE_MTE2>(12 + slot); // both stores done
            }
            cube_.RetireRecord();
            CrossCoreSetFlag<0x2, PIPE_FIX>(6 + slot);
        }
        cube_.Drain();
    }
};

} // namespace KdaPrepare::Arch22::Small

// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause

namespace KdaPrepare::Arch22::Small {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && !defined(ASCENDC_CPU_DEBUG)
// Share code across keys, but keep AIC and AIV symbols distinct at link time.
template <class InputT, class GateT, class BetaT, int32_t CoreType = g_coreType>
__aicore__ __attribute__((noinline))
#else
template <class InputT, class GateT, class BetaT>
__aicore__ inline
#endif
void Run(const PrepareKernelArgs &args) {
    AscendC::TPipe pipe;
    VectorStage<InputT,GateT,BetaT> vector(args,pipe);
    CubeStage cube(args,pipe);
    Pipeline<VectorStage<InputT,GateT,BetaT>,CubeStage> pipeline(args,vector,cube);
    if ASCEND_IS_AIV {
        vector.Init();
        pipeline.RunVector();
    } else {
        cube.Init();
        pipeline.RunCube();
    }
}
} // namespace KdaPrepare::Arch22::Small
