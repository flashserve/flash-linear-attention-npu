// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "kernel_operator.h"

namespace VdnFeatures {
using namespace AscendC;
#if defined(__DAV_VEC__)
constexpr int D = 128;
constexpr int Rows = 16;
constexpr int Tile = Rows * D;
enum class Kind { Query, Key, Value };

template<class T> __aicore__ inline AscendC::GlobalTensor<T> Global(GM_ADDR addr) {
    AscendC::GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(addr));
    return tensor;
}

__aicore__ inline void RoundBF(AscendC::LocalTensor<float> x, AscendC::LocalTensor<bfloat16_t> bf, int n) {
    Cast(bf,x,AscendC::RoundMode::CAST_RINT,n);
    PipeBarrier<PIPE_V>();
    Cast(x,bf,AscendC::RoundMode::CAST_NONE,n);
    PipeBarrier<PIPE_V>();
}

template<Kind Feature, bool Temporal>
__aicore__ inline void Run(GM_ADDR source, GM_ADDR weight, GM_ADDR beta, GM_ADDR dest,
                           int heads, int tokens, int firstFrame, int frames, int outputFrames) {
    auto src=Global<bfloat16_t>(source), dst=Global<bfloat16_t>(dest);
    auto weights=Global<bfloat16_t>(weight), coeff=Global<bfloat16_t>(beta);
    AscendC::LocalTensor<bfloat16_t> bf(AscendC::TPosition::VECCALC,0,Tile);
    AscendC::LocalTensor<float> x(AscendC::TPosition::VECCALC,4096,Tile), tmp(AscendC::TPosition::VECCALC,12288,Tile);
    AscendC::LocalTensor<float> aux(AscendC::TPosition::VECCALC,20480,Tile), sums(AscendC::TPosition::VECCALC,28672,128);
    AscendC::LocalTensor<uint32_t> index(AscendC::TPosition::VECCALC,29696,Tile);
    AscendC::LocalTensor<float> taps(AscendC::TPosition::VECCALC,37888,5*D);
    const int blocks=(tokens+Rows-1)/Rows;
    // Each index expands one row scalar to all 128 contiguous channels.
    for(int r=0;r<Rows;++r)
        Duplicate(index[r*D],uint32_t(r*sizeof(float)),D);
    PipeBarrier<PIPE_ALL>();
    for(int job=GetBlockIdx();job<outputFrames*heads*blocks;job+=GetBlockNum()*GetSubBlockNum()) {
        const int frame=job/(heads*blocks), head=(job/blocks)%heads, token=(job%blocks)*Rows;
        const int n=tokens-token<Rows?tokens-token:Rows;
        const int64_t outRow=(int64_t(frame)*heads+head)*tokens+token;
        if constexpr(Temporal) {
            Duplicate(x,0.0f,n*D);
            for(int k=0;k<5;++k) {
                const int inputFrame=frame+firstFrame+k-2;
                if(inputFrame<0 || inputFrame>=frames) continue;
                DataCopy(bf,src[((int64_t(inputFrame)*heads+head)*tokens+token)*D],n*D);
                AscendC::LocalTensor<bfloat16_t> wb(AscendC::TPosition::VECCALC,40960,D);
                DataCopy(wb,weights[(k*heads+head)*D],D);
                PipeBarrier<PIPE_ALL>();
                Cast(tmp,bf,AscendC::RoundMode::CAST_NONE,n*D);
                Cast(taps,wb,AscendC::RoundMode::CAST_NONE,D);
                PipeBarrier<PIPE_V>();
                for(int halfRow=0;halfRow<D;halfRow+=64)
                    Mul(tmp[halfRow],tmp[halfRow],taps[halfRow],64,n,{1,1,1,16,16,0});
                PipeBarrier<PIPE_V>();
                RoundBF(tmp,bf,n*D);
                Add(x,x,tmp,n*D);
                PipeBarrier<PIPE_V>();
                RoundBF(x,bf,n*D);
                PipeBarrier<PIPE_ALL>();
            }
        } else {
            const int64_t row=(int64_t(frame)*tokens+token)*heads+head;
            DataCopy(bf,src[row*D],{uint16_t(n),8,uint16_t((heads-1)*8),0});
            PipeBarrier<PIPE_ALL>();
            Cast(x,bf,AscendC::RoundMode::CAST_NONE,n*D);
            PipeBarrier<PIPE_V>();
        }
        Muls(tmp,x,-1.0f,n*D);PipeBarrier<PIPE_V>();
        Exp(tmp,tmp,n*D);PipeBarrier<PIPE_V>();
        Adds(tmp,tmp,1.0f,n*D);PipeBarrier<PIPE_V>();
        Div(x,x,tmp,n*D);PipeBarrier<PIPE_V>();
        RoundBF(x,bf,n*D);
        if constexpr(Feature==Kind::Value) {
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(bf,coeff[outRow],{1,uint32_t(n*2),0,0,0},{false,0,0,0});
            PipeBarrier<PIPE_ALL>();
            Cast(sums,bf,AscendC::RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();
            Gather(tmp,sums,index,0,n*D);PipeBarrier<PIPE_V>();
            Mul(x,x,tmp,n*D);
        } else {
            Mul(tmp,x,x,n*D);PipeBarrier<PIPE_V>();
            // Fold both 64-lane halves before the horizontal reduction.
            Add(aux,tmp,tmp[64],64,n,{1,1,1,8,16,16});
            PipeBarrier<PIPE_V>();
            WholeReduceSum(sums,aux,64,n,1,1,8);PipeBarrier<PIPE_V>();
            Gather(tmp,sums,index,0,n*D);PipeBarrier<PIPE_V>();
            Sqrt(tmp,tmp,n*D);PipeBarrier<PIPE_V>();
            RoundBF(tmp,bf,n*D);
            Maxs(tmp,tmp,9.98377799987793e-7f,n*D);PipeBarrier<PIPE_V>();
            Div(x,x,tmp,n*D);
        }
        PipeBarrier<PIPE_V>();
        Cast(bf,x,AscendC::RoundMode::CAST_RINT,n*D);
        PipeBarrier<PIPE_ALL>(); DataCopy(dst[outRow*D],bf,n*D); PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void Initialize(GM_ADDR gram, GM_ADDR system, GM_ADDR first, int batch) {
    auto a=Global<float>(gram), m=Global<float>(system), x=Global<float>(first);
    AscendC::LocalTensor<float> full(AscendC::TPosition::VECCALC,0,D*D), tile(AscendC::TPosition::VECCALC,65536,Tile);
    AscendC::LocalTensor<float> work(AscendC::TPosition::VECCALC,73728,Tile);
    AscendC::LocalTensor<uint32_t> index(AscendC::TPosition::VECCALC,81920,Tile);
    for(int row=0;row<Rows;++row)
        for(int col=0;col<D;++col)
            index.SetValue(row*D+col,(col*D+row)*sizeof(float));
    constexpr float diagonal=0x1.420b520000000p-7f;  // FP32(2c), c = 2/407
    constexpr float weight=-0x1.95207c0000000p-16f;  // FP32(-c²)
    for(int job=GetBlockIdx();job<batch;job+=GetBlockNum()*GetSubBlockNum()) {
        const int64_t base=int64_t(job)*D*D;
        DataCopy(full,a[base],D*D);PipeBarrier<PIPE_ALL>();
        for(int row=0;row<D;row+=Rows) {
            Gather(tile,full,index,row*sizeof(float),Tile);PipeBarrier<PIPE_V>();
            Add(tile,tile,full[row*D],Tile);PipeBarrier<PIPE_V>();
            Muls(tile,tile,0.5f,Tile);PipeBarrier<PIPE_ALL>();
            for(int r=0;r<Rows;++r) {
                const int diag=r*D+row+r;
                tile.SetValue(diag,tile.GetValue(diag)+1.f);
            }
            PipeBarrier<PIPE_ALL>();
            // RunFour forms 2I - M @ X, so it consumes the positive system.
            DataCopy(m[base+row*D],tile,Tile);PipeBarrier<PIPE_ALL>();
            Muls(work,tile,weight,Tile);PipeBarrier<PIPE_ALL>();
            for(int r=0;r<Rows;++r) {
                const int diag=r*D+row+r;
                work.SetValue(diag,work.GetValue(diag)+diagonal);
            }
            PipeBarrier<PIPE_ALL>();DataCopy(x[base+row*D],work,Tile);PipeBarrier<PIPE_ALL>();
        }
    }
}
#endif
}
