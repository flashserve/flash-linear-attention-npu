#pragma once
#include "kernel_operator.h"
#include "../glm_kda_verify_fused_tiling_data.h"

namespace glm_verify {
using namespace AscendC;
constexpr uint32_t D = 128;
constexpr uint32_t Half = 64;
constexpr uint32_t StateSize = D * D;

// Intermediate state is FP32 [V,K]. A complete head fits in the 910B3 UB.
template<class State>
class VerifyHead {
public:
    __aicore__ inline void Init(GM_ADDR qkvPtr, GM_ADDR rawPtr, GM_ADDR gatePtr, GM_ADDR mergedPtr,
        GM_ADDR aLogPtr, GM_ADDR biasPtr, GM_ADDR gammaPtr, GM_ADDR statePtr, GM_ADDR startsPtr,
        GM_ADDR pagesPtr, GM_ADDR uPtr, GM_ADDR rawKeyPtr, GM_ADDR decayPtr, GM_ADDR keyPtr,
        GM_ADDR yPtr, GlmKdaVerifyFusedTiling config)
    {
        d = config;
        qkv.SetGlobalBuffer((__gm__ bfloat16_t *)qkvPtr);
        raw.SetGlobalBuffer((__gm__ bfloat16_t *)rawPtr);
        gate.SetGlobalBuffer((__gm__ bfloat16_t *)gatePtr);
        merged.SetGlobalBuffer((__gm__ bfloat16_t *)mergedPtr);
        aLog.SetGlobalBuffer((__gm__ float *)aLogPtr);
        bias.SetGlobalBuffer((__gm__ float *)biasPtr);
        gamma.SetGlobalBuffer((__gm__ float *)gammaPtr);
        state.SetGlobalBuffer((__gm__ State *)statePtr);
        starts.SetGlobalBuffer((__gm__ int32_t *)startsPtr);
        pages.SetGlobalBuffer((__gm__ int32_t *)pagesPtr);
        u.SetGlobalBuffer((__gm__ float *)uPtr);
        rawKey.SetGlobalBuffer((__gm__ bfloat16_t *)rawKeyPtr);
        decay.SetGlobalBuffer((__gm__ bfloat16_t *)decayPtr);
        key.SetGlobalBuffer((__gm__ bfloat16_t *)keyPtr);
        y.SetGlobalBuffer((__gm__ bfloat16_t *)yPtr);
        pipe.InitBuffer(memory, (StateSize + StateSize / 2 + D * 32) * sizeof(float));
        h = memory.Get<float>();
        scratch = h[StateSize];         // [V,64], also stages one BF16 checkpoint
        group = scratch[StateSize/2];   // 8 block sums or 8 copies per V row
        q = group[8*D]; k = q[D]; v = k[D]; dc = v[D]; g = dc[D];
        biasVec = g[2*D]; gammaVec = biasVec[D]; ones = gammaVec[D]; corr = ones[2*D];
        prod = corr[D]; work = prod[D]; stat = work[D];
        bf = stat[D].template ReinterpretCast<bfloat16_t>();
        Duplicate(ones, 1.0f, D+16);
    }

    template<bool LongOnly=false>
    __aicore__ inline void Process()
    {
        const uint32_t core = GetBlockIdx(), cores = GetBlockNum()*(LongOnly ? GetTaskRation() : 1);
        const uint32_t valid = starts.GetValue(d.batch);
        const uint64_t paddedHeads = valid <= d.tokens ? uint64_t(d.tokens-valid)*d.heads : 0;
        // A captured bucket can include tail tokens beyond the last prefix.
        if (paddedHeads) {
            Duplicate(bf.template ReinterpretCast<uint16_t>(), uint16_t(0), D);
            PipeBarrier<PIPE_ALL>();
            for (uint64_t i=core; i<paddedHeads; i+=cores)
                DataCopy(y[(uint64_t(valid)*d.heads+i)*D], bf, D);
            PipeBarrier<PIPE_ALL>();
        }
        for (uint32_t task=core; task<d.batch*d.heads; task+=cores) {
            const uint32_t b=task/d.heads, head=task%d.heads;
            const int32_t first=starts.GetValue(b), end=starts.GetValue(b+1), page=pages.GetValue(b);
            if (first < 0 || end <= first || uint32_t(end) > d.tokens) continue;
            if constexpr (LongOnly) {
                if (end-first<=6) continue;
            }
            if (page <= 0 || uint32_t(page) >= d.slots) {
                Duplicate(bf.template ReinterpretCast<uint16_t>(),uint16_t(0),D);
                PipeBarrier<PIPE_ALL>();
                for (int32_t t=first; t<end; ++t) DataCopy(y[(uint64_t(t)*d.heads+head)*D],bf,D);
                PipeBarrier<PIPE_ALL>();
                continue;
            }
            float alpha;
            { // CopyIn: checkpoint and head constants are reused for the whole window.
                uint64_t offset=(uint64_t(page)*d.heads+head)*StateSize;
                if constexpr (IsSameType<State,float>::value) {
                    DataCopy(h,state[offset],StateSize);
                } else {
                    auto packed=scratch.template ReinterpretCast<bfloat16_t>();
                    DataCopy(packed,state[offset],StateSize);
                    PipeBarrier<PIPE_ALL>();
                    Cast(h,packed,RoundMode::CAST_NONE,StateSize);
                }
                DataCopy(biasVec,bias[head*D],D);
                DataCopy(gammaVec,gamma,D);
                Duplicate(work,aLog.GetValue(head),8);
                Exp(work,work,8);
                PipeBarrier<PIPE_ALL>();
                alpha=work.GetValue(0);
            }
            for (int32_t t=first; t<end; ++t) {
                uint64_t th=uint64_t(t)*d.heads+head, off=th*D;
                uint64_t qoff=(uint64_t(t)*3*d.heads+head)*D;
                uint64_t rec=(uint64_t(task)*d.capacity+uint32_t(t-first))*D;
                uint64_t betaOffset=uint64_t(t)*(3ull*d.heads*D+d.heads+2*D)+uint64_t(3)*d.heads*D+head;
                float betaValue;
                { // CopyIn: preserve the convolved raw K before normalization.
                    DataCopy(bf,qkv[qoff],D);
                    DataCopy(bf[D],qkv[qoff+d.heads*D],D);
                    DataCopy(bf[2*D],qkv[qoff+2*d.heads*D],D);
                    DataCopy(bf[3*D],raw[off],D);
                    DataCopy(bf[4*D],gate[off],D);
                    // The two D-wide projection fields following beta cover the aligned tail.
                    DataCopy(bf[8*D],merged[betaOffset & ~uint64_t(15)],16);
                    PipeBarrier<PIPE_ALL>();
                }
                { // Compute: normalize, decay, recur and apply the BF16 output boundary.
                    Cast(q,bf,RoundMode::CAST_NONE,D);
                    Cast(k,bf[D],RoundMode::CAST_NONE,D);
                    Cast(v,bf[2*D],RoundMode::CAST_NONE,D);
                    Cast(dc,bf[3*D],RoundMode::CAST_NONE,D);
                    Cast(g,bf[4*D],RoundMode::CAST_NONE,D);
                    Cast(g[D],bf[8*D],RoundMode::CAST_NONE,16);
                    Sigmoid(g,D+16);
                    PipeBarrier<PIPE_ALL>();
                    betaValue=g.GetValue(D+(betaOffset & 15));
                    Normalize(q,1.f,0.f,0.08838834764831845f);
                    Normalize(k,1.f,0.f,1.f);
                    Add(dc,dc,biasVec,D);
                    Muls(dc,dc,alpha,D);
                    Sigmoid(dc);
                    Muls(dc,dc,d.lower,D);
                    Exp(dc,dc,D);
                    Step(betaValue);
                    Cast(bf[5*D],k,RoundMode::CAST_RINT,D);
                    Cast(bf[6*D],dc,RoundMode::CAST_RINT,D);
                    Cast(bf[7*D],prod,RoundMode::CAST_RINT,D);
                    Cast(prod,bf[7*D],RoundMode::CAST_NONE,D);
                    Normalize(prod,1.f/D,d.eps,1.f);
                    Mul(prod,prod,gammaVec,D);
                    Mul(prod,prod,g,D);
                    Cast(bf[7*D],prod,RoundMode::CAST_RINT,D);
                }
                { // CopyOut: only the active request row and valid window positions are touched.
                    PipeBarrier<PIPE_ALL>();
                    if (uint32_t(t-first)<d.capacity) {
                        DataCopy(u[rec],corr,D);
                        DataCopy(rawKey[2*rec],bf[D],D);
                        DataCopy(key[rec],bf[5*D],D);
                        DataCopy(decay[rec],bf[6*D],D);
                    }
                    DataCopy(y[off],bf[7*D],D);
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
    }
private:
    __aicore__ inline void Sigmoid(LocalTensor<float> x, uint32_t count=D)
    {
        Muls(x,x,-1.f,count);
        Exp(x,x,count);
        Adds(x,x,1.f,count);
        Div(x,ones,x,count);
    }
    __aicore__ inline void Normalize(LocalTensor<float> x,float mean,float eps,float scale)
    {
        float root;
        Mul(work,x,x,D);
        Add(work,work,work[Half],Half);
        WholeReduceSum(stat,work,Half,1,1,1,8);
        Muls(stat,stat,mean,1);
        Adds(stat,stat,eps,1);
        Sqrt(stat,stat,1);
        PipeBarrier<PIPE_ALL>();
        root=stat.GetValue(0);
        Muls(x,x,root>0.f ? scale/root : scale,D);
    }
    __aicore__ inline void Dot(LocalTensor<float> x)
    {
        const BinaryRepeatParams params(1,1,1,8,16,0);
        Mul(scratch,h,x,Half,D,params);
        MulAddDst(scratch,h[Half],x[Half],Half,D,params);
        ReduceDataBlock<ReduceType::SUM>(group,scratch,Half,D,1,1,8);
        ReduceDataBlock<ReduceType::SUM>(prod,group,Half,D/8,1,1,8);
    }
    __aicore__ inline void Step(float betaValue)
    {
        const BinaryRepeatParams scale(1,1,1,16,16,0), outer(1,0,1,16,1,0);
        Mul(h,h,dc,Half,D,scale);
        Mul(h[Half],h[Half],dc[Half],Half,D,scale);
        Dot(k);
        Sub(corr,v,prod,D);
        Muls(corr,corr,betaValue,D);
        Brcb(group,corr,D/8,BrcbRepeatParams(1,8));
        MulAddDst(h,group,k,Half,D,outer);
        MulAddDst(h[Half],group,k[Half],Half,D,outer);
        Dot(q);
    }
    GlmKdaVerifyFusedTiling d;
    TPipe pipe;
    TBuf<TPosition::VECCALC> memory;
    LocalTensor<float> h,scratch,group,q,k,v,dc,g,biasVec,gammaVec,ones,corr,prod,work,stat;
    LocalTensor<bfloat16_t> bf;
    GlobalTensor<bfloat16_t> qkv,raw,gate,merged,rawKey,decay,key,y;
    GlobalTensor<float> aLog,bias,gamma,u;
    GlobalTensor<State> state;
    GlobalTensor<int32_t> starts,pages;
};
}
