/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef RECURRENT_GDN2_ARCH35_H
#define RECURRENT_GDN2_ARCH35_H

#include <type_traits>

#include "kernel_operator.h"
#include "../recurrent_gdn2_tiling_data.h"

namespace RecurrentGdn2 {

using namespace AscendC;
using namespace AscendC::MicroAPI;

constexpr uint16_t GDN2_FP32_LANES = 64;
constexpr uint16_t GDN2_DIM_U16 = 128;

constexpr CastTrait GDN2_B16_TO_FP32_ZERO = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING,
                                             RoundMode::CAST_NONE};
constexpr CastTrait GDN2_B16_TO_FP32_ONE = {RegLayout::ONE, SatMode::SAT, MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};

// ---------------------------------------------------------------------------
// Per-token preprocessing: q/k L2 norm + scale, gate (softplus or lower bound),
// b/w sigmoid (b may be doubled by allow_neg_eigval) and the rank-one operand
// vectors consumed by the recurrence.
//
// All 128-lane fp32 vectors are held as an (even, odd) register pair; results
// are stored to plain 128-float UB arrays with DIST_INTLV_B32 so the FMA loops
// below can index them by scalar.
// ---------------------------------------------------------------------------
template <typename GateT, typename BwT>
__simd_vf__ inline void Gdn2PrepVf(
    __ubuf__ float *wq, __ubuf__ float *wk, __ubuf__ float *wa, __ubuf__ float *we,
    __ubuf__ float *wz, __ubuf__ bfloat16_t *qRaw, __ubuf__ bfloat16_t *kRaw,
    __ubuf__ bfloat16_t *vRaw, __ubuf__ GateT *gRaw, __ubuf__ BwT *bRaw,
    __ubuf__ BwT *wRaw, __ubuf__ float *biasRaw, float scale, float aLog, float lb,
    uint32_t flags)
{
    MaskReg maskFp32 = CreateMask<float, MaskPattern::ALL>();
    MaskReg maskB16 = CreateMask<half, MaskPattern::ALL>();
    MaskReg maskFirst = CreateMask<float, MaskPattern::VL1>();

    RegTensor<float> one;
    Duplicate(one, 1.0f, maskFp32);
    RegTensor<float> zero;
    Duplicate(zero, 0.0f, maskFp32);

    RegTensor<bfloat16_t> qPacked, kPacked, vPacked;
    RegTensor<float> q0, q1, k0, k1, v0, v1;
    LoadAlign<bfloat16_t, LoadDist::DIST_NORM>(qPacked, qRaw);
    LoadAlign<bfloat16_t, LoadDist::DIST_NORM>(kPacked, kRaw);
    LoadAlign<bfloat16_t, LoadDist::DIST_NORM>(vPacked, vRaw);
    Cast<float, bfloat16_t, GDN2_B16_TO_FP32_ZERO>(q0, qPacked, maskB16);
    Cast<float, bfloat16_t, GDN2_B16_TO_FP32_ONE>(q1, qPacked, maskB16);
    Cast<float, bfloat16_t, GDN2_B16_TO_FP32_ZERO>(k0, kPacked, maskB16);
    Cast<float, bfloat16_t, GDN2_B16_TO_FP32_ONE>(k1, kPacked, maskB16);
    Cast<float, bfloat16_t, GDN2_B16_TO_FP32_ZERO>(v0, vPacked, maskB16);
    Cast<float, bfloat16_t, GDN2_B16_TO_FP32_ONE>(v1, vPacked, maskB16);

    if ((flags & GDN2_FLAG_QK_L2NORM) != 0u) {
        RegTensor<float> dot0, dot1, work, norm, inv, invB;
        Mul(dot0, q0, q0, maskFp32);
        Mul(dot1, q1, q1, maskFp32);
        Add(work, dot0, dot1, maskFp32);
        ReduceSum(norm, work, maskFp32);
        Adds(norm, norm, 1.0e-6f, maskFirst);
        Sqrt(norm, norm, maskFirst);
        Div(inv, one, norm, maskFirst);
        Duplicate(invB, inv, maskFp32);
        Mul(q0, q0, invB, maskFp32);
        Mul(q1, q1, invB, maskFp32);

        Mul(dot0, k0, k0, maskFp32);
        Mul(dot1, k1, k1, maskFp32);
        Add(work, dot0, dot1, maskFp32);
        ReduceSum(norm, work, maskFp32);
        Adds(norm, norm, 1.0e-6f, maskFirst);
        Sqrt(norm, norm, maskFirst);
        Div(inv, one, norm, maskFirst);
        Duplicate(invB, inv, maskFp32);
        Mul(k0, k0, invB, maskFp32);
        Mul(k1, k1, invB, maskFp32);
    }
    Muls(q0, q0, scale, maskFp32);
    Muls(q1, q1, scale, maskFp32);

    // Gate: raw g (bf16/fp32) -> log decay.
    RegTensor<float> g0, g1;
    if constexpr (std::is_same<GateT, float>::value) {
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(g0, g1, gRaw);
    } else {
        RegTensor<GateT> gPacked;
        LoadAlign<GateT, LoadDist::DIST_NORM>(gPacked, gRaw);
        Cast<float, GateT, GDN2_B16_TO_FP32_ZERO>(g0, gPacked, maskB16);
        Cast<float, GateT, GDN2_B16_TO_FP32_ONE>(g1, gPacked, maskB16);
    }
    if ((flags & GDN2_FLAG_GATE) != 0u) {
        if ((flags & GDN2_FLAG_HAS_DT_BIAS) != 0u) {
            RegTensor<float> bias0, bias1;
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(bias0, bias1, biasRaw);
            Add(g0, g0, bias0, maskFp32);
            Add(g1, g1, bias1, maskFp32);
        }
        RegTensor<float> aVec;
        if ((flags & GDN2_FLAG_HAS_A_LOG) != 0u) {
            Duplicate(aVec, aLog, maskFp32);
            Exp(aVec, aVec, maskFp32);
        } else {
            Duplicate(aVec, 1.0f, maskFp32);
        }
        if ((flags & GDN2_FLAG_LOWER_BOUND) != 0u) {
            RegTensor<float> s0, s1;
            Muls(s0, g0, -1.0f, maskFp32);
            Mul(s0, s0, aVec, maskFp32);
            Exp(s0, s0, maskFp32);
            Adds(s0, s0, 1.0f, maskFp32);
            Div(s0, one, s0, maskFp32);
            Muls(g0, s0, lb, maskFp32);
            Muls(s1, g1, -1.0f, maskFp32);
            Mul(s1, s1, aVec, maskFp32);
            Exp(s1, s1, maskFp32);
            Adds(s1, s1, 1.0f, maskFp32);
            Div(s1, one, s1, maskFp32);
            Muls(g1, s1, lb, maskFp32);
        } else {
            // softplus(x) = max(x, 0) + ln(1 + exp(-|x|))
            RegTensor<float> sp0, sp1, t0, t1;
            Abs(t0, g0, maskFp32);
            Muls(t0, t0, -1.0f, maskFp32);
            Exp(t0, t0, maskFp32);
            Adds(t0, t0, 1.0f, maskFp32);
            Ln(t0, t0, maskFp32);
            Max(sp0, g0, zero, maskFp32);
            Add(sp0, sp0, t0, maskFp32);
            Mul(g0, aVec, sp0, maskFp32);
            Muls(g0, g0, -1.0f, maskFp32);

            Abs(t1, g1, maskFp32);
            Muls(t1, t1, -1.0f, maskFp32);
            Exp(t1, t1, maskFp32);
            Adds(t1, t1, 1.0f, maskFp32);
            Ln(t1, t1, maskFp32);
            Max(sp1, g1, zero, maskFp32);
            Add(sp1, sp1, t1, maskFp32);
            Mul(g1, aVec, sp1, maskFp32);
            Muls(g1, g1, -1.0f, maskFp32);
        }
    }
    RegTensor<float> d0, d1;
    Exp(d0, g0, maskFp32);
    Exp(d1, g1, maskFp32);

    // b / w: optional sigmoid; allow_neg_eigval doubles b only.
    RegTensor<float> b0, b1, w0, w1;
    if constexpr (std::is_same<BwT, float>::value) {
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(b0, b1, bRaw);
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(w0, w1, wRaw);
    } else {
        RegTensor<BwT> bPacked, wPacked;
        LoadAlign<BwT, LoadDist::DIST_NORM>(bPacked, bRaw);
        LoadAlign<BwT, LoadDist::DIST_NORM>(wPacked, wRaw);
        Cast<float, BwT, GDN2_B16_TO_FP32_ZERO>(b0, bPacked, maskB16);
        Cast<float, BwT, GDN2_B16_TO_FP32_ONE>(b1, bPacked, maskB16);
        Cast<float, BwT, GDN2_B16_TO_FP32_ZERO>(w0, wPacked, maskB16);
        Cast<float, BwT, GDN2_B16_TO_FP32_ONE>(w1, wPacked, maskB16);
    }
    if ((flags & GDN2_FLAG_BW_SIGMOID) != 0u) {
        RegTensor<float> s0, s1;
        Muls(s0, b0, -1.0f, maskFp32);
        Exp(s0, s0, maskFp32);
        Adds(s0, s0, 1.0f, maskFp32);
        Div(s0, one, s0, maskFp32);
        b0 = s0;
        Muls(s1, b1, -1.0f, maskFp32);
        Exp(s1, s1, maskFp32);
        Adds(s1, s1, 1.0f, maskFp32);
        Div(s1, one, s1, maskFp32);
        b1 = s1;
        Muls(s0, w0, -1.0f, maskFp32);
        Exp(s0, s0, maskFp32);
        Adds(s0, s0, 1.0f, maskFp32);
        Div(s0, one, s0, maskFp32);
        w0 = s0;
        Muls(s1, w1, -1.0f, maskFp32);
        Exp(s1, s1, maskFp32);
        Adds(s1, s1, 1.0f, maskFp32);
        Div(s1, one, s1, maskFp32);
        w1 = s1;
        if ((flags & GDN2_FLAG_ALLOW_NEG) != 0u) {
            Muls(b0, b0, 2.0f, maskFp32);
            Muls(b1, b1, 2.0f, maskFp32);
        }
    }

    RegTensor<float> e0, e1, z0, z1;
    Mul(e0, b0, k0, maskFp32);
    Mul(e1, b1, k1, maskFp32);
    if ((flags & GDN2_FLAG_STATE_V_FIRST) == 0u) {
        Mul(e0, e0, d0, maskFp32);
        Mul(e1, e1, d1, maskFp32);
    }
    Mul(z0, w0, v0, maskFp32);
    Mul(z1, w1, v1, maskFp32);

    StoreAlign<float, StoreDist::DIST_INTLV_B32>(wq, q0, q1, maskFp32);
    StoreAlign<float, StoreDist::DIST_INTLV_B32>(wk, k0, k1, maskFp32);
    StoreAlign<float, StoreDist::DIST_INTLV_B32>(wa, d0, d1, maskFp32);
    StoreAlign<float, StoreDist::DIST_INTLV_B32>(we, e0, e1, maskFp32);
    StoreAlign<float, StoreDist::DIST_INTLV_B32>(wz, z0, z1, maskFp32);
}

// ---------------------------------------------------------------------------
// K-first recurrence step. State is [K=128, V=128] fp32; one row is one V row.
//   r  = sum_k e_k * S[k, :]                 (e = d * (b * k))
//   dv = z - r
//   S[k, :] = d_k * S[k, :] + k_k * dv
//   o  = sum_k q_k * S[k, :]
// ---------------------------------------------------------------------------
__simd_vf__ inline void Gdn2FmaKFirstVf(
    __ubuf__ float *h_src, __ubuf__ float *h_dst, __ubuf__ float *w_e,
    __ubuf__ float *w_a, __ubuf__ float *w_k, __ubuf__ float *w_q,
    __ubuf__ float *w_z, __ubuf__ float *o_f32)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> r0, r1;
    Duplicate(r0, 0.0f, mask);
    Duplicate(r1, 0.0f, mask);
    for (int32_t ki = 0; ki < GDN2_DIM_U16; ++ki) {
        RegTensor<float> h0, h1, t;
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(h0, h1, h_src + ki * GDN2_DIM_U16);
        Duplicate(t, w_e[ki], mask);
        MulAddDst(r0, h0, t, mask);
        MulAddDst(r1, h1, t, mask);
    }
    RegTensor<float> z0, z1, dv0, dv1;
    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(z0, z1, w_z);
    Sub(dv0, z0, r0, mask);
    Sub(dv1, z1, r1, mask);

    RegTensor<float> o0, o1;
    Duplicate(o0, 0.0f, mask);
    Duplicate(o1, 0.0f, mask);
    for (int32_t ki = 0; ki < GDN2_DIM_U16; ++ki) {
        RegTensor<float> h0, h1, tk, tq;
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(h0, h1, h_src + ki * GDN2_DIM_U16);
        Muls(h0, h0, w_a[ki], mask);
        Muls(h1, h1, w_a[ki], mask);
        Duplicate(tk, w_k[ki], mask);
        MulAddDst(h0, dv0, tk, mask);
        MulAddDst(h1, dv1, tk, mask);
        StoreAlign<float, StoreDist::DIST_INTLV_B32>(h_dst + ki * GDN2_DIM_U16, h0, h1, mask);
        Duplicate(tq, w_q[ki], mask);
        MulAddDst(o0, h0, tq, mask);
        MulAddDst(o1, h1, tq, mask);
    }
    StoreAlign<float, StoreDist::DIST_INTLV_B32>(o_f32, o0, o1, mask);
}

// ---------------------------------------------------------------------------
// V-first recurrence step. State is [V=128, K=128] fp32; one row is one K row.
//   r_v  = sum_k (b_k*k_k) * S[v, k]
//   dv_v = z_v - r_v
//   S[v, :] = d * S[v, :] + k * dv_v
//   o_v  = sum_k q_k * S[v, k]
// ---------------------------------------------------------------------------
__simd_vf__ inline void Gdn2FmaVFirstVf(
    __ubuf__ float *h_src, __ubuf__ float *h_dst, __ubuf__ float *w_e,
    __ubuf__ float *w_a, __ubuf__ float *w_k, __ubuf__ float *w_q,
    __ubuf__ float *w_z, __ubuf__ float *o_f32)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> d0, d1, e0, e1, k0, k1, q0, q1;
    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(d0, d1, w_a);
    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(e0, e1, w_e);
    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(k0, k1, w_k);
    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(q0, q1, w_q);
    Muls(e0, e0, -1.0f, mask);
    Muls(e1, e1, -1.0f, mask);

    UnalignRegForStore outStore;
    __ubuf__ float *outAddr = o_f32;
    for (int32_t j = 0; j < GDN2_DIM_U16; ++j) {
        RegTensor<float> s0, s1, p, red, dv, qq, oo;
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(s0, s1, h_src + j * GDN2_DIM_U16);
        Mul(s0, s0, d0, mask);
        Mul(s1, s1, d1, mask);
        Mul(p, s0, e0, mask);
        MulAddDst(p, s1, e1, mask);
        ReduceSum(red, p, mask);
        Duplicate(dv, red, mask);
        Adds(dv, dv, w_z[j], mask);
        MulAddDst(s0, k0, dv, mask);
        MulAddDst(s1, k1, dv, mask);
        StoreAlign<float, StoreDist::DIST_INTLV_B32>(h_dst + j * GDN2_DIM_U16, s0, s1, mask);
        Mul(qq, s0, q0, mask);
        MulAddDst(qq, s1, q1, mask);
        ReduceSum(oo, qq, mask);
        StoreUnAlign(outAddr, oo, outStore, 1);
    }
    StoreUnAlignPost(outAddr, outStore, 0);
}

// ---------------------------------------------------------------------------
// Kernel: one task = (sequence, value head). The full 128x128 state lives in
// UB (fp32); inputs are streamed token by token, the state is updated in place
// and the output is written back token by token.
// ---------------------------------------------------------------------------
template <typename StateType, typename GateType, typename BwType>
class Gdn2Kernel {
public:
    __aicore__ inline explicit Gdn2Kernel(const RecurrentGdn2TilingData *tilingData)
    {
        batchSize_ = tilingData->batchSize;
        totalTokens_ = tilingData->totalTokens;
        fixedSeqLen_ = tilingData->fixedSeqLen;
        keyHeads_ = tilingData->keyHeads;
        valueHeads_ = tilingData->valueHeads;
        stateSlots_ = tilingData->stateSlots;
        sidxWidth_ = tilingData->sidxWidth;
        vectorCoreNum_ = tilingData->vectorCoreNum;
        taskCount_ = tilingData->taskCount;
        flags_ = tilingData->flags;
        for (uint32_t i = 0; i < GDN2_STRIDE_DIMS; ++i) {
            qStrides_[i] = tilingData->qStrides[i];
            kStrides_[i] = tilingData->kStrides[i];
            vStrides_[i] = tilingData->vStrides[i];
            gStrides_[i] = tilingData->gStrides[i];
            bStrides_[i] = tilingData->bStrides[i];
            wStrides_[i] = tilingData->wStrides[i];
        }
        for (uint32_t i = 0; i < 4; ++i) {
            stateStrides_[i] = tilingData->stateStrides[i];
            stateOutStrides_[i] = tilingData->stateOutStrides[i];
            finalStateStrides_[i] = tilingData->finalStateStrides[i];
        }
        scale_ = tilingData->scale;
        lowerBound_ = tilingData->lowerBound;
        varlen_ = (flags_ & GDN2_FLAG_VARLEN) != 0u;
        hasSidx_ = (flags_ & GDN2_FLAG_HAS_SIDX) != 0u;
        hasAccepted_ = (flags_ & GDN2_FLAG_HAS_ACCEPTED) != 0u;
        stateVFirst_ = (flags_ & GDN2_FLAG_STATE_V_FIRST) != 0u;
        is2dSidx_ = sidxWidth_ > 0u;
        storeFinal_ = ((flags_ & GDN2_FLAG_OUTPUT_FINAL) != 0u) ||
                      ((flags_ & GDN2_FLAG_INPLACE_FINAL) != 0u);
        inplaceFinal_ = (flags_ & GDN2_FLAG_INPLACE_FINAL) != 0u;
    }

    __aicore__ inline void Init(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR g,
                                GM_ADDR b, GM_ADDR w, GM_ADDR initialState,
                                GM_ADDR cuSeqlens, GM_ADDR ssmStateIndices, GM_ADDR aLog,
                                GM_ADDR dtBias, GM_ADDR numAcceptedTokens, GM_ADDR attnOut,
                                GM_ADDR stateOut, GM_ADDR finalStateOut)
    {
        blockIdx_ = GetBlockIdx();
        queryGm_.SetGlobalBuffer((__gm__ bfloat16_t *)query);
        keyGm_.SetGlobalBuffer((__gm__ bfloat16_t *)key);
        valueGm_.SetGlobalBuffer((__gm__ bfloat16_t *)value);
        gGm_.SetGlobalBuffer((__gm__ GateType *)g);
        bGm_.SetGlobalBuffer((__gm__ BwType *)b);
        wGm_.SetGlobalBuffer((__gm__ BwType *)w);
        initStateGm_.SetGlobalBuffer((__gm__ StateType *)initialState);
        cuSeqlens32Gm_.SetGlobalBuffer((__gm__ int32_t *)cuSeqlens);
        cuSeqlens64Gm_.SetGlobalBuffer((__gm__ int64_t *)cuSeqlens);
        sidx32Gm_.SetGlobalBuffer((__gm__ int32_t *)ssmStateIndices);
        sidx64Gm_.SetGlobalBuffer((__gm__ int64_t *)ssmStateIndices);
        accepted32Gm_.SetGlobalBuffer((__gm__ int32_t *)numAcceptedTokens);
        accepted64Gm_.SetGlobalBuffer((__gm__ int64_t *)numAcceptedTokens);
        aLogGm_.SetGlobalBuffer((__gm__ float *)aLog);
        dtBiasAddr_ = dtBias;
        outGm_.SetGlobalBuffer((__gm__ bfloat16_t *)attnOut);
        stateOutGm_.SetGlobalBuffer((__gm__ StateType *)stateOut);
        finalStateGm_.SetGlobalBuffer((__gm__ StateType *)finalStateOut);
        InitBuffers();
    }

    __aicore__ inline void Process()
    {
        for (uint64_t taskIdx = blockIdx_; taskIdx < taskCount_; taskIdx += vectorCoreNum_) {
            const uint64_t batch = taskIdx / valueHeads_;
            const uint64_t hv = taskIdx % valueHeads_;
            const uint64_t qkHead = hv / (valueHeads_ / keyHeads_);
            UpdateSeq(batch);
            if (seqStart_ >= seqEnd_) {
                continue;
            }
            const uint64_t tokenCount = static_cast<uint64_t>(seqEnd_ - seqStart_);
            const uint64_t slotIn = ResolveInitialSlot(batch);
            const float aLog = ReadALog(hv);
            LoadBias(hv);

            LocalTensor<StateType> ioState = StateIoTensor();
            LocalTensor<float> computeState = StateComputeTensor();

            LoadState(ioState, computeState, slotIn, hv);

            for (uint64_t tokenPos = 0; tokenPos < tokenCount; ++tokenPos) {
                const int64_t globalToken = static_cast<int64_t>(seqStart_ + static_cast<int64_t>(tokenPos));
                LoadTokenInputs(batch, static_cast<int64_t>(tokenPos), globalToken, qkHead, hv);
                PipeBarrier<PIPE_ALL>();

                Gdn2PrepVf<GateType, BwType>(
                    (__ubuf__ float *)wq_.GetPhyAddr(), (__ubuf__ float *)wk_.GetPhyAddr(),
                    (__ubuf__ float *)wa_.GetPhyAddr(), (__ubuf__ float *)we_.GetPhyAddr(),
                    (__ubuf__ float *)wz_.GetPhyAddr(),
                    (__ubuf__ bfloat16_t *)qLocal_.GetPhyAddr(),
                    (__ubuf__ bfloat16_t *)kLocal_.GetPhyAddr(),
                    (__ubuf__ bfloat16_t *)vLocal_.GetPhyAddr(),
                    (__ubuf__ GateType *)gLocal_.GetPhyAddr(),
                    (__ubuf__ BwType *)bLocal_.GetPhyAddr(),
                    (__ubuf__ BwType *)wLocal_.GetPhyAddr(),
                    (__ubuf__ float *)biasLocal_.GetPhyAddr(), scale_, aLog, lowerBound_, flags_);
                PipeBarrier<PIPE_V>();

                __ubuf__ float *stateAddr = (__ubuf__ float *)computeState.GetPhyAddr();
                if (stateVFirst_) {
                    Gdn2FmaVFirstVf(stateAddr, stateAddr, (__ubuf__ float *)we_.GetPhyAddr(),
                                    (__ubuf__ float *)wa_.GetPhyAddr(),
                                    (__ubuf__ float *)wk_.GetPhyAddr(),
                                    (__ubuf__ float *)wq_.GetPhyAddr(),
                                    (__ubuf__ float *)wz_.GetPhyAddr(),
                                    (__ubuf__ float *)oF32_.GetPhyAddr());
                } else {
                    Gdn2FmaKFirstVf(stateAddr, stateAddr, (__ubuf__ float *)we_.GetPhyAddr(),
                                    (__ubuf__ float *)wa_.GetPhyAddr(),
                                    (__ubuf__ float *)wk_.GetPhyAddr(),
                                    (__ubuf__ float *)wq_.GetPhyAddr(),
                                    (__ubuf__ float *)wz_.GetPhyAddr(),
                                    (__ubuf__ float *)oF32_.GetPhyAddr());
                }
                PipeBarrier<PIPE_V>();
                Cast(oBf16_, oF32_, RoundMode::CAST_RINT, GDN2_DIM);
                PipeBarrier<PIPE_ALL>();

                const uint64_t outOffset =
                    (static_cast<uint64_t>(globalToken) * valueHeads_ + hv) * GDN2_DIM;
                DataCopyPad(outGm_[outOffset], oBf16_,
                            DataCopyExtParams{1, GDN2_DIM * sizeof(bfloat16_t), 0, 0, 0});

                if (is2dSidx_ && storeFinal_) {
                    const uint64_t slotOut = ReadSidx(batch, static_cast<uint64_t>(tokenPos));
                    StoreState(ioState, computeState, slotOut, hv, false);
                }
                PipeBarrier<PIPE_ALL>();
            }

            if (!is2dSidx_ && storeFinal_) {
                StoreState(ioState, computeState, slotIn, hv, false);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    __aicore__ inline LocalTensor<StateType> StateIoTensor()
    {
        return stateIo_;
    }

    __aicore__ inline LocalTensor<float> StateComputeTensor()
    {
        if constexpr (std::is_same<StateType, float>::value) {
            return stateIo_.template ReinterpretCast<float>();
        } else {
            return stateFp32_;
        }
    }

    __aicore__ inline void InitBuffers()
    {
        uint32_t offset = 0;
        stateIo_ = LocalTensor<StateType>(TPosition::VECCALC, offset, GDN2_STATE_ELEMS);
        offset += GDN2_STATE_ELEMS * sizeof(StateType);
        if constexpr (!std::is_same<StateType, float>::value) {
            stateFp32_ = LocalTensor<float>(TPosition::VECCALC, offset, GDN2_STATE_ELEMS);
            offset += GDN2_STATE_ELEMS * sizeof(float);
        }
        qLocal_ = LocalTensor<bfloat16_t>(TPosition::VECCALC, offset, GDN2_DIM);
        offset += GDN2_DIM * sizeof(bfloat16_t);
        kLocal_ = LocalTensor<bfloat16_t>(TPosition::VECCALC, offset, GDN2_DIM);
        offset += GDN2_DIM * sizeof(bfloat16_t);
        vLocal_ = LocalTensor<bfloat16_t>(TPosition::VECCALC, offset, GDN2_DIM);
        offset += GDN2_DIM * sizeof(bfloat16_t);
        gLocal_ = LocalTensor<GateType>(TPosition::VECCALC, offset, GDN2_DIM);
        offset += GDN2_DIM * sizeof(GateType);
        bLocal_ = LocalTensor<BwType>(TPosition::VECCALC, offset, GDN2_DIM);
        offset += GDN2_DIM * sizeof(BwType);
        wLocal_ = LocalTensor<BwType>(TPosition::VECCALC, offset, GDN2_DIM);
        offset += GDN2_DIM * sizeof(BwType);
        oBf16_ = LocalTensor<bfloat16_t>(TPosition::VECCALC, offset, GDN2_DIM);
        offset += GDN2_DIM * sizeof(bfloat16_t);
        biasLocal_ = LocalTensor<float>(TPosition::VECCALC, offset, GDN2_DIM);
        offset += GDN2_DIM * sizeof(float);
        biasRaw_ = LocalTensor<bfloat16_t>(TPosition::VECCALC, offset, GDN2_DIM);
        offset += GDN2_DIM * sizeof(bfloat16_t);
        oF32_ = LocalTensor<float>(TPosition::VECCALC, offset, GDN2_DIM);
        offset += GDN2_DIM * sizeof(float);
        wq_ = LocalTensor<float>(TPosition::VECCALC, offset, GDN2_DIM);
        offset += GDN2_DIM * sizeof(float);
        wk_ = LocalTensor<float>(TPosition::VECCALC, offset, GDN2_DIM);
        offset += GDN2_DIM * sizeof(float);
        wa_ = LocalTensor<float>(TPosition::VECCALC, offset, GDN2_DIM);
        offset += GDN2_DIM * sizeof(float);
        we_ = LocalTensor<float>(TPosition::VECCALC, offset, GDN2_DIM);
        offset += GDN2_DIM * sizeof(float);
        wz_ = LocalTensor<float>(TPosition::VECCALC, offset, GDN2_DIM);
        offset += GDN2_DIM * sizeof(float);
    }

    __aicore__ inline void UpdateSeq(uint64_t batch)
    {
        if (batch == seqBatch_ && seqValid_) {
            return;
        }
        seqBatch_ = batch;
        seqValid_ = true;
        if (!varlen_) {
            seqStart_ = static_cast<int64_t>(batch * fixedSeqLen_);
            seqEnd_ = seqStart_ + static_cast<int64_t>(fixedSeqLen_);
            return;
        }
        seqStart_ = ReadCuSeqLen(batch);
        seqEnd_ = ReadCuSeqLen(batch + 1);
        if (seqStart_ < 0) {
            seqStart_ = 0;
        }
        if (seqEnd_ > static_cast<int64_t>(totalTokens_)) {
            seqEnd_ = static_cast<int64_t>(totalTokens_);
        }
        if (seqEnd_ < seqStart_) {
            seqEnd_ = seqStart_;
        }
    }

    __aicore__ inline int64_t ReadCuSeqLen(uint64_t index) const
    {
        if ((flags_ & GDN2_FLAG_CU_INT64) != 0u) {
            return cuSeqlens64Gm_.GetValue(index);
        }
        return static_cast<int64_t>(cuSeqlens32Gm_.GetValue(index));
    }

    __aicore__ inline uint64_t ReadSidx(uint64_t batch, uint64_t tokenPos) const
    {
        uint64_t idx = 0;
        if (is2dSidx_) {
            idx = batch * static_cast<uint64_t>(sidxWidth_) + tokenPos;
        } else {
            idx = batch;
        }
        int64_t slot = 0;
        if ((flags_ & GDN2_FLAG_SIDX_INT64) != 0u) {
            slot = sidx64Gm_.GetValue(idx);
        } else {
            slot = static_cast<int64_t>(sidx32Gm_.GetValue(idx));
        }
        const int64_t maxSlot = static_cast<int64_t>(stateSlots_);
        if (slot < 0) {
            slot = 0;
        }
        if (slot >= maxSlot) {
            slot = maxSlot > 0 ? maxSlot - 1 : 0;
        }
        return static_cast<uint64_t>(slot);
    }

    __aicore__ inline uint64_t ResolveInitialSlot(uint64_t batch) const
    {
        if (!hasSidx_) {
            return batch < stateSlots_ ? batch : (stateSlots_ > 0 ? stateSlots_ - 1 : 0);
        }
        if (!is2dSidx_) {
            return ReadSidx(batch, 0);
        }
        uint64_t initPos = 0;
        if (hasAccepted_) {
            int64_t accepted = 0;
            if ((flags_ & GDN2_FLAG_ACCEPTED_INT64) != 0u) {
                accepted = accepted64Gm_.GetValue(batch);
            } else {
                accepted = static_cast<int64_t>(accepted32Gm_.GetValue(batch));
            }
            initPos = accepted > 0 ? static_cast<uint64_t>(accepted - 1) : 0;
        }
        return ReadSidx(batch, initPos);
    }

    __aicore__ inline float ReadALog(uint64_t hv) const
    {
        if ((flags_ & GDN2_FLAG_HAS_A_LOG) == 0u) {
            return 0.0f;
        }
        return aLogGm_.GetValue(hv);
    }

    __aicore__ inline void LoadBias(uint64_t hv)
    {
        if ((flags_ & GDN2_FLAG_HAS_DT_BIAS) == 0u) {
            return;
        }
        const uint64_t off = hv * GDN2_DIM;
        if ((flags_ & GDN2_FLAG_DT_BIAS_BF16) != 0u) {
            GlobalTensor<bfloat16_t> biasBf16;
            biasBf16.SetGlobalBuffer((__gm__ bfloat16_t *)dtBiasAddr_);
            DataCopyPad(biasRaw_, biasBf16[off],
                        DataCopyExtParams{1, GDN2_DIM * sizeof(bfloat16_t), 0, 0, 0},
                        DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
            Cast(biasLocal_, biasRaw_, RoundMode::CAST_NONE, GDN2_DIM);
        } else {
            GlobalTensor<float> biasF32;
            biasF32.SetGlobalBuffer((__gm__ float *)dtBiasAddr_);
            DataCopyPad(biasLocal_, biasF32[off],
                        DataCopyExtParams{1, GDN2_DIM * sizeof(float), 0, 0, 0},
                        DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void LoadTokenInputs(uint64_t batch, int64_t tokenPos, int64_t globalToken,
                                           uint64_t qkHead, uint64_t hv)
    {
        const uint64_t qOff = InputOffset(qStrides_, batch, tokenPos, globalToken, qkHead);
        const uint64_t kOff = InputOffset(kStrides_, batch, tokenPos, globalToken, qkHead);
        const uint64_t vOff = InputOffset(vStrides_, batch, tokenPos, globalToken, hv);
        const uint64_t gOff = InputOffset(gStrides_, batch, tokenPos, globalToken, hv);
        const uint64_t bOff = InputOffset(bStrides_, batch, tokenPos, globalToken, hv);
        const uint64_t wOff = InputOffset(wStrides_, batch, tokenPos, globalToken, hv);
        const DataCopyPadExtParams<bfloat16_t> padQkv{false, 0, 0, 0};
        DataCopyPad(qLocal_, queryGm_[qOff],
                    DataCopyExtParams{1, GDN2_DIM * sizeof(bfloat16_t), 0, 0, 0}, padQkv);
        DataCopyPad(kLocal_, keyGm_[kOff],
                    DataCopyExtParams{1, GDN2_DIM * sizeof(bfloat16_t), 0, 0, 0}, padQkv);
        DataCopyPad(vLocal_, valueGm_[vOff],
                    DataCopyExtParams{1, GDN2_DIM * sizeof(bfloat16_t), 0, 0, 0}, padQkv);
        const DataCopyPadExtParams<GateType> padGate{false, 0, 0, 0};
        DataCopyPad(gLocal_, gGm_[gOff],
                    DataCopyExtParams{1, GDN2_DIM * sizeof(GateType), 0, 0, 0}, padGate);
        const DataCopyPadExtParams<BwType> padBw{false, 0, 0, 0};
        DataCopyPad(bLocal_, bGm_[bOff],
                    DataCopyExtParams{1, GDN2_DIM * sizeof(BwType), 0, 0, 0}, padBw);
        DataCopyPad(wLocal_, wGm_[wOff],
                    DataCopyExtParams{1, GDN2_DIM * sizeof(BwType), 0, 0, 0}, padBw);
    }

    __aicore__ inline uint64_t InputOffset(const uint64_t *strides, uint64_t batch,
                                           int64_t tokenPos, int64_t globalToken, uint64_t head) const
    {
        if (varlen_) {
            return static_cast<uint64_t>(globalToken) * strides[1] + head * strides[2];
        }
        return batch * strides[0] + static_cast<uint64_t>(tokenPos) * strides[1] + head * strides[2];
    }

    __aicore__ inline uint64_t StateOffset(const uint64_t *st, uint64_t slot, uint64_t hv) const
    {
        return slot * st[0] + hv * st[1];
    }

    __aicore__ inline void LoadState(const LocalTensor<StateType> &ioState,
                                     const LocalTensor<float> &computeState, uint64_t slot, uint64_t hv)
    {
        const uint64_t off = StateOffset(stateStrides_, slot, hv);
        const DataCopyExtParams params{
            static_cast<uint16_t>(GDN2_DIM),
            static_cast<uint32_t>(GDN2_DIM * sizeof(StateType)),
            0,
            static_cast<uint32_t>((stateStrides_[2] - GDN2_DIM) * sizeof(StateType)),
            0};
        const DataCopyPadExtParams<StateType> pad{false, 0, 0, static_cast<StateType>(0)};
        DataCopyPad(ioState, initStateGm_[off], params, pad);
        PipeBarrier<PIPE_ALL>();
        if constexpr (!std::is_same<StateType, float>::value) {
            Cast(computeState, ioState, RoundMode::CAST_NONE, GDN2_STATE_ELEMS);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void StoreState(const LocalTensor<StateType> &ioState,
                                      const LocalTensor<float> &computeState, uint64_t slot,
                                      uint64_t hv, bool inplace)
    {
        (void)inplace;
        if constexpr (!std::is_same<StateType, float>::value) {
            Cast(ioState, computeState, RoundMode::CAST_RINT, GDN2_STATE_ELEMS);
            PipeBarrier<PIPE_ALL>();
        }
        if (inplaceFinal_) {
            const uint64_t off = StateOffset(stateOutStrides_, slot, hv);
            const DataCopyExtParams params{
                static_cast<uint16_t>(GDN2_DIM),
                static_cast<uint32_t>(GDN2_DIM * sizeof(StateType)),
                static_cast<uint32_t>((stateOutStrides_[2] - GDN2_DIM) * sizeof(StateType)),
                0,
                0};
            DataCopyPad(stateOutGm_[off], ioState, params);
        } else {
            const uint64_t off = StateOffset(finalStateStrides_, slot, hv);
            const DataCopyExtParams params{
                static_cast<uint16_t>(GDN2_DIM),
                static_cast<uint32_t>(GDN2_DIM * sizeof(StateType)),
                static_cast<uint32_t>((finalStateStrides_[2] - GDN2_DIM) * sizeof(StateType)),
                0,
                0};
            DataCopyPad(finalStateGm_[off], ioState, params);
        }
    }

    GlobalTensor<bfloat16_t> queryGm_;
    GlobalTensor<bfloat16_t> keyGm_;
    GlobalTensor<bfloat16_t> valueGm_;
    GlobalTensor<GateType> gGm_;
    GlobalTensor<BwType> bGm_;
    GlobalTensor<BwType> wGm_;
    GlobalTensor<StateType> initStateGm_;
    GlobalTensor<int32_t> cuSeqlens32Gm_;
    GlobalTensor<int64_t> cuSeqlens64Gm_;
    GlobalTensor<int32_t> sidx32Gm_;
    GlobalTensor<int64_t> sidx64Gm_;
    GlobalTensor<int32_t> accepted32Gm_;
    GlobalTensor<int64_t> accepted64Gm_;
    GlobalTensor<float> aLogGm_;
    GM_ADDR dtBiasAddr_ = nullptr;
    GlobalTensor<bfloat16_t> outGm_;
    GlobalTensor<StateType> stateOutGm_;
    GlobalTensor<StateType> finalStateGm_;

    LocalTensor<StateType> stateIo_;
    LocalTensor<float> stateFp32_;
    LocalTensor<bfloat16_t> qLocal_;
    LocalTensor<bfloat16_t> kLocal_;
    LocalTensor<bfloat16_t> vLocal_;
    LocalTensor<GateType> gLocal_;
    LocalTensor<BwType> bLocal_;
    LocalTensor<BwType> wLocal_;
    LocalTensor<bfloat16_t> oBf16_;
    LocalTensor<float> biasLocal_;
    LocalTensor<bfloat16_t> biasRaw_;
    LocalTensor<float> oF32_;
    LocalTensor<float> wq_;
    LocalTensor<float> wk_;
    LocalTensor<float> wa_;
    LocalTensor<float> we_;
    LocalTensor<float> wz_;

    uint32_t batchSize_;
    uint32_t totalTokens_;
    uint32_t fixedSeqLen_;
    uint32_t keyHeads_;
    uint32_t valueHeads_;
    uint32_t stateSlots_;
    uint32_t sidxWidth_;
    uint32_t vectorCoreNum_;
    uint32_t taskCount_;
    uint32_t flags_;
    uint64_t qStrides_[GDN2_STRIDE_DIMS];
    uint64_t kStrides_[GDN2_STRIDE_DIMS];
    uint64_t vStrides_[GDN2_STRIDE_DIMS];
    uint64_t gStrides_[GDN2_STRIDE_DIMS];
    uint64_t bStrides_[GDN2_STRIDE_DIMS];
    uint64_t wStrides_[GDN2_STRIDE_DIMS];
    uint64_t stateStrides_[4];
    uint64_t stateOutStrides_[4];
    uint64_t finalStateStrides_[4];
    float scale_;
    float lowerBound_;
    bool varlen_;
    bool hasSidx_;
    bool hasAccepted_;
    bool stateVFirst_;
    bool is2dSidx_;
    bool storeFinal_;
    bool inplaceFinal_;
    uint64_t blockIdx_;
    uint64_t seqBatch_;
    int64_t seqStart_;
    int64_t seqEnd_;
    bool seqValid_ = false;
};

} // namespace RecurrentGdn2

#endif // RECURRENT_GDN2_ARCH35_H
