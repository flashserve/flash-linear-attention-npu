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
constexpr uint32_t GDN2_BT = 4;
constexpr uint32_t GDN2_STATE_BANKS = 3;
constexpr uint32_t GDN2_ALOG_UB_MAX = 512;

// Compile-time 512B-aligned helper for flat UB layout
__aicore__ constexpr uint32_t Gdn2Align512(uint32_t x)
{
    return (x + 511u) & ~511u;
}

constexpr CastTrait GDN2_B16_TO_FP32_ZERO = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING,
                                             RoundMode::CAST_NONE};
constexpr CastTrait GDN2_B16_TO_FP32_ONE = {RegLayout::ONE, SatMode::SAT, MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};

// ---------------------------------------------------------------------------
// Branchless (__simd_vf__, 100% if constexpr) per-block preprocessing VFs:
// 1. Gdn2PrepQkVf:   q/k bf16->fp32, optional L2Norm (2-way q||k interleaved),
//                    scale, store wq/wk over bi in [0, cur_bt).
// 2. Gdn2PrepGateVf: g -> log decay -> alpha = exp(g_hat) over bi in [0, cur_bt),
//                    hoisting bias load & exp(aLog) outside the token loop,
//                    2-way g0||g1 interleaved for dual-issue.
// 3. Gdn2PrepBwEzVf: v/b/w -> optional sigmoid (4-way b0||b1||w0||w1 interleaved),
//                    e = b*k (* alpha if K-first), z = w*v over bi in [0, cur_bt).
// ---------------------------------------------------------------------------
template <bool QkL2Norm>
__simd_vf__ inline void Gdn2PrepQkVf(
    __ubuf__ float * __restrict__ wq, __ubuf__ float * __restrict__ wk,
    __ubuf__ bfloat16_t * __restrict__ qRaw, __ubuf__ bfloat16_t * __restrict__ kRaw,
    float scale, int32_t cur_bt)
{
    MaskReg maskFp32 = CreateMask<float, MaskPattern::ALL>();
    MaskReg maskB16 = CreateMask<half, MaskPattern::ALL>();
    MaskReg maskFirst = CreateMask<float, MaskPattern::VL1>();

    RegTensor<float> one;
    if constexpr (QkL2Norm) {
        Duplicate(one, 1.0f, maskFp32);
    }

    for (int32_t bi = 0; bi < cur_bt; ++bi) {
        const int32_t off = bi * 128;
        RegTensor<bfloat16_t> qPacked, kPacked;
        RegTensor<float> q0, q1, k0, k1;
        LoadAlign<bfloat16_t, LoadDist::DIST_NORM>(qPacked, qRaw + off);
        LoadAlign<bfloat16_t, LoadDist::DIST_NORM>(kPacked, kRaw + off);
        Cast<float, bfloat16_t, GDN2_B16_TO_FP32_ZERO>(q0, qPacked, maskB16);
        Cast<float, bfloat16_t, GDN2_B16_TO_FP32_ONE>(q1, qPacked, maskB16);
        Cast<float, bfloat16_t, GDN2_B16_TO_FP32_ZERO>(k0, kPacked, maskB16);
        Cast<float, bfloat16_t, GDN2_B16_TO_FP32_ONE>(k1, kPacked, maskB16);

        if constexpr (QkL2Norm) {
            RegTensor<float> qd0, qd1, kd0, kd1, qw, kw, qn, kn, qi, ki, qib, kib;
            Mul(qd0, q0, q0, maskFp32);
            Mul(kd0, k0, k0, maskFp32);
            Mul(qd1, q1, q1, maskFp32);
            Mul(kd1, k1, k1, maskFp32);
            Add(qw, qd0, qd1, maskFp32);
            Add(kw, kd0, kd1, maskFp32);
            ReduceSum(qn, qw, maskFp32);
            ReduceSum(kn, kw, maskFp32);
            Adds(qn, qn, 1.0e-6f, maskFirst);
            Adds(kn, kn, 1.0e-6f, maskFirst);
            Sqrt(qn, qn, maskFirst);
            Sqrt(kn, kn, maskFirst);
            Div(qi, one, qn, maskFirst);
            Div(ki, one, kn, maskFirst);
            Duplicate(qib, qi, maskFp32);
            Duplicate(kib, ki, maskFp32);
            Mul(q0, q0, qib, maskFp32);
            Mul(k0, k0, kib, maskFp32);
            Mul(q1, q1, qib, maskFp32);
            Mul(k1, k1, kib, maskFp32);
        }
        Muls(q0, q0, scale, maskFp32);
        Muls(q1, q1, scale, maskFp32);
        StoreAlign<float, StoreDist::DIST_INTLV_B32>(wq + off, q0, q1, maskFp32);
        StoreAlign<float, StoreDist::DIST_INTLV_B32>(wk + off, k0, k1, maskFp32);
    }
}

// GateMode: 0 = raw g (no fused gate), 1 = softplus, 2 = lower_bound sigmoid
template <typename GateT, uint32_t GateMode, bool HasBias, bool HasALog>
__simd_vf__ inline void Gdn2PrepGateVf(
    __ubuf__ float * __restrict__ wa, __ubuf__ GateT * __restrict__ gRaw,
    __ubuf__ float * __restrict__ biasRaw, float aLog, float lb, int32_t cur_bt)
{
    MaskReg maskFp32 = CreateMask<float, MaskPattern::ALL>();
    MaskReg maskB16 = CreateMask<half, MaskPattern::ALL>();

    RegTensor<float> one, zero, aVec, bias0, bias1;
    if constexpr (GateMode == 2u) {
        Duplicate(one, 1.0f, maskFp32);
    }
    if constexpr (GateMode == 1u) {
        Duplicate(zero, 0.0f, maskFp32);
    }
    if constexpr (GateMode != 0u) {
        if constexpr (HasBias) {
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(bias0, bias1, biasRaw);
        }
        if constexpr (HasALog) {
            Duplicate(aVec, aLog, maskFp32);
            Exp(aVec, aVec, maskFp32);
        } else {
            Duplicate(aVec, 1.0f, maskFp32);
        }
    }

    for (int32_t bi = 0; bi < cur_bt; ++bi) {
        const int32_t off = bi * 128;
        RegTensor<float> g0, g1;
        if constexpr (std::is_same<GateT, float>::value) {
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(g0, g1, gRaw + off);
        } else {
            RegTensor<GateT> gPacked;
            LoadAlign<GateT, LoadDist::DIST_NORM>(gPacked, gRaw + off);
            Cast<float, GateT, GDN2_B16_TO_FP32_ZERO>(g0, gPacked, maskB16);
            Cast<float, GateT, GDN2_B16_TO_FP32_ONE>(g1, gPacked, maskB16);
        }

        if constexpr (GateMode != 0u) {
            if constexpr (HasBias) {
                Add(g0, g0, bias0, maskFp32);
                Add(g1, g1, bias1, maskFp32);
            }
            if constexpr (GateMode == 2u) {
                RegTensor<float> s0, s1;
                Muls(s0, g0, -1.0f, maskFp32);
                Muls(s1, g1, -1.0f, maskFp32);
                Mul(s0, s0, aVec, maskFp32);
                Mul(s1, s1, aVec, maskFp32);
                Exp(s0, s0, maskFp32);
                Exp(s1, s1, maskFp32);
                Adds(s0, s0, 1.0f, maskFp32);
                Adds(s1, s1, 1.0f, maskFp32);
                Div(s0, one, s0, maskFp32);
                Div(s1, one, s1, maskFp32);
                Muls(g0, s0, lb, maskFp32);
                Muls(g1, s1, lb, maskFp32);
            } else {
                // softplus(x) = max(x, 0) + ln(1 + exp(-|x|)), 2-way interleaved
                RegTensor<float> sp0, sp1, t0, t1;
                Abs(t0, g0, maskFp32);
                Abs(t1, g1, maskFp32);
                Muls(t0, t0, -1.0f, maskFp32);
                Muls(t1, t1, -1.0f, maskFp32);
                Exp(t0, t0, maskFp32);
                Exp(t1, t1, maskFp32);
                Adds(t0, t0, 1.0f, maskFp32);
                Adds(t1, t1, 1.0f, maskFp32);
                Ln(t0, t0, maskFp32);
                Ln(t1, t1, maskFp32);
                Max(sp0, g0, zero, maskFp32);
                Max(sp1, g1, zero, maskFp32);
                Add(sp0, sp0, t0, maskFp32);
                Add(sp1, sp1, t1, maskFp32);
                Mul(g0, aVec, sp0, maskFp32);
                Mul(g1, aVec, sp1, maskFp32);
                Muls(g0, g0, -1.0f, maskFp32);
                Muls(g1, g1, -1.0f, maskFp32);
            }
        }
        RegTensor<float> d0, d1;
        Exp(d0, g0, maskFp32);
        Exp(d1, g1, maskFp32);
        StoreAlign<float, StoreDist::DIST_INTLV_B32>(wa + off, d0, d1, maskFp32);
    }
}

// BwMode: 0 = raw b/w, 1 = sigmoid, 2 = sigmoid + 2*b (allow_neg_eigval)
template <typename BwT, uint32_t BwMode, bool StateVFirst>
__simd_vf__ inline void Gdn2PrepBwEzVf(
    __ubuf__ float * __restrict__ we, __ubuf__ float * __restrict__ wz,
    __ubuf__ bfloat16_t * __restrict__ vRaw, __ubuf__ BwT * __restrict__ bRaw,
    __ubuf__ BwT * __restrict__ wRaw, __ubuf__ float * __restrict__ wk,
    __ubuf__ float * __restrict__ wa, int32_t cur_bt)
{
    MaskReg maskFp32 = CreateMask<float, MaskPattern::ALL>();
    MaskReg maskB16 = CreateMask<half, MaskPattern::ALL>();

    RegTensor<float> one;
    if constexpr (BwMode != 0u) {
        Duplicate(one, 1.0f, maskFp32);
    }

    for (int32_t bi = 0; bi < cur_bt; ++bi) {
        const int32_t off = bi * 128;
        RegTensor<float> b0, b1, w0, w1, v0, v1, k0, k1;
        RegTensor<bfloat16_t> vPacked;
        if constexpr (std::is_same<BwT, float>::value) {
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(b0, b1, bRaw + off);
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(w0, w1, wRaw + off);
        } else {
            RegTensor<BwT> bPacked, wPacked;
            LoadAlign<BwT, LoadDist::DIST_NORM>(bPacked, bRaw + off);
            LoadAlign<BwT, LoadDist::DIST_NORM>(wPacked, wRaw + off);
            Cast<float, BwT, GDN2_B16_TO_FP32_ZERO>(b0, bPacked, maskB16);
            Cast<float, BwT, GDN2_B16_TO_FP32_ONE>(b1, bPacked, maskB16);
            Cast<float, BwT, GDN2_B16_TO_FP32_ZERO>(w0, wPacked, maskB16);
            Cast<float, BwT, GDN2_B16_TO_FP32_ONE>(w1, wPacked, maskB16);
        }
        LoadAlign<bfloat16_t, LoadDist::DIST_NORM>(vPacked, vRaw + off);
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(k0, k1, wk + off);

        if constexpr (BwMode != 0u) {
            // 4-way b0||b1||w0||w1 interleaved sigmoid + v Cast for dual-issue
            Muls(b0, b0, -1.0f, maskFp32);
            Muls(b1, b1, -1.0f, maskFp32);
            Muls(w0, w0, -1.0f, maskFp32);
            Muls(w1, w1, -1.0f, maskFp32);
            Exp(b0, b0, maskFp32);
            Exp(b1, b1, maskFp32);
            Exp(w0, w0, maskFp32);
            Exp(w1, w1, maskFp32);
            Adds(b0, b0, 1.0f, maskFp32);
            Adds(b1, b1, 1.0f, maskFp32);
            Adds(w0, w0, 1.0f, maskFp32);
            Adds(w1, w1, 1.0f, maskFp32);
            Cast<float, bfloat16_t, GDN2_B16_TO_FP32_ZERO>(v0, vPacked, maskB16);
            Cast<float, bfloat16_t, GDN2_B16_TO_FP32_ONE>(v1, vPacked, maskB16);
            Div(b0, one, b0, maskFp32);
            Div(b1, one, b1, maskFp32);
            Div(w0, one, w0, maskFp32);
            Div(w1, one, w1, maskFp32);
            if constexpr (BwMode == 2u) {
                Muls(b0, b0, 2.0f, maskFp32);
                Muls(b1, b1, 2.0f, maskFp32);
            }
        } else {
            Cast<float, bfloat16_t, GDN2_B16_TO_FP32_ZERO>(v0, vPacked, maskB16);
            Cast<float, bfloat16_t, GDN2_B16_TO_FP32_ONE>(v1, vPacked, maskB16);
        }

        RegTensor<float> e0, e1, z0, z1;
        Mul(e0, b0, k0, maskFp32);
        Mul(z0, w0, v0, maskFp32);
        Mul(e1, b1, k1, maskFp32);
        Mul(z1, w1, v1, maskFp32);
        if constexpr (!StateVFirst) {
            RegTensor<float> d0, d1;
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(d0, d1, wa + off);
            Mul(e0, e0, d0, maskFp32);
            Mul(e1, e1, d1, maskFp32);
        }
        StoreAlign<float, StoreDist::DIST_INTLV_B32>(we + off, e0, e1, maskFp32);
        StoreAlign<float, StoreDist::DIST_INTLV_B32>(wz + off, z0, z1, maskFp32);
    }
}

// ---------------------------------------------------------------------------
// Single-VF fused preprocessing for the hot production path:
//   QkL2Norm=true, GateMode=1 (softplus), HasBias=true, HasALog=true, BwMode=1 (sigmoid).
// Eliminates 2 VF launches, 2 internal PipeBarriers, and 4 UB reloads/token (wk & wa stay
// live in registers across e = b * k (* d)). Uses compact hardware RVECLP (no 4x unroll)
// to stay within A5 16 KB AIV ICache budget (12 KB soft limit).
// ---------------------------------------------------------------------------
template <typename GateT, typename BwT, bool StateVFirst, bool ReuseQk>
__simd_vf__ inline void Gdn2PrepFusedFastVf(
    __ubuf__ float * __restrict__ wq, __ubuf__ float * __restrict__ wk,
    __ubuf__ float * __restrict__ wa, __ubuf__ float * __restrict__ we,
    __ubuf__ float * __restrict__ wz,
    __ubuf__ bfloat16_t * __restrict__ qRaw, __ubuf__ bfloat16_t * __restrict__ kRaw,
    __ubuf__ bfloat16_t * __restrict__ vRaw, __ubuf__ GateT * __restrict__ gRaw,
    __ubuf__ BwT * __restrict__ bRaw, __ubuf__ BwT * __restrict__ wRaw,
    __ubuf__ float * __restrict__ biasRaw, float scale, float aLog, int32_t cur_bt)
{
    MaskReg maskFp32 = CreateMask<float, MaskPattern::ALL>();
    MaskReg maskB16 = CreateMask<half, MaskPattern::ALL>();
    MaskReg maskFirst = CreateMask<float, MaskPattern::VL1>();

    RegTensor<float> one, zero, negAVec, bias0, bias1;
    Duplicate(one, 1.0f, maskFp32);
    Duplicate(zero, 0.0f, maskFp32);
    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(bias0, bias1, biasRaw);
    Duplicate(negAVec, aLog, maskFp32);
    Exp(negAVec, negAVec, maskFp32);
    Muls(negAVec, negAVec, -1.0f, maskFp32);

    for (int32_t bi = 0; bi < cur_bt; ++bi) {
        const int32_t off = bi * 128;

        // 1) Q / K: bf16 -> fp32, 2-way L2Norm, scale q; keep k0, k1 live in registers
        RegTensor<float> k0, k1;
        if constexpr (!ReuseQk) {
            RegTensor<bfloat16_t> qPacked, kPacked;
            RegTensor<float> q0, q1;
            LoadAlign<bfloat16_t, LoadDist::DIST_NORM>(qPacked, qRaw + off);
            LoadAlign<bfloat16_t, LoadDist::DIST_NORM>(kPacked, kRaw + off);
            Cast<float, bfloat16_t, GDN2_B16_TO_FP32_ZERO>(q0, qPacked, maskB16);
            Cast<float, bfloat16_t, GDN2_B16_TO_FP32_ONE>(q1, qPacked, maskB16);
            Cast<float, bfloat16_t, GDN2_B16_TO_FP32_ZERO>(k0, kPacked, maskB16);
            Cast<float, bfloat16_t, GDN2_B16_TO_FP32_ONE>(k1, kPacked, maskB16);
            {
                RegTensor<float> qd0, qd1, kd0, kd1, qw, kw, qn, kn, qi, ki, qib, kib;
                Mul(qd0, q0, q0, maskFp32);
                Mul(kd0, k0, k0, maskFp32);
                Mul(qd1, q1, q1, maskFp32);
                Mul(kd1, k1, k1, maskFp32);
                Add(qw, qd0, qd1, maskFp32);
                Add(kw, kd0, kd1, maskFp32);
                ReduceSum(qn, qw, maskFp32);
                ReduceSum(kn, kw, maskFp32);
                Adds(qn, qn, 1.0e-6f, maskFirst);
                Adds(kn, kn, 1.0e-6f, maskFirst);
                Sqrt(qn, qn, maskFirst);
                Sqrt(kn, kn, maskFirst);
                Div(qi, one, qn, maskFirst);
                Div(ki, one, kn, maskFirst);
                Duplicate(qib, qi, maskFp32);
                Duplicate(kib, ki, maskFp32);
                Mul(q0, q0, qib, maskFp32);
                Mul(k0, k0, kib, maskFp32);
                Mul(q1, q1, qib, maskFp32);
                Mul(k1, k1, kib, maskFp32);
            }
            Muls(q0, q0, scale, maskFp32);
            Muls(q1, q1, scale, maskFp32);
            StoreAlign<float, StoreDist::DIST_INTLV_B32>(wq + off, q0, q1, maskFp32);
            StoreAlign<float, StoreDist::DIST_INTLV_B32>(wk + off, k0, k1, maskFp32);
        } else {
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(k0, k1, wk + off);
        }

        // 2) Gate: g + bias -> softplus -> * (-exp(aLog)) -> exp; keep d0, d1 live in registers
        RegTensor<float> d0, d1;
        {
            RegTensor<float> g0, g1, sp0, sp1, t0, t1;
            if constexpr (std::is_same<GateT, float>::value) {
                LoadAlign<float, LoadDist::DIST_DINTLV_B32>(g0, g1, gRaw + off);
            } else {
                RegTensor<GateT> gPacked;
                LoadAlign<GateT, LoadDist::DIST_NORM>(gPacked, gRaw + off);
                Cast<float, GateT, GDN2_B16_TO_FP32_ZERO>(g0, gPacked, maskB16);
                Cast<float, GateT, GDN2_B16_TO_FP32_ONE>(g1, gPacked, maskB16);
            }
            Add(g0, g0, bias0, maskFp32);
            Add(g1, g1, bias1, maskFp32);
            Abs(t0, g0, maskFp32);
            Abs(t1, g1, maskFp32);
            Muls(t0, t0, -1.0f, maskFp32);
            Muls(t1, t1, -1.0f, maskFp32);
            Exp(t0, t0, maskFp32);
            Exp(t1, t1, maskFp32);
            Adds(t0, t0, 1.0f, maskFp32);
            Adds(t1, t1, 1.0f, maskFp32);
            Ln(t0, t0, maskFp32);
            Ln(t1, t1, maskFp32);
            Max(sp0, g0, zero, maskFp32);
            Max(sp1, g1, zero, maskFp32);
            Add(sp0, sp0, t0, maskFp32);
            Add(sp1, sp1, t1, maskFp32);
            Mul(g0, negAVec, sp0, maskFp32);
            Mul(g1, negAVec, sp1, maskFp32);
            Exp(d0, g0, maskFp32);
            Exp(d1, g1, maskFp32);
            StoreAlign<float, StoreDist::DIST_INTLV_B32>(wa + off, d0, d1, maskFp32);
        }

        // 3) B/W/V: 4-way sigmoid + v Cast, then e = b * k (* d if K-first), z = w * v
        {
            RegTensor<float> b0, b1, w0, w1, v0, v1, e0, e1, z0, z1;
            RegTensor<bfloat16_t> vPacked;
            if constexpr (std::is_same<BwT, float>::value) {
                LoadAlign<float, LoadDist::DIST_DINTLV_B32>(b0, b1, bRaw + off);
                LoadAlign<float, LoadDist::DIST_DINTLV_B32>(w0, w1, wRaw + off);
            } else {
                RegTensor<BwT> bPacked, wPacked;
                LoadAlign<BwT, LoadDist::DIST_NORM>(bPacked, bRaw + off);
                LoadAlign<BwT, LoadDist::DIST_NORM>(wPacked, wRaw + off);
                Cast<float, BwT, GDN2_B16_TO_FP32_ZERO>(b0, bPacked, maskB16);
                Cast<float, BwT, GDN2_B16_TO_FP32_ONE>(b1, bPacked, maskB16);
                Cast<float, BwT, GDN2_B16_TO_FP32_ZERO>(w0, wPacked, maskB16);
                Cast<float, BwT, GDN2_B16_TO_FP32_ONE>(w1, wPacked, maskB16);
            }
            LoadAlign<bfloat16_t, LoadDist::DIST_NORM>(vPacked, vRaw + off);
            Muls(b0, b0, -1.0f, maskFp32);
            Muls(b1, b1, -1.0f, maskFp32);
            Muls(w0, w0, -1.0f, maskFp32);
            Muls(w1, w1, -1.0f, maskFp32);
            Exp(b0, b0, maskFp32);
            Exp(b1, b1, maskFp32);
            Exp(w0, w0, maskFp32);
            Exp(w1, w1, maskFp32);
            Adds(b0, b0, 1.0f, maskFp32);
            Adds(b1, b1, 1.0f, maskFp32);
            Adds(w0, w0, 1.0f, maskFp32);
            Adds(w1, w1, 1.0f, maskFp32);
            Cast<float, bfloat16_t, GDN2_B16_TO_FP32_ZERO>(v0, vPacked, maskB16);
            Cast<float, bfloat16_t, GDN2_B16_TO_FP32_ONE>(v1, vPacked, maskB16);
            Div(b0, one, b0, maskFp32);
            Div(b1, one, b1, maskFp32);
            Div(w0, one, w0, maskFp32);
            Div(w1, one, w1, maskFp32);
            Mul(e0, b0, k0, maskFp32);
            Mul(z0, w0, v0, maskFp32);
            Mul(e1, b1, k1, maskFp32);
            Mul(z1, w1, v1, maskFp32);
            if constexpr (!StateVFirst) {
                Mul(e0, e0, d0, maskFp32);
                Mul(e1, e1, d1, maskFp32);
            }
            StoreAlign<float, StoreDist::DIST_INTLV_B32>(we + off, e0, e1, maskFp32);
            StoreAlign<float, StoreDist::DIST_INTLV_B32>(wz + off, z0, z1, maskFp32);
        }
    }
}

// ---------------------------------------------------------------------------
// Zero-transpose, zero-SLDI, zero-if K-first single-step recurrence.
// Hoists idx0/idx1 outside the ki loop (pure vector Add step) and interleaves
// LSU (LoadAlign/StoreAlign) with ALU (Gather/Mul/MulAddDst) for dual-issue.
// ---------------------------------------------------------------------------
__simd_vf__ inline void Gdn2FmaKFirstVselrStepVf(
    __ubuf__ float * __restrict__ h_src, __ubuf__ float * __restrict__ h_dst,
    __ubuf__ float * __restrict__ w_e, __ubuf__ float * __restrict__ w_a,
    __ubuf__ float * __restrict__ w_k, __ubuf__ float * __restrict__ w_q,
    __ubuf__ float * __restrict__ w_z, __ubuf__ float * __restrict__ o_f32)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    MaskReg umask = CreateMask<uint32_t, MaskPattern::ALL>();

    RegTensor<float> r0a, r1a, r0b, r1b;
    Duplicate(r0a, 0.0f, mask);
    Duplicate(r1a, 0.0f, mask);
    Duplicate(r0b, 0.0f, mask);
    Duplicate(r1b, 0.0f, mask);
    for (int32_t half = 0; half < 2; ++half) {
        RegTensor<float> ve;
        LoadAlign<float, LoadDist::DIST_NORM>(ve, w_e + half * 64);
        __ubuf__ float *hp = h_src + half * 64 * 128;
        for (int32_t ki = 0; ki < 64; ki += 2) {
            RegTensor<float> be0, be1, h00, h10, h01, h11;
            {
                RegTensor<uint32_t> idx0, idx1;
                Duplicate(idx0, static_cast<uint32_t>(ki), umask);
                LoadAlign<float, LoadDist::DIST_NORM>(h00, hp + ki * 128);
                Duplicate(idx1, static_cast<uint32_t>(ki + 1), umask);
                LoadAlign<float, LoadDist::DIST_NORM>(h10, hp + ki * 128 + 64);
                Gather(be0, ve, idx0);
                LoadAlign<float, LoadDist::DIST_NORM>(h01, hp + (ki + 1) * 128);
                Gather(be1, ve, idx1);
                LoadAlign<float, LoadDist::DIST_NORM>(h11, hp + (ki + 1) * 128 + 64);
            }
            MulAddDst(r0a, h00, be0, mask);
            MulAddDst(r1a, h10, be0, mask);
            MulAddDst(r0b, h01, be1, mask);
            MulAddDst(r1b, h11, be1, mask);
        }
    }
    RegTensor<float> r0, r1, z0, z1, dv0, dv1;
    Add(r0, r0a, r0b, mask);
    LoadAlign<float, LoadDist::DIST_NORM>(z0, w_z);
    Add(r1, r1a, r1b, mask);
    LoadAlign<float, LoadDist::DIST_NORM>(z1, w_z + 64);
    Sub(dv0, z0, r0, mask);
    Sub(dv1, z1, r1, mask);

    RegTensor<float> o0a, o1a, o0b, o1b;
    Duplicate(o0a, 0.0f, mask);
    Duplicate(o1a, 0.0f, mask);
    Duplicate(o0b, 0.0f, mask);
    Duplicate(o1b, 0.0f, mask);
    for (int32_t half = 0; half < 2; ++half) {
        RegTensor<float> va, vk, vq;
        LoadAlign<float, LoadDist::DIST_NORM>(va, w_a + half * 64);
        LoadAlign<float, LoadDist::DIST_NORM>(vk, w_k + half * 64);
        LoadAlign<float, LoadDist::DIST_NORM>(vq, w_q + half * 64);
        __ubuf__ float *ps = h_src + half * 64 * 128;
        __ubuf__ float *pd = h_dst + half * 64 * 128;
        for (int32_t ki = 0; ki < 64; ki += 2) {
            RegTensor<float> h00, h10, h01, h11, ba0, ba1, bk0, bk1, bq0, bq1;
            {
                RegTensor<uint32_t> idx0, idx1;
                Duplicate(idx0, static_cast<uint32_t>(ki), umask);
                LoadAlign<float, LoadDist::DIST_NORM>(h00, ps + ki * 128);
                Duplicate(idx1, static_cast<uint32_t>(ki + 1), umask);
                LoadAlign<float, LoadDist::DIST_NORM>(h10, ps + ki * 128 + 64);
                Gather(ba0, va, idx0);
                Gather(bk0, vk, idx0);
                Gather(bq0, vq, idx0);
                LoadAlign<float, LoadDist::DIST_NORM>(h01, ps + (ki + 1) * 128);
                Gather(ba1, va, idx1);
                Gather(bk1, vk, idx1);
                LoadAlign<float, LoadDist::DIST_NORM>(h11, ps + (ki + 1) * 128 + 64);
                Gather(bq1, vq, idx1);
            }
            Mul(h00, h00, ba0, mask);
            Mul(h10, h10, ba0, mask);
            Mul(h01, h01, ba1, mask);
            Mul(h11, h11, ba1, mask);
            MulAddDst(h00, dv0, bk0, mask);
            MulAddDst(h10, dv1, bk0, mask);
            StoreAlign<float, StoreDist::DIST_NORM>(pd + ki * 128, h00, mask);
            MulAddDst(h01, dv0, bk1, mask);
            StoreAlign<float, StoreDist::DIST_NORM>(pd + ki * 128 + 64, h10, mask);
            MulAddDst(h11, dv1, bk1, mask);
            MulAddDst(o0a, h00, bq0, mask);
            StoreAlign<float, StoreDist::DIST_NORM>(pd + (ki + 1) * 128, h01, mask);
            MulAddDst(o1a, h10, bq0, mask);
            StoreAlign<float, StoreDist::DIST_NORM>(pd + (ki + 1) * 128 + 64, h11, mask);
            MulAddDst(o0b, h01, bq1, mask);
            MulAddDst(o1b, h11, bq1, mask);
        }
    }
    RegTensor<float> o0, o1;
    Add(o0, o0a, o0b, mask);
    Add(o1, o1a, o1b, mask);
    StoreAlign<float, StoreDist::DIST_NORM>(o_f32, o0, mask);
    StoreAlign<float, StoreDist::DIST_NORM>(o_f32 + 64, o1, mask);
}

// ---------------------------------------------------------------------------
// Zero-transpose, zero-SLDI, zero-if K-first multi-token fused Pass2(t)+Pass1(t+1).
// Splits bi in [0, cur_bt - 1) and epilogue bi = cur_bt - 1 so there is ZERO
// runtime if branch inside __simd_vf__.
// ---------------------------------------------------------------------------
__simd_vf__ inline void Gdn2FmaKFirstVselrFusedVf(
    __ubuf__ float * __restrict__ h_ub, __ubuf__ float * __restrict__ w_e,
    __ubuf__ float * __restrict__ w_a, __ubuf__ float * __restrict__ w_k,
    __ubuf__ float * __restrict__ w_q, __ubuf__ float * __restrict__ w_z,
    __ubuf__ float * __restrict__ o_f32, int32_t cur_bt)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    MaskReg umask = CreateMask<uint32_t, MaskPattern::ALL>();

    // Prologue: Pass1 for token 0
    RegTensor<float> r0a, r1a, r0b, r1b;
    Duplicate(r0a, 0.0f, mask);
    Duplicate(r1a, 0.0f, mask);
    Duplicate(r0b, 0.0f, mask);
    Duplicate(r1b, 0.0f, mask);
    for (int32_t half = 0; half < 2; ++half) {
        RegTensor<float> ve;
        LoadAlign<float, LoadDist::DIST_NORM>(ve, w_e + half * 64);
        __ubuf__ float *hp = h_ub + half * 64 * 128;
        for (int32_t ki = 0; ki < 64; ki += 2) {
            RegTensor<float> be0, be1, h00, h10, h01, h11;
            {
                RegTensor<uint32_t> idx0, idx1;
                Duplicate(idx0, static_cast<uint32_t>(ki), umask);
                LoadAlign<float, LoadDist::DIST_NORM>(h00, hp + ki * 128);
                Duplicate(idx1, static_cast<uint32_t>(ki + 1), umask);
                LoadAlign<float, LoadDist::DIST_NORM>(h10, hp + ki * 128 + 64);
                Gather(be0, ve, idx0);
                LoadAlign<float, LoadDist::DIST_NORM>(h01, hp + (ki + 1) * 128);
                Gather(be1, ve, idx1);
                LoadAlign<float, LoadDist::DIST_NORM>(h11, hp + (ki + 1) * 128 + 64);
            }
            MulAddDst(r0a, h00, be0, mask);
            MulAddDst(r1a, h10, be0, mask);
            MulAddDst(r0b, h01, be1, mask);
            MulAddDst(r1b, h11, be1, mask);
        }
    }
    RegTensor<float> r0, r1;
    Add(r0, r0a, r0b, mask);
    Add(r1, r1a, r1b, mask);

    // Main loop: fused Pass2(bi) + Pass1(bi + 1) for bi in [0, cur_bt - 1)
    for (int32_t bi = 0; bi < cur_bt - 1; ++bi) {
        const int32_t off = bi * 128;
        const int32_t noff = (bi + 1) * 128;
        RegTensor<float> z0, z1, dv0, dv1;
        LoadAlign<float, LoadDist::DIST_NORM>(z0, w_z + off);
        LoadAlign<float, LoadDist::DIST_NORM>(z1, w_z + off + 64);
        Sub(dv0, z0, r0, mask);
        Sub(dv1, z1, r1, mask);

        RegTensor<float> o0a, o1a, o0b, o1b;
        Duplicate(o0a, 0.0f, mask);
        Duplicate(o1a, 0.0f, mask);
        Duplicate(o0b, 0.0f, mask);
        Duplicate(o1b, 0.0f, mask);
        Duplicate(r0a, 0.0f, mask);
        Duplicate(r1a, 0.0f, mask);
        Duplicate(r0b, 0.0f, mask);
        Duplicate(r1b, 0.0f, mask);

        for (int32_t half = 0; half < 2; ++half) {
            RegTensor<float> va, vk, vq, ve;
            LoadAlign<float, LoadDist::DIST_NORM>(va, w_a + off + half * 64);
            LoadAlign<float, LoadDist::DIST_NORM>(vk, w_k + off + half * 64);
            LoadAlign<float, LoadDist::DIST_NORM>(vq, w_q + off + half * 64);
            LoadAlign<float, LoadDist::DIST_NORM>(ve, w_e + noff + half * 64);
            __ubuf__ float *p = h_ub + half * 64 * 128;
            for (int32_t ki = 0; ki < 64; ki += 2) {
                RegTensor<float> h00, h10, h01, h11, ba0, ba1, bk0, bk1, bq0, bq1, be0, be1;
                {
                    RegTensor<uint32_t> idx0, idx1;
                    Duplicate(idx0, static_cast<uint32_t>(ki), umask);
                    LoadAlign<float, LoadDist::DIST_NORM>(h00, p + ki * 128);
                    Duplicate(idx1, static_cast<uint32_t>(ki + 1), umask);
                    LoadAlign<float, LoadDist::DIST_NORM>(h10, p + ki * 128 + 64);
                    Gather(ba0, va, idx0);
                    Gather(bk0, vk, idx0);
                    Gather(bq0, vq, idx0);
                    Gather(be0, ve, idx0);
                    LoadAlign<float, LoadDist::DIST_NORM>(h01, p + (ki + 1) * 128);
                    Gather(ba1, va, idx1);
                    Gather(bk1, vk, idx1);
                    LoadAlign<float, LoadDist::DIST_NORM>(h11, p + (ki + 1) * 128 + 64);
                    Gather(bq1, vq, idx1);
                    Gather(be1, ve, idx1);
                }
                Mul(h00, h00, ba0, mask);
                Mul(h10, h10, ba0, mask);
                Mul(h01, h01, ba1, mask);
                Mul(h11, h11, ba1, mask);
                MulAddDst(h00, dv0, bk0, mask);
                MulAddDst(h10, dv1, bk0, mask);
                StoreAlign<float, StoreDist::DIST_NORM>(p + ki * 128, h00, mask);
                MulAddDst(h01, dv0, bk1, mask);
                StoreAlign<float, StoreDist::DIST_NORM>(p + ki * 128 + 64, h10, mask);
                MulAddDst(h11, dv1, bk1, mask);
                MulAddDst(o0a, h00, bq0, mask);
                StoreAlign<float, StoreDist::DIST_NORM>(p + (ki + 1) * 128, h01, mask);
                MulAddDst(o1a, h10, bq0, mask);
                StoreAlign<float, StoreDist::DIST_NORM>(p + (ki + 1) * 128 + 64, h11, mask);
                MulAddDst(r0a, h00, be0, mask);
                MulAddDst(r1a, h10, be0, mask);
                MulAddDst(o0b, h01, bq1, mask);
                MulAddDst(o1b, h11, bq1, mask);
                MulAddDst(r0b, h01, be1, mask);
                MulAddDst(r1b, h11, be1, mask);
            }
        }
        RegTensor<float> o0, o1;
        Add(o0, o0a, o0b, mask);
        Add(r0, r0a, r0b, mask);
        Add(o1, o1a, o1b, mask);
        Add(r1, r1a, r1b, mask);
        StoreAlign<float, StoreDist::DIST_NORM>(o_f32 + off, o0, mask);
        StoreAlign<float, StoreDist::DIST_NORM>(o_f32 + off + 64, o1, mask);
    }

    // Epilogue: final token bi = cur_bt - 1 (Pass2 only, no Pass1)
    {
        const int32_t off = (cur_bt - 1) * 128;
        RegTensor<float> z0, z1, dv0, dv1;
        LoadAlign<float, LoadDist::DIST_NORM>(z0, w_z + off);
        LoadAlign<float, LoadDist::DIST_NORM>(z1, w_z + off + 64);
        Sub(dv0, z0, r0, mask);
        Sub(dv1, z1, r1, mask);

        RegTensor<float> o0a, o1a, o0b, o1b;
        Duplicate(o0a, 0.0f, mask);
        Duplicate(o1a, 0.0f, mask);
        Duplicate(o0b, 0.0f, mask);
        Duplicate(o1b, 0.0f, mask);
        for (int32_t half = 0; half < 2; ++half) {
            RegTensor<float> va, vk, vq;
            LoadAlign<float, LoadDist::DIST_NORM>(va, w_a + off + half * 64);
            LoadAlign<float, LoadDist::DIST_NORM>(vk, w_k + off + half * 64);
            LoadAlign<float, LoadDist::DIST_NORM>(vq, w_q + off + half * 64);
            __ubuf__ float *p = h_ub + half * 64 * 128;
            for (int32_t ki = 0; ki < 64; ki += 2) {
                RegTensor<float> h00, h10, h01, h11, ba0, ba1, bk0, bk1, bq0, bq1;
                {
                    RegTensor<uint32_t> idx0, idx1;
                    Duplicate(idx0, static_cast<uint32_t>(ki), umask);
                    LoadAlign<float, LoadDist::DIST_NORM>(h00, p + ki * 128);
                    Duplicate(idx1, static_cast<uint32_t>(ki + 1), umask);
                    LoadAlign<float, LoadDist::DIST_NORM>(h10, p + ki * 128 + 64);
                    Gather(ba0, va, idx0);
                    Gather(bk0, vk, idx0);
                    Gather(bq0, vq, idx0);
                    LoadAlign<float, LoadDist::DIST_NORM>(h01, p + (ki + 1) * 128);
                    Gather(ba1, va, idx1);
                    Gather(bk1, vk, idx1);
                    LoadAlign<float, LoadDist::DIST_NORM>(h11, p + (ki + 1) * 128 + 64);
                    Gather(bq1, vq, idx1);
                }
                Mul(h00, h00, ba0, mask);
                Mul(h10, h10, ba0, mask);
                Mul(h01, h01, ba1, mask);
                Mul(h11, h11, ba1, mask);
                MulAddDst(h00, dv0, bk0, mask);
                MulAddDst(h10, dv1, bk0, mask);
                StoreAlign<float, StoreDist::DIST_NORM>(p + ki * 128, h00, mask);
                MulAddDst(h01, dv0, bk1, mask);
                StoreAlign<float, StoreDist::DIST_NORM>(p + ki * 128 + 64, h10, mask);
                MulAddDst(h11, dv1, bk1, mask);
                MulAddDst(o0a, h00, bq0, mask);
                StoreAlign<float, StoreDist::DIST_NORM>(p + (ki + 1) * 128, h01, mask);
                MulAddDst(o1a, h10, bq0, mask);
                StoreAlign<float, StoreDist::DIST_NORM>(p + (ki + 1) * 128 + 64, h11, mask);
                MulAddDst(o0b, h01, bq1, mask);
                MulAddDst(o1b, h11, bq1, mask);
            }
        }
        RegTensor<float> o0, o1;
        Add(o0, o0a, o0b, mask);
        Add(o1, o1a, o1b, mask);
        StoreAlign<float, StoreDist::DIST_NORM>(o_f32 + off, o0, mask);
        StoreAlign<float, StoreDist::DIST_NORM>(o_f32 + off + 64, o1, mask);
    }
}

// ---------------------------------------------------------------------------
// Zero-transpose, zero-SLDI, zero-if V-first recurrence (2-row unroll + VSELR.b32).
// Hoists idx0/idx1 and StoreUnAlign register, interleaves LSU||ALU for dual-issue.
// MultiStep=true loops bi in [0, cur_bt) in-place inside one VF (eliminates per-token
// VF launch + PipeBarrier); MultiStep=false runs a single step (h_src -> h_dst, 2D MTP).
// ---------------------------------------------------------------------------
template <bool MultiStep>
__simd_vf__ inline void Gdn2FmaVFirstVselrVf(
    __ubuf__ float * __restrict__ h_src, __ubuf__ float * __restrict__ h_dst,
    __ubuf__ float * __restrict__ w_e, __ubuf__ float * __restrict__ w_a,
    __ubuf__ float * __restrict__ w_k, __ubuf__ float * __restrict__ w_q,
    __ubuf__ float * __restrict__ w_z, __ubuf__ float * __restrict__ o_f32,
    int32_t cur_bt)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    MaskReg umask = CreateMask<uint32_t, MaskPattern::ALL>();

    const int32_t steps = MultiStep ? cur_bt : 1;
    for (int32_t bi = 0; bi < steps; ++bi) {
        const int32_t off = bi * 128;
        RegTensor<float> d0, d1, e0, e1, k0, k1, q0, q1;
        LoadAlign<float, LoadDist::DIST_NORM>(d0, w_a + off);
        LoadAlign<float, LoadDist::DIST_NORM>(d1, w_a + off + 64);
        LoadAlign<float, LoadDist::DIST_NORM>(e0, w_e + off);
        LoadAlign<float, LoadDist::DIST_NORM>(e1, w_e + off + 64);
        LoadAlign<float, LoadDist::DIST_NORM>(k0, w_k + off);
        LoadAlign<float, LoadDist::DIST_NORM>(k1, w_k + off + 64);
        LoadAlign<float, LoadDist::DIST_NORM>(q0, w_q + off);
        LoadAlign<float, LoadDist::DIST_NORM>(q1, w_q + off + 64);
        Muls(e0, e0, -1.0f, mask);
        Muls(e1, e1, -1.0f, mask);

        UnalignRegForStore outStore;
        __ubuf__ float *outAddr = o_f32 + off;
        for (int32_t half = 0; half < 2; ++half) {
            RegTensor<float> vz;
            LoadAlign<float, LoadDist::DIST_NORM>(vz, w_z + off + half * 64);
            __ubuf__ float *hs = h_src + half * 64 * 128;
            __ubuf__ float *hd = h_dst + half * 64 * 128;
            for (int32_t j = 0; j < 64; j += 2) {
                RegTensor<float> bz0, bz1, s0a, s1a, s0b, s1b;
                {
                    RegTensor<uint32_t> idx0, idx1;
                    Duplicate(idx0, static_cast<uint32_t>(j), umask);
                    LoadAlign<float, LoadDist::DIST_NORM>(s0a, hs + j * 128);
                    Duplicate(idx1, static_cast<uint32_t>(j + 1), umask);
                    LoadAlign<float, LoadDist::DIST_NORM>(s1a, hs + j * 128 + 64);
                    Gather(bz0, vz, idx0);
                    LoadAlign<float, LoadDist::DIST_NORM>(s0b, hs + (j + 1) * 128);
                    Gather(bz1, vz, idx1);
                    LoadAlign<float, LoadDist::DIST_NORM>(s1b, hs + (j + 1) * 128 + 64);
                }
                Mul(s0a, s0a, d0, mask);
                Mul(s1a, s1a, d1, mask);
                Mul(s0b, s0b, d0, mask);
                Mul(s1b, s1b, d1, mask);

                RegTensor<float> pa, pb, nea, neb, dva, dvb;
                Mul(pa, s0a, e0, mask);
                Mul(pb, s0b, e0, mask);
                MulAddDst(pa, s1a, e1, mask);
                MulAddDst(pb, s1b, e1, mask);
                ReduceSum(nea, pa, mask);
                ReduceSum(neb, pb, mask);
                Duplicate(dva, nea, mask);
                Duplicate(dvb, neb, mask);
                Add(dva, dva, bz0, mask);
                Add(dvb, dvb, bz1, mask);
                MulAddDst(s0a, k0, dva, mask);
                MulAddDst(s1a, k1, dva, mask);
                StoreAlign<float, StoreDist::DIST_NORM>(hd + j * 128, s0a, mask);
                MulAddDst(s0b, k0, dvb, mask);
                StoreAlign<float, StoreDist::DIST_NORM>(hd + j * 128 + 64, s1a, mask);
                MulAddDst(s1b, k1, dvb, mask);

                RegTensor<float> qa, qb, oa, ob;
                Mul(qa, s0a, q0, mask);
                StoreAlign<float, StoreDist::DIST_NORM>(hd + (j + 1) * 128, s0b, mask);
                MulAddDst(qa, s1a, q1, mask);
                StoreAlign<float, StoreDist::DIST_NORM>(hd + (j + 1) * 128 + 64, s1b, mask);
                ReduceSum(oa, qa, mask);
                Mul(qb, s0b, q0, mask);
                MulAddDst(qb, s1b, q1, mask);
                StoreUnAlign(outAddr, oa, outStore, 1);
                ReduceSum(ob, qb, mask);
                StoreUnAlign(outAddr, ob, outStore, 1);
            }
        }
        StoreUnAlignPost(outAddr, outStore, 0);
    }
}

// ---------------------------------------------------------------------------
// Kernel: one task = (sequence, value head), contiguous [tStart, tEnd) per core
// for GQA (batch, qkHead) reuse, 3-Bank H_ub[0..2] async state ring (fp32),
// and BT=4 double-buffered MTE2 || VEC || MTE3 token pipeline.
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
        hasInitState_ = (flags_ & GDN2_FLAG_HAS_INIT_STATE) != 0u;
        hasDtBias_ = ((flags_ & GDN2_FLAG_GATE) != 0u) && ((flags_ & GDN2_FLAG_HAS_DT_BIAS) != 0u);
        stateVFirst_ = (flags_ & GDN2_FLAG_STATE_V_FIRST) != 0u;
        is2dSidx_ = sidxWidth_ > 0u;
        storeFinal_ = ((flags_ & GDN2_FLAG_OUTPUT_FINAL) != 0u) ||
                      ((flags_ & GDN2_FLAG_INPLACE_FINAL) != 0u);
        inplaceFinal_ = (flags_ & GDN2_FLAG_INPLACE_FINAL) != 0u;
    }

    __aicore__ inline __attribute__((always_inline)) void Init(
        GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR g,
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
        if (hasInitState_) {
            initStateGm_.SetGlobalBuffer((__gm__ StateType *)initialState);
        }
        if (varlen_) {
            if ((flags_ & GDN2_FLAG_CU_INT64) != 0u) {
                cuSeqlens64Gm_.SetGlobalBuffer((__gm__ int64_t *)cuSeqlens);
            } else {
                cuSeqlens32Gm_.SetGlobalBuffer((__gm__ int32_t *)cuSeqlens);
            }
        }
        if (hasSidx_) {
            if ((flags_ & GDN2_FLAG_SIDX_INT64) != 0u) {
                sidx64Gm_.SetGlobalBuffer((__gm__ int64_t *)ssmStateIndices);
            } else {
                sidx32Gm_.SetGlobalBuffer((__gm__ int32_t *)ssmStateIndices);
            }
        }
        if (hasAccepted_) {
            if ((flags_ & GDN2_FLAG_ACCEPTED_INT64) != 0u) {
                accepted64Gm_.SetGlobalBuffer((__gm__ int64_t *)numAcceptedTokens);
            } else {
                accepted32Gm_.SetGlobalBuffer((__gm__ int32_t *)numAcceptedTokens);
            }
        }
        if ((flags_ & GDN2_FLAG_HAS_A_LOG) != 0u) {
            aLogGm_.SetGlobalBuffer((__gm__ float *)aLog);
        }
        dtBiasAddr_ = dtBias;
        outGm_.SetGlobalBuffer((__gm__ bfloat16_t *)attnOut);
        if (inplaceFinal_) {
            stateOutGm_.SetGlobalBuffer((__gm__ StateType *)stateOut);
        } else if (storeFinal_) {
            finalStateGm_.SetGlobalBuffer((__gm__ StateType *)finalStateOut);
        }
        InitBuffers();
    }

    __aicore__ inline void Process()
    {
        // GQA-aligned balanced partition across all active AIV cores:
        // When vectorCoreNum >= numGroups (e.g. c04: 16 groups x G=8 across 56 cores),
        // split each GQA group cleanly (8 groups 2+2+2+2, 8 groups 3+3+2) so zero cores
        // straddle group boundaries and all 3-task bottleneck cores get full 2/3 reuseQk.
        const uint64_t groupSize = valueHeads_ / keyHeads_;
        const uint64_t numGroups = static_cast<uint64_t>(batchSize_) * keyHeads_;
        uint64_t tStart = 0;
        uint64_t tEnd = 0;
        if (groupSize >= 2u && vectorCoreNum_ >= numGroups && vectorCoreNum_ <= taskCount_) {
            const uint64_t cLo = vectorCoreNum_ / numGroups;
            const uint64_t cRem = vectorCoreNum_ % numGroups;
            const uint64_t hiCores = cRem * (cLo + 1u);
            uint64_t gIdx = 0;
            uint64_t localCore = 0;
            uint64_t coresInGroup = 0;
            if (blockIdx_ < hiCores) {
                gIdx = blockIdx_ / (cLo + 1u);
                localCore = blockIdx_ % (cLo + 1u);
                coresInGroup = cLo + 1u;
            } else {
                const uint64_t remBlock = blockIdx_ - hiCores;
                gIdx = cRem + remBlock / cLo;
                localCore = remBlock % cLo;
                coresInGroup = cLo;
            }
            const uint64_t baseInG = groupSize / coresInGroup;
            const uint64_t remInG = groupSize % coresInGroup;
            const uint64_t localStart = (localCore < remInG)
                ? localCore * (baseInG + 1u)
                : remInG * (baseInG + 1u) + (localCore - remInG) * baseInG;
            const uint64_t localCnt = baseInG + (localCore < remInG ? 1u : 0u);
            tStart = gIdx * groupSize + localStart;
            tEnd = tStart + localCnt;
        } else {
            const uint64_t baseCnt = taskCount_ / vectorCoreNum_;
            const uint64_t remCnt = taskCount_ % vectorCoreNum_;
            tStart = (blockIdx_ < remCnt)
                ? blockIdx_ * (baseCnt + 1u)
                : remCnt * (baseCnt + 1u) + (blockIdx_ - remCnt) * baseCnt;
            tEnd = tStart + baseCnt + (blockIdx_ < remCnt ? 1u : 0u);
        }

        if constexpr (std::is_same<StateType, float>::value) {
            ProcessFp32Pipelined(tStart, tEnd);
        } else {
            ProcessBf16State(tStart, tEnd);
        }
    }

private:
    __aicore__ inline static event_t BankEvt(uint32_t bank)
    {
        return (bank == 0u) ? EVENT_ID0 : ((bank == 1u) ? EVENT_ID1 : EVENT_ID2);
    }

    __aicore__ inline static event_t BufEvt(uint32_t slot)
    {
        return (slot == 0u) ? EVENT_ID3 : EVENT_ID4;
    }

    __aicore__ inline static event_t BiasEvt(uint32_t slot)
    {
        return (slot == 0u) ? EVENT_ID5 : EVENT_ID6;
    }

    // Scalar dispatch to branchless (__simd_vf__, 100% if constexpr) preprocessing VFs.
    __aicore__ inline __attribute__((always_inline)) void RunPrepBlock(
        uint32_t slot, uint32_t biasSlot, uint32_t curBt, float aLog, bool reuseQk,
        uint32_t qkOff = 0u)
    {
        const int32_t bt = static_cast<int32_t>(curBt);
        __ubuf__ float *wq = (__ubuf__ float *)wq_.GetPhyAddr() + qkOff;
        __ubuf__ float *wk = (__ubuf__ float *)wk_.GetPhyAddr() + qkOff;
        __ubuf__ float *wa = (__ubuf__ float *)wa_.GetPhyAddr();
        __ubuf__ float *we = (__ubuf__ float *)we_.GetPhyAddr();
        __ubuf__ float *wz = (__ubuf__ float *)wz_.GetPhyAddr();
        __ubuf__ bfloat16_t *qRaw = (__ubuf__ bfloat16_t *)qLocal_[slot].GetPhyAddr();
        __ubuf__ bfloat16_t *kRaw = (__ubuf__ bfloat16_t *)kLocal_[slot].GetPhyAddr();
        __ubuf__ bfloat16_t *vRaw = (__ubuf__ bfloat16_t *)vLocal_[slot].GetPhyAddr();
        __ubuf__ GateType *gRaw = (__ubuf__ GateType *)gLocal_[slot].GetPhyAddr();
        __ubuf__ BwType *bRaw = (__ubuf__ BwType *)bLocal_[slot].GetPhyAddr();
        __ubuf__ BwType *wRaw = (__ubuf__ BwType *)wLocal_[slot].GetPhyAddr();
        __ubuf__ float *biasRaw = (__ubuf__ float *)biasLocal_[biasSlot].GetPhyAddr();

        // Hot production path: single-VF fused Qk+Gate+BwEz (eliminates 2 VF launches,
        // 2 PipeBarriers, and 4 UB reloads/token).
        constexpr uint32_t kFastMask = GDN2_FLAG_QK_L2NORM | GDN2_FLAG_GATE |
                                       GDN2_FLAG_HAS_DT_BIAS | GDN2_FLAG_HAS_A_LOG |
                                       GDN2_FLAG_LOWER_BOUND | GDN2_FLAG_BW_SIGMOID |
                                       GDN2_FLAG_ALLOW_NEG;
        constexpr uint32_t kFastVal = GDN2_FLAG_QK_L2NORM | GDN2_FLAG_GATE |
                                      GDN2_FLAG_HAS_DT_BIAS | GDN2_FLAG_HAS_A_LOG |
                                      GDN2_FLAG_BW_SIGMOID;
        if ((flags_ & kFastMask) == kFastVal) {
            if (stateVFirst_) {
                if (reuseQk) {
                    Gdn2PrepFusedFastVf<GateType, BwType, true, true>(
                        wq, wk, wa, we, wz, qRaw, kRaw, vRaw, gRaw, bRaw, wRaw, biasRaw,
                        scale_, aLog, bt);
                } else {
                    Gdn2PrepFusedFastVf<GateType, BwType, true, false>(
                        wq, wk, wa, we, wz, qRaw, kRaw, vRaw, gRaw, bRaw, wRaw, biasRaw,
                        scale_, aLog, bt);
                }
            } else {
                if (reuseQk) {
                    Gdn2PrepFusedFastVf<GateType, BwType, false, true>(
                        wq, wk, wa, we, wz, qRaw, kRaw, vRaw, gRaw, bRaw, wRaw, biasRaw,
                        scale_, aLog, bt);
                } else {
                    Gdn2PrepFusedFastVf<GateType, BwType, false, false>(
                        wq, wk, wa, we, wz, qRaw, kRaw, vRaw, gRaw, bRaw, wRaw, biasRaw,
                        scale_, aLog, bt);
                }
            }
            return;
        }

        if (!reuseQk) {
            if ((flags_ & GDN2_FLAG_QK_L2NORM) != 0u) {
                Gdn2PrepQkVf<true>(wq, wk, qRaw, kRaw, scale_, bt);
            } else {
                Gdn2PrepQkVf<false>(wq, wk, qRaw, kRaw, scale_, bt);
            }
        }

        if ((flags_ & GDN2_FLAG_GATE) == 0u) {
            Gdn2PrepGateVf<GateType, 0u, false, false>(wa, gRaw, biasRaw, aLog, lowerBound_, bt);
        } else {
            const bool hasBias = (flags_ & GDN2_FLAG_HAS_DT_BIAS) != 0u;
            const bool hasALog = (flags_ & GDN2_FLAG_HAS_A_LOG) != 0u;
            const bool hasLb = (flags_ & GDN2_FLAG_LOWER_BOUND) != 0u;
            if (!hasLb) {
                if (hasBias) {
                    Gdn2PrepGateVf<GateType, 1u, true, true>(wa, gRaw, biasRaw, aLog, lowerBound_, bt);
                } else {
                    Gdn2PrepGateVf<GateType, 1u, false, true>(wa, gRaw, biasRaw, aLog, lowerBound_, bt);
                }
            } else {
                if (hasBias && hasALog) {
                    Gdn2PrepGateVf<GateType, 2u, true, true>(wa, gRaw, biasRaw, aLog, lowerBound_, bt);
                } else if (hasBias) {
                    Gdn2PrepGateVf<GateType, 2u, true, false>(wa, gRaw, biasRaw, aLog, lowerBound_, bt);
                } else if (hasALog) {
                    Gdn2PrepGateVf<GateType, 2u, false, true>(wa, gRaw, biasRaw, aLog, lowerBound_, bt);
                } else {
                    Gdn2PrepGateVf<GateType, 2u, false, false>(wa, gRaw, biasRaw, aLog, lowerBound_, bt);
                }
            }
        }
        PipeBarrier<PIPE_V>();

        const uint32_t bwMode = ((flags_ & GDN2_FLAG_BW_SIGMOID) == 0u)
            ? 0u
            : (((flags_ & GDN2_FLAG_ALLOW_NEG) != 0u) ? 2u : 1u);
        if (stateVFirst_) {
            if (bwMode == 0u) {
                Gdn2PrepBwEzVf<BwType, 0u, true>(we, wz, vRaw, bRaw, wRaw, wk, wa, bt);
            } else if (bwMode == 1u) {
                Gdn2PrepBwEzVf<BwType, 1u, true>(we, wz, vRaw, bRaw, wRaw, wk, wa, bt);
            } else {
                Gdn2PrepBwEzVf<BwType, 2u, true>(we, wz, vRaw, bRaw, wRaw, wk, wa, bt);
            }
        } else {
            if (bwMode == 0u) {
                Gdn2PrepBwEzVf<BwType, 0u, false>(we, wz, vRaw, bRaw, wRaw, wk, wa, bt);
            } else if (bwMode == 1u) {
                Gdn2PrepBwEzVf<BwType, 1u, false>(we, wz, vRaw, bRaw, wRaw, wk, wa, bt);
            } else {
                Gdn2PrepBwEzVf<BwType, 2u, false>(we, wz, vRaw, bRaw, wRaw, wk, wa, bt);
            }
        }
    }

    // Fast FP32 state path: 3-Bank H_ub[0..2] async state ring + biasLocal_[2] DB + BT=4 double-buffered pipeline
    __aicore__ inline void ProcessFp32Pipelined(uint64_t tStart, uint64_t tEnd)
    {
        // Pre-arm all bank, input/output double-buffer, and dt_bias double-buffer flags
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID5);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID6);

        uint32_t curBank = 0u;
        uint32_t inSlot = 0u;
        uint32_t outSlot = 0u;
        uint32_t biasSlot = 0u;
        int64_t prevBatchQk = -1;
        int64_t prevSeqStart = -1;
        int64_t prevSeqEnd = -1;
        bool nextPrefetched = false;

        // Batch-DMA A_log[0..HV-1] into UB once per core (eliminates per-task synchronous GM scalar read)
        bool aLogPending = false;
        if (((flags_ & GDN2_FLAG_HAS_A_LOG) != 0u) && (valueHeads_ <= GDN2_ALOG_UB_MAX)) {
            const DataCopyPadExtParams<float> padALog{false, 0, 0, 0.0f};
            DataCopyPad(aLogUb_, aLogGm_[0],
                        DataCopyExtParams{1, valueHeads_ * static_cast<uint32_t>(sizeof(float)), 0, 0, 0},
                        padALog);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID7);
            aLogPending = true;
            aLogCached_ = true;
        }

        for (uint64_t taskIdx = tStart; taskIdx < tEnd; ++taskIdx) {
            const uint64_t batch = taskIdx / valueHeads_;
            const uint64_t hv = taskIdx % valueHeads_;
            const uint64_t qkHead = hv / (valueHeads_ / keyHeads_);
            UpdateSeq(batch);
            if (seqStart_ >= seqEnd_) {
                if (storeFinal_ && ((flags_ & GDN2_FLAG_INPLACE_FINAL) == 0u)) {
                    const uint64_t slotIn = ResolveInitialSlot(batch);
                    WaitFlag<HardEvent::MTE3_MTE2>(BankEvt(curBank));
                    WaitFlag<HardEvent::MTE3_V>(BankEvt(curBank));
                    if (hasInitState_) {
                        LoadStateFp32Async(stateBanks_[curBank], slotIn, hv);
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    } else {
                        Duplicate(stateBanks_[curBank], 0.0f, GDN2_STATE_ELEMS);
                        PipeBarrier<PIPE_V>();
                    }
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    StoreStateFp32Async(stateBanks_[curBank], slotIn, hv);
                    SetFlag<HardEvent::MTE3_MTE2>(BankEvt(curBank));
                    SetFlag<HardEvent::MTE3_V>(BankEvt(curBank));
                    curBank = (curBank + 1u) % GDN2_STATE_BANKS;
                }
                continue;
            }
            const uint64_t tokenCount = static_cast<uint64_t>(seqEnd_ - seqStart_);
            const uint64_t slotIn = ResolveInitialSlot(batch);
            const uint64_t numBlks = (tokenCount + GDN2_BT - 1) / GDN2_BT;
            const int64_t curBatchQk = static_cast<int64_t>(batch * keyHeads_ + qkHead);
            const bool reuseQk = (numBlks <= 2u) && (curBatchQk == prevBatchQk) &&
                                 (seqStart_ == prevSeqStart) && (seqEnd_ == prevSeqEnd);
            const uint32_t bt0 = static_cast<uint32_t>(
                tokenCount < GDN2_BT ? tokenCount : GDN2_BT);

            if (!nextPrefetched) {
                // Critical-path Prologue DMA FIRST: fire initial_state + blk0 + dt_bias immediately
                // without stalling on A_log scalar read.
                WaitFlag<HardEvent::MTE3_MTE2>(BankEvt(curBank));
                WaitFlag<HardEvent::MTE3_V>(BankEvt(curBank));
                if (hasInitState_) {
                    LoadStateFp32Async(stateBanks_[curBank], slotIn, hv);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                }

                WaitFlag<HardEvent::V_MTE2>(BufEvt(inSlot));
                LoadBlockInputs(inSlot, batch, 0, bt0, qkHead, hv, reuseQk);
                SetFlag<HardEvent::MTE2_V>(BufEvt(inSlot));

                if (hasDtBias_) {
                    WaitFlag<HardEvent::V_MTE2>(BiasEvt(biasSlot));
                    LoadBiasAsync(biasSlot, hv);
                    SetFlag<HardEvent::MTE2_V>(BiasEvt(biasSlot));
                }
            } else {
                nextPrefetched = false;
            }

            // Finish one-time A_log UB DMA wait (already in flight since entry) and read from UB
            if (aLogPending) {
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID7);
                aLogPending = false;
            }
            const float aLog = ReadALog(hv);

            // Finish dt_bias wait (+ bf16->fp32 cast on PIPE_V if needed) once per task
            if (hasDtBias_) {
                WaitFlag<HardEvent::MTE2_V>(BiasEvt(biasSlot));
                if ((flags_ & GDN2_FLAG_DT_BIAS_BF16) != 0u) {
                    Cast(biasLocal_[biasSlot], biasRaw_[biasSlot], RoundMode::CAST_NONE, GDN2_DIM);
                    PipeBarrier<PIPE_V>();
                }
            }

            // Wait for initial state load (or zero-initialize directly in UB when initial_state is nullptr)
            if (hasInitState_) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            } else {
                Duplicate(stateBanks_[curBank], 0.0f, GDN2_STATE_ELEMS);
                PipeBarrier<PIPE_V>();
            }
            const uint32_t initBank = curBank;
            bool initBankReleased = false;

            for (uint64_t blk = 0; blk < numBlks; ++blk) {
                const uint32_t curSlot = inSlot;
                const uint32_t nxtSlot = curSlot ^ 1u;
                const uint64_t blkStart = blk * GDN2_BT;
                const uint32_t curBt = static_cast<uint32_t>(
                    (tokenCount - blkStart) < GDN2_BT ? (tokenCount - blkStart) : GDN2_BT);
                const bool hasNextBlk = (blk + 1 < numBlks);
                const uint32_t qkOff = (numBlks <= 2u)
                    ? static_cast<uint32_t>(blk * (GDN2_BT * GDN2_DIM))
                    : 0u;

                // Wait for curSlot inputs -> preprocess all curBt tokens via branchless if-constexpr VFs
                WaitFlag<HardEvent::MTE2_V>(BufEvt(curSlot));
                RunPrepBlock(curSlot, biasSlot, curBt, aLog, reuseQk, qkOff);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(BufEvt(curSlot));
                if (hasDtBias_ && !hasNextBlk) {
                    // Release biasSlot right after the last Prep VF finishes reading biasLocal_[biasSlot]
                    SetFlag<HardEvent::V_MTE2>(BiasEvt(biasSlot));
                }

                // Recurrence: issue main FMA VF onto PIPE_V immediately so RVECEX has zero gap after Prep,
                // then let Scalar issue next-block or next-task MTE2 prefetch under the multi-us FMA shadow.
                if (!is2dSidx_) {
                    __ubuf__ float *hAddr = (__ubuf__ float *)stateBanks_[curBank].GetPhyAddr();
                    __ubuf__ float *wkAddr = (__ubuf__ float *)wk_.GetPhyAddr() + qkOff;
                    __ubuf__ float *wqAddr = (__ubuf__ float *)wq_.GetPhyAddr() + qkOff;
                    if (stateVFirst_) {
                        Gdn2FmaVFirstVselrVf<true>(
                            hAddr, hAddr,
                            (__ubuf__ float *)we_.GetPhyAddr(),
                            (__ubuf__ float *)wa_.GetPhyAddr(),
                            wkAddr, wqAddr,
                            (__ubuf__ float *)wz_.GetPhyAddr(),
                            (__ubuf__ float *)oF32_.GetPhyAddr(),
                            static_cast<int32_t>(curBt));
                    } else if (curBt > 1u) {
                        Gdn2FmaKFirstVselrFusedVf(
                            hAddr,
                            (__ubuf__ float *)we_.GetPhyAddr(),
                            (__ubuf__ float *)wa_.GetPhyAddr(),
                            wkAddr, wqAddr,
                            (__ubuf__ float *)wz_.GetPhyAddr(),
                            (__ubuf__ float *)oF32_.GetPhyAddr(),
                            static_cast<int32_t>(curBt));
                    } else {
                        Gdn2FmaKFirstVselrStepVf(
                            hAddr, hAddr,
                            (__ubuf__ float *)we_.GetPhyAddr(),
                            (__ubuf__ float *)wa_.GetPhyAddr(),
                            wkAddr, wqAddr,
                            (__ubuf__ float *)wz_.GetPhyAddr(),
                            (__ubuf__ float *)oF32_.GetPhyAddr());
                    }
                    if (hasNextBlk) {
                        const uint64_t nxtStart = (blk + 1) * GDN2_BT;
                        const uint32_t nxtBt = static_cast<uint32_t>(
                            (tokenCount - nxtStart) < GDN2_BT ? (tokenCount - nxtStart) : GDN2_BT);
                        WaitFlag<HardEvent::V_MTE2>(BufEvt(nxtSlot));
                        LoadBlockInputs(nxtSlot, batch, static_cast<int64_t>(nxtStart), nxtBt,
                                        qkHead, hv, reuseQk);
                        SetFlag<HardEvent::MTE2_V>(BufEvt(nxtSlot));
                    } else if ((taskIdx + 1u < tEnd) && !varlen_) {
                        // CP-SAT optimal cross-task prefetch: overlap Task k+1's LoadState -> LoadBlk0 -> LoadBias
                        // directly under Task k's last-block FMA execution window for zero-bubble handoff.
                        const uint64_t nxtTask = taskIdx + 1u;
                        const uint64_t nxtBatch = nxtTask / valueHeads_;
                        const uint64_t nxtHv = nxtTask % valueHeads_;
                        const uint64_t nxtQkHead = nxtHv / (valueHeads_ / keyHeads_);
                        const uint64_t nxtSlotIn = ResolveInitialSlot(nxtBatch);
                        const bool nxtReuseQk = (numBlks <= 2u) &&
                            (static_cast<int64_t>(nxtBatch * keyHeads_ + nxtQkHead) == curBatchQk);
                        const uint32_t nxtBank = (curBank + 1u) % GDN2_STATE_BANKS;
                        const uint32_t nxtBiasSlot = hasDtBias_ ? (biasSlot ^ 1u) : biasSlot;

                        WaitFlag<HardEvent::MTE3_MTE2>(BankEvt(nxtBank));
                        WaitFlag<HardEvent::MTE3_V>(BankEvt(nxtBank));
                        if (hasInitState_) {
                            LoadStateFp32Async(stateBanks_[nxtBank], nxtSlotIn, nxtHv);
                            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        }
                        WaitFlag<HardEvent::V_MTE2>(BufEvt(nxtSlot));
                        LoadBlockInputs(nxtSlot, nxtBatch, 0, bt0, nxtQkHead, nxtHv, nxtReuseQk);
                        SetFlag<HardEvent::MTE2_V>(BufEvt(nxtSlot));
                        if (hasDtBias_) {
                            WaitFlag<HardEvent::V_MTE2>(BiasEvt(nxtBiasSlot));
                            LoadBiasAsync(nxtBiasSlot, nxtHv);
                            SetFlag<HardEvent::MTE2_V>(BiasEvt(nxtBiasSlot));
                        }
                        nextPrefetched = true;
                    }
                    PipeBarrier<PIPE_V>();
                } else {
                    // 2D MTP: per-frame 3-Bank ring (curBank -> nxtBank) with async MTE3 writeback
                    __ubuf__ float *wkBase = (__ubuf__ float *)wk_.GetPhyAddr() + qkOff;
                    __ubuf__ float *wqBase = (__ubuf__ float *)wq_.GetPhyAddr() + qkOff;
                    for (uint32_t bi = 0; bi < curBt; ++bi) {
                        const uint32_t off = bi * GDN2_DIM;
                        const uint32_t nxtBank = (curBank + 1u) % GDN2_STATE_BANKS;
                        WaitFlag<HardEvent::MTE3_V>(BankEvt(nxtBank));
                        WaitFlag<HardEvent::MTE3_MTE2>(BankEvt(nxtBank));

                        __ubuf__ float *hSrc = (__ubuf__ float *)stateBanks_[curBank].GetPhyAddr();
                        __ubuf__ float *hDst = (__ubuf__ float *)stateBanks_[nxtBank].GetPhyAddr();
                        if (stateVFirst_) {
                            Gdn2FmaVFirstVselrVf<false>(
                                hSrc, hDst,
                                (__ubuf__ float *)we_.GetPhyAddr() + off,
                                (__ubuf__ float *)wa_.GetPhyAddr() + off,
                                wkBase + off, wqBase + off,
                                (__ubuf__ float *)wz_.GetPhyAddr() + off,
                                (__ubuf__ float *)oF32_.GetPhyAddr() + off, 1);
                        } else {
                            Gdn2FmaKFirstVselrStepVf(
                                hSrc, hDst,
                                (__ubuf__ float *)we_.GetPhyAddr() + off,
                                (__ubuf__ float *)wa_.GetPhyAddr() + off,
                                wkBase + off, wqBase + off,
                                (__ubuf__ float *)wz_.GetPhyAddr() + off,
                                (__ubuf__ float *)oF32_.GetPhyAddr() + off);
                        }
                        if (bi == 0u && hasNextBlk) {
                            const uint64_t nxtStart = (blk + 1) * GDN2_BT;
                            const uint32_t nxtBt = static_cast<uint32_t>(
                                (tokenCount - nxtStart) < GDN2_BT ? (tokenCount - nxtStart) : GDN2_BT);
                            WaitFlag<HardEvent::V_MTE2>(BufEvt(nxtSlot));
                            LoadBlockInputs(nxtSlot, batch, static_cast<int64_t>(nxtStart), nxtBt,
                                            qkHead, hv, reuseQk);
                            SetFlag<HardEvent::MTE2_V>(BufEvt(nxtSlot));
                        }
                        PipeBarrier<PIPE_V>();

                        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        if (storeFinal_) {
                            const uint64_t slotOut = ReadSidx(batch, blkStart + bi);
                            StoreStateFp32Async(stateBanks_[nxtBank], slotOut, hv);
                        }
                        if (!initBankReleased) {
                            // Now PIPE_V has finished reading initBank (bi == 0); safe to release initBank
                            SetFlag<HardEvent::MTE3_MTE2>(BankEvt(initBank));
                            SetFlag<HardEvent::MTE3_V>(BankEvt(initBank));
                            initBankReleased = true;
                        }
                        SetFlag<HardEvent::MTE3_V>(BankEvt(nxtBank));
                        SetFlag<HardEvent::MTE3_MTE2>(BankEvt(nxtBank));
                        curBank = nxtBank;
                    }
                }

                // Cast curBt outputs fp32 -> bf16 into oBf16_[outSlot] and async 2D MTE3 writeback
                WaitFlag<HardEvent::MTE3_V>(BufEvt(outSlot));
                Cast(oBf16_[outSlot], oF32_, RoundMode::CAST_RINT, curBt * GDN2_DIM);
                SetFlag<HardEvent::V_MTE3>(BufEvt(outSlot));
                WaitFlag<HardEvent::V_MTE3>(BufEvt(outSlot));
                StoreOutBlock(oBf16_[outSlot], blkStart, curBt, hv);
                SetFlag<HardEvent::MTE3_V>(BufEvt(outSlot));

                inSlot ^= 1u;
                outSlot ^= 1u;
            }

            if (numBlks <= 2u) {
                prevBatchQk = curBatchQk;
                prevSeqStart = seqStart_;
                prevSeqEnd = seqEnd_;
            } else {
                prevBatchQk = -1;
            }
            if (hasDtBias_) {
                biasSlot ^= 1u;
            }

            if (!is2dSidx_) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                if (storeFinal_) {
                    StoreStateFp32Async(stateBanks_[curBank], slotIn, hv);
                }
                SetFlag<HardEvent::MTE3_MTE2>(BankEvt(curBank));
                SetFlag<HardEvent::MTE3_V>(BankEvt(curBank));
            }
            curBank = (curBank + 1u) % GDN2_STATE_BANKS;
        }

        // Drain all outstanding async flags cleanly before kernel exit
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID6);
        if (aLogPending) {
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID7);
        }
        PipeBarrier<PIPE_ALL>();
    }

    // BF16 state path: single fp32 compute state + bf16 IO state, still benefits from vselr FMA & BT=4
    __aicore__ inline void ProcessBf16State(uint64_t tStart, uint64_t tEnd)
    {
        for (uint64_t taskIdx = tStart; taskIdx < tEnd; ++taskIdx) {
            const uint64_t batch = taskIdx / valueHeads_;
            const uint64_t hv = taskIdx % valueHeads_;
            const uint64_t qkHead = hv / (valueHeads_ / keyHeads_);
            UpdateSeq(batch);
            if (seqStart_ >= seqEnd_) {
                if (storeFinal_ && ((flags_ & GDN2_FLAG_INPLACE_FINAL) == 0u)) {
                    const uint64_t slotIn = ResolveInitialSlot(batch);
                    if (hasInitState_) {
                        LoadStateBf16(slotIn, hv);
                    } else {
                        Duplicate(stateFp32_, 0.0f, GDN2_STATE_ELEMS);
                        PipeBarrier<PIPE_V>();
                    }
                    StoreStateBf16(slotIn, hv);
                }
                continue;
            }
            const uint64_t tokenCount = static_cast<uint64_t>(seqEnd_ - seqStart_);
            const uint64_t slotIn = ResolveInitialSlot(batch);
            const float aLog = ReadALog(hv);
            if (hasDtBias_) {
                LoadBiasAsync(0u, hv);
                PipeBarrier<PIPE_ALL>();
                if ((flags_ & GDN2_FLAG_DT_BIAS_BF16) != 0u) {
                    Cast(biasLocal_[0], biasRaw_[0], RoundMode::CAST_NONE, GDN2_DIM);
                    PipeBarrier<PIPE_V>();
                }
            }
            if (hasInitState_) {
                LoadStateBf16(slotIn, hv);
            } else {
                Duplicate(stateFp32_, 0.0f, GDN2_STATE_ELEMS);
                PipeBarrier<PIPE_V>();
            }

            __ubuf__ float *stateAddr = (__ubuf__ float *)stateFp32_.GetPhyAddr();
            const uint64_t numBlks = (tokenCount + GDN2_BT - 1) / GDN2_BT;
            for (uint64_t blk = 0; blk < numBlks; ++blk) {
                const uint64_t blkStart = blk * GDN2_BT;
                const uint32_t curBt = static_cast<uint32_t>(
                    (tokenCount - blkStart) < GDN2_BT ? (tokenCount - blkStart) : GDN2_BT);
                LoadBlockInputs(0u, batch, static_cast<int64_t>(blkStart), curBt, qkHead, hv, false);
                PipeBarrier<PIPE_ALL>();

                RunPrepBlock(0u, 0u, curBt, aLog, false);
                PipeBarrier<PIPE_V>();

                if (!is2dSidx_) {
                    if (stateVFirst_) {
                        Gdn2FmaVFirstVselrVf<true>(
                            stateAddr, stateAddr,
                            (__ubuf__ float *)we_.GetPhyAddr(),
                            (__ubuf__ float *)wa_.GetPhyAddr(),
                            (__ubuf__ float *)wk_.GetPhyAddr(),
                            (__ubuf__ float *)wq_.GetPhyAddr(),
                            (__ubuf__ float *)wz_.GetPhyAddr(),
                            (__ubuf__ float *)oF32_.GetPhyAddr(),
                            static_cast<int32_t>(curBt));
                        PipeBarrier<PIPE_V>();
                    } else if (curBt > 1u) {
                        Gdn2FmaKFirstVselrFusedVf(
                            stateAddr,
                            (__ubuf__ float *)we_.GetPhyAddr(),
                            (__ubuf__ float *)wa_.GetPhyAddr(),
                            (__ubuf__ float *)wk_.GetPhyAddr(),
                            (__ubuf__ float *)wq_.GetPhyAddr(),
                            (__ubuf__ float *)wz_.GetPhyAddr(),
                            (__ubuf__ float *)oF32_.GetPhyAddr(),
                            static_cast<int32_t>(curBt));
                        PipeBarrier<PIPE_V>();
                    } else {
                        Gdn2FmaKFirstVselrStepVf(
                            stateAddr, stateAddr,
                            (__ubuf__ float *)we_.GetPhyAddr(),
                            (__ubuf__ float *)wa_.GetPhyAddr(),
                            (__ubuf__ float *)wk_.GetPhyAddr(),
                            (__ubuf__ float *)wq_.GetPhyAddr(),
                            (__ubuf__ float *)wz_.GetPhyAddr(),
                            (__ubuf__ float *)oF32_.GetPhyAddr());
                        PipeBarrier<PIPE_V>();
                    }
                    Cast(oBf16_[0], oF32_, RoundMode::CAST_RINT, curBt * GDN2_DIM);
                    PipeBarrier<PIPE_ALL>();
                    StoreOutBlock(oBf16_[0], blkStart, curBt, hv);
                    PipeBarrier<PIPE_ALL>();
                } else {
                    for (uint32_t bi = 0; bi < curBt; ++bi) {
                        const uint32_t off = bi * GDN2_DIM;
                        if (stateVFirst_) {
                            Gdn2FmaVFirstVselrVf<false>(
                                stateAddr, stateAddr,
                                (__ubuf__ float *)we_.GetPhyAddr() + off,
                                (__ubuf__ float *)wa_.GetPhyAddr() + off,
                                (__ubuf__ float *)wk_.GetPhyAddr() + off,
                                (__ubuf__ float *)wq_.GetPhyAddr() + off,
                                (__ubuf__ float *)wz_.GetPhyAddr() + off,
                                (__ubuf__ float *)oF32_.GetPhyAddr() + off, 1);
                        } else {
                            Gdn2FmaKFirstVselrStepVf(
                                stateAddr, stateAddr,
                                (__ubuf__ float *)we_.GetPhyAddr() + off,
                                (__ubuf__ float *)wa_.GetPhyAddr() + off,
                                (__ubuf__ float *)wk_.GetPhyAddr() + off,
                                (__ubuf__ float *)wq_.GetPhyAddr() + off,
                                (__ubuf__ float *)wz_.GetPhyAddr() + off,
                                (__ubuf__ float *)oF32_.GetPhyAddr() + off);
                        }
                        PipeBarrier<PIPE_V>();
                        Cast(oBf16_[0], oF32_[off], RoundMode::CAST_RINT, GDN2_DIM);
                        PipeBarrier<PIPE_ALL>();
                        const uint64_t globalToken =
                            static_cast<uint64_t>(seqStart_ + static_cast<int64_t>(blkStart + bi));
                        const uint64_t outOffset = (globalToken * valueHeads_ + hv) * GDN2_DIM;
                        DataCopyPad(outGm_[outOffset], oBf16_[0],
                                    DataCopyExtParams{1, GDN2_DIM * sizeof(bfloat16_t), 0, 0, 0});
                        if (storeFinal_) {
                            const uint64_t slotOut = ReadSidx(batch, blkStart + bi);
                            StoreStateBf16(slotOut, hv);
                        }
                        PipeBarrier<PIPE_ALL>();
                    }
                }
            }

            if (!is2dSidx_ && storeFinal_) {
                StoreStateBf16(slotIn, hv);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

    // Flattened compile-time UB layout: zero runtime loops or offset arithmetic in Init()
    __aicore__ inline __attribute__((always_inline)) void InitBuffers()
    {
        constexpr uint32_t kBtElems = GDN2_BT * GDN2_DIM;
        constexpr uint32_t kStateEnd = std::is_same<StateType, float>::value
            ? (GDN2_STATE_BANKS * GDN2_STATE_ELEMS * sizeof(float))
            : (GDN2_STATE_ELEMS * sizeof(StateType) + GDN2_STATE_ELEMS * sizeof(float));

        if constexpr (std::is_same<StateType, float>::value) {
            stateBanks_[0] = LocalTensor<float>(TPosition::VECCALC, 0u, GDN2_STATE_ELEMS);
            stateBanks_[1] = LocalTensor<float>(TPosition::VECCALC, 65536u, GDN2_STATE_ELEMS);
            stateBanks_[2] = LocalTensor<float>(TPosition::VECCALC, 131072u, GDN2_STATE_ELEMS);
        } else {
            stateIo_ = LocalTensor<StateType>(TPosition::VECCALC, 0u, GDN2_STATE_ELEMS);
            stateFp32_ = LocalTensor<float>(TPosition::VECCALC, GDN2_STATE_ELEMS * sizeof(StateType), GDN2_STATE_ELEMS);
        }

        constexpr uint32_t kB16Sz = Gdn2Align512(kBtElems * sizeof(bfloat16_t));
        constexpr uint32_t kGateSz = Gdn2Align512(kBtElems * sizeof(GateType));
        constexpr uint32_t kBwSz = Gdn2Align512(kBtElems * sizeof(BwType));
        constexpr uint32_t kF32BtSz = Gdn2Align512(kBtElems * sizeof(float));
        constexpr uint32_t kSlotStride = kB16Sz * 4u + kGateSz + kBwSz * 2u;

        constexpr uint32_t kSlot0 = kStateEnd;
        constexpr uint32_t kSlot1 = kSlot0 + kSlotStride;
        qLocal_[0] = LocalTensor<bfloat16_t>(TPosition::VECCALC, kSlot0, kBtElems);
        kLocal_[0] = LocalTensor<bfloat16_t>(TPosition::VECCALC, kSlot0 + kB16Sz, kBtElems);
        vLocal_[0] = LocalTensor<bfloat16_t>(TPosition::VECCALC, kSlot0 + kB16Sz * 2u, kBtElems);
        gLocal_[0] = LocalTensor<GateType>(TPosition::VECCALC, kSlot0 + kB16Sz * 3u, kBtElems);
        bLocal_[0] = LocalTensor<BwType>(TPosition::VECCALC, kSlot0 + kB16Sz * 3u + kGateSz, kBtElems);
        wLocal_[0] = LocalTensor<BwType>(TPosition::VECCALC, kSlot0 + kB16Sz * 3u + kGateSz + kBwSz, kBtElems);
        oBf16_[0]  = LocalTensor<bfloat16_t>(TPosition::VECCALC, kSlot0 + kB16Sz * 3u + kGateSz + kBwSz * 2u, kBtElems);

        qLocal_[1] = LocalTensor<bfloat16_t>(TPosition::VECCALC, kSlot1, kBtElems);
        kLocal_[1] = LocalTensor<bfloat16_t>(TPosition::VECCALC, kSlot1 + kB16Sz, kBtElems);
        vLocal_[1] = LocalTensor<bfloat16_t>(TPosition::VECCALC, kSlot1 + kB16Sz * 2u, kBtElems);
        gLocal_[1] = LocalTensor<GateType>(TPosition::VECCALC, kSlot1 + kB16Sz * 3u, kBtElems);
        bLocal_[1] = LocalTensor<BwType>(TPosition::VECCALC, kSlot1 + kB16Sz * 3u + kGateSz, kBtElems);
        wLocal_[1] = LocalTensor<BwType>(TPosition::VECCALC, kSlot1 + kB16Sz * 3u + kGateSz + kBwSz, kBtElems);
        oBf16_[1]  = LocalTensor<bfloat16_t>(TPosition::VECCALC, kSlot1 + kB16Sz * 3u + kGateSz + kBwSz * 2u, kBtElems);

        constexpr uint32_t kBiasBase = kSlot1 + kSlotStride;
        biasLocal_[0] = LocalTensor<float>(TPosition::VECCALC, kBiasBase, GDN2_DIM);
        biasRaw_[0]   = LocalTensor<bfloat16_t>(TPosition::VECCALC, kBiasBase + 512u, GDN2_DIM);
        biasLocal_[1] = LocalTensor<float>(TPosition::VECCALC, kBiasBase + 1024u, GDN2_DIM);
        biasRaw_[1]   = LocalTensor<bfloat16_t>(TPosition::VECCALC, kBiasBase + 1536u, GDN2_DIM);

        constexpr uint32_t kWorkBase = kBiasBase + 2048u;
        constexpr uint32_t kQkCacheElems = 2u * kBtElems;
        constexpr uint32_t kQkCacheSz = Gdn2Align512(kQkCacheElems * sizeof(float));
        wq_   = LocalTensor<float>(TPosition::VECCALC, kWorkBase, kQkCacheElems);
        wk_   = LocalTensor<float>(TPosition::VECCALC, kWorkBase + kQkCacheSz, kQkCacheElems);
        wa_   = LocalTensor<float>(TPosition::VECCALC, kWorkBase + kQkCacheSz * 2u, kBtElems);
        we_   = LocalTensor<float>(TPosition::VECCALC, kWorkBase + kQkCacheSz * 2u + kF32BtSz, kBtElems);
        wz_   = LocalTensor<float>(TPosition::VECCALC, kWorkBase + kQkCacheSz * 2u + kF32BtSz * 2u, kBtElems);
        oF32_ = LocalTensor<float>(TPosition::VECCALC, kWorkBase + kQkCacheSz * 2u + kF32BtSz * 3u, kBtElems);

        constexpr uint32_t kALogBase = kWorkBase + kQkCacheSz * 2u + kF32BtSz * 4u;
        aLogUb_ = LocalTensor<float>(TPosition::VECCALC, kALogBase, GDN2_ALOG_UB_MAX);
    }

    __aicore__ inline __attribute__((always_inline)) void UpdateSeq(uint64_t batch)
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
        uint64_t col = tokenPos;
        if (is2dSidx_ && col >= static_cast<uint64_t>(sidxWidth_)) {
            col = static_cast<uint64_t>(sidxWidth_) - 1u;
        }
        uint64_t idx = is2dSidx_ ? (batch * static_cast<uint64_t>(sidxWidth_) + col) : batch;
        int64_t slot = ((flags_ & GDN2_FLAG_SIDX_INT64) != 0u)
            ? sidx64Gm_.GetValue(idx)
            : static_cast<int64_t>(sidx32Gm_.GetValue(idx));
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
            int64_t accepted = ((flags_ & GDN2_FLAG_ACCEPTED_INT64) != 0u)
                ? accepted64Gm_.GetValue(batch)
                : static_cast<int64_t>(accepted32Gm_.GetValue(batch));
            initPos = accepted > 0 ? static_cast<uint64_t>(accepted - 1) : 0;
        }
        return ReadSidx(batch, initPos);
    }

    __aicore__ inline __attribute__((always_inline)) float ReadALog(uint64_t hv) const
    {
        if ((flags_ & GDN2_FLAG_HAS_A_LOG) == 0u) {
            return 0.0f;
        }
        if (aLogCached_) {
            return aLogUb_.GetValue(hv);
        }
        return aLogGm_.GetValue(hv);
    }

    __aicore__ inline __attribute__((always_inline)) void LoadBiasAsync(uint32_t slot, uint64_t hv)
    {
        const uint64_t off = hv * GDN2_DIM;
        if ((flags_ & GDN2_FLAG_DT_BIAS_BF16) != 0u) {
            GlobalTensor<bfloat16_t> biasBf16;
            biasBf16.SetGlobalBuffer((__gm__ bfloat16_t *)dtBiasAddr_);
            DataCopyPad(biasRaw_[slot], biasBf16[off],
                        DataCopyExtParams{1, GDN2_DIM * sizeof(bfloat16_t), 0, 0, 0},
                        DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
        } else {
            GlobalTensor<float> biasF32;
            biasF32.SetGlobalBuffer((__gm__ float *)dtBiasAddr_);
            DataCopyPad(biasLocal_[slot], biasF32[off],
                        DataCopyExtParams{1, GDN2_DIM * sizeof(float), 0, 0, 0},
                        DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        }
    }

    // dav-3510 DataCopyPad 2D GM stride (gap in bytes) hardware upper bound: [0, 2^40 - 1]
    static constexpr uint64_t kMax2dStrideBytes = (1ull << 40) - 1ull;

    template <typename ElemT>
    __aicore__ inline __attribute__((always_inline)) void LoadTensorBlock2D(
        const LocalTensor<ElemT> &dst, const GlobalTensor<ElemT> &src,
        const uint64_t *strides, uint64_t batch, int64_t blkStart, uint32_t curBt, uint64_t head)
    {
        const DataCopyPadExtParams<ElemT> pad{false, 0, 0, static_cast<ElemT>(0)};
        constexpr uint32_t blockLen = GDN2_DIM * sizeof(ElemT);
        const uint64_t tokenStrideElems = strides[1];
        const bool can2d = (curBt == 1u) ||
            (tokenStrideElems >= GDN2_DIM &&
             (tokenStrideElems - GDN2_DIM) <= (kMax2dStrideBytes / sizeof(ElemT)));
        if (can2d) {
            const int64_t globalToken0 = seqStart_ + blkStart;
            const uint64_t off0 = InputOffset(strides, batch, blkStart, globalToken0, head);
            const int64_t srcGapBytes = (curBt > 1u)
                ? static_cast<int64_t>((tokenStrideElems - GDN2_DIM) * sizeof(ElemT))
                : 0;
            DataCopyPad(dst, src[off0],
                        DataCopyExtParams{static_cast<uint16_t>(curBt), blockLen, srcGapBytes, 0, 0},
                        pad);
            return;
        }
        // Fallback: per-token 1D DataCopyPad when token stride < GDN2_DIM or gap exceeds hardware 2D limit
        for (uint32_t bi = 0; bi < curBt; ++bi) {
            const int64_t tokenPos = blkStart + static_cast<int64_t>(bi);
            const int64_t globalToken = seqStart_ + tokenPos;
            const uint64_t off = InputOffset(strides, batch, tokenPos, globalToken, head);
            DataCopyPad(dst[bi * GDN2_DIM], src[off],
                        DataCopyExtParams{1, blockLen, 0, 0, 0}, pad);
        }
    }

    __aicore__ inline __attribute__((always_inline)) void LoadBlockInputs(
        uint32_t slot, uint64_t batch, int64_t blkStart,
        uint32_t curBt, uint64_t qkHead, uint64_t hv, bool reuseQk)
    {
        if (!reuseQk) {
            LoadTensorBlock2D(qLocal_[slot], queryGm_, qStrides_, batch, blkStart, curBt, qkHead);
            LoadTensorBlock2D(kLocal_[slot], keyGm_, kStrides_, batch, blkStart, curBt, qkHead);
        }
        LoadTensorBlock2D(vLocal_[slot], valueGm_, vStrides_, batch, blkStart, curBt, hv);
        LoadTensorBlock2D(gLocal_[slot], gGm_, gStrides_, batch, blkStart, curBt, hv);
        LoadTensorBlock2D(bLocal_[slot], bGm_, bStrides_, batch, blkStart, curBt, hv);
        LoadTensorBlock2D(wLocal_[slot], wGm_, wStrides_, batch, blkStart, curBt, hv);
    }

    __aicore__ inline __attribute__((always_inline)) void StoreOutBlock(
        const LocalTensor<bfloat16_t> &src, uint64_t blkStart, uint32_t curBt, uint64_t hv)
    {
        constexpr uint32_t blockLen = GDN2_DIM * sizeof(bfloat16_t);
        const uint64_t dstGapBytes = (valueHeads_ - 1u) * static_cast<uint64_t>(blockLen);
        if (curBt == 1u || dstGapBytes <= kMax2dStrideBytes) {
            const uint64_t globalToken0 =
                static_cast<uint64_t>(seqStart_ + static_cast<int64_t>(blkStart));
            const uint64_t outOffset0 = (globalToken0 * valueHeads_ + hv) * GDN2_DIM;
            const int64_t strideBytes = (curBt > 1u) ? static_cast<int64_t>(dstGapBytes) : 0;
            DataCopyPad(outGm_[outOffset0], src,
                        DataCopyExtParams{static_cast<uint16_t>(curBt), blockLen, 0, strideBytes, 0});
            return;
        }
        for (uint32_t bi = 0; bi < curBt; ++bi) {
            const uint64_t globalToken =
                static_cast<uint64_t>(seqStart_ + static_cast<int64_t>(blkStart + bi));
            const uint64_t outOffset = (globalToken * valueHeads_ + hv) * GDN2_DIM;
            DataCopyPad(outGm_[outOffset], src[bi * GDN2_DIM],
                        DataCopyExtParams{1, blockLen, 0, 0, 0});
        }
    }

    __aicore__ inline __attribute__((always_inline)) uint64_t InputOffset(
        const uint64_t *strides, uint64_t batch, int64_t tokenPos, int64_t globalToken, uint64_t head) const
    {
        if (varlen_) {
            return static_cast<uint64_t>(globalToken) * strides[1] + head * strides[2];
        }
        return batch * strides[0] + static_cast<uint64_t>(tokenPos) * strides[1] + head * strides[2];
    }

    __aicore__ inline __attribute__((always_inline)) uint64_t StateOffset(
        const uint64_t *st, uint64_t slot, uint64_t hv) const
    {
        return slot * st[0] + hv * st[1];
    }

    __aicore__ inline __attribute__((always_inline)) void LoadStateFp32Async(
        const LocalTensor<float> &dstBank, uint64_t slot, uint64_t hv)
    {
        if constexpr (std::is_same<StateType, float>::value) {
            const uint64_t off = StateOffset(stateStrides_, slot, hv);
            const DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
            DataCopyPad(dstBank, initStateGm_[off],
                        DataCopyExtParams{1, GDN2_STATE_ELEMS * sizeof(float), 0, 0, 0}, pad);
        }
    }

    __aicore__ inline __attribute__((always_inline)) void StoreStateFp32Async(
        const LocalTensor<float> &srcBank, uint64_t slot, uint64_t hv)
    {
        if constexpr (std::is_same<StateType, float>::value) {
            if (inplaceFinal_) {
                const uint64_t off = StateOffset(stateOutStrides_, slot, hv);
                DataCopyPad(stateOutGm_[off], srcBank,
                            DataCopyExtParams{1, GDN2_STATE_ELEMS * sizeof(float), 0, 0, 0});
            } else {
                const uint64_t off = StateOffset(finalStateStrides_, slot, hv);
                DataCopyPad(finalStateGm_[off], srcBank,
                            DataCopyExtParams{1, GDN2_STATE_ELEMS * sizeof(float), 0, 0, 0});
            }
        }
    }

    __aicore__ inline void LoadStateBf16(uint64_t slot, uint64_t hv)
    {
        const uint64_t off = StateOffset(stateStrides_, slot, hv);
        const DataCopyPadExtParams<StateType> pad{false, 0, 0, static_cast<StateType>(0)};
        DataCopyPad(stateIo_, initStateGm_[off],
                    DataCopyExtParams{1, GDN2_STATE_ELEMS * sizeof(StateType), 0, 0, 0}, pad);
        PipeBarrier<PIPE_ALL>();
        Cast(stateFp32_, stateIo_, RoundMode::CAST_NONE, GDN2_STATE_ELEMS);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void StoreStateBf16(uint64_t slot, uint64_t hv)
    {
        Cast(stateIo_, stateFp32_, RoundMode::CAST_RINT, GDN2_STATE_ELEMS);
        PipeBarrier<PIPE_ALL>();
        if (inplaceFinal_) {
            const uint64_t off = StateOffset(stateOutStrides_, slot, hv);
            DataCopyPad(stateOutGm_[off], stateIo_,
                        DataCopyExtParams{1, GDN2_STATE_ELEMS * sizeof(StateType), 0, 0, 0});
        } else {
            const uint64_t off = StateOffset(finalStateStrides_, slot, hv);
            DataCopyPad(finalStateGm_[off], stateIo_,
                        DataCopyExtParams{1, GDN2_STATE_ELEMS * sizeof(StateType), 0, 0, 0});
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

    LocalTensor<float> stateBanks_[GDN2_STATE_BANKS];
    LocalTensor<StateType> stateIo_;
    LocalTensor<float> stateFp32_;
    LocalTensor<bfloat16_t> qLocal_[2];
    LocalTensor<bfloat16_t> kLocal_[2];
    LocalTensor<bfloat16_t> vLocal_[2];
    LocalTensor<GateType> gLocal_[2];
    LocalTensor<BwType> bLocal_[2];
    LocalTensor<BwType> wLocal_[2];
    LocalTensor<bfloat16_t> oBf16_[2];
    LocalTensor<float> biasLocal_[2];
    LocalTensor<bfloat16_t> biasRaw_[2];
    LocalTensor<float> wq_;
    LocalTensor<float> wk_;
    LocalTensor<float> wa_;
    LocalTensor<float> we_;
    LocalTensor<float> wz_;
    LocalTensor<float> oF32_;
    LocalTensor<float> aLogUb_;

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
    bool hasInitState_;
    bool hasDtBias_;
    bool stateVFirst_;
    bool is2dSidx_;
    bool storeFinal_;
    bool inplaceFinal_;
    uint64_t blockIdx_;
    uint64_t seqBatch_;
    int64_t seqStart_;
    int64_t seqEnd_;
    bool seqValid_ = false;
    bool aLogCached_ = false;
};

} // namespace RecurrentGdn2

#endif // RECURRENT_GDN2_ARCH35_H
