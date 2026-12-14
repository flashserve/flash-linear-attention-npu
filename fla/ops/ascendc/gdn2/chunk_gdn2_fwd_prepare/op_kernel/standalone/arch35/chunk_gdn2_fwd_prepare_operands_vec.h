/** Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause */
#pragma once

#include "kernel_operator.h"
#include "kernel_utils/vector/regbase.hpp"
#include "../chunk_gdn2_fwd_prepare_policy.h"

namespace Gdn2Prepare::Arch35::Detail {
using namespace AscendC::MicroAPI;

__simd_vf__ inline void MaxAbsIncrement(__ubuf__ float *dst, __ubuf__ float *gate,
                                        uint16_t rows)
{
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> peak;
    Duplicate(peak, 0.0F, full);
    for (uint16_t i = 0; i < rows; ++i) {
        RegTensor<float> lo;
        RegTensor<float> hi;
        LoadAlign(lo, gate + i*128);
        LoadAlign(hi, gate + i*128 + 64);
        Abs(lo, lo, full);
        Abs(hi, hi, full);
        Max(peak, peak, lo, full);
        Max(peak, peak, hi, full);
    }
    ReduceMax(peak, peak, full);
    MaskReg first = CreateMask<float, MaskPattern::VL1>();
    StoreAlign(dst, peak, first);
}

__simd_vf__ inline void SumScoreProduct(__ubuf__ float *dst, __ubuf__ float *product)
{
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> lo;
    RegTensor<float> hi;
    LoadAlign(lo, product);
    LoadAlign(hi, product + 64);
    Add(lo, lo, hi, full);
    ReduceSum(lo, lo, full);
    MaskReg first = CreateMask<float, MaskPattern::VL1>();
    StoreAlign(dst, lo, first);
}


// Bounded raw safe-sigmoid only. GPU-visible contract is unaltered: strict float32
// add/bias, multiply, exp, add, ordinary division, scaling, then ascending-time prefix.
template <bool Bias>
__simd_vf__ inline void SafeGatePrefix(__ubuf__ float *g, __ubuf__ float *dt,
                                      uint16_t rows, float negativeA, float lower,
                                      float stepScale)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> bias0, bias1, bound, prev0, prev1;
    Duplicate(bound, lower, mask);
    if constexpr (Bias) { LoadAlign(bias0, dt); LoadAlign(bias1, dt + 64); }
    for (uint16_t i = 0; i < rows; ++i) {
        RegTensor<float> x, y;
        auto row = g + i * 128;
        LoadAlign(x, row); LoadAlign(y, row + 64);
        if constexpr (Bias) { Add(x,x,bias0,mask); Add(y,y,bias1,mask); }
        Muls(x,x,negativeA,mask); Muls(y,y,negativeA,mask);
        Exp(x,x,mask); Exp(y,y,mask);
        Adds(x,x,1.0F,mask); Adds(y,y,1.0F,mask);
        Div(x,bound,x,mask); Div(y,bound,y,mask);
        Muls(x,x,stepScale,mask); Muls(y,y,stepScale,mask);
        if (i != 0) { Add(x,x,prev0,mask); Add(y,y,prev1,mask); }
        StoreAlign(row,x,mask); StoreAlign(row+64,y,mask);
        prev0=x; prev1=y;
    }
}

template <bool Bias>
__simd_vf__ inline void SafeGateResident(__ubuf__ float *g, __ubuf__ float *dt,
                                      __ubuf__ float *aLog, uint16_t rows, float lower,
                                      float stepScale)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> bias0, bias1, bound, prev0, prev1;
    RegTensor<float> negativeA;
    LoadAlign<float, LoadDist::DIST_BRC_B32>(negativeA, aLog);
    Exp(negativeA,negativeA,mask);
    Muls(negativeA,negativeA,-1.0F,mask);
    Duplicate(bound, lower, mask);
    if constexpr (Bias) { LoadAlign(bias0, dt); LoadAlign(bias1, dt + 64); }
    for (uint16_t i = 0; i < rows; ++i) {
        RegTensor<float> x, y;
        auto row = g + i * 128;
        LoadAlign(x, row); LoadAlign(y, row + 64);
        Adds(x,x,0.0F,mask); Adds(y,y,0.0F,mask); // original in-place FP32 gate canonicalization
        if constexpr (Bias) { Add(x,x,bias0,mask); Add(y,y,bias1,mask); }
        Mul(x,x,negativeA,mask); Mul(y,y,negativeA,mask);
        Exp(x,x,mask); Exp(y,y,mask);
        Adds(x,x,1.0F,mask); Adds(y,y,1.0F,mask);
        Div(x,bound,x,mask); Div(y,bound,y,mask);
        Muls(x,x,stepScale,mask); Muls(y,y,stepScale,mask);
        if (i != 0) { Add(x,x,prev0,mask); Add(y,y,prev1,mask); }
        StoreAlign(row,x,mask); StoreAlign(row+64,y,mask);
        prev0=x; prev1=y;
    }
}

__simd_vf__ inline void AccumulateFullGate(__ubuf__ float *g)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> carryEven;
    RegTensor<float> carryOdd;
    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(carryEven, carryOdd, g);
    for (uint16_t row = 1; row < Shape::kChunkRows; ++row) {
        auto src = g + row * Shape::kHeadDim;
        RegTensor<float> even;
        RegTensor<float> odd;
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(even, odd, src);
        Add(carryEven, even, carryEven, mask);
        Add(carryOdd, odd, carryOdd, mask);
        StoreAlign<float, StoreDist::DIST_INTLV_B32>(src, carryEven, carryOdd, mask);
    }
}

__simd_callee__ inline void LoadBf16RowAsFp32(RegTensor<float> &even,
    RegTensor<float> &odd, __ubuf__ bfloat16_t *src)
{
    RegTensor<bfloat16_t> packed;
    LoadIn<bfloat16_t, false>(packed, src);
    MaskReg mask = CreateMask<bfloat16_t, MaskPattern::ALL>();
    CastHalf2Float<bfloat16_t>(even, odd, packed, mask);
}

template <bool UseExp2, bool IsRhs = false>
__simd_callee__ inline void ExpGatePair(RegTensor<float> &even,
    RegTensor<float> &odd, MaskReg &mask)
{
    using Domain = ExpDomainTraits<UseExp2>;
    constexpr float lo = Domain::StoredBound(
        IsRhs ? ExpDomain::kV6LowerBase2 : ExpDomain::kV1Bf16LowerBase2);
    constexpr float hi = Domain::StoredBound(
        IsRhs ? ExpDomain::kV6UpperBase2 : ExpDomain::kV1Bf16UpperBase2);
    Maxs(even, even, lo, mask);
    Maxs(odd, odd, lo, mask);
    Mins(even, even, hi, mask);
    Mins(odd, odd, hi, mask);
    if constexpr (UseExp2) {
        Muls(even, even, Domain::expInputScale, mask);
        Muls(odd, odd, Domain::expInputScale, mask);
    }
    Exp(even, even, mask);
    Exp(odd, odd, mask);
}

template <bool UseExp2>
__simd_vf__ inline void BuildKMinus(__ubuf__ bfloat16_t *k, __ubuf__ float *g,
    __ubuf__ float *dst, uint16_t prefix)
{
    constexpr uint16_t dim = Shape::kHeadDim;
    const uint16_t mid = prefix - Shape::kSubChunkRows / 2;
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> refEven;
    RegTensor<float> refOdd;
    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(refEven, refOdd, g + mid * dim);
    for (uint16_t row = 0; row < prefix; ++row) {
        const uint32_t offset = row * dim;
        RegTensor<float> factorEven;
        RegTensor<float> factorOdd;
        RegTensor<float> kEven;
        RegTensor<float> kOdd;
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(factorEven, factorOdd, g + offset);
        Sub(factorEven, refEven, factorEven, mask);
        Sub(factorOdd, refOdd, factorOdd, mask);
        ExpGatePair<UseExp2>(factorEven, factorOdd, mask);
        LoadBf16RowAsFp32(kEven, kOdd, k + offset);
        Mul(kEven, kEven, factorEven, mask);
        Mul(kOdd, kOdd, factorOdd, mask);
        StoreAlign<float, StoreDist::DIST_INTLV_B32>(dst + offset, kEven, kOdd, mask);
    }
}

__simd_callee__ inline void StoreScoreRowNz(__ubuf__ float* dst,uint16_t r,uint16_t rows,
 RegTensor<float>& ev,RegTensor<float>& od,MaskReg& mask) {
 RegTensor<float> low,high;Interleave(low,high,ev,od);
 StoreAlign<float,DataCopyMode::DATA_BLOCK_COPY>(dst+r*8,low,rows,mask);
 StoreAlign<float,DataCopyMode::DATA_BLOCK_COPY>(dst+r*8+64*rows,high,rows,mask);
}
template <bool UseExp2>
__simd_vf__ inline void BuildKMinusNz(__ubuf__ bfloat16_t *k, __ubuf__ float *g,
    __ubuf__ float *dst, uint16_t prefix)
{
    constexpr uint16_t dim = Shape::kHeadDim;
    const uint16_t mid = prefix - Shape::kSubChunkRows / 2;
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> refEven;
    RegTensor<float> refOdd;
    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(refEven, refOdd, g + mid * dim);
    for (uint16_t row = 0; row < prefix; ++row) {
        const uint32_t offset = row * dim;
        RegTensor<float> factorEven;
        RegTensor<float> factorOdd;
        RegTensor<float> kEven;
        RegTensor<float> kOdd;
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(factorEven, factorOdd, g + offset);
        Sub(factorEven, refEven, factorEven, mask);
        Sub(factorOdd, refOdd, factorOdd, mask);
        ExpGatePair<UseExp2>(factorEven, factorOdd, mask);
        LoadBf16RowAsFp32(kEven, kOdd, k + offset);
        Mul(kEven, kEven, factorEven, mask);
        Mul(kOdd, kOdd, factorOdd, mask);
        StoreScoreRowNz(dst,row,prefix,kEven,kOdd,mask);
    }
}

template <bool UseExp2>
__simd_vf__ inline void BuildPlus(__ubuf__ bfloat16_t *q, __ubuf__ bfloat16_t *k,
    __ubuf__ float *g, __ubuf__ float *b, __ubuf__ float *qPlus, __ubuf__ float *kPlus)
{
    constexpr uint16_t dim = Shape::kHeadDim;
    constexpr uint16_t rows = Shape::kSubChunkRows;
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    for (uint16_t band = 0; band < Shape::kSubChunkCount; ++band) {
        const uint16_t begin = band * rows;
        const uint16_t mid = begin + rows / 2;
        RegTensor<float> refEven;
        RegTensor<float> refOdd;
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(refEven, refOdd, g + mid * dim);
        for (uint16_t row = begin; row < begin + rows; ++row) {
            const uint32_t offset = row * dim;
            RegTensor<float> factorEven;
            RegTensor<float> factorOdd;
            RegTensor<float> qEven;
            RegTensor<float> qOdd;
            RegTensor<float> kEven;
            RegTensor<float> kOdd;
            RegTensor<float> bEven;
            RegTensor<float> bOdd;
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(factorEven, factorOdd, g + offset);
            Sub(factorEven, factorEven, refEven, mask);
            Sub(factorOdd, factorOdd, refOdd, mask);
            ExpGatePair<UseExp2>(factorEven, factorOdd, mask);
            LoadBf16RowAsFp32(qEven, qOdd, q + offset);
            LoadBf16RowAsFp32(kEven, kOdd, k + offset);
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(bEven, bOdd, b + offset);
            Mul(qEven, qEven, factorEven, mask);
            Mul(qOdd, qOdd, factorOdd, mask);
            Mul(kEven, kEven, bEven, mask);
            Mul(kOdd, kOdd, bOdd, mask);
            Mul(kEven, kEven, factorEven, mask);
            Mul(kOdd, kOdd, factorOdd, mask);
            StoreAlign<float, StoreDist::DIST_INTLV_B32>(qPlus + offset, qEven, qOdd, mask);
            StoreAlign<float, StoreDist::DIST_INTLV_B32>(kPlus + offset, kEven, kOdd, mask);
        }
    }
}

template <bool UseExp2>
__simd_vf__ inline void BuildKMinusTail(__ubuf__ bfloat16_t *k, __ubuf__ float *g,
    __ubuf__ float *dst, uint16_t rows, uint16_t mid)
{
    constexpr uint16_t dim = Shape::kHeadDim;
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> refEven;
    RegTensor<float> refOdd;
    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(refEven, refOdd, g + mid * dim);
    for (uint16_t row = 0; row < rows; ++row) {
        const uint32_t offset = row * dim;
        RegTensor<float> factorEven;
        RegTensor<float> factorOdd;
        RegTensor<float> kEven;
        RegTensor<float> kOdd;
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(factorEven, factorOdd, g + offset);
        Sub(factorEven, refEven, factorEven, mask);
        Sub(factorOdd, refOdd, factorOdd, mask);
        ExpGatePair<UseExp2>(factorEven, factorOdd, mask);
        LoadBf16RowAsFp32(kEven, kOdd, k + offset);
        Mul(kEven, kEven, factorEven, mask);
        Mul(kOdd, kOdd, factorOdd, mask);
        StoreAlign<float, StoreDist::DIST_INTLV_B32>(dst + offset, kEven, kOdd, mask);
    }
}

template <bool UseExp2>
__simd_vf__ inline void BuildPlusTail(__ubuf__ bfloat16_t *q, __ubuf__ bfloat16_t *k,
    __ubuf__ float *g, __ubuf__ float *b, __ubuf__ float *qPlus, __ubuf__ float *kPlus, uint16_t valid)
{
    constexpr uint16_t dim = Shape::kHeadDim;
    constexpr uint16_t rows = Shape::kSubChunkRows;
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    for (uint16_t band = 0; band < Shape::kSubChunkCount; ++band) {
        const uint16_t begin = band * rows;
        if(begin>=valid) break;
        const uint16_t end=valid<begin+rows?valid:begin+rows;
        const uint16_t mid=(begin+end)/2;
        RegTensor<float> refEven;
        RegTensor<float> refOdd;
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(refEven, refOdd, g + mid * dim);
        for (uint16_t row = begin; row < end; ++row) {
            const uint32_t offset = row * dim;
            RegTensor<float> factorEven;
            RegTensor<float> factorOdd;
            RegTensor<float> qEven;
            RegTensor<float> qOdd;
            RegTensor<float> kEven;
            RegTensor<float> kOdd;
            RegTensor<float> bEven;
            RegTensor<float> bOdd;
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(factorEven, factorOdd, g + offset);
            Sub(factorEven, factorEven, refEven, mask);
            Sub(factorOdd, factorOdd, refOdd, mask);
            ExpGatePair<UseExp2>(factorEven, factorOdd, mask);
            LoadBf16RowAsFp32(qEven, qOdd, q + offset);
            LoadBf16RowAsFp32(kEven, kOdd, k + offset);
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(bEven, bOdd, b + offset);
            Mul(qEven, qEven, factorEven, mask);
            Mul(qOdd, qOdd, factorOdd, mask);
            Mul(kEven, kEven, bEven, mask);
            Mul(kOdd, kOdd, bOdd, mask);
            Mul(kEven, kEven, factorEven, mask);
            Mul(kOdd, kOdd, factorOdd, mask);
            StoreAlign<float, StoreDist::DIST_INTLV_B32>(qPlus + offset, qEven, qOdd, mask);
            StoreAlign<float, StoreDist::DIST_INTLV_B32>(kPlus + offset, kEven, kOdd, mask);
        }
    }
}

constexpr CastTrait kRhsCastEven = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::MERGING,
    AscendC::RoundMode::CAST_RINT,
};
constexpr CastTrait kRhsCastOdd = {
    RegLayout::ONE, SatMode::NO_SAT, MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

__simd_callee__ inline void RoundRhsBf16(RegTensor<bfloat16_t> &packed,
    RegTensor<float> &even, RegTensor<float> &odd, MaskReg &mask)
{
    Cast<bfloat16_t, float, kRhsCastOdd>(packed, odd, mask);
    Cast<bfloat16_t, float, kRhsCastEven>(packed, even, mask);
}

template <bool UseExp2, bool Tail>
__simd_vf__ inline void BuildFullRhs(__ubuf__ bfloat16_t *q,
    __ubuf__ bfloat16_t *kg, __ubuf__ bfloat16_t *v, __ubuf__ float *g,
    __ubuf__ float *b, __ubuf__ float *w, __ubuf__ bfloat16_t *qgScaled,
    float scale, uint16_t rows)
{
    const uint16_t valid = Tail ? rows : Shape::kChunkRows;
    constexpr uint16_t dim = Shape::kHeadDim;
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    MaskReg bf16Mask = CreateMask<bfloat16_t, MaskPattern::ALL>();
    RegTensor<float> lastEven;
    RegTensor<float> lastOdd;
    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(
        lastEven, lastOdd, g + (valid - 1) * dim);
    for (uint16_t row = 0; row < valid; ++row) {
        const uint32_t offset = row * dim;
        RegTensor<float> gEven;
        RegTensor<float> gOdd;
        RegTensor<float> factorEven;
        RegTensor<float> factorOdd;
        RegTensor<float> qEven;
        RegTensor<float> qOdd;
        RegTensor<float> kEven;
        RegTensor<float> kOdd;
        RegTensor<float> bEven;
        RegTensor<float> bOdd;
        RegTensor<bfloat16_t> packed;
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(gEven, gOdd, g + offset);
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(factorEven, factorOdd, g + offset);
        ExpGatePair<UseExp2, true>(factorEven, factorOdd, mask);
        LoadBf16RowAsFp32(qEven, qOdd, q + offset);
        Mul(qEven, qEven, factorEven, mask);
        Mul(qOdd, qOdd, factorOdd, mask);
        // Preserve the BF16 rounding of qg before applying scale.
        RoundRhsBf16(packed, qEven, qOdd, mask);
        CastHalf2Float<bfloat16_t>(qEven, qOdd, packed, bf16Mask);
        Muls(qEven, qEven, scale, mask);
        Muls(qOdd, qOdd, scale, mask);
        RoundRhsBf16(packed, qEven, qOdd, mask);
        StoreAlign(qgScaled + offset, packed, bf16Mask);

        LoadBf16RowAsFp32(kEven, kOdd, kg + offset);
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(bEven, bOdd, b + offset);
        Mul(bEven, kEven, bEven, mask);
        Mul(bOdd, kOdd, bOdd, mask);
        Mul(bEven, bEven, factorEven, mask);
        Mul(bOdd, bOdd, factorOdd, mask);
        StoreAlign<float, StoreDist::DIST_INTLV_B32>(b + offset, bEven, bOdd, mask);

        Sub(gEven, lastEven, gEven, mask);
        Sub(gOdd, lastOdd, gOdd, mask);
        ExpGatePair<UseExp2, true>(gEven, gOdd, mask);
        Mul(kEven, kEven, gEven, mask);
        Mul(kOdd, kOdd, gOdd, mask);
        RoundRhsBf16(packed, kEven, kOdd, mask);
        StoreAlign(kg + offset, packed, bf16Mask);
    }
    for (uint16_t row = 0; row < valid; ++row) {
        const uint32_t offset = row * dim;
        RegTensor<float> vEven;
        RegTensor<float> vOdd;
        RegTensor<float> wEven;
        RegTensor<float> wOdd;
        LoadBf16RowAsFp32(vEven, vOdd, v + offset);
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(wEven, wOdd, w + offset);
        Mul(vEven, vEven, wEven, mask);
        Mul(vOdd, vOdd, wOdd, mask);
        StoreAlign<float, StoreDist::DIST_INTLV_B32>(w + offset, vEven, vOdd, mask);
    }
    if constexpr(Tail) {
        const uint16_t padded = valid>32 ? 64 : 32;RegTensor<float> zero;Duplicate(zero,0.0f,mask);
        for(uint16_t row=valid;row<padded;++row) {
            const uint32_t off=row*dim;
            StoreAlign(b+off,zero,mask);StoreAlign(b+off+64,zero,mask);
            StoreAlign(w+off,zero,mask);StoreAlign(w+off+64,zero,mask);
        }
    }
}

template <bool UseExp2>
__simd_vf__ inline void BuildFlaBfRhs(__ubuf__ bfloat16_t *q,
    __ubuf__ bfloat16_t *kg, __ubuf__ bfloat16_t *v, __ubuf__ float *g,
    __ubuf__ float *b, __ubuf__ float *w, __ubuf__ bfloat16_t *qgScaled,
    float scale)
{
    constexpr uint16_t dim = Shape::kHeadDim;
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    MaskReg bf16Mask = CreateMask<bfloat16_t, MaskPattern::ALL>();
    RegTensor<float> lastEven;
    RegTensor<float> lastOdd;
    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(
        lastEven, lastOdd, g + (Shape::kChunkRows - 1) * dim);
    for (uint16_t row = 0; row < Shape::kChunkRows; ++row) {
        const uint32_t offset = row * dim;
        RegTensor<float> gEven;
        RegTensor<float> gOdd;
        RegTensor<float> factorEven;
        RegTensor<float> factorOdd;
        RegTensor<float> qEven;
        RegTensor<float> qOdd;
        RegTensor<float> kEven;
        RegTensor<float> kOdd;
        RegTensor<float> bEven;
        RegTensor<float> bOdd;
        RegTensor<bfloat16_t> packed;
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(gEven, gOdd, g + offset);
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(factorEven, factorOdd, g + offset);
        ExpGatePair<UseExp2, true>(factorEven, factorOdd, mask);
        LoadBf16RowAsFp32(qEven, qOdd, q + offset);
        Mul(qEven, qEven, factorEven, mask);
        Mul(qOdd, qOdd, factorOdd, mask);
        // Preserve the BF16 rounding of qg before applying scale.
        RoundRhsBf16(packed, qEven, qOdd, mask);
        CastHalf2Float<bfloat16_t>(qEven, qOdd, packed, bf16Mask);
        Muls(qEven, qEven, scale, mask);
        Muls(qOdd, qOdd, scale, mask);
        RoundRhsBf16(packed, qEven, qOdd, mask);
        StoreAlign(qgScaled + offset, packed, bf16Mask);

        LoadBf16RowAsFp32(kEven, kOdd, kg + offset);
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(bEven, bOdd, b + offset);
        Mul(bEven, kEven, bEven, mask);
        Mul(bOdd, kOdd, bOdd, mask);
        Mul(bEven, bEven, factorEven, mask);
        Mul(bOdd, bOdd, factorOdd, mask);
        RoundRhsBf16(packed, bEven, bOdd, mask);
        // q row is dead after producing qgScaled on the forward-only route.
        StoreAlign(q + offset, packed, bf16Mask);

        Sub(gEven, lastEven, gEven, mask);
        Sub(gOdd, lastOdd, gOdd, mask);
        ExpGatePair<UseExp2, true>(gEven, gOdd, mask);
        Mul(kEven, kEven, gEven, mask);
        Mul(kOdd, kOdd, gOdd, mask);
        RoundRhsBf16(packed, kEven, kOdd, mask);
        StoreAlign(kg + offset, packed, bf16Mask);
    }
    for (uint16_t row = 0; row < Shape::kChunkRows; ++row) {
        const uint32_t offset = row * dim;
        RegTensor<float> vEven;
        RegTensor<float> vOdd;
        RegTensor<float> wEven;
        RegTensor<float> wOdd;
        LoadBf16RowAsFp32(vEven, vOdd, v + offset);
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(wEven, wOdd, w + offset);
        Mul(vEven, vEven, wEven, mask);
        Mul(vOdd, vOdd, wOdd, mask);
        RegTensor<bfloat16_t> narrowV;
        RoundRhsBf16(narrowV, vEven, vOdd, mask);StoreAlign(v + offset, narrowV, bf16Mask);
    }
}
template <bool UseExp2>
__simd_vf__ inline void BuildTailFlaBfRhs(__ubuf__ bfloat16_t *q,
    __ubuf__ bfloat16_t *kg, __ubuf__ bfloat16_t *v, __ubuf__ float *g,
    __ubuf__ float *b, __ubuf__ float *w, __ubuf__ bfloat16_t *qgScaled,
    float scale, uint16_t validRows)
{
    constexpr uint16_t dim = Shape::kHeadDim;
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    MaskReg bf16Mask = CreateMask<bfloat16_t, MaskPattern::ALL>();
    RegTensor<float> lastEven;
    RegTensor<float> lastOdd;
    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(
        lastEven, lastOdd, g + (validRows - 1) * dim);
    for (uint16_t row = 0; row < validRows; ++row) {
        const uint32_t offset = row * dim;
        RegTensor<float> gEven;
        RegTensor<float> gOdd;
        RegTensor<float> factorEven;
        RegTensor<float> factorOdd;
        RegTensor<float> qEven;
        RegTensor<float> qOdd;
        RegTensor<float> kEven;
        RegTensor<float> kOdd;
        RegTensor<float> bEven;
        RegTensor<float> bOdd;
        RegTensor<bfloat16_t> packed;
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(gEven, gOdd, g + offset);
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(factorEven, factorOdd, g + offset);
        ExpGatePair<UseExp2, true>(factorEven, factorOdd, mask);
        LoadBf16RowAsFp32(qEven, qOdd, q + offset);
        Mul(qEven, qEven, factorEven, mask);
        Mul(qOdd, qOdd, factorOdd, mask);
        // Preserve the BF16 rounding of qg before applying scale.
        RoundRhsBf16(packed, qEven, qOdd, mask);
        CastHalf2Float<bfloat16_t>(qEven, qOdd, packed, bf16Mask);
        Muls(qEven, qEven, scale, mask);
        Muls(qOdd, qOdd, scale, mask);
        RoundRhsBf16(packed, qEven, qOdd, mask);
        StoreAlign(qgScaled + offset, packed, bf16Mask);

        LoadBf16RowAsFp32(kEven, kOdd, kg + offset);
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(bEven, bOdd, b + offset);
        Mul(bEven, kEven, bEven, mask);
        Mul(bOdd, kOdd, bOdd, mask);
        Mul(bEven, bEven, factorEven, mask);
        Mul(bOdd, bOdd, factorOdd, mask);
        RoundRhsBf16(packed, bEven, bOdd, mask);
        // q row is dead after producing qgScaled on the forward-only route.
        StoreAlign(q + offset, packed, bf16Mask);

        Sub(gEven, lastEven, gEven, mask);
        Sub(gOdd, lastOdd, gOdd, mask);
        ExpGatePair<UseExp2, true>(gEven, gOdd, mask);
        Mul(kEven, kEven, gEven, mask);
        Mul(kOdd, kOdd, gOdd, mask);
        RoundRhsBf16(packed, kEven, kOdd, mask);
        StoreAlign(kg + offset, packed, bf16Mask);
    }
    for (uint16_t row = 0; row < validRows; ++row) {
        const uint32_t offset = row * dim;
        RegTensor<float> vEven;
        RegTensor<float> vOdd;
        RegTensor<float> wEven;
        RegTensor<float> wOdd;
        LoadBf16RowAsFp32(vEven, vOdd, v + offset);
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(wEven, wOdd, w + offset);
        Mul(vEven, vEven, wEven, mask);
        Mul(vOdd, vOdd, wOdd, mask);
        RegTensor<bfloat16_t> narrowV;
        RoundRhsBf16(narrowV, vEven, vOdd, mask);StoreAlign(v + offset, narrowV, bf16Mask);
    }
    const uint16_t padded = ((validRows + 15) / 16) * 16;
    RegTensor<bfloat16_t> zero; Duplicate(zero, (bfloat16_t)0, bf16Mask);
    for (uint16_t row = validRows; row < padded; ++row) {
        StoreAlign(q + row * dim, zero, bf16Mask);
        StoreAlign(v + row * dim, zero, bf16Mask);
    }

}

} // namespace Gdn2Prepare::Arch35::Detail
