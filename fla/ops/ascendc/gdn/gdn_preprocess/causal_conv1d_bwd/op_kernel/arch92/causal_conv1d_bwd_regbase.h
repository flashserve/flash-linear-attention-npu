/**
 * Copyright (c) 2025 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#ifndef ASCENDC_CAUSAL_CONV1D_BWD_ARCH92_REGBASE_H_
#define ASCENDC_CAUSAL_CONV1D_BWD_ARCH92_REGBASE_H_

#include "kernel_utils/vector/regbase.hpp"

namespace NsCausalConv1dBwd {
using namespace AscendC;
using namespace AscendC::MicroAPI;

constexpr uint32_t BWD_DIRECT_BD = 64;
constexpr uint32_t BWD_DIRECT_W_MAX = 8;
constexpr uint32_t BWD_TAP_REVERSE_STEP = 1;

constexpr CastTrait B16_TO_F32_ZERO = {
    RegLayout::ZERO,
    SatMode::UNKNOWN,
    MaskMergeMode::ZEROING,
    RoundMode::UNKNOWN,
};

template <typename T>
__simd_callee__ inline void LoadAsFloatPair(
    RegTensor<float> &zero, RegTensor<float> &one, __ubuf__ T *src, MaskReg &maskB16)
{
    if constexpr (std::is_same<T, float>()) {
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(zero, one, reinterpret_cast<__ubuf__ float *>(src));
    } else if constexpr (std::is_same<T, half>()) {
        RegTensor<half> raw;
        LoadIn<T, false>(raw, src);
        CastHalf2Float<half>(zero, one, raw, maskB16);
    } else {
        static_assert(!std::is_same<T, T>::value, "LoadAsFloatPair supports float/half only");
    }
}

__simd_callee__ inline void LoadFloatPair(
    RegTensor<float> &zero, RegTensor<float> &one, __ubuf__ float *src)
{
    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(zero, one, src);
}

__simd_callee__ inline void StoreFloatPair(
    __ubuf__ float *dst, RegTensor<float> &zero, RegTensor<float> &one, MaskReg &maskF32)
{
    StoreAlign<float, StoreDist::DIST_INTLV_B32>(dst, zero, one, maskF32);
}

__simd_callee__ inline void AddPair(
    RegTensor<float> &dstZero, RegTensor<float> &dstOne,
    RegTensor<float> &srcZero, RegTensor<float> &srcOne, MaskReg &maskF32)
{
    Add(dstZero, dstZero, srcZero, maskF32);
    Add(dstOne, dstOne, srcOne, maskF32);
}

__simd_callee__ inline void MulPair(
    RegTensor<float> &dstZero, RegTensor<float> &dstOne,
    RegTensor<float> &lhsZero, RegTensor<float> &lhsOne,
    RegTensor<float> &rhsZero, RegTensor<float> &rhsOne, MaskReg &maskF32)
{
    Mul(dstZero, lhsZero, rhsZero, maskF32);
    Mul(dstOne, lhsOne, rhsOne, maskF32);
}

__simd_callee__ inline void ApplySiluBackwardOne(
    RegTensor<float> &dy, RegTensor<float> &y, MaskReg &maskF32)
{
    RegTensor<float> e;
    RegTensor<float> d;
    Muls(e, y, -1.0f, maskF32);
    Exp(e, e, maskF32);
    Adds(d, e, 1.0f, maskF32);
    Mul(e, e, y, maskF32);
    Add(e, d, e, maskF32);
    Mul(d, d, d, maskF32);
    Div(d, e, d, maskF32);
    Mul(dy, dy, d, maskF32);
}

__simd_callee__ inline void ApplySiluBackwardPair(
    RegTensor<float> &dyZero, RegTensor<float> &dyOne,
    RegTensor<float> &yZero, RegTensor<float> &yOne, MaskReg &maskF32)
{
    ApplySiluBackwardOne(dyZero, yZero, maskF32);
    ApplySiluBackwardOne(dyOne, yOne, maskF32);
}

__simd_callee__ inline void StoreDwSum(
    __ubuf__ float *dwAddr, RegTensor<float> &sumZero, RegTensor<float> &sumOne,
    uint32_t wIdx, MaskReg &maskF32)
{
    RegTensor<float> oldZero;
    RegTensor<float> oldOne;
    LoadFloatPair(oldZero, oldOne, dwAddr + wIdx * BWD_DIRECT_BD);
    AddPair(oldZero, oldOne, sumZero, sumOne, maskF32);
    StoreFloatPair(dwAddr + wIdx * BWD_DIRECT_BD, oldZero, oldOne, maskF32);
}

template <uint32_t BD>
__simd_callee__ inline MaskReg MaskF32ForBd()
{
    if constexpr (BD == BWD_DIRECT_BD) {
        return CreateMask<float, MaskPattern::ALL>();
    } else {
        uint32_t bdCnt = BD;
        return UpdateMask<float>(bdCnt);
    }
}

template <typename T>
__simd_callee__ inline void LoadB16AsFloat(
    RegTensor<float> &dst, __ubuf__ T *src, MaskReg &maskF32)
{
    if constexpr (std::is_same<T, half>() || std::is_same<T, bfloat16_t>()) {
        RegTensor<T> raw;
        DataCopy<T, LoadDist::DIST_UNPACK_B16>(raw, src);
        Cast<float, T, B16_TO_F32_ZERO>(dst, raw, maskF32);
    } else {
        static_assert(!std::is_same<T, T>::value, "LoadB16AsFloat supports half/bfloat16_t only");
    }
}

__simd_callee__ inline void LoadFloatOne(RegTensor<float> &dst, __ubuf__ float *src)
{
    DataCopy<float, LoadDist::DIST_NORM>(dst, src);
}

__simd_callee__ inline void StoreFloatOne(
    __ubuf__ float *dst, RegTensor<float> &src, MaskReg &maskF32)
{
    DataCopy<float, StoreDist::DIST_NORM_B32>(dst, src, maskF32);
}

template <uint32_t BD = BWD_DIRECT_BD>
__simd_callee__ inline void StoreDwSumOne(
    __ubuf__ float *dwAddr, RegTensor<float> &sum, uint32_t wIdx, MaskReg &maskF32)
{
    RegTensor<float> old;
    LoadFloatOne(old, dwAddr + wIdx * BD);
    Add(old, old, sum, maskF32);
    StoreFloatOne(dwAddr + wIdx * BD, old, maskF32);
}

template <typename T, uint32_t BD = BWD_DIRECT_BD>
static __simd_vf__ inline void ComputeActivatedDyB16Vf(
    __ubuf__ T *dyAddr, __ubuf__ T *yAddr, __ubuf__ float *dyActAddr, uint32_t rows)
{
    MaskReg maskF32 = MaskF32ForBd<BD>();

    RegTensor<float> dy;
    RegTensor<float> y;

    for (uint32_t row = 0; row < rows; row++) {
        LoadB16AsFloat<T>(dy, dyAddr + row * BD, maskF32);
        LoadB16AsFloat<T>(y, yAddr + row * BD, maskF32);
        ApplySiluBackwardOne(dy, y, maskF32);
        StoreFloatOne(dyActAddr + row * BD, dy, maskF32);
    }
}

template <typename T, uint32_t BD = BWD_DIRECT_BD, uint32_t W = 0U>
static __simd_vf__ inline void ComputeDxActivatedB16Vf(
    __ubuf__ float *dyActAddr, __ubuf__ T *weightAddr, __ubuf__ float *dxAddr,
    uint32_t rows, uint32_t width)
{
    MaskReg maskF32 = MaskF32ForBd<BD>();

    RegTensor<float> dy;
    RegTensor<float> weight;
    RegTensor<float> dx;
    RegTensor<float> prod;

    if constexpr (W == 4U) {
        RegTensor<float> w0;
        RegTensor<float> w1;
        RegTensor<float> w2;
        RegTensor<float> w3;
        RegTensor<float> dy0;
        RegTensor<float> dy1;
        RegTensor<float> dy2;
        RegTensor<float> dy3;
        LoadB16AsFloat<T>(w0, weightAddr, maskF32);
        LoadB16AsFloat<T>(w1, weightAddr + BD, maskF32);
        LoadB16AsFloat<T>(w2, weightAddr + 2U * BD, maskF32);
        LoadB16AsFloat<T>(w3, weightAddr + 3U * BD, maskF32);
        for (uint32_t row = 0; row < rows; row++) {
            LoadFloatOne(dy0, dyActAddr + row * BD);
            LoadFloatOne(dy1, dyActAddr + (row + 1U) * BD);
            LoadFloatOne(dy2, dyActAddr + (row + 2U) * BD);
            LoadFloatOne(dy3, dyActAddr + (row + 3U) * BD);
            Mul(dx, dy0, w3, maskF32);
            Mul(prod, dy1, w2, maskF32);
            Add(dx, dx, prod, maskF32);
            Mul(prod, dy2, w1, maskF32);
            Add(dx, dx, prod, maskF32);
            Mul(prod, dy3, w0, maskF32);
            Add(dx, dx, prod, maskF32);
            StoreFloatOne(dxAddr + row * BD, dx, maskF32);
        }
        return;
    }

    for (uint32_t row = 0; row < rows; row++) {
        LoadFloatOne(dy, dyActAddr + row * BD);
        LoadB16AsFloat<T>(weight, weightAddr + (width - 1U) * BD, maskF32);
        Mul(dx, dy, weight, maskF32);
        for (uint32_t iW = 1U; iW < width; iW++) {
            uint32_t wIdx = width - iW - 1U;
            LoadFloatOne(dy, dyActAddr + (row + iW) * BD);
            LoadB16AsFloat<T>(weight, weightAddr + wIdx * BD, maskF32);
            Mul(prod, dy, weight, maskF32);
            Add(dx, dx, prod, maskF32);
        }
        StoreFloatOne(dxAddr + row * BD, dx, maskF32);
    }
}

template <typename T, uint32_t BD = BWD_DIRECT_BD, uint32_t W = 0U>
static __simd_vf__ inline void ComputeDwOneActivatedB16Vf(
    __ubuf__ T *xAddr, __ubuf__ float *dyActAddr, __ubuf__ float *dwAddr,
    uint16_t rows, uint16_t width)
{
    MaskReg maskF32 = MaskF32ForBd<BD>();

    RegTensor<float> sum;
    RegTensor<float> x;
    RegTensor<float> dy;
    RegTensor<float> prod;

    if constexpr (W == 4U) {
        RegTensor<float> s0;
        RegTensor<float> s1;
        RegTensor<float> s2;
        RegTensor<float> s3;
        RegTensor<float> dy0;
        RegTensor<float> dy1;
        RegTensor<float> dy2;
        RegTensor<float> dy3;
        Duplicate(s0, 0.0f, maskF32);
        Duplicate(s1, 0.0f, maskF32);
        Duplicate(s2, 0.0f, maskF32);
        Duplicate(s3, 0.0f, maskF32);
        for (uint16_t row = 0; row < rows; row++) {
            LoadB16AsFloat<T>(x, xAddr + row * BD, maskF32);
            LoadFloatOne(dy0, dyActAddr + (row + 3U) * BD);
            LoadFloatOne(dy1, dyActAddr + (row + 2U) * BD);
            LoadFloatOne(dy2, dyActAddr + (row + 1U) * BD);
            LoadFloatOne(dy3, dyActAddr + row * BD);
            Mul(prod, dy0, x, maskF32);
            Add(s0, s0, prod, maskF32);
            Mul(prod, dy1, x, maskF32);
            Add(s1, s1, prod, maskF32);
            Mul(prod, dy2, x, maskF32);
            Add(s2, s2, prod, maskF32);
            Mul(prod, dy3, x, maskF32);
            Add(s3, s3, prod, maskF32);
        }
        StoreDwSumOne<BD>(dwAddr, s0, 0U, maskF32);
        StoreDwSumOne<BD>(dwAddr, s1, 1U, maskF32);
        StoreDwSumOne<BD>(dwAddr, s2, 2U, maskF32);
        StoreDwSumOne<BD>(dwAddr, s3, 3U, maskF32);
        return;
    }

    for (uint16_t wIdx = 0; wIdx < width; wIdx++) {
        Duplicate(sum, 0.0f, maskF32);

        uint16_t iW = static_cast<uint16_t>(width - wIdx - BWD_TAP_REVERSE_STEP);
        for (uint16_t row = 0; row < rows; row++) {
            LoadB16AsFloat<T>(x, xAddr + row * BD, maskF32);
            LoadFloatOne(dy, dyActAddr + (row + iW) * BD);
            Mul(prod, dy, x, maskF32);
            Add(sum, sum, prod, maskF32);
        }

        StoreDwSumOne<BD>(dwAddr, sum, wIdx, maskF32);
    }
}

template <uint32_t BD = BWD_DIRECT_BD>
static __simd_vf__ inline void ComputeDbActivatedB16Vf(
    __ubuf__ float *dyActAddr, __ubuf__ float *dbAddr, uint32_t rows)
{
    MaskReg maskF32 = MaskF32ForBd<BD>();

    RegTensor<float> sum;
    RegTensor<float> dy;
    RegTensor<float> old;

    Duplicate(sum, 0.0f, maskF32);
    for (uint32_t row = 0; row < rows; row++) {
        LoadFloatOne(dy, dyActAddr + row * BD);
        Add(sum, sum, dy, maskF32);
    }

    LoadFloatOne(old, dbAddr);
    Add(old, old, sum, maskF32);
    StoreFloatOne(dbAddr, old, maskF32);
}

template <typename T, uint32_t BD = BWD_DIRECT_BD, uint32_t W = 0U>
static __simd_vf__ inline void ComputeDxDirectB16Vf(
    __ubuf__ T *dyAddr, __ubuf__ T *weightAddr, __ubuf__ float *dxAddr,
    uint32_t rows, uint32_t width)
{
    MaskReg maskF32 = MaskF32ForBd<BD>();

    RegTensor<float> dy;
    RegTensor<float> weight;
    RegTensor<float> dx;
    RegTensor<float> prod;

    if constexpr (W == 4U) {
        RegTensor<float> w0;
        RegTensor<float> w1;
        RegTensor<float> w2;
        RegTensor<float> w3;
        RegTensor<float> dy0;
        RegTensor<float> dy1;
        RegTensor<float> dy2;
        RegTensor<float> dy3;
        LoadB16AsFloat<T>(w0, weightAddr, maskF32);
        LoadB16AsFloat<T>(w1, weightAddr + BD, maskF32);
        LoadB16AsFloat<T>(w2, weightAddr + 2U * BD, maskF32);
        LoadB16AsFloat<T>(w3, weightAddr + 3U * BD, maskF32);
        for (uint32_t row = 0; row < rows; row++) {
            LoadB16AsFloat<T>(dy0, dyAddr + row * BD, maskF32);
            LoadB16AsFloat<T>(dy1, dyAddr + (row + 1U) * BD, maskF32);
            LoadB16AsFloat<T>(dy2, dyAddr + (row + 2U) * BD, maskF32);
            LoadB16AsFloat<T>(dy3, dyAddr + (row + 3U) * BD, maskF32);
            Mul(dx, dy0, w3, maskF32);
            Mul(prod, dy1, w2, maskF32);
            Add(dx, dx, prod, maskF32);
            Mul(prod, dy2, w1, maskF32);
            Add(dx, dx, prod, maskF32);
            Mul(prod, dy3, w0, maskF32);
            Add(dx, dx, prod, maskF32);
            StoreFloatOne(dxAddr + row * BD, dx, maskF32);
        }
        return;
    }

    for (uint32_t row = 0; row < rows; row++) {
        LoadB16AsFloat<T>(dy, dyAddr + row * BD, maskF32);
        LoadB16AsFloat<T>(weight, weightAddr + (width - 1U) * BD, maskF32);
        Mul(dx, dy, weight, maskF32);
        for (uint32_t iW = 1U; iW < width; iW++) {
            uint32_t wIdx = width - iW - 1U;
            LoadB16AsFloat<T>(dy, dyAddr + (row + iW) * BD, maskF32);
            LoadB16AsFloat<T>(weight, weightAddr + wIdx * BD, maskF32);
            Mul(prod, dy, weight, maskF32);
            Add(dx, dx, prod, maskF32);
        }
        StoreFloatOne(dxAddr + row * BD, dx, maskF32);
    }
}

template <typename T, uint32_t BD = BWD_DIRECT_BD, uint32_t W = 0U>
static __simd_vf__ inline void ComputeDwOneDirectB16Vf(
    __ubuf__ T *xAddr, __ubuf__ T *dyAddr, __ubuf__ float *dwAddr,
    uint16_t rows, uint16_t width)
{
    MaskReg maskF32 = MaskF32ForBd<BD>();

    RegTensor<float> sum;
    RegTensor<float> x;
    RegTensor<float> dy;
    RegTensor<float> prod;

    if constexpr (W == 4U) {
        RegTensor<float> s0;
        RegTensor<float> s1;
        RegTensor<float> s2;
        RegTensor<float> s3;
        RegTensor<float> dy0;
        RegTensor<float> dy1;
        RegTensor<float> dy2;
        RegTensor<float> dy3;
        Duplicate(s0, 0.0f, maskF32);
        Duplicate(s1, 0.0f, maskF32);
        Duplicate(s2, 0.0f, maskF32);
        Duplicate(s3, 0.0f, maskF32);
        for (uint16_t row = 0; row < rows; row++) {
            LoadB16AsFloat<T>(x, xAddr + row * BD, maskF32);
            LoadB16AsFloat<T>(dy0, dyAddr + (row + 3U) * BD, maskF32);
            LoadB16AsFloat<T>(dy1, dyAddr + (row + 2U) * BD, maskF32);
            LoadB16AsFloat<T>(dy2, dyAddr + (row + 1U) * BD, maskF32);
            LoadB16AsFloat<T>(dy3, dyAddr + row * BD, maskF32);
            Mul(prod, dy0, x, maskF32);
            Add(s0, s0, prod, maskF32);
            Mul(prod, dy1, x, maskF32);
            Add(s1, s1, prod, maskF32);
            Mul(prod, dy2, x, maskF32);
            Add(s2, s2, prod, maskF32);
            Mul(prod, dy3, x, maskF32);
            Add(s3, s3, prod, maskF32);
        }
        StoreDwSumOne<BD>(dwAddr, s0, 0U, maskF32);
        StoreDwSumOne<BD>(dwAddr, s1, 1U, maskF32);
        StoreDwSumOne<BD>(dwAddr, s2, 2U, maskF32);
        StoreDwSumOne<BD>(dwAddr, s3, 3U, maskF32);
        return;
    }

    for (uint16_t wIdx = 0; wIdx < width; wIdx++) {
        Duplicate(sum, 0.0f, maskF32);

        uint16_t iW = static_cast<uint16_t>(width - wIdx - BWD_TAP_REVERSE_STEP);
        for (uint16_t row = 0; row < rows; row++) {
            LoadB16AsFloat<T>(x, xAddr + row * BD, maskF32);
            LoadB16AsFloat<T>(dy, dyAddr + (row + iW) * BD, maskF32);
            Mul(prod, dy, x, maskF32);
            Add(sum, sum, prod, maskF32);
        }

        StoreDwSumOne<BD>(dwAddr, sum, wIdx, maskF32);
    }
}

template <typename T, uint32_t BD = BWD_DIRECT_BD>
static __simd_vf__ inline void ComputeDbDirectB16Vf(
    __ubuf__ T *dyAddr, __ubuf__ float *dbAddr, uint32_t rows)
{
    MaskReg maskF32 = MaskF32ForBd<BD>();

    RegTensor<float> sum;
    RegTensor<float> dy;
    RegTensor<float> old;

    Duplicate(sum, 0.0f, maskF32);
    for (uint32_t row = 0; row < rows; row++) {
        LoadB16AsFloat<T>(dy, dyAddr + row * BD, maskF32);
        Add(sum, sum, dy, maskF32);
    }

    LoadFloatOne(old, dbAddr);
    Add(old, old, sum, maskF32);
    StoreFloatOne(dbAddr, old, maskF32);
}

template <uint32_t BD>
static __simd_vf__ inline void ComputeActivatedDyF32Vf(
    __ubuf__ float *dyAddr, __ubuf__ float *yAddr, __ubuf__ float *dyActAddr, uint32_t rows)
{
    MaskReg maskF32 = MaskF32ForBd<BD>();

    RegTensor<float> dy;
    RegTensor<float> y;

    for (uint32_t row = 0; row < rows; row++) {
        LoadFloatOne(dy, dyAddr + row * BD);
        LoadFloatOne(y, yAddr + row * BD);
        ApplySiluBackwardOne(dy, y, maskF32);
        StoreFloatOne(dyActAddr + row * BD, dy, maskF32);
    }
}

template <uint32_t BD>
static __simd_vf__ inline void ComputeDxActivatedF32Vf(
    __ubuf__ float *dyActAddr, __ubuf__ float *weightAddr, __ubuf__ float *dxAddr,
    uint32_t rows, uint32_t width)
{
    MaskReg maskF32 = MaskF32ForBd<BD>();

    RegTensor<float> dy;
    RegTensor<float> weight;
    RegTensor<float> dx;
    RegTensor<float> prod;

    for (uint32_t row = 0; row < rows; row++) {
        LoadFloatOne(dy, dyActAddr + row * BD);
        LoadFloatOne(weight, weightAddr + (width - 1U) * BD);
        Mul(dx, dy, weight, maskF32);
        for (uint32_t iW = 1U; iW < width; iW++) {
            uint32_t wIdx = width - iW - 1U;
            LoadFloatOne(dy, dyActAddr + (row + iW) * BD);
            LoadFloatOne(weight, weightAddr + wIdx * BD);
            Mul(prod, dy, weight, maskF32);
            Add(dx, dx, prod, maskF32);
        }
        StoreFloatOne(dxAddr + row * BD, dx, maskF32);
    }
}

template <uint32_t BD>
static __simd_vf__ inline void ComputeDwOneActivatedF32Vf(
    __ubuf__ float *xAddr, __ubuf__ float *dyActAddr, __ubuf__ float *dwAddr,
    uint16_t rows, uint16_t width)
{
    MaskReg maskF32 = MaskF32ForBd<BD>();

    RegTensor<float> sum;
    RegTensor<float> x;
    RegTensor<float> dy;
    RegTensor<float> prod;

    for (uint16_t wIdx = 0; wIdx < width; wIdx++) {
        Duplicate(sum, 0.0f, maskF32);

        uint16_t iW = static_cast<uint16_t>(width - wIdx - BWD_TAP_REVERSE_STEP);
        for (uint16_t row = 0; row < rows; row++) {
            LoadFloatOne(x, xAddr + row * BD);
            LoadFloatOne(dy, dyActAddr + (row + iW) * BD);
            Mul(prod, dy, x, maskF32);
            Add(sum, sum, prod, maskF32);
        }

        StoreDwSumOne<BD>(dwAddr, sum, wIdx, maskF32);
    }
}

template <uint32_t BD>
static __simd_vf__ inline void ComputeDbActivatedF32Vf(
    __ubuf__ float *dyActAddr, __ubuf__ float *dbAddr, uint32_t rows)
{
    MaskReg maskF32 = MaskF32ForBd<BD>();

    RegTensor<float> sum;
    RegTensor<float> dy;
    RegTensor<float> old;

    Duplicate(sum, 0.0f, maskF32);
    for (uint32_t row = 0; row < rows; row++) {
        LoadFloatOne(dy, dyActAddr + row * BD);
        Add(sum, sum, dy, maskF32);
    }

    LoadFloatOne(old, dbAddr);
    Add(old, old, sum, maskF32);
    StoreFloatOne(dbAddr, old, maskF32);
}

template <uint32_t BD>
static __simd_vf__ inline void ComputeDxDirectF32Vf(
    __ubuf__ float *dyAddr, __ubuf__ float *weightAddr, __ubuf__ float *dxAddr,
    uint32_t rows, uint32_t width)
{
    MaskReg maskF32 = MaskF32ForBd<BD>();

    RegTensor<float> dy;
    RegTensor<float> weight;
    RegTensor<float> dx;
    RegTensor<float> prod;

    for (uint32_t row = 0; row < rows; row++) {
        LoadFloatOne(dy, dyAddr + row * BD);
        LoadFloatOne(weight, weightAddr + (width - 1U) * BD);
        Mul(dx, dy, weight, maskF32);
        for (uint32_t iW = 1U; iW < width; iW++) {
            uint32_t wIdx = width - iW - 1U;
            LoadFloatOne(dy, dyAddr + (row + iW) * BD);
            LoadFloatOne(weight, weightAddr + wIdx * BD);
            Mul(prod, dy, weight, maskF32);
            Add(dx, dx, prod, maskF32);
        }
        StoreFloatOne(dxAddr + row * BD, dx, maskF32);
    }
}

template <uint32_t BD>
static __simd_vf__ inline void ComputeDwOneDirectF32Vf(
    __ubuf__ float *xAddr, __ubuf__ float *dyAddr, __ubuf__ float *dwAddr,
    uint16_t rows, uint16_t width)
{
    MaskReg maskF32 = MaskF32ForBd<BD>();

    RegTensor<float> sum;
    RegTensor<float> x;
    RegTensor<float> dy;
    RegTensor<float> prod;

    for (uint16_t wIdx = 0; wIdx < width; wIdx++) {
        Duplicate(sum, 0.0f, maskF32);

        uint16_t iW = static_cast<uint16_t>(width - wIdx - BWD_TAP_REVERSE_STEP);
        for (uint16_t row = 0; row < rows; row++) {
            LoadFloatOne(x, xAddr + row * BD);
            LoadFloatOne(dy, dyAddr + (row + iW) * BD);
            Mul(prod, dy, x, maskF32);
            Add(sum, sum, prod, maskF32);
        }

        StoreDwSumOne<BD>(dwAddr, sum, wIdx, maskF32);
    }
}

template <uint32_t BD>
static __simd_vf__ inline void ComputeDbDirectF32Vf(
    __ubuf__ float *dyAddr, __ubuf__ float *dbAddr, uint32_t rows)
{
    MaskReg maskF32 = MaskF32ForBd<BD>();

    RegTensor<float> sum;
    RegTensor<float> dy;
    RegTensor<float> old;

    Duplicate(sum, 0.0f, maskF32);
    for (uint32_t row = 0; row < rows; row++) {
        LoadFloatOne(dy, dyAddr + row * BD);
        Add(sum, sum, dy, maskF32);
    }

    LoadFloatOne(old, dbAddr);
    Add(old, old, sum, maskF32);
    StoreFloatOne(dbAddr, old, maskF32);
}

template <typename T>
static __simd_vf__ inline void ComputeDxDirectVf(
    __ubuf__ T *dyAddr, __ubuf__ T *weightAddr, __ubuf__ float *dxAddr,
    uint32_t rows, uint32_t width)
{
    MaskReg maskB16 = CreateMask<half, MaskPattern::ALL>();
    MaskReg maskF32 = CreateMask<float, MaskPattern::ALL>();

    RegTensor<float> dyZero;
    RegTensor<float> dyOne;
    RegTensor<float> weightZero;
    RegTensor<float> weightOne;
    RegTensor<float> dxZero;
    RegTensor<float> dxOne;
    RegTensor<float> prodZero;
    RegTensor<float> prodOne;

    for (uint32_t row = 0; row < rows; row++) {
        LoadAsFloatPair<T>(dyZero, dyOne, dyAddr + row * BWD_DIRECT_BD, maskB16);
        LoadAsFloatPair<T>(weightZero, weightOne, weightAddr + (width - 1U) * BWD_DIRECT_BD, maskB16);
        MulPair(dxZero, dxOne, dyZero, dyOne, weightZero, weightOne, maskF32);
        for (uint32_t iW = 1U; iW < width; iW++) {
            uint32_t wIdx = width - iW - 1U;
            LoadAsFloatPair<T>(dyZero, dyOne, dyAddr + (row + iW) * BWD_DIRECT_BD, maskB16);
            LoadAsFloatPair<T>(weightZero, weightOne, weightAddr + wIdx * BWD_DIRECT_BD, maskB16);
            MulPair(prodZero, prodOne, dyZero, dyOne, weightZero, weightOne, maskF32);
            AddPair(dxZero, dxOne, prodZero, prodOne, maskF32);
        }
        StoreFloatPair(dxAddr + row * BWD_DIRECT_BD, dxZero, dxOne, maskF32);
    }
}

template <typename T>
static __simd_vf__ inline void ComputeActivatedDyVf(
    __ubuf__ T *dyAddr, __ubuf__ T *yAddr, __ubuf__ float *dyActAddr, uint32_t rows)
{
    MaskReg maskB16 = CreateMask<half, MaskPattern::ALL>();
    MaskReg maskF32 = CreateMask<float, MaskPattern::ALL>();

    RegTensor<float> dyZero;
    RegTensor<float> dyOne;
    RegTensor<float> yZero;
    RegTensor<float> yOne;

    for (uint32_t row = 0; row < rows; row++) {
        LoadAsFloatPair<T>(dyZero, dyOne, dyAddr + row * BWD_DIRECT_BD, maskB16);
        LoadAsFloatPair<T>(yZero, yOne, yAddr + row * BWD_DIRECT_BD, maskB16);
        ApplySiluBackwardPair(dyZero, dyOne, yZero, yOne, maskF32);
        StoreFloatPair(dyActAddr + row * BWD_DIRECT_BD, dyZero, dyOne, maskF32);
    }
}

template <typename T>
static __simd_vf__ inline void ComputeDxActivatedVf(
    __ubuf__ float *dyActAddr, __ubuf__ T *weightAddr, __ubuf__ float *dxAddr,
    uint32_t rows, uint32_t width)
{
    MaskReg maskB16 = CreateMask<half, MaskPattern::ALL>();
    MaskReg maskF32 = CreateMask<float, MaskPattern::ALL>();

    RegTensor<float> dyZero;
    RegTensor<float> dyOne;
    RegTensor<float> weightZero;
    RegTensor<float> weightOne;
    RegTensor<float> dxZero;
    RegTensor<float> dxOne;
    RegTensor<float> prodZero;
    RegTensor<float> prodOne;

    for (uint32_t row = 0; row < rows; row++) {
        LoadFloatPair(dyZero, dyOne, dyActAddr + row * BWD_DIRECT_BD);
        LoadAsFloatPair<T>(weightZero, weightOne, weightAddr + (width - 1U) * BWD_DIRECT_BD, maskB16);
        MulPair(dxZero, dxOne, dyZero, dyOne, weightZero, weightOne, maskF32);
        for (uint32_t iW = 1U; iW < width; iW++) {
            uint32_t wIdx = width - iW - 1U;
            LoadFloatPair(dyZero, dyOne, dyActAddr + (row + iW) * BWD_DIRECT_BD);
            LoadAsFloatPair<T>(weightZero, weightOne, weightAddr + wIdx * BWD_DIRECT_BD, maskB16);
            MulPair(prodZero, prodOne, dyZero, dyOne, weightZero, weightOne, maskF32);
            AddPair(dxZero, dxOne, prodZero, prodOne, maskF32);
        }
        StoreFloatPair(dxAddr + row * BWD_DIRECT_BD, dxZero, dxOne, maskF32);
    }
}

template <typename T>
static __simd_vf__ inline void ComputeDwOneDirectVf(
    __ubuf__ T *xAddr, __ubuf__ T *dyAddr, __ubuf__ float *dwAddr,
    uint16_t rows, uint16_t width)
{
    MaskReg maskB16 = CreateMask<half, MaskPattern::ALL>();
    MaskReg maskF32 = CreateMask<float, MaskPattern::ALL>();

    RegTensor<float> sumZero;
    RegTensor<float> sumOne;
    RegTensor<float> xZero;
    RegTensor<float> xOne;
    RegTensor<float> dyZero;
    RegTensor<float> dyOne;
    RegTensor<float> prodZero;
    RegTensor<float> prodOne;

    for (uint16_t wIdx = 0; wIdx < width; wIdx++) {
        Duplicate(sumZero, 0.0f, maskF32);
        Duplicate(sumOne, 0.0f, maskF32);

        uint16_t iW = static_cast<uint16_t>(width - wIdx - BWD_TAP_REVERSE_STEP);
        for (uint16_t row = 0; row < rows; row++) {
            LoadAsFloatPair<T>(xZero, xOne, xAddr + row * BWD_DIRECT_BD, maskB16);
            LoadAsFloatPair<T>(dyZero, dyOne, dyAddr + (row + iW) * BWD_DIRECT_BD, maskB16);
            MulPair(prodZero, prodOne, dyZero, dyOne, xZero, xOne, maskF32);
            AddPair(sumZero, sumOne, prodZero, prodOne, maskF32);
        }

        StoreDwSum(dwAddr, sumZero, sumOne, wIdx, maskF32);
    }
}

template <typename T>
static __simd_vf__ inline void ComputeDwOneActivatedVf(
    __ubuf__ T *xAddr, __ubuf__ float *dyActAddr, __ubuf__ float *dwAddr,
    uint16_t rows, uint16_t width)
{
    MaskReg maskB16 = CreateMask<half, MaskPattern::ALL>();
    MaskReg maskF32 = CreateMask<float, MaskPattern::ALL>();

    RegTensor<float> sumZero;
    RegTensor<float> sumOne;
    RegTensor<float> xZero;
    RegTensor<float> xOne;
    RegTensor<float> dyZero;
    RegTensor<float> dyOne;
    RegTensor<float> prodZero;
    RegTensor<float> prodOne;

    for (uint16_t wIdx = 0; wIdx < width; wIdx++) {
        Duplicate(sumZero, 0.0f, maskF32);
        Duplicate(sumOne, 0.0f, maskF32);

        uint16_t iW = static_cast<uint16_t>(width - wIdx - BWD_TAP_REVERSE_STEP);
        for (uint16_t row = 0; row < rows; row++) {
            LoadAsFloatPair<T>(xZero, xOne, xAddr + row * BWD_DIRECT_BD, maskB16);
            LoadFloatPair(dyZero, dyOne, dyActAddr + (row + iW) * BWD_DIRECT_BD);
            MulPair(prodZero, prodOne, dyZero, dyOne, xZero, xOne, maskF32);
            AddPair(sumZero, sumOne, prodZero, prodOne, maskF32);
        }

        StoreDwSum(dwAddr, sumZero, sumOne, wIdx, maskF32);
    }
}

template <typename T>
static __simd_vf__ inline void ComputeDbDirectVf(
    __ubuf__ T *dyAddr, __ubuf__ float *dbAddr, uint32_t rows)
{
    MaskReg maskB16 = CreateMask<half, MaskPattern::ALL>();
    MaskReg maskF32 = CreateMask<float, MaskPattern::ALL>();

    RegTensor<float> sumZero;
    RegTensor<float> sumOne;
    RegTensor<float> dyZero;
    RegTensor<float> dyOne;
    RegTensor<float> oldZero;
    RegTensor<float> oldOne;

    Duplicate(sumZero, 0.0f, maskF32);
    Duplicate(sumOne, 0.0f, maskF32);
    for (uint32_t row = 0; row < rows; row++) {
        LoadAsFloatPair<T>(dyZero, dyOne, dyAddr + row * BWD_DIRECT_BD, maskB16);
        AddPair(sumZero, sumOne, dyZero, dyOne, maskF32);
    }

    LoadFloatPair(oldZero, oldOne, dbAddr);
    AddPair(oldZero, oldOne, sumZero, sumOne, maskF32);
    StoreFloatPair(dbAddr, oldZero, oldOne, maskF32);
}

static __simd_vf__ inline void ComputeDbActivatedVf(
    __ubuf__ float *dyActAddr, __ubuf__ float *dbAddr, uint32_t rows)
{
    MaskReg maskF32 = CreateMask<float, MaskPattern::ALL>();

    RegTensor<float> sumZero;
    RegTensor<float> sumOne;
    RegTensor<float> dyZero;
    RegTensor<float> dyOne;
    RegTensor<float> oldZero;
    RegTensor<float> oldOne;

    Duplicate(sumZero, 0.0f, maskF32);
    Duplicate(sumOne, 0.0f, maskF32);
    for (uint32_t row = 0; row < rows; row++) {
        LoadFloatPair(dyZero, dyOne, dyActAddr + row * BWD_DIRECT_BD);
        AddPair(sumZero, sumOne, dyZero, dyOne, maskF32);
    }

    LoadFloatPair(oldZero, oldOne, dbAddr);
    AddPair(oldZero, oldOne, sumZero, sumOne, maskF32);
    StoreFloatPair(dbAddr, oldZero, oldOne, maskF32);
}

// Single-pass 4-row unrolled sliding-window step for W=4 B16 backward:
// eliminates dyAct UB materialization (615 KiB/tile) and overlaps SiLU bwd
// Exp/Div on row+3 with 7 independent dx/dw/db MulAddDst ops.
template <typename T, uint32_t BD, bool HAS_ACT, bool HAS_BIAS>
__simd_callee__ inline void FusedW4B16Step(
    RegTensor<float> &r0, RegTensor<float> &r1, RegTensor<float> &r2, RegTensor<float> &r3,
    __ubuf__ T *xAddr, __ubuf__ T *dyAddr, __ubuf__ T *yAddr, __ubuf__ float *dxAddr,
    RegTensor<float> &w0, RegTensor<float> &w1, RegTensor<float> &w2, RegTensor<float> &w3,
    RegTensor<float> &dw0, RegTensor<float> &dw1, RegTensor<float> &dw2, RegTensor<float> &dw3,
    RegTensor<float> &dbAcc, uint32_t row, MaskReg &maskF32)
{
    RegTensor<float> x;
    RegTensor<float> dx;
    LoadB16AsFloat<T>(x, xAddr + row * BD, maskF32);
    LoadB16AsFloat<T>(r3, dyAddr + (row + 3U) * BD, maskF32);
    if constexpr (HAS_ACT) {
        RegTensor<float> y3;
        RegTensor<float> e;
        RegTensor<float> d;
        LoadB16AsFloat<T>(y3, yAddr + (row + 3U) * BD, maskF32);
        Muls(e, y3, -1.0f, maskF32);
        Exp(e, e, maskF32);
        // Overlap independent r0/r1/r2 dx/dw/db FMAs with long-pipe Exp(e).
        Mul(dx, r0, w3, maskF32);
        MulAddDst(dx, r1, w2, maskF32);
        MulAddDst(dx, r2, w1, maskF32);
        MulAddDst(dw3, r0, x, maskF32);
        MulAddDst(dw2, r1, x, maskF32);
        MulAddDst(dw1, r2, x, maskF32);
        if constexpr (HAS_BIAS) {
            Add(dbAcc, dbAcc, r0, maskF32);
        }
        Adds(d, e, 1.0f, maskF32);
        Mul(e, e, y3, maskF32);
        Add(e, d, e, maskF32);
        Mul(d, d, d, maskF32);
        Div(d, e, d, maskF32);
        Mul(r3, r3, d, maskF32);
    } else {
        (void)yAddr;
        Mul(dx, r0, w3, maskF32);
        MulAddDst(dx, r1, w2, maskF32);
        MulAddDst(dx, r2, w1, maskF32);
        MulAddDst(dw3, r0, x, maskF32);
        MulAddDst(dw2, r1, x, maskF32);
        MulAddDst(dw1, r2, x, maskF32);
        if constexpr (HAS_BIAS) {
            Add(dbAcc, dbAcc, r0, maskF32);
        }
    }
    MulAddDst(dx, r3, w0, maskF32);
    MulAddDst(dw0, r3, x, maskF32);
    StoreFloatOne(dxAddr + row * BD, dx, maskF32);
}

template <typename T, uint32_t BD, bool HAS_ACT, bool HAS_BIAS>
static __simd_vf__ inline void ComputeFusedW4B16Vf(
    __ubuf__ T *xAddr, __ubuf__ T *dyAddr, __ubuf__ T *yAddr, __ubuf__ T *weightAddr,
    __ubuf__ float *dxAddr, __ubuf__ float *dwAddr, __ubuf__ float *dbAddr, uint32_t rows)
{
    MaskReg maskF32 = MaskF32ForBd<BD>();
    RegTensor<float> w0, w1, w2, w3;
    RegTensor<float> dw0, dw1, dw2, dw3;
    RegTensor<float> dbAcc;
    RegTensor<float> dy0, dy1, dy2, dy3;

    LoadB16AsFloat<T>(w0, weightAddr, maskF32);
    LoadB16AsFloat<T>(w1, weightAddr + BD, maskF32);
    LoadB16AsFloat<T>(w2, weightAddr + 2U * BD, maskF32);
    LoadB16AsFloat<T>(w3, weightAddr + 3U * BD, maskF32);
    Duplicate(dw0, 0.0f, maskF32);
    Duplicate(dw1, 0.0f, maskF32);
    Duplicate(dw2, 0.0f, maskF32);
    Duplicate(dw3, 0.0f, maskF32);
    if constexpr (HAS_BIAS) {
        Duplicate(dbAcc, 0.0f, maskF32);
    }

    if (rows > 0U) {
        LoadB16AsFloat<T>(dy0, dyAddr, maskF32);
        LoadB16AsFloat<T>(dy1, dyAddr + BD, maskF32);
        LoadB16AsFloat<T>(dy2, dyAddr + 2U * BD, maskF32);
        if constexpr (HAS_ACT) {
            RegTensor<float> yTmp;
            LoadB16AsFloat<T>(yTmp, yAddr, maskF32);
            ApplySiluBackwardOne(dy0, yTmp, maskF32);
            LoadB16AsFloat<T>(yTmp, yAddr + BD, maskF32);
            ApplySiluBackwardOne(dy1, yTmp, maskF32);
            LoadB16AsFloat<T>(yTmp, yAddr + 2U * BD, maskF32);
            ApplySiluBackwardOne(dy2, yTmp, maskF32);
        } else {
            (void)yAddr;
        }

        uint32_t row = 0U;
        for (; row + 4U <= rows; row += 4U) {
            FusedW4B16Step<T, BD, HAS_ACT, HAS_BIAS>(
                dy0, dy1, dy2, dy3, xAddr, dyAddr, yAddr, dxAddr,
                w0, w1, w2, w3, dw0, dw1, dw2, dw3, dbAcc, row, maskF32);
            FusedW4B16Step<T, BD, HAS_ACT, HAS_BIAS>(
                dy1, dy2, dy3, dy0, xAddr, dyAddr, yAddr, dxAddr,
                w0, w1, w2, w3, dw0, dw1, dw2, dw3, dbAcc, row + 1U, maskF32);
            FusedW4B16Step<T, BD, HAS_ACT, HAS_BIAS>(
                dy2, dy3, dy0, dy1, xAddr, dyAddr, yAddr, dxAddr,
                w0, w1, w2, w3, dw0, dw1, dw2, dw3, dbAcc, row + 2U, maskF32);
            FusedW4B16Step<T, BD, HAS_ACT, HAS_BIAS>(
                dy3, dy0, dy1, dy2, xAddr, dyAddr, yAddr, dxAddr,
                w0, w1, w2, w3, dw0, dw1, dw2, dw3, dbAcc, row + 3U, maskF32);
        }
        if (row < rows) {
            FusedW4B16Step<T, BD, HAS_ACT, HAS_BIAS>(
                dy0, dy1, dy2, dy3, xAddr, dyAddr, yAddr, dxAddr,
                w0, w1, w2, w3, dw0, dw1, dw2, dw3, dbAcc, row, maskF32);
            if (row + 1U < rows) {
                FusedW4B16Step<T, BD, HAS_ACT, HAS_BIAS>(
                    dy1, dy2, dy3, dy0, xAddr, dyAddr, yAddr, dxAddr,
                    w0, w1, w2, w3, dw0, dw1, dw2, dw3, dbAcc, row + 1U, maskF32);
                if (row + 2U < rows) {
                    FusedW4B16Step<T, BD, HAS_ACT, HAS_BIAS>(
                        dy2, dy3, dy0, dy1, xAddr, dyAddr, yAddr, dxAddr,
                        w0, w1, w2, w3, dw0, dw1, dw2, dw3, dbAcc, row + 2U, maskF32);
                }
            }
        }
    }

    StoreDwSumOne<BD>(dwAddr, dw0, 0U, maskF32);
    StoreDwSumOne<BD>(dwAddr, dw1, 1U, maskF32);
    StoreDwSumOne<BD>(dwAddr, dw2, 2U, maskF32);
    StoreDwSumOne<BD>(dwAddr, dw3, 3U, maskF32);
    if constexpr (HAS_BIAS) {
        RegTensor<float> oldDb;
        LoadFloatOne(oldDb, dbAddr);
        Add(oldDb, oldDb, dbAcc, maskF32);
        StoreFloatOne(dbAddr, oldDb, maskF32);
    } else {
        (void)dbAddr;
    }
}

template <typename T, uint32_t BD>
__aicore__ inline void ComputeTileDirectRegbaseBd(
    LocalTensor<T> xRaw, LocalTensor<T> dyRaw, LocalTensor<T> yRaw, LocalTensor<T> weightRaw,
    LocalTensor<float> stateLocal, LocalTensor<float> dxLocal, LocalTensor<float> dwLocal,
    LocalTensor<float> dbLocal, LocalTensor<float> dh0Local,
    uint32_t rows, uint32_t width, uint32_t dyRows, uint32_t activation,
    uint32_t validRows, uint32_t useInitialState, uint32_t computeDh0, uint32_t hasBias)
{
    auto xAddr = reinterpret_cast<__ubuf__ T *>(xRaw.GetPhyAddr());
    auto dyAddr = reinterpret_cast<__ubuf__ T *>(dyRaw.GetPhyAddr());
    auto yAddr = reinterpret_cast<__ubuf__ T *>(yRaw.GetPhyAddr());
    auto weightAddr = reinterpret_cast<__ubuf__ T *>(weightRaw.GetPhyAddr());
    auto dyActAddr = reinterpret_cast<__ubuf__ float *>(stateLocal.GetPhyAddr());
    auto dxAddr = reinterpret_cast<__ubuf__ float *>(dxLocal.GetPhyAddr());
    auto dwAddr = reinterpret_cast<__ubuf__ float *>(dwLocal.GetPhyAddr());
    auto dbAddr = reinterpret_cast<__ubuf__ float *>(dbLocal.GetPhyAddr());
    (void)dh0Local;
    (void)validRows;
    (void)useInitialState;
    (void)computeDh0;
    if constexpr (std::is_same<T, half>() || std::is_same<T, bfloat16_t>()) {
        if (activation == 1U || activation == 2U) {
            if (width == 4U && dyRows >= rows + 3U) {
                if (hasBias != 0U) {
                    AscendC::VF_CALL<ComputeFusedW4B16Vf<T, BD, true, true>>(
                        xAddr, dyAddr, yAddr, weightAddr, dxAddr, dwAddr, dbAddr, rows);
                } else {
                    AscendC::VF_CALL<ComputeFusedW4B16Vf<T, BD, true, false>>(
                        xAddr, dyAddr, yAddr, weightAddr, dxAddr, dwAddr, dbAddr, rows);
                }
                return;
            }
            AscendC::VF_CALL<ComputeActivatedDyB16Vf<T, BD>>(dyAddr, yAddr, dyActAddr, dyRows);
            AscendC::VF_CALL<ComputeDxActivatedB16Vf<T, BD>>(dyActAddr, weightAddr, dxAddr, rows, width);
            AscendC::VF_CALL<ComputeDwOneActivatedB16Vf<T, BD>>(
                xAddr, dyActAddr, dwAddr, static_cast<uint16_t>(rows), static_cast<uint16_t>(width));
            if (hasBias != 0U) {
                AscendC::VF_CALL<ComputeDbActivatedB16Vf<BD>>(dyActAddr, dbAddr, rows);
            }
            return;
        }
        if (activation != 0U) {
            return;
        }
        if (width == 4U && dyRows >= rows + 3U) {
            if (hasBias != 0U) {
                AscendC::VF_CALL<ComputeFusedW4B16Vf<T, BD, false, true>>(
                    xAddr, dyAddr, yAddr, weightAddr, dxAddr, dwAddr, dbAddr, rows);
            } else {
                AscendC::VF_CALL<ComputeFusedW4B16Vf<T, BD, false, false>>(
                    xAddr, dyAddr, yAddr, weightAddr, dxAddr, dwAddr, dbAddr, rows);
            }
            return;
        }
        AscendC::VF_CALL<ComputeDxDirectB16Vf<T, BD>>(dyAddr, weightAddr, dxAddr, rows, width);
        AscendC::VF_CALL<ComputeDwOneDirectB16Vf<T, BD>>(
            xAddr, dyAddr, dwAddr, static_cast<uint16_t>(rows), static_cast<uint16_t>(width));
        if (hasBias != 0U) {
            AscendC::VF_CALL<ComputeDbDirectB16Vf<T, BD>>(dyAddr, dbAddr, rows);
        }
        return;
    } else if constexpr (std::is_same<T, float>::value) {
        if (activation == 1U || activation == 2U) {
            AscendC::VF_CALL<ComputeActivatedDyF32Vf<BD>>(dyAddr, yAddr, dyActAddr, dyRows);
            AscendC::VF_CALL<ComputeDxActivatedF32Vf<BD>>(dyActAddr, weightAddr, dxAddr, rows, width);
            AscendC::VF_CALL<ComputeDwOneActivatedF32Vf<BD>>(
                xAddr, dyActAddr, dwAddr, static_cast<uint16_t>(rows), static_cast<uint16_t>(width));
            if (hasBias != 0U) {
                AscendC::VF_CALL<ComputeDbActivatedF32Vf<BD>>(dyActAddr, dbAddr, rows);
            }
            return;
        }
        if (activation != 0U) {
            return;
        }
        AscendC::VF_CALL<ComputeDxDirectF32Vf<BD>>(dyAddr, weightAddr, dxAddr, rows, width);
        AscendC::VF_CALL<ComputeDwOneDirectF32Vf<BD>>(
            xAddr, dyAddr, dwAddr, static_cast<uint16_t>(rows), static_cast<uint16_t>(width));
        if (hasBias != 0U) {
            AscendC::VF_CALL<ComputeDbDirectF32Vf<BD>>(dyAddr, dbAddr, rows);
        }
    }
}

template <typename T>
__aicore__ inline void ComputeTileDirectRegbase(
    LocalTensor<T> xRaw, LocalTensor<T> dyRaw, LocalTensor<T> yRaw, LocalTensor<T> weightRaw,
    LocalTensor<float> stateLocal, LocalTensor<float> dxLocal, LocalTensor<float> dwLocal,
    LocalTensor<float> dbLocal, LocalTensor<float> dh0Local,
    uint32_t rows, uint32_t width, uint32_t dyRows, uint32_t activation,
    uint32_t validRows, uint32_t useInitialState, uint32_t computeDh0, uint32_t hasBias,
    uint32_t bd)
{
    if (bd == 16U) {
        ComputeTileDirectRegbaseBd<T, 16U>(xRaw, dyRaw, yRaw, weightRaw, stateLocal, dxLocal, dwLocal,
                                           dbLocal, dh0Local, rows, width, dyRows, activation,
                                           validRows, useInitialState, computeDh0, hasBias);
    } else {
        ComputeTileDirectRegbaseBd<T, BWD_DIRECT_BD>(xRaw, dyRaw, yRaw, weightRaw, stateLocal, dxLocal, dwLocal,
                                                     dbLocal, dh0Local, rows, width, dyRows, activation,
                                                     validRows, useInitialState, computeDh0, hasBias);
    }
}

}

#endif
