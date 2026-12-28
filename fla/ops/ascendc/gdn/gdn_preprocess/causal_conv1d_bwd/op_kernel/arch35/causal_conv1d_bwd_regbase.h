/**
 * Copyright (c) 2025 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#ifndef ASCENDC_CAUSAL_CONV1D_BWD_REGBASE_H_
#define ASCENDC_CAUSAL_CONV1D_BWD_REGBASE_H_

#include "kernel_utils/vector/regbase.hpp"

namespace NsCausalConv1dBwd {
using namespace AscendC;
using namespace AscendC::MicroAPI;

constexpr uint32_t BWD_DIRECT_BD = 64;
constexpr uint32_t BWD_DIRECT_W_MAX = 8;
constexpr uint32_t BWD_DIRECT_BD_NARROW = 16;

constexpr uint32_t BWD_ACTIVATION_NONE = 0;
constexpr uint32_t BWD_ACTIVATION_SILU = 1;
constexpr uint32_t BWD_ACTIVATION_SWISH = 2;

constexpr uint32_t BWD_FLAG_OFF = 0;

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
    // 等价式 silu'(y) = (d + y*e) / d^2，e=exp(-y)、d=1+e，仅 8 条向量指令
    //（原 10 条：省去 Duplicate 与一次 Mul）。仅重排运算顺序，数值语义不变。
    RegTensor<float> expNegY;
    RegTensor<float> onePlusExpNegY;
    Muls(expNegY, y, -1.0f, maskF32);
    Exp(expNegY, expNegY, maskF32);
    Adds(onePlusExpNegY, expNegY, 1.0f, maskF32);
    Mul(expNegY, expNegY, y, maskF32);
    Add(expNegY, onePlusExpNegY, expNegY, maskF32);
    Mul(onePlusExpNegY, onePlusExpNegY, onePlusExpNegY, maskF32);
    Div(onePlusExpNegY, expNegY, onePlusExpNegY, maskF32);
    Mul(dy, dy, onePlusExpNegY, maskF32);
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

template <typename T>
__simd_callee__ inline void LoadRowAsFloat(
    RegTensor<float> &dst, __ubuf__ T *src, MaskReg &maskF32)
{
    if constexpr (std::is_same<T, float>()) {
        LoadFloatOne(dst, src);
    } else {
        LoadB16AsFloat<T>(dst, src, maskF32);
    }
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

template <typename TX, typename TY, uint32_t BD>
__simd_callee__ inline void SumDw4Rows(
    __ubuf__ TX *xBase, __ubuf__ TY *dyBase,
    RegTensor<float> &out, MaskReg &maskF32)
{
    // 4 行各自使用独立寄存器，load/mul 互不依赖，便于双发；加法顺序与原树形归约一致。
    RegTensor<float> x0, x1, x2, x3;
    RegTensor<float> p0, p1, p2, p3;
    LoadRowAsFloat<TX>(x0, xBase, maskF32);
    LoadRowAsFloat<TY>(p0, dyBase, maskF32);
    LoadRowAsFloat<TX>(x1, xBase + BD, maskF32);
    LoadRowAsFloat<TY>(p1, dyBase + BD, maskF32);
    LoadRowAsFloat<TX>(x2, xBase + 2U * BD, maskF32);
    LoadRowAsFloat<TY>(p2, dyBase + 2U * BD, maskF32);
    LoadRowAsFloat<TX>(x3, xBase + 3U * BD, maskF32);
    LoadRowAsFloat<TY>(p3, dyBase + 3U * BD, maskF32);
    Mul(p0, x0, p0, maskF32);
    Mul(p1, x1, p1, maskF32);
    Mul(p2, x2, p2, maskF32);
    Mul(p3, x3, p3, maskF32);
    Add(p0, p0, p1, maskF32);
    Add(p2, p2, p3, maskF32);
    Add(out, p0, p2, maskF32);
}

// 按 16 行为一组做配对树归约后再累加（与普通路径 ReduceRowsInplace 的树形归约同量级精度），
// 避免长行序列线性累加在正负抵消场景下放大舍入误差；乘法与加法总数与逐行累加相同。
// TX 为 x 行元素类型，TY 为 dy 行元素类型（activated 路径为 float，direct 路径与 TX 相同）。
template <typename TX, typename TY, uint32_t BD>
__simd_callee__ inline void AccumulateDw(
    __ubuf__ TX *xAddr, __ubuf__ TY *dyBase, __ubuf__ float *dwAddr,
    uint32_t wIdx, uint32_t rows, MaskReg &maskF32)
{
    RegTensor<float> sum;
    RegTensor<float> lo;
    RegTensor<float> hi;
    RegTensor<float> blk0;
    RegTensor<float> blk1;

    Duplicate(sum, 0.0f, maskF32);

    const uint32_t row16End = rows - (rows % 16U);
    for (uint32_t row = 0; row < row16End; row += 16U) {
        __ubuf__ TX *xb = xAddr + row * BD;
        __ubuf__ TY *yb = dyBase + row * BD;
        // 4 个 4 行子树结果互不覆盖，加法保持原顺序 ((A+B)+(C+D))。
        SumDw4Rows<TX, TY, BD>(xb, yb, lo, maskF32);
        SumDw4Rows<TX, TY, BD>(xb + 4U * BD, yb + 4U * BD, blk0, maskF32);
        SumDw4Rows<TX, TY, BD>(xb + 8U * BD, yb + 8U * BD, hi, maskF32);
        SumDw4Rows<TX, TY, BD>(xb + 12U * BD, yb + 12U * BD, blk1, maskF32);
        Add(lo, lo, blk0, maskF32);
        Add(hi, hi, blk1, maskF32);
        Add(lo, lo, hi, maskF32);
        Add(sum, sum, lo, maskF32);
    }
    const uint32_t row4End = rows - (rows % 4U);
    for (uint32_t row = row16End; row < row4End; row += 4U) {
        SumDw4Rows<TX, TY, BD>(xAddr + row * BD, dyBase + row * BD, lo, maskF32);
        Add(sum, sum, lo, maskF32);
    }
    RegTensor<float> tx;
    RegTensor<float> tp;
    for (uint32_t row = row4End; row < rows; row++) {
        LoadRowAsFloat<TX>(tx, xAddr + row * BD, maskF32);
        LoadRowAsFloat<TY>(tp, dyBase + row * BD, maskF32);
        Mul(tp, tx, tp, maskF32);
        Add(sum, sum, tp, maskF32);
    }

    StoreDwSumOne<BD>(dwAddr, sum, wIdx, maskF32);
}

template <typename T, uint32_t BD>
__simd_callee__ inline void SumDb4Rows(
    __ubuf__ T *base, RegTensor<float> &out, MaskReg &maskF32)
{
    // 4 行各自使用独立寄存器，load 互不依赖，便于双发；加法顺序不变。
    RegTensor<float> r0, r1, r2, r3;
    LoadRowAsFloat<T>(r0, base, maskF32);
    LoadRowAsFloat<T>(r1, base + BD, maskF32);
    LoadRowAsFloat<T>(r2, base + 2U * BD, maskF32);
    LoadRowAsFloat<T>(r3, base + 3U * BD, maskF32);
    Add(r0, r0, r1, maskF32);
    Add(r2, r2, r3, maskF32);
    Add(out, r0, r2, maskF32);
}

template <typename T, uint32_t BD>
__simd_callee__ inline void AccumulateDb(
    __ubuf__ T *srcAddr, __ubuf__ float *dbAddr, uint32_t rows, MaskReg &maskF32)
{
    RegTensor<float> sum;
    RegTensor<float> lo;
    RegTensor<float> hi;
    RegTensor<float> blk0;
    RegTensor<float> blk1;
    RegTensor<float> old;

    Duplicate(sum, 0.0f, maskF32);

    // 按 16 行为一组做配对树归约后再累加，避免长行序列线性累加在正负抵消场景下
    // 放大舍入误差；加法总数与逐行累加相同。
    const uint32_t row16End = rows - (rows % 16U);
    for (uint32_t row = 0; row < row16End; row += 16U) {
        __ubuf__ T *base = srcAddr + row * BD;
        // 4 个 4 行子树结果互不覆盖，加法保持原顺序 ((A+B)+(C+D))。
        SumDb4Rows<T, BD>(base, lo, maskF32);
        SumDb4Rows<T, BD>(base + 4U * BD, blk0, maskF32);
        SumDb4Rows<T, BD>(base + 8U * BD, hi, maskF32);
        SumDb4Rows<T, BD>(base + 12U * BD, blk1, maskF32);
        Add(lo, lo, blk0, maskF32);
        Add(hi, hi, blk1, maskF32);
        Add(lo, lo, hi, maskF32);
        Add(sum, sum, lo, maskF32);
    }
    const uint32_t row4End = rows - (rows % 4U);
    for (uint32_t row = row16End; row < row4End; row += 4U) {
        SumDb4Rows<T, BD>(srcAddr + row * BD, lo, maskF32);
        Add(sum, sum, lo, maskF32);
    }
    RegTensor<float> t0;
    for (uint32_t row = row4End; row < rows; row++) {
        LoadRowAsFloat<T>(t0, srcAddr + row * BD, maskF32);
        Add(sum, sum, t0, maskF32);
    }

    LoadFloatOne(old, dbAddr);
    Add(old, old, sum, maskF32);
    StoreFloatOne(dbAddr, old, maskF32);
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

template <typename T, uint32_t BD = BWD_DIRECT_BD>
static __simd_vf__ inline void ComputeDxActivatedB16Vf(
    __ubuf__ float *dyActAddr, __ubuf__ T *weightAddr, __ubuf__ float *dxAddr,
    uint32_t rows, uint32_t width)
{
    MaskReg maskF32 = MaskF32ForBd<BD>();

    RegTensor<float> dy;
    RegTensor<float> weight;
    RegTensor<float> dx;
    RegTensor<float> prod;

    for (uint32_t row = 0; row < rows; row++) {
        Duplicate(dx, 0.0f, maskF32);
        for (uint32_t iW = 0; iW < width; iW++) {
            uint32_t wIdx = width - iW - 1;
            LoadFloatOne(dy, dyActAddr + (row + iW) * BD);
            LoadB16AsFloat<T>(weight, weightAddr + wIdx * BD, maskF32);
            Mul(prod, dy, weight, maskF32);
            Add(dx, dx, prod, maskF32);
        }
        StoreFloatOne(dxAddr + row * BD, dx, maskF32);
    }
}

template <typename T, uint32_t BD = BWD_DIRECT_BD>
static __simd_vf__ inline void ComputeDwOneActivatedB16Vf(
    __ubuf__ T *xAddr, __ubuf__ float *dyActAddr, __ubuf__ float *dwAddr,
    uint16_t rows, uint16_t width)
{
    MaskReg maskF32 = MaskF32ForBd<BD>();

    for (uint16_t wIdx = 0; wIdx < width; wIdx++) {
        uint16_t iW = static_cast<uint16_t>(width - wIdx - BWD_TAP_REVERSE_STEP);
        AccumulateDw<T, float, BD>(xAddr, dyActAddr + iW * BD, dwAddr, wIdx, rows, maskF32);
    }
}

template <uint32_t BD = BWD_DIRECT_BD>
static __simd_vf__ inline void ComputeDbActivatedB16Vf(
    __ubuf__ float *dyActAddr, __ubuf__ float *dbAddr, uint32_t rows)
{
    MaskReg maskF32 = MaskF32ForBd<BD>();
    AccumulateDb<float, BD>(dyActAddr, dbAddr, rows, maskF32);
}

template <typename T, uint32_t BD = BWD_DIRECT_BD>
static __simd_vf__ inline void ComputeDxDirectB16Vf(
    __ubuf__ T *dyAddr, __ubuf__ T *weightAddr, __ubuf__ float *dxAddr,
    uint32_t rows, uint32_t width)
{
    MaskReg maskF32 = MaskF32ForBd<BD>();

    RegTensor<float> dy;
    RegTensor<float> weight;
    RegTensor<float> dx;
    RegTensor<float> prod;

    for (uint32_t row = 0; row < rows; row++) {
        Duplicate(dx, 0.0f, maskF32);
        for (uint32_t iW = 0; iW < width; iW++) {
            uint32_t wIdx = width - iW - 1;
            LoadB16AsFloat<T>(dy, dyAddr + (row + iW) * BD, maskF32);
            LoadB16AsFloat<T>(weight, weightAddr + wIdx * BD, maskF32);
            Mul(prod, dy, weight, maskF32);
            Add(dx, dx, prod, maskF32);
        }
        StoreFloatOne(dxAddr + row * BD, dx, maskF32);
    }
}

template <typename T, uint32_t BD = BWD_DIRECT_BD>
static __simd_vf__ inline void ComputeDwOneDirectB16Vf(
    __ubuf__ T *xAddr, __ubuf__ T *dyAddr, __ubuf__ float *dwAddr,
    uint16_t rows, uint16_t width)
{
    MaskReg maskF32 = MaskF32ForBd<BD>();

    for (uint16_t wIdx = 0; wIdx < width; wIdx++) {
        uint16_t iW = static_cast<uint16_t>(width - wIdx - BWD_TAP_REVERSE_STEP);
        AccumulateDw<T, T, BD>(xAddr, dyAddr + iW * BD, dwAddr, wIdx, rows, maskF32);
    }
}

template <typename T, uint32_t BD = BWD_DIRECT_BD>
static __simd_vf__ inline void ComputeDbDirectB16Vf(
    __ubuf__ T *dyAddr, __ubuf__ float *dbAddr, uint32_t rows)
{
    MaskReg maskF32 = MaskF32ForBd<BD>();
    AccumulateDb<T, BD>(dyAddr, dbAddr, rows, maskF32);
}

// fp32 行宽 BD 模板化 VF：BD=64 时行步长恰为一个 fp32 寄存器全宽；BD=16 时用 16 车道掩码，
// 加载沿用无掩码 DIST_NORM（一次读满 64 元素，低 BD 车道即目标行），与 b16 BD=16 路径同构，仅省去 Cast。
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
        Duplicate(dx, 0.0f, maskF32);
        for (uint32_t iW = 0; iW < width; iW++) {
            uint32_t wIdx = width - iW - 1;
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

    for (uint16_t wIdx = 0; wIdx < width; wIdx++) {
        uint16_t iW = static_cast<uint16_t>(width - wIdx - BWD_TAP_REVERSE_STEP);
        AccumulateDw<float, float, BD>(xAddr, dyActAddr + iW * BD, dwAddr, wIdx, rows, maskF32);
    }
}

template <uint32_t BD>
static __simd_vf__ inline void ComputeDbActivatedF32Vf(
    __ubuf__ float *dyActAddr, __ubuf__ float *dbAddr, uint32_t rows)
{
    MaskReg maskF32 = MaskF32ForBd<BD>();
    AccumulateDb<float, BD>(dyActAddr, dbAddr, rows, maskF32);
}

// activation == NONE 时的 fp32 直接路径：与 Activated 版本同构，仅把 dyAct 换成 dy 直读。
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
        Duplicate(dx, 0.0f, maskF32);
        for (uint32_t iW = 0; iW < width; iW++) {
            uint32_t wIdx = width - iW - 1;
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

    for (uint16_t wIdx = 0; wIdx < width; wIdx++) {
        uint16_t iW = static_cast<uint16_t>(width - wIdx - BWD_TAP_REVERSE_STEP);
        AccumulateDw<float, float, BD>(xAddr, dyAddr + iW * BD, dwAddr, wIdx, rows, maskF32);
    }
}

template <uint32_t BD>
static __simd_vf__ inline void ComputeDbDirectF32Vf(
    __ubuf__ float *dyAddr, __ubuf__ float *dbAddr, uint32_t rows)
{
    MaskReg maskF32 = MaskF32ForBd<BD>();
    AccumulateDb<float, BD>(dyAddr, dbAddr, rows, maskF32);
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
        Duplicate(dxZero, 0.0f, maskF32);
        Duplicate(dxOne, 0.0f, maskF32);
        for (uint32_t iW = 0; iW < width; iW++) {
            uint32_t wIdx = width - iW - 1;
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
        Duplicate(dxZero, 0.0f, maskF32);
        Duplicate(dxOne, 0.0f, maskF32);
        for (uint32_t iW = 0; iW < width; iW++) {
            uint32_t wIdx = width - iW - 1;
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

// 行宽 BD 作为编译期模板参数：BD=64 时行步长恰为一个 fp32 向量寄存器全宽（原有实例，语义不变）；
// BD=16 时用 16 车道掩码 + 行步长 16，让 D 不是 64 整数倍的场景也走同一套 VF 快路径。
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
        if (activation == BWD_ACTIVATION_SILU || activation == BWD_ACTIVATION_SWISH) {
            AscendC::VF_CALL<ComputeActivatedDyB16Vf<T, BD>>(dyAddr, yAddr, dyActAddr, dyRows);
            AscendC::VF_CALL<ComputeDxActivatedB16Vf<T, BD>>(dyActAddr, weightAddr, dxAddr, rows, width);
            AscendC::VF_CALL<ComputeDwOneActivatedB16Vf<T, BD>>(
                xAddr, dyActAddr, dwAddr, static_cast<uint16_t>(rows), static_cast<uint16_t>(width));
            if (hasBias != BWD_FLAG_OFF) {
                AscendC::VF_CALL<ComputeDbActivatedB16Vf<BD>>(dyActAddr, dbAddr, rows);
            }
            return;
        }
        if (activation != BWD_ACTIVATION_NONE) {
            return;
        }
        // activation == NONE：dy 直接参与计算，无需 y 与 dyAct 中间缓冲。
        AscendC::VF_CALL<ComputeDxDirectB16Vf<T, BD>>(dyAddr, weightAddr, dxAddr, rows, width);
        AscendC::VF_CALL<ComputeDwOneDirectB16Vf<T, BD>>(
            xAddr, dyAddr, dwAddr, static_cast<uint16_t>(rows), static_cast<uint16_t>(width));
        if (hasBias != BWD_FLAG_OFF) {
            AscendC::VF_CALL<ComputeDbDirectB16Vf<T, BD>>(dyAddr, dbAddr, rows);
        }
        return;
    } else if constexpr (std::is_same<T, float>::value) {
        if (activation == BWD_ACTIVATION_SILU || activation == BWD_ACTIVATION_SWISH) {
            AscendC::VF_CALL<ComputeActivatedDyF32Vf<BD>>(dyAddr, yAddr, dyActAddr, dyRows);
            AscendC::VF_CALL<ComputeDxActivatedF32Vf<BD>>(dyActAddr, weightAddr, dxAddr, rows, width);
            AscendC::VF_CALL<ComputeDwOneActivatedF32Vf<BD>>(
                xAddr, dyActAddr, dwAddr, static_cast<uint16_t>(rows), static_cast<uint16_t>(width));
            if (hasBias != BWD_FLAG_OFF) {
                AscendC::VF_CALL<ComputeDbActivatedF32Vf<BD>>(dyActAddr, dbAddr, rows);
            }
            return;
        }
        if (activation != BWD_ACTIVATION_NONE) {
            return;
        }
        // activation == NONE：dy 直接参与计算，无需 y 与 dyAct 中间缓冲。
        AscendC::VF_CALL<ComputeDxDirectF32Vf<BD>>(dyAddr, weightAddr, dxAddr, rows, width);
        AscendC::VF_CALL<ComputeDwOneDirectF32Vf<BD>>(
            xAddr, dyAddr, dwAddr, static_cast<uint16_t>(rows), static_cast<uint16_t>(width));
        if (hasBias != BWD_FLAG_OFF) {
            AscendC::VF_CALL<ComputeDbDirectF32Vf<BD>>(dyAddr, dbAddr, rows);
        }
    } else {
        if (activation == BWD_ACTIVATION_SILU) {
            AscendC::VF_CALL<ComputeActivatedDyVf<T>>(dyAddr, yAddr, dyActAddr, dyRows);
            AscendC::VF_CALL<ComputeDxActivatedVf<T>>(dyActAddr, weightAddr, dxAddr, rows, width);
            AscendC::VF_CALL<ComputeDwOneActivatedVf<T>>(
                xAddr, dyActAddr, dwAddr, static_cast<uint16_t>(rows), static_cast<uint16_t>(width));
            if (hasBias != BWD_FLAG_OFF) {
                AscendC::VF_CALL<ComputeDbActivatedVf>(dyActAddr, dbAddr, rows);
            }
            return;
        }

        AscendC::VF_CALL<ComputeDxDirectVf<T>>(dyAddr, weightAddr, dxAddr, rows, width);
        AscendC::VF_CALL<ComputeDwOneDirectVf<T>>(
            xAddr, dyAddr, dwAddr, static_cast<uint16_t>(rows), static_cast<uint16_t>(width));
        if (hasBias != BWD_FLAG_OFF) {
            AscendC::VF_CALL<ComputeDbDirectVf<T>>(dyAddr, dbAddr, rows);
        }
    }
}

// 运行期按行宽分发：BD=64（b16/多 64 通道）与 BD=16（D 非 64 整数倍）各实例化一份。
template <typename T>
__aicore__ inline void ComputeTileDirectRegbase(
    LocalTensor<T> xRaw, LocalTensor<T> dyRaw, LocalTensor<T> yRaw, LocalTensor<T> weightRaw,
    LocalTensor<float> stateLocal, LocalTensor<float> dxLocal, LocalTensor<float> dwLocal,
    LocalTensor<float> dbLocal, LocalTensor<float> dh0Local,
    uint32_t rows, uint32_t width, uint32_t dyRows, uint32_t activation,
    uint32_t validRows, uint32_t useInitialState, uint32_t computeDh0, uint32_t hasBias,
    uint32_t bd)
{
    if (bd == BWD_DIRECT_BD_NARROW) {
        ComputeTileDirectRegbaseBd<T, BWD_DIRECT_BD_NARROW>(xRaw, dyRaw, yRaw, weightRaw, stateLocal, dxLocal, dwLocal,
                                           dbLocal, dh0Local, rows, width, dyRows, activation,
                                           validRows, useInitialState, computeDh0, hasBias);
    } else {
        ComputeTileDirectRegbaseBd<T, BWD_DIRECT_BD>(xRaw, dyRaw, yRaw, weightRaw, stateLocal, dxLocal, dwLocal,
                                                     dbLocal, dh0Local, rows, width, dyRows, activation,
                                                     validRows, useInitialState, computeDh0, hasBias);
    }
}

} // namespace NsCausalConv1dBwd

#endif // ASCENDC_CAUSAL_CONV1D_BWD_REGBASE_H_
