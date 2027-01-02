/** Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause */
#pragma once

#include "kernel_operator.h"
#include "kernel_utils/vector/regbase.hpp"
#include "../chunk_gdn2_fwd_prepare_policy.h"

namespace Gdn2Prepare::Arch35 {

namespace Detail {
using namespace AscendC::MicroAPI;

constexpr CastTrait kScoreBf16Cast = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

__simd_callee__ inline void StoreBf16Row(__ubuf__ bfloat16_t *dst,
    RegTensor<float> &row, MaskReg &mask)
{
    RegTensor<bfloat16_t> packed;
    Cast<bfloat16_t, float, kScoreBf16Cast>(packed, row, mask);
    StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dst, packed, mask);
}

template <uint16_t Band>
__simd_callee__ inline void UnpackFullScoreBand(__ubuf__ float *raw,
    __ubuf__ bfloat16_t *aqk, __ubuf__ float *lkk, __ubuf__ float *crossBlock,
    float scale, MaskReg &full, MaskReg &lo, MaskReg &hi)
{
    constexpr uint16_t bandRows = Shape::kSubChunkRows;
    constexpr uint16_t columns = Shape::kPrefixRows[Band];
    constexpr uint32_t offset = bandRows * bandRows * Band * (Band + 1);
    for (uint16_t row = 0; row < bandRows; ++row) {
        const uint16_t globalRow = Band * bandRows + row;
        RegTensor<float> qk;
        RegTensor<float> kk;
        RegTensor<float> zero;
        Duplicate(zero, 0.0F, full);
        LoadAlign(qk, raw + offset + row * columns);
        LoadAlign(kk, raw + offset + (bandRows + row) * columns);
        uint32_t qkColumns = globalRow + 1;
        uint32_t kkColumns = globalRow;
        MaskReg qkMask = UpdateMask<float>(qkColumns);
        MaskReg kkMask = UpdateMask<float>(kkColumns);
        Muls(qk, qk, scale, qkMask);
        Select(qk, qk, zero, qkMask);
        // Match the basic vector path's Adds(x, 0) when unpacking Lkk.
        Adds(kk, kk, 0.0F, kkMask);
        Select(kk, kk, zero, kkMask);
        StoreBf16Row(aqk + globalRow * 64, qk, full);
        if constexpr (Band < 2) {
            StoreAlign(lkk + globalRow * 64, kk, lo);
        } else {
            StoreAlign(crossBlock + (globalRow - 32) * 32, kk, lo);
            StoreAlign(lkk + globalRow * 64, kk, hi);
        }
    }
}

__simd_vf__ inline void InvertFullScore(__ubuf__ float *raw,
    __ubuf__ bfloat16_t *aqk, __ubuf__ float *lkk, __ubuf__ float *crossBlock,
    __ubuf__ float *x0, __ubuf__ float *x1, __ubuf__ float *negX1,
    __ubuf__ bfloat16_t *akk, float scale)
{
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    uint32_t halfWidth = 32;
    MaskReg lo = UpdateMask<float>(halfWidth);
    RegTensor<int32_t> column;
    MaskReg hi;
    Arange<int32_t, IndexOrder::INCREASE_ORDER>(column, 0);
    CompareScalar<int32_t, AscendC::CMPMODE::GE>(hi, column, 32, full);
    UnpackFullScoreBand<0>(raw, aqk, lkk, crossBlock, scale, full, lo, hi);
    UnpackFullScoreBand<1>(raw, aqk, lkk, crossBlock, scale, full, lo, hi);
    UnpackFullScoreBand<2>(raw, aqk, lkk, crossBlock, scale, full, lo, hi);
    UnpackFullScoreBand<3>(raw, aqk, lkk, crossBlock, scale, full, lo, hi);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    RegTensor<float> zero;
    RegTensor<float> one;
    Duplicate(zero, 0.0F, full);
    Duplicate(one, 1.0F, full);
    MaskReg firstColumn;
    CompareScalar<int32_t, AscendC::CMPMODE::EQ>(firstColumn, column, 0, lo);
    RegTensor<float> previous0;
    RegTensor<float> previous1;
    Select(previous0, one, zero, firstColumn);
    Select(previous1, one, zero, firstColumn);
    StoreAlign(x0, previous0, lo);
    StoreAlign(x1, previous1, lo);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    // Compute each row from the preceding rows in the same source order as
    // right-looking updates. Keep multiplication and subtraction separate.
    for (uint16_t row = 1; row < 32; ++row) {
        RegTensor<float> result0;
        RegTensor<float> result1;
        MaskReg diagonal;
        CompareScalar<int32_t, AscendC::CMPMODE::EQ>(diagonal, column, row, lo);
        Select(result0, one, zero, diagonal);
        Select(result1, one, zero, diagonal);
        for (uint16_t source = 0; source + 1 < row; ++source) {
            RegTensor<float> coeff0;
            RegTensor<float> coeff1;
            RegTensor<float> prev0;
            RegTensor<float> prev1;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(coeff0, lkk + row * 64 + source);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(coeff1, lkk + (row + 32) * 64 + 32 + source);
            LoadAlign(prev0, x0 + source * 32);
            LoadAlign(prev1, x1 + source * 32);
            Mul(prev0, prev0, coeff0, lo);
            Mul(prev1, prev1, coeff1, lo);
            Sub(result0, result0, prev0, lo);
            Sub(result1, result1, prev1, lo);
        }
        // Forward the immediately preceding row directly from registers.
        // The rest of the recurrence still loads the older rows from UB.
        RegTensor<float> coefficient0;
        RegTensor<float> coefficient1;
        RegTensor<float> product0;
        RegTensor<float> product1;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(coefficient0, lkk + row * 64 + row - 1);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(coefficient1, lkk + (row + 32) * 64 + 32 + row - 1);
        Mul(product0, previous0, coefficient0, lo);
        Mul(product1, previous1, coefficient1, lo);
        Sub(previous0, result0, product0, lo);
        Sub(previous1, result1, product1, lo);
        StoreAlign(x0 + row * 32, previous0, lo);
        StoreAlign(x1 + row * 32, previous1, lo);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }

    // Akk shares UB with compact raw scores and is written after unpacking.
    for (uint16_t row = 0; row < 32; ++row) {
        RegTensor<float> upper;
        RegTensor<float> lower;
        RegTensor<float> negative;
        LoadAlign(upper, x0 + row * 32);
        LoadAlign(lower, x1 + row * 32);
        StoreBf16Row(akk + row * 64, upper, lo);
        StoreBf16Row(akk + row * 64 + 32, zero, lo);
        StoreBf16Row(akk + (row + 32) * 64, zero, lo);
        StoreBf16Row(akk + (row + 32) * 64 + 32, lower, lo);
        Muls(negative, lower, -1.0F, lo);
        StoreAlign(negX1 + row * 32, negative, lo);
    }
}
} // namespace Detail
} // namespace Gdn2Prepare::Arch35
