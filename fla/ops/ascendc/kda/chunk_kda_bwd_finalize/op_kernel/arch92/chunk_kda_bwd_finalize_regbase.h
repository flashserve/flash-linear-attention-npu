/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
// A6 register formulas, included inside namespace KDA::Arch92.
// All UB pointers are explicit. Load/store helpers bound the active lanes;
// VF loops use constant bounds with predicates for valid rows. Stage5 emits
// FP32 NZ operands; state/WY stages retain BF16 RNE high/low correction.
#ifndef CHUNK_KDA_BWD_FINALIZE_ARCH92_REGBASE_H
#define CHUNK_KDA_BWD_FINALIZE_ARCH92_REGBASE_H
using namespace AscendC::MicroAPI;

// Arch92 VF loops use uint16_t bounds directly with zero runtime guards inside loops.

template <typename T, uint32_t ELEMENTS>
__simd_callee__ inline MaskReg FinalizeMask()
{
    uint32_t count = ELEMENTS;
    return UpdateMask<T>(count);
}

template <typename T, bool BROADCAST = false>
__simd_callee__ inline void FinalizeLoadIn(RegTensor<T> &dst, __ubuf__ T *src)
{
    if constexpr (!BROADCAST) {
        uint32_t count = sizeof(T) == sizeof(float) ? 64 : 128;
        MaskReg mask = UpdateMask<T>(count);
        LoadAlign<T, DataCopyMode::DATA_BLOCK_COPY>(dst, src, 1, mask);
    } else {
        LoadIn<T, true>(dst, src);
    }
}

__simd_callee__ inline void FinalizeLoad64(RegTensor<float> &dst, __ubuf__ float *src)
{
    uint32_t count = 64;
    MaskReg mask = UpdateMask<float>(count);
    LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(dst, src, 1, mask);
}

__simd_callee__ inline void FinalizeLoadPair(RegTensor<float> &even, RegTensor<float> &odd, __ubuf__ float *src)
{
    if constexpr (AscendC::VECTOR_REG_WIDTH / sizeof(float) >= 128) {
        RegTensor<float> row;
        uint32_t count = 128;
        MaskReg mask = UpdateMask<float>(count);
        LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(row, src, 1, mask);
        DeInterleave(even, odd, row, row);
    } else {
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(even, odd, src);
    }
}

__simd_callee__ inline void FinalizeStorePair(__ubuf__ float *dst, RegTensor<float> &even, RegTensor<float> &odd,
                                              MaskReg &mask)
{
    if constexpr (AscendC::VECTOR_REG_WIDTH / sizeof(float) >= 128) {
        RegTensor<float> row, unused;
        Interleave(row, unused, even, odd);
        uint32_t count = 128;
        MaskReg rowMask = UpdateMask<float>(count);
        StoreAlign(dst, row, rowMask);
    } else {
        StoreAlign<float, StoreDist::DIST_INTLV_B32>(dst, even, odd, mask);
    }
}


// Retain small intra-chunk gradients through Cube accumulation. Undo the
// power-of-two scale only after restoring the per-band exponent factor.
constexpr float KDA_FINALIZE_LOCAL_SCALE = 65536.0f;
constexpr float KDA_FINALIZE_LN2 = 0.6931471805599453f;
constexpr CastTrait KDA_FINALIZE_FP32_TO_BF16_RNE = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::MERGING,
                                                     AscendC::RoundMode::CAST_RINT};
constexpr CastTrait KDA_FINALIZE_FP32_TO_BF16_RNE_ONE = {RegLayout::ONE, SatMode::NO_SAT, MaskMergeMode::ZEROING,
                                                         AscendC::RoundMode::CAST_RINT};

__simd_callee__ inline void FinalizeCastBf16(RegTensor<bfloat16_t> &dst, RegTensor<float> &even, RegTensor<float> &odd,
                                             MaskReg &mask)
{
    Cast<bfloat16_t, float, KDA_FINALIZE_FP32_TO_BF16_RNE_ONE>(dst, odd, mask);
    Cast<bfloat16_t, float, KDA_FINALIZE_FP32_TO_BF16_RNE>(dst, even, mask);
}

// Cast ZERO places one BF16 value in each 32-bit lane. Pack the 64
// values in registers, then scatter them into a 64-row NZ plane.
__simd_callee__ inline void FinalizeStoreNz64(__ubuf__ bfloat16_t *dst, RegTensor<bfloat16_t> &packed,
                                              RegTensor<uint16_t> &nzIndex)
{
    RegTensor<bfloat16_t> values, unused;
    DeInterleave(values, unused, packed, packed);
    uint32_t count = 64;
    MaskReg mask = UpdateMask<bfloat16_t>(count);
    Scatter(dst, values, nzIndex, mask);
}

__simd_callee__ inline void FinalizeZeroNzTail(__ubuf__ bfloat16_t *dst, uint16_t validRows, uint16_t cols)
{
    uint32_t count = cols;
    MaskReg mask = UpdateMask<bfloat16_t>(count);
    RegTensor<bfloat16_t> zero;
    Duplicate(zero, static_cast<bfloat16_t>(0), mask);
    RegTensor<uint16_t> column, block, nzIndex;
    MaskReg indexMask = FinalizeMask<half, 128>();
    Arange(reinterpret_cast<RegTensor<int16_t> &>(column), int16_t(0));
    ShiftRights(block, column, int16_t(4), indexMask);
    Muls(block, block, uint16_t(1008), indexMask);
    Add(nzIndex, column, block, indexMask);
    for (uint16_t row = validRows; row < KDA_FINALIZE_CHUNK; ++row) {
        Scatter(dst + row * 16, zero, nzIndex, mask);
    }
}

__simd_callee__ inline void FinalizeLocalNzIndex(RegTensor<uint32_t> &index, MaskReg &mask)
{
    RegTensor<uint32_t> column, block;
    Arange(reinterpret_cast<RegTensor<int32_t> &>(column), int32_t(0));
    ShiftRights(block, column, int16_t(3), mask);
    Muls(block, block, uint32_t(504), mask);
    Add(index, column, block, mask);
}

__simd_callee__ inline void FinalizeStoreLocalPair(__ubuf__ float *dst, RegTensor<float> &even, RegTensor<float> &odd,
                                                   MaskReg &mask, RegTensor<uint32_t> &index)
{
    // Only 64 lanes of even/odd are active. Scatter channels 2*i and 2*i+1
    // directly: the wider A6 Interleave would put both halves in one register.
    (void)index;
    RegTensor<uint32_t> column, block, pairIndex;
    Arange(reinterpret_cast<RegTensor<int32_t> &>(column), int32_t(0));
    Muls(column, column, uint32_t(2), mask);
    ShiftRights(block, column, int16_t(3), mask);
    Muls(block, block, uint32_t(504), mask);
    Add(pairIndex, column, block, mask);
    Scatter(dst, even, pairIndex, mask);
    Adds(pairIndex, pairIndex, uint32_t(1), mask);
    Scatter(dst, odd, pairIndex, mask);
}

__simd_vf__ inline void FinalizeStage5TailVF(__ubuf__ float *daq, __ubuf__ float *dak, __ubuf__ float *kn,
                                             __ubuf__ float *qp, __ubuf__ float *bp, uint16_t validRows)
{
    MaskReg mask = FinalizeMask<float, 64>();
    RegTensor<uint32_t> index;
    FinalizeLocalNzIndex(index, mask);
    RegTensor<float> zero;
    Duplicate(zero, 0.0f, mask);
    const uint16_t paddedRows = static_cast<uint16_t>((validRows + 7U) / 8U * 8U);
    for (uint16_t row = validRows; row < paddedRows; ++row) {
        Scatter(daq + row * 8, zero, index, mask);
        Scatter(dak + row * 8, zero, index, mask);
        FinalizeStoreLocalPair(kn + row * 8, zero, zero, mask, index);
        FinalizeStoreLocalPair(qp + row * 8, zero, zero, mask, index);
        FinalizeStoreLocalPair(bp + row * 8, zero, zero, mask, index);
    }
}

// Stage0 emits paired NZ kE for contiguous UB-to-L1 copies and caches
// exp2(g) in the HeadBase(1) UB scratch so Stage3/Stage4 reuse it without
// recomputing Exp(g*LN2).
__simd_vf__ inline void FinalizeStage0VF(__ubuf__ bfloat16_t *kENd, __ubuf__ bfloat16_t *lowNd, __ubuf__ float *rH,
                                         __ubuf__ float *exp2G, __ubuf__ bfloat16_t *k, __ubuf__ float *gk,
                                         __ubuf__ bfloat16_t *h, __ubuf__ bfloat16_t *dh, uint16_t validRows)
{
    MaskReg fpMask = FinalizeMask<float, 64>();
    MaskReg bfMask = FinalizeMask<half, 128>();
    RegTensor<float> g0;
    RegTensor<float> g1;
    RegTensor<float> e0;
    RegTensor<float> e1;
    RegTensor<float> k0;
    RegTensor<float> k1;
    RegTensor<bfloat16_t> kb;
    RegTensor<bfloat16_t> out;

    RegTensor<uint16_t> column, block, nzIndex;
    Arange(reinterpret_cast<RegTensor<int16_t> &>(column), int16_t(0));
    ShiftRights(block, column, int16_t(4), bfMask);
    Muls(block, block, uint16_t(1008), bfMask);
    Add(nzIndex, column, block, bfMask);

    // The kE plane rows and the rH reduction rows touch disjoint UB ranges.
    // Fuse both loops and interleave two rH rows per iteration to hide
    // CastHalf2Float / ReduceSum latency.
    for (uint16_t row = 0; row < validRows; ++row) {
        const uint32_t rowOffset = static_cast<uint32_t>(row) * KDA_FINALIZE_DIM;
        FinalizeLoadPair(g0, g1, gk + rowOffset);
        Muls(e0, g0, KDA_FINALIZE_LN2, fpMask);
        Muls(e1, g1, KDA_FINALIZE_LN2, fpMask);
        Exp(e0, e0, fpMask);
        Exp(e1, e1, fpMask);
        FinalizeStorePair(exp2G + rowOffset, e0, e1, fpMask);

        FinalizeLoadIn<bfloat16_t, false>(kb, k + rowOffset);
        CastHalf2Float<bfloat16_t>(k0, k1, kb, bfMask);
        Mul(k0, k0, e0, fpMask);
        Mul(k1, k1, e1, fpMask);
        FinalizeCastBf16(out, k0, k1, fpMask);
        Scatter(kENd + row * 16, out, nzIndex, bfMask);
        RegTensor<float> high0, high1;
        CastHalf2Float<bfloat16_t>(high0, high1, out, bfMask);
        Sub(high0, k0, high0, fpMask);
        Sub(high1, k1, high1, fpMask);
        FinalizeCastBf16(out, high0, high1, fpMask);
        Scatter(lowNd + row * 16, out, nzIndex, bfMask);

        // r_h[k] = sum_v h[k,v] * dh[k,v] (2 interleaved rows per iteration).
        const uint32_t rhOffset = 2U * rowOffset;
        RegTensor<bfloat16_t> hbA, dhbA, hbB, dhbB;
        RegTensor<float> hA0, hA1, dhA0, dhA1, hB0, hB1, dhB0, dhB1;
        RegTensor<float> prodA, prodB, sumA, sumB;
        FinalizeLoadIn<bfloat16_t, false>(hbA, h + rhOffset);
        FinalizeLoadIn<bfloat16_t, false>(dhbA, dh + rhOffset);
        FinalizeLoadIn<bfloat16_t, false>(hbB, h + rhOffset + KDA_FINALIZE_DIM);
        FinalizeLoadIn<bfloat16_t, false>(dhbB, dh + rhOffset + KDA_FINALIZE_DIM);
        CastHalf2Float<bfloat16_t>(hA0, hA1, hbA, bfMask);
        CastHalf2Float<bfloat16_t>(dhA0, dhA1, dhbA, bfMask);
        CastHalf2Float<bfloat16_t>(hB0, hB1, hbB, bfMask);
        CastHalf2Float<bfloat16_t>(dhB0, dhB1, dhbB, bfMask);
        Mul(hA0, hA0, dhA0, fpMask);
        Mul(hA1, hA1, dhA1, fpMask);
        Mul(hB0, hB0, dhB0, fpMask);
        Mul(hB1, hB1, dhB1, fpMask);
        Add(prodA, hA0, hA1, fpMask);
        Add(prodB, hB0, hB1, fpMask);
        ReduceSum(sumA, prodA, fpMask);
        ReduceSum(sumB, prodB, fpMask);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rH + 2U * row, sumA, fpMask);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rH + 2U * row + 1U, sumB, fpMask);
    }

    // Short chunks leave the rH rows beyond 2 * validRows to this loop.
    for (uint16_t row = static_cast<uint16_t>(2 * validRows); row < KDA_FINALIZE_DIM; ++row) {
        const uint32_t rowOffset = static_cast<uint32_t>(row) * KDA_FINALIZE_DIM;
        RegTensor<bfloat16_t> hb;
        RegTensor<bfloat16_t> dhb;
        RegTensor<float> h0;
        RegTensor<float> h1;
        RegTensor<float> dh0;
        RegTensor<float> dh1;
        RegTensor<float> product;
        RegTensor<float> sum;
        FinalizeLoadIn<bfloat16_t, false>(hb, h + rowOffset);
        FinalizeLoadIn<bfloat16_t, false>(dhb, dh + rowOffset);
        CastHalf2Float<bfloat16_t>(h0, h1, hb, bfMask);
        CastHalf2Float<bfloat16_t>(dh0, dh1, dhb, bfMask);
        Mul(h0, h0, dh0, fpMask);
        Mul(h1, h1, dh1, fpMask);
        Add(product, h0, h1, fpMask);
        ReduceSum(sum, product, fpMask);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rH + row, sum, fpMask);
    }

    if (validRows < KDA_FINALIZE_CHUNK) {
        Duplicate(out, static_cast<bfloat16_t>(0), bfMask);
        for (uint16_t row = validRows; row < KDA_FINALIZE_CHUNK; ++row) {
            Scatter(kENd + row * 16, out, nzIndex, bfMask);
            Scatter(lowNd + row * 16, out, nzIndex, bfMask);
        }
    }
}

// Stage2 BuildZ.  zV/zW are direct FP32 FixPipe results in row-major UB.
// Paired Zb is produced in NZ order before the contiguous L1 publication.
template <typename BetaT>
__simd_vf__ inline void FinalizeStage2VF(__ubuf__ bfloat16_t *zbNd, __ubuf__ float *zV, __ubuf__ float *zW,
                                         __ubuf__ BetaT *beta, uint16_t validRows)
{
    MaskReg fpMask = FinalizeMask<float, 64>();
    MaskReg bfMask = FinalizeMask<half, 128>();
    RegTensor<bfloat16_t> betaBf;
    RegTensor<float> betaFp;
    if constexpr (AscendC::IsSameType<BetaT, float>::value) {
        FinalizeLoad64(betaFp, beta);
    } else {
        DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(betaBf, beta);
        Cast<float, bfloat16_t, ctHalf2Fp32Zero>(betaFp, betaBf, fpMask);
    }

    RegTensor<float> zero;
    Duplicate(zero, 0.0f, fpMask);
    uint32_t betaCount = validRows;
    MaskReg betaMask = UpdateMask<float>(betaCount);
    Select(betaFp, betaFp, zero, betaMask);
    RegTensor<uint16_t> column, block, nzIndex;
    MaskReg indexMask = FinalizeMask<half, 128>();
    Arange(reinterpret_cast<RegTensor<int16_t> &>(column), int16_t(0));
    ShiftRights(block, column, int16_t(4), indexMask);
    Muls(block, block, uint16_t(1008), indexMask);
    Add(nzIndex, column, block, indexMask);
    // Interleave independent operations from two rows; handle an odd tail separately.
    const uint16_t pairs = validRows / 2U;
    for (uint16_t pair = 0; pair < pairs; ++pair) {
        const uint16_t row = static_cast<uint16_t>(2U * pair);
        const uint32_t offsetA = static_cast<uint32_t>(row) * KDA_FINALIZE_CHUNK;
        const uint32_t offsetB = static_cast<uint32_t>(row + 1U) * KDA_FINALIZE_CHUNK;
        RegTensor<float> zvA, zwA, resultA;
        RegTensor<float> zvB, zwB, resultB;
        RegTensor<bfloat16_t> packedA, packedB;
        FinalizeLoad64(zvA, zV + offsetA);
        FinalizeLoad64(zvB, zV + offsetB);
        FinalizeLoad64(zwA, zW + offsetA);
        FinalizeLoad64(zwB, zW + offsetB);
        Sub(resultA, zvA, zwA, fpMask);
        Sub(resultB, zvB, zwB, fpMask);
        Mul(resultA, resultA, betaFp, fpMask);
        Mul(resultB, resultB, betaFp, fpMask);
        uint32_t lowerCountA = row;
        uint32_t lowerCountB = row + 1U;
        MaskReg lowerA = UpdateMask<float>(lowerCountA);
        MaskReg lowerB = UpdateMask<float>(lowerCountB);
        Select(resultA, resultA, zero, lowerA);
        Select(resultB, resultB, zero, lowerB);
        Cast<bfloat16_t, float, KDA_FINALIZE_FP32_TO_BF16_RNE>(packedA, resultA, fpMask);
        Cast<bfloat16_t, float, KDA_FINALIZE_FP32_TO_BF16_RNE>(packedB, resultB, fpMask);
        FinalizeStoreNz64(zbNd + row * 16, packedA, nzIndex);
        FinalizeStoreNz64(zbNd + (row + 1U) * 16, packedB, nzIndex);
        RegTensor<float> highA, highB;
        Cast<float, bfloat16_t, ctHalf2Fp32Zero>(highA, packedA, fpMask);
        Cast<float, bfloat16_t, ctHalf2Fp32Zero>(highB, packedB, fpMask);
        Sub(highA, resultA, highA, fpMask);
        Sub(highB, resultB, highB, fpMask);
        Cast<bfloat16_t, float, KDA_FINALIZE_FP32_TO_BF16_RNE>(packedA, highA, fpMask);
        Cast<bfloat16_t, float, KDA_FINALIZE_FP32_TO_BF16_RNE>(packedB, highB, fpMask);
        FinalizeStoreNz64(zbNd + 4096 + row * 16, packedA, nzIndex);
        FinalizeStoreNz64(zbNd + 4096 + (row + 1U) * 16, packedB, nzIndex);
    }
    const uint16_t tailRow = static_cast<uint16_t>(pairs * 2U);
    if (tailRow < validRows) {
        const uint32_t rowOffset = static_cast<uint32_t>(tailRow) * KDA_FINALIZE_CHUNK;
        RegTensor<float> zv;
        RegTensor<float> zw;
        RegTensor<float> result;
        RegTensor<bfloat16_t> packed;
        FinalizeLoad64(zv, zV + rowOffset);
        FinalizeLoad64(zw, zW + rowOffset);
        Sub(result, zv, zw, fpMask);
        Mul(result, result, betaFp, fpMask);
        uint32_t lowerCount = tailRow;
        MaskReg lower = UpdateMask<float>(lowerCount);
        Select(result, result, zero, lower);
        Cast<bfloat16_t, float, KDA_FINALIZE_FP32_TO_BF16_RNE>(packed, result, fpMask);
        FinalizeStoreNz64(zbNd + tailRow * 16, packed, nzIndex);
        RegTensor<float> high;
        Cast<float, bfloat16_t, ctHalf2Fp32Zero>(high, packed, fpMask);
        Sub(high, result, high, fpMask);
        Cast<bfloat16_t, float, KDA_FINALIZE_FP32_TO_BF16_RNE>(packed, high, fpMask);
        FinalizeStoreNz64(zbNd + 4096 + tailRow * 16, packed, nzIndex);
    }
    if (validRows < KDA_FINALIZE_CHUNK) {
        FinalizeZeroNzTail(zbNd, validRows, KDA_FINALIZE_CHUNK);
        FinalizeZeroNzTail(zbNd + 4096, validRows, KDA_FINALIZE_CHUNK);
    }
}

// Stage3 StatePre.  One VF invocation consumes one 32-row band slice of a
// head/chunk.  The two 64-lane FP32 register halves cover K/V=128 without a
// second pass.  exp2G carries the exp2(g) factors cached by Stage0 so Stage3
// only computes the relative decay exp2(g_last - g), dv, dbV, and in-place
// dqBase scaling.
template <typename BetaT>
__simd_vf__ inline void FinalizeStage3VF(__ubuf__ float *dkState, __ubuf__ float *dvb, __ubuf__ bfloat16_t *dv,
                                         __ubuf__ float *dbV, __ubuf__ float *dqRaw, __ubuf__ float *exp2G,
                                         __ubuf__ float *gk, __ubuf__ bfloat16_t *v, __ubuf__ BetaT *beta,
                                         __ubuf__ float *gkLast, float scale, uint16_t rows)
{
    MaskReg fpMask = FinalizeMask<float, 64>();
    MaskReg bfMask = FinalizeMask<half, 128>();
    RegTensor<float> last0;
    RegTensor<float> last1;
    FinalizeLoadPair(last0, last1, gkLast);

    // Interleave independent operations from two rows; handle an odd tail separately.
    const uint16_t pairs = rows / 2U;
    for (uint16_t pair = 0; pair < pairs; ++pair) {
        const uint16_t row = static_cast<uint16_t>(2U * pair);
        const uint32_t offA = static_cast<uint32_t>(row) * KDA_FINALIZE_DIM;
        const uint32_t offB = static_cast<uint32_t>(row + 1U) * KDA_FINALIZE_DIM;

        RegTensor<float> gA0, gA1, gB0, gB1;
        RegTensor<float> stA0, stA1, stB0, stB1;
        RegTensor<float> dvbA0, dvbA1, dvbB0, dvbB1;
        RegTensor<float> dqA0, dqA1, dqB0, dqB1;
        RegTensor<bfloat16_t> vA, vB;
        FinalizeLoadPair(gA0, gA1, gk + offA);
        FinalizeLoadPair(gB0, gB1, gk + offB);
        FinalizeLoadPair(stA0, stA1, dkState + offA);
        FinalizeLoadPair(stB0, stB1, dkState + offB);
        FinalizeLoadPair(dvbA0, dvbA1, dvb + offA);
        FinalizeLoadPair(dvbB0, dvbB1, dvb + offB);
        FinalizeLoadPair(dqA0, dqA1, dqRaw + offA);
        FinalizeLoadPair(dqB0, dqB1, dqRaw + offB);
        FinalizeLoadIn<bfloat16_t, false>(vA, v + offA);
        FinalizeLoadIn<bfloat16_t, false>(vB, v + offB);

        RegTensor<float> decA0, decA1, decB0, decB1;
        Sub(decA0, last0, gA0, fpMask);
        Sub(decA1, last1, gA1, fpMask);
        Sub(decB0, last0, gB0, fpMask);
        Sub(decB1, last1, gB1, fpMask);
        Muls(decA0, decA0, KDA_FINALIZE_LN2, fpMask);
        Muls(decA1, decA1, KDA_FINALIZE_LN2, fpMask);
        Muls(decB0, decB0, KDA_FINALIZE_LN2, fpMask);
        Muls(decB1, decB1, KDA_FINALIZE_LN2, fpMask);
        Exp(decA0, decA0, fpMask);
        Exp(decA1, decA1, fpMask);
        Exp(decB0, decB0, fpMask);
        Exp(decB1, decB1, fpMask);

        Mul(stA0, stA0, decA0, fpMask);
        Mul(stA1, stA1, decA1, fpMask);
        Mul(stB0, stB0, decB0, fpMask);
        Mul(stB1, stB1, decB1, fpMask);
        FinalizeStorePair(dkState + offA, stA0, stA1, fpMask);
        FinalizeStorePair(dkState + offB, stB0, stB1, fpMask);

        RegTensor<bfloat16_t> betaBfA, betaBfB;
        RegTensor<float> betaFpA, betaFpB;
        if constexpr (AscendC::IsSameType<BetaT, float>::value) {
            FinalizeLoadIn<float, true>(betaFpA, beta + row);
            FinalizeLoadIn<float, true>(betaFpB, beta + row + 1);
        } else {
            FinalizeLoadIn<bfloat16_t, true>(betaBfA, beta + row);
            FinalizeLoadIn<bfloat16_t, true>(betaBfB, beta + row + 1);
            Cast<float, bfloat16_t, ctHalf2Fp32Zero>(betaFpA, betaBfA, bfMask);
            Cast<float, bfloat16_t, ctHalf2Fp32Zero>(betaFpB, betaBfB, bfMask);
        }
        RegTensor<float> dvA0, dvA1, dvB0, dvB1;
        Mul(dvA0, dvbA0, betaFpA, fpMask);
        Mul(dvA1, dvbA1, betaFpA, fpMask);
        Mul(dvB0, dvbB0, betaFpB, fpMask);
        Mul(dvB1, dvbB1, betaFpB, fpMask);
        RegTensor<bfloat16_t> dvBfA, dvBfB;
        FinalizeCastBf16(dvBfA, dvA0, dvA1, fpMask);
        FinalizeCastBf16(dvBfB, dvB0, dvB1, fpMask);
        StoreAlign(dv + offA, dvBfA, bfMask);
        StoreAlign(dv + offB, dvBfB, bfMask);

        RegTensor<float> vA0, vA1, vB0, vB1, prodA, prodB, sumA, sumB;
        CastHalf2Float<bfloat16_t>(vA0, vA1, vA, bfMask);
        CastHalf2Float<bfloat16_t>(vB0, vB1, vB, bfMask);
        Mul(vA0, vA0, dvbA0, fpMask);
        Mul(vA1, vA1, dvbA1, fpMask);
        Mul(vB0, vB0, dvbB0, fpMask);
        Mul(vB1, vB1, dvbB1, fpMask);
        Add(prodA, vA0, vA1, fpMask);
        Add(prodB, vB0, vB1, fpMask);
        ReduceSum(sumA, prodA, fpMask);
        ReduceSum(sumB, prodB, fpMask);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbV + row, sumA, fpMask);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbV + row + 1, sumB, fpMask);

        // Reuse exp2(g) cached by Stage0 to produce dqBase in place.
        RegTensor<float> expA0, expA1, expB0, expB1;
        FinalizeLoadPair(expA0, expA1, exp2G + offA);
        FinalizeLoadPair(expB0, expB1, exp2G + offB);
        Mul(dqA0, dqA0, expA0, fpMask);
        Mul(dqA1, dqA1, expA1, fpMask);
        Mul(dqB0, dqB0, expB0, fpMask);
        Mul(dqB1, dqB1, expB1, fpMask);
        Muls(dqA0, dqA0, scale, fpMask);
        Muls(dqA1, dqA1, scale, fpMask);
        Muls(dqB0, dqB0, scale, fpMask);
        Muls(dqB1, dqB1, scale, fpMask);
        FinalizeStorePair(dqRaw + offA, dqA0, dqA1, fpMask);
        FinalizeStorePair(dqRaw + offB, dqB0, dqB1, fpMask);
    }
    const uint16_t tailRow = static_cast<uint16_t>(pairs * 2U);
    if (tailRow < rows) {
        const uint32_t rowOffset = static_cast<uint32_t>(tailRow) * KDA_FINALIZE_DIM;
        RegTensor<float> g0, g1, decay0, decay1, state0, state1;
        FinalizeLoadPair(g0, g1, gk + rowOffset);
        Sub(decay0, last0, g0, fpMask);
        Sub(decay1, last1, g1, fpMask);
        Muls(decay0, decay0, KDA_FINALIZE_LN2, fpMask);
        Muls(decay1, decay1, KDA_FINALIZE_LN2, fpMask);
        Exp(decay0, decay0, fpMask);
        Exp(decay1, decay1, fpMask);
        FinalizeLoadPair(state0, state1, dkState + rowOffset);
        Mul(state0, state0, decay0, fpMask);
        Mul(state1, state1, decay1, fpMask);
        FinalizeStorePair(dkState + rowOffset, state0, state1, fpMask);

        RegTensor<float> dvb0, dvb1;
        FinalizeLoadPair(dvb0, dvb1, dvb + rowOffset);
        RegTensor<bfloat16_t> betaBf;
        RegTensor<float> betaFp;
        if constexpr (AscendC::IsSameType<BetaT, float>::value) {
            FinalizeLoadIn<float, true>(betaFp, beta + tailRow);
        } else {
            FinalizeLoadIn<bfloat16_t, true>(betaBf, beta + tailRow);
            Cast<float, bfloat16_t, ctHalf2Fp32Zero>(betaFp, betaBf, bfMask);
        }
        RegTensor<float> dv0, dv1;
        Mul(dv0, dvb0, betaFp, fpMask);
        Mul(dv1, dvb1, betaFp, fpMask);
        RegTensor<bfloat16_t> dvBf;
        FinalizeCastBf16(dvBf, dv0, dv1, fpMask);
        StoreAlign(dv + rowOffset, dvBf, bfMask);

        RegTensor<bfloat16_t> vb;
        RegTensor<float> v0, v1, product, sum;
        FinalizeLoadIn<bfloat16_t, false>(vb, v + rowOffset);
        CastHalf2Float<bfloat16_t>(v0, v1, vb, bfMask);
        Mul(v0, v0, dvb0, fpMask);
        Mul(v1, v1, dvb1, fpMask);
        Add(product, v0, v1, fpMask);
        ReduceSum(sum, product, fpMask);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbV + tailRow, sum, fpMask);

        RegTensor<float> exp0, exp1, dq0, dq1;
        FinalizeLoadPair(exp0, exp1, exp2G + rowOffset);
        FinalizeLoadPair(dq0, dq1, dqRaw + rowOffset);
        Mul(dq0, dq0, exp0, fpMask);
        Mul(dq1, dq1, exp1, fpMask);
        Muls(dq0, dq0, scale, fpMask);
        Muls(dq1, dq1, scale, fpMask);
        FinalizeStorePair(dqRaw + rowOffset, dq0, dq1, fpMask);
    }
}

// Stage4 BaseFinalize, one 32-row band slice per invocation.  dkState is
// updated in place to dkBase and dbV to dbBase; dg is written straight to
// its per-head resident frame (band offset applied by the caller).  dqBase
// (already scaled by scale in Stage3) stays live for Stage7, and exp2G carries
// the exp2(g) factors cached by Stage0.  gateState accumulates across bands in
// exact row order and joins rH*exp2(gkLast) into dg after the final band loop.
template <typename BetaT>
__simd_vf__ inline void FinalizeStage4VF(__ubuf__ float *dkState, __ubuf__ float *dqBase, __ubuf__ float *dKgbRaw,
                                         __ubuf__ float *dg, __ubuf__ float *exp2G, __ubuf__ bfloat16_t *q,
                                         __ubuf__ bfloat16_t *k, __ubuf__ BetaT *beta, __ubuf__ float *gateState,
                                         __ubuf__ float *dbV, __ubuf__ float *expGLast, __ubuf__ float *rH,
                                         uint16_t validRows, uint16_t rowBegin, uint16_t rows)
{
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    MaskReg fpMask = FinalizeMask<float, 64>();
    MaskReg bfMask = FinalizeMask<half, 128>();
    RegTensor<float> gate0;
    RegTensor<float> gate1;
    if (rowBegin == 0) {
        Duplicate(gate0, 0.0f, fpMask);
        Duplicate(gate1, 0.0f, fpMask);
    } else {
        FinalizeLoadPair(gate0, gate1, gateState);
    }

    // Interleave independent operations across two rows while preserving exact
    // row-by-row FP addition order for gate0/gate1.
    const uint16_t pairs = rows / 2U;
    for (uint16_t pair = 0; pair < pairs; ++pair) {
        const uint16_t row = static_cast<uint16_t>(2U * pair);
        const uint32_t offA = static_cast<uint32_t>(row) * KDA_FINALIZE_DIM;
        const uint32_t offB = static_cast<uint32_t>(row + 1U) * KDA_FINALIZE_DIM;

        RegTensor<float> stA0, stA1, stB0, stB1;
        RegTensor<float> dkgA0, dkgA1, dkgB0, dkgB1;
        RegTensor<float> expA0, expA1, expB0, expB1;
        FinalizeLoadPair(stA0, stA1, dkState + offA);
        FinalizeLoadPair(stB0, stB1, dkState + offB);
        FinalizeLoadPair(dkgA0, dkgA1, dKgbRaw + offA);
        FinalizeLoadPair(dkgB0, dkgB1, dKgbRaw + offB);
        FinalizeLoadPair(expA0, expA1, exp2G + offA);
        FinalizeLoadPair(expB0, expB1, exp2G + offB);

        RegTensor<bfloat16_t> betaBfA, betaBfB;
        RegTensor<float> betaFpA, betaFpB;
        if constexpr (AscendC::IsSameType<BetaT, float>::value) {
            FinalizeLoadIn<float, true>(betaFpA, beta + row);
            FinalizeLoadIn<float, true>(betaFpB, beta + row + 1U);
        } else {
            FinalizeLoadIn<bfloat16_t, true>(betaBfA, beta + row);
            FinalizeLoadIn<bfloat16_t, true>(betaBfB, beta + row + 1U);
            Cast<float, bfloat16_t, ctHalf2Fp32Zero>(betaFpA, betaBfA, bfMask);
            Cast<float, bfloat16_t, ctHalf2Fp32Zero>(betaFpB, betaBfB, bfMask);
        }

        RegTensor<float> dkgExpA0, dkgExpA1, dkgExpB0, dkgExpB1;
        RegTensor<float> dkTermA0, dkTermA1, dkTermB0, dkTermB1;
        Mul(dkgExpA0, expA0, dkgA0, fpMask);
        Mul(dkgExpA1, expA1, dkgA1, fpMask);
        Mul(dkgExpB0, expB0, dkgB0, fpMask);
        Mul(dkgExpB1, expB1, dkgB1, fpMask);
        Mul(dkTermA0, dkgExpA0, betaFpA, fpMask);
        Mul(dkTermA1, dkgExpA1, betaFpA, fpMask);
        Mul(dkTermB0, dkgExpB0, betaFpB, fpMask);
        Mul(dkTermB1, dkgExpB1, betaFpB, fpMask);
        Sub(dkTermA0, stA0, dkTermA0, fpMask);
        Sub(dkTermA1, stA1, dkTermA1, fpMask);
        Sub(dkTermB0, stB0, dkTermB0, fpMask);
        Sub(dkTermB1, stB1, dkTermB1, fpMask);
        FinalizeStorePair(dkState + offA, dkTermA0, dkTermA1, fpMask);
        FinalizeStorePair(dkState + offB, dkTermB0, dkTermB1, fpMask);

        RegTensor<float> dqA0, dqA1, dqB0, dqB1;
        RegTensor<bfloat16_t> qBfA, qBfB, kBfA, kBfB;
        RegTensor<float> qA0, qA1, qB0, qB1, kA0, kA1, kB0, kB1;
        FinalizeLoadPair(dqA0, dqA1, dqBase + offA);
        FinalizeLoadPair(dqB0, dqB1, dqBase + offB);
        FinalizeLoadIn<bfloat16_t, false>(qBfA, q + offA);
        FinalizeLoadIn<bfloat16_t, false>(qBfB, q + offB);
        FinalizeLoadIn<bfloat16_t, false>(kBfA, k + offA);
        FinalizeLoadIn<bfloat16_t, false>(kBfB, k + offB);
        CastHalf2Float<bfloat16_t>(qA0, qA1, qBfA, bfMask);
        CastHalf2Float<bfloat16_t>(qB0, qB1, qBfB, bfMask);
        CastHalf2Float<bfloat16_t>(kA0, kA1, kBfA, bfMask);
        CastHalf2Float<bfloat16_t>(kB0, kB1, kBfB, bfMask);

        RegTensor<float> dgA0, dgA1, dgB0, dgB1;
        RegTensor<float> stKA0, stKA1, stKB0, stKB1;
        RegTensor<float> dkgKeA0, dkgKeA1, dkgKeB0, dkgKeB1;
        Mul(dgA0, qA0, dqA0, fpMask);
        Mul(dgA1, qA1, dqA1, fpMask);
        Mul(dgB0, qB0, dqB0, fpMask);
        Mul(dgB1, qB1, dqB1, fpMask);
        Mul(stKA0, kA0, stA0, fpMask);
        Mul(stKA1, kA1, stA1, fpMask);
        Mul(stKB0, kB0, stB0, fpMask);
        Mul(stKB1, kB1, stB1, fpMask);
        Add(gate0, gate0, stKA0, fpMask);
        Add(gate1, gate1, stKA1, fpMask);
        Add(gate0, gate0, stKB0, fpMask);
        Add(gate1, gate1, stKB1, fpMask);
        Sub(dgA0, dgA0, stKA0, fpMask);
        Sub(dgA1, dgA1, stKA1, fpMask);
        Sub(dgB0, dgB0, stKB0, fpMask);
        Sub(dgB1, dgB1, stKB1, fpMask);
        Mul(dkgKeA0, dkgExpA0, kA0, fpMask);
        Mul(dkgKeA1, dkgExpA1, kA1, fpMask);
        Mul(dkgKeB0, dkgExpB0, kB0, fpMask);
        Mul(dkgKeB1, dkgExpB1, kB1, fpMask);

        RegTensor<float> redA, redB, sumA, sumB, dbA, dbB;
        Add(redA, dkgKeA0, dkgKeA1, fpMask);
        Add(redB, dkgKeB0, dkgKeB1, fpMask);
        ReduceSum(sumA, redA, fpMask);
        ReduceSum(sumB, redB, fpMask);
        FinalizeLoadIn<float, true>(dbA, dbV + row);
        FinalizeLoadIn<float, true>(dbB, dbV + row + 1U);
        Sub(dbA, dbA, sumA, fpMask);
        Sub(dbB, dbB, sumB, fpMask);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbV + row, dbA, fpMask);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbV + row + 1U, dbB, fpMask);

        Mul(dkgKeA0, dkgKeA0, betaFpA, fpMask);
        Mul(dkgKeA1, dkgKeA1, betaFpA, fpMask);
        Mul(dkgKeB0, dkgKeB0, betaFpB, fpMask);
        Mul(dkgKeB1, dkgKeB1, betaFpB, fpMask);
        Sub(dgA0, dgA0, dkgKeA0, fpMask);
        Sub(dgA1, dgA1, dkgKeA1, fpMask);
        Sub(dgB0, dgB0, dkgKeB0, fpMask);
        Sub(dgB1, dgB1, dkgKeB1, fpMask);
        FinalizeStorePair(dg + offA, dgA0, dgA1, fpMask);
        FinalizeStorePair(dg + offB, dgB0, dgB1, fpMask);
    }
    const uint16_t tailRow = static_cast<uint16_t>(pairs * 2U);
    if (tailRow < rows) {
        const uint32_t rowOffset = static_cast<uint32_t>(tailRow) * KDA_FINALIZE_DIM;
        RegTensor<float> state0, state1, dq0, dq1, dkg0, dkg1, exp0, exp1;
        FinalizeLoadPair(state0, state1, dkState + rowOffset);
        FinalizeLoadPair(dq0, dq1, dqBase + rowOffset);
        FinalizeLoadPair(dkg0, dkg1, dKgbRaw + rowOffset);
        FinalizeLoadPair(exp0, exp1, exp2G + rowOffset);

        RegTensor<bfloat16_t> betaBf;
        RegTensor<float> betaFp;
        if constexpr (AscendC::IsSameType<BetaT, float>::value) {
            FinalizeLoadIn<float, true>(betaFp, beta + tailRow);
        } else {
            FinalizeLoadIn<bfloat16_t, true>(betaBf, beta + tailRow);
            Cast<float, bfloat16_t, ctHalf2Fp32Zero>(betaFp, betaBf, bfMask);
        }

        RegTensor<float> dkTerm0, dkTerm1, dkgExp0, dkgExp1;
        Mul(dkgExp0, exp0, dkg0, fpMask);
        Mul(dkgExp1, exp1, dkg1, fpMask);
        Mul(dkTerm0, dkgExp0, betaFp, fpMask);
        Mul(dkTerm1, dkgExp1, betaFp, fpMask);
        Sub(dkTerm0, state0, dkTerm0, fpMask);
        Sub(dkTerm1, state1, dkTerm1, fpMask);
        FinalizeStorePair(dkState + rowOffset, dkTerm0, dkTerm1, fpMask);

        RegTensor<bfloat16_t> qBf, kBf;
        RegTensor<float> q0, q1, k0, k1;
        FinalizeLoadIn<bfloat16_t, false>(qBf, q + rowOffset);
        FinalizeLoadIn<bfloat16_t, false>(kBf, k + rowOffset);
        CastHalf2Float<bfloat16_t>(q0, q1, qBf, bfMask);
        CastHalf2Float<bfloat16_t>(k0, k1, kBf, bfMask);

        RegTensor<float> dg0, dg1, stateK0, stateK1, dkgKe0, dkgKe1;
        Mul(dg0, q0, dq0, fpMask);
        Mul(dg1, q1, dq1, fpMask);
        Mul(stateK0, k0, state0, fpMask);
        Mul(stateK1, k1, state1, fpMask);
        Add(gate0, gate0, stateK0, fpMask);
        Add(gate1, gate1, stateK1, fpMask);
        Sub(dg0, dg0, stateK0, fpMask);
        Sub(dg1, dg1, stateK1, fpMask);
        Mul(dkgKe0, dkgExp0, k0, fpMask);
        Mul(dkgKe1, dkgExp1, k1, fpMask);

        RegTensor<float> reduceInput, reduceSum, dbBase;
        Add(reduceInput, dkgKe0, dkgKe1, fpMask);
        ReduceSum(reduceSum, reduceInput, fpMask);
        FinalizeLoadIn<float, true>(dbBase, dbV + tailRow);
        Sub(dbBase, dbBase, reduceSum, fpMask);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbV + tailRow, dbBase, fpMask);

        Mul(dkgKe0, dkgKe0, betaFp, fpMask);
        Mul(dkgKe1, dkgKe1, betaFp, fpMask);
        Sub(dg0, dg0, dkgKe0, fpMask);
        Sub(dg1, dg1, dkgKe1, fpMask);
        FinalizeStorePair(dg + rowOffset, dg0, dg1, fpMask);
    }
    if (rows > 0 && rowBegin + rows == validRows) {
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        const uint32_t lastOffset = static_cast<uint32_t>(rows - 1U) * KDA_FINALIZE_DIM;
        RegTensor<float> rh0, rh1, le0, le1, dgLast0, dgLast1;
        FinalizeLoadPair(le0, le1, expGLast);
        FinalizeLoadPair(rh0, rh1, rH);
        Mul(rh0, rh0, le0, fpMask);
        Mul(rh1, rh1, le1, fpMask);
        Add(gate0, gate0, rh0, fpMask);
        Add(gate1, gate1, rh1, fpMask);
        FinalizeLoadPair(dgLast0, dgLast1, dg + lastOffset);
        Add(dgLast0, dgLast0, gate0, fpMask);
        Add(dgLast1, dgLast1, gate1, fpMask);
        FinalizeStorePair(dg + lastOffset, dgLast0, dgLast1, fpMask);
    }
    FinalizeStorePair(gateState, gate0, gate1, fpMask);
}

// Stage5 rebases one output band. The FP32 operands are
// produced directly in NZ order for contiguous UB-to-L1 copies.
// The supported safe-gate contract supplies a chunk cumsum of nonpositive
// gate steps. Each feature is nonincreasing, so its endpoints are exactly
// the max/min previously obtained by scanning every row of this band.
__simd_vf__ inline void FinalizeIntraCenterVF(__ubuf__ float *g, __ubuf__ float *center, uint16_t rows)
{
    MaskReg mask = FinalizeMask<float, 64>();
    for (uint16_t half = 0; half < 2; ++half) {
        RegTensor<float> first, last, value;
        FinalizeLoad64(first, g + half * 64);
        FinalizeLoad64(last, g + (rows - 1U) * 128 + half * 64);
        Add(value, first, last, mask);
        Muls(value, value, 0.5f, mask);
        StoreAlign(center + half * 64, value, mask);
    }
}



template <typename BetaT>
__simd_vf__ inline void FinalizeStage5VF(__ubuf__ FinalizeLocalType *dAkkNd, __ubuf__ FinalizeLocalType *kNegNd,
                                         __ubuf__ FinalizeLocalType *qPosNd, __ubuf__ FinalizeLocalType *bkPosNd,
                                         __ubuf__ float *dAqkOut, __ubuf__ float *dAqk, __ubuf__ float *diagonal,
                                         __ubuf__ float *dAkkRaw, __ubuf__ bfloat16_t *q, __ubuf__ bfloat16_t *k,
                                         __ubuf__ float *g, __ubuf__ BetaT *beta, __ubuf__ float *center,
                                         __ubuf__ float *bandExpPos, __ubuf__ float *bandExpNeg, uint16_t validRows,
                                         uint16_t rowBegin, uint16_t rowEnd)
{
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    MaskReg fpMask = FinalizeMask<float, 64>();
    MaskReg bfMask = FinalizeMask<half, 128>();
    RegTensor<float> zero;
    Duplicate(zero, 0.0f, fpMask);

    RegTensor<float> center0, center1;
    FinalizeLoadPair(center0, center1, center);
    MaskReg one = CreateMask<float, MaskPattern::VL1>();
    RegTensor<uint32_t> nzIndex;
    FinalizeLocalNzIndex(nzIndex, fpMask);

    if (rowBegin == 0) {
        for (uint16_t row = 0; row < validRows; ++row) {
            const uint32_t matrixOffset = static_cast<uint32_t>(row) * KDA_FINALIZE_CHUNK;
            RegTensor<float> raw0;
            FinalizeLoad64(raw0, dAkkRaw + matrixOffset);
            Muls(raw0, raw0, -KDA_FINALIZE_LOCAL_SCALE, fpMask);
            uint32_t lowerCount = row;
            MaskReg lower = UpdateMask<float>(lowerCount);
            Select(raw0, raw0, zero, lower);
            Scatter(dAkkNd + row * 8, raw0, nzIndex, fpMask);
            // The diagonal contributes to dq/dk but cancels in the gate derivative.
            RegTensor<float> diag, value;
            DataCopy<float, LoadDist::DIST_BRC_B32>(diag, dAqk + matrixOffset + row);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(diagonal + row, diag, one);
            FinalizeLoad64(value, dAqk + matrixOffset);
            Select(value, value, zero, lower);
            Muls(value, value, KDA_FINALIZE_LOCAL_SCALE, fpMask);
            Scatter(dAqkOut + row * 8, value, nzIndex, fpMask);
        }
    }

    // Prefix rows [0, rowBegin): only kNeg is needed for causal Stage8 GEMM.
    for (uint16_t row = 0; row < rowBegin; ++row) {
        const uint32_t vectorOffset = static_cast<uint32_t>(row) * KDA_FINALIZE_DIM;
        RegTensor<float> e0, e1, k0, k1, kNeg0, kNeg1;
        RegTensor<bfloat16_t> kBf;
        FinalizeLoadPair(e0, e1, g + vectorOffset);
        FinalizeLoadIn<bfloat16_t, false>(kBf, k + vectorOffset);
        CastHalf2Float<bfloat16_t>(k0, k1, kBf, bfMask);
        Sub(kNeg0, center0, e0, fpMask);
        Sub(kNeg1, center1, e1, fpMask);
        Muls(kNeg0, kNeg0, KDA_FINALIZE_LN2, fpMask);
        Muls(kNeg1, kNeg1, KDA_FINALIZE_LN2, fpMask);
        Exp(kNeg0, kNeg0, fpMask);
        Exp(kNeg1, kNeg1, fpMask);
        Mul(kNeg0, kNeg0, k0, fpMask);
        Mul(kNeg1, kNeg1, k1, fpMask);
        FinalizeStoreLocalPair(kNegNd + row * 8, kNeg0, kNeg1, fpMask, nzIndex);
    }

    // Active band rows [rowBegin, rowEnd): produce kNeg, qPos, bkPos and cache
    // exp2(g - center) and exp2(center - g) so Stage7/Stage9 skip Exp and Div.
    const uint16_t bandRows = static_cast<uint16_t>(rowEnd - rowBegin);
    for (uint16_t local = 0; local < bandRows; ++local) {
        const uint16_t row = static_cast<uint16_t>(rowBegin + local);
        const uint32_t vectorOffset = static_cast<uint32_t>(row) * KDA_FINALIZE_DIM;
        const uint32_t localOffset = static_cast<uint32_t>(local) * KDA_FINALIZE_DIM;
        RegTensor<float> g0, g1, expPos0, expPos1, expNeg0, expNeg1;
        RegTensor<bfloat16_t> kBf, qBf;
        RegTensor<float> k0, k1, q0, q1, kNeg0, kNeg1;
        FinalizeLoadPair(g0, g1, g + vectorOffset);
        FinalizeLoadIn<bfloat16_t, false>(kBf, k + vectorOffset);
        CastHalf2Float<bfloat16_t>(k0, k1, kBf, bfMask);

        Sub(expNeg0, center0, g0, fpMask);
        Sub(expNeg1, center1, g1, fpMask);
        Muls(expNeg0, expNeg0, KDA_FINALIZE_LN2, fpMask);
        Muls(expNeg1, expNeg1, KDA_FINALIZE_LN2, fpMask);
        Exp(expNeg0, expNeg0, fpMask);
        Exp(expNeg1, expNeg1, fpMask);
        FinalizeStorePair(bandExpNeg + localOffset, expNeg0, expNeg1, fpMask);
        Mul(kNeg0, expNeg0, k0, fpMask);
        Mul(kNeg1, expNeg1, k1, fpMask);
        FinalizeStoreLocalPair(kNegNd + row * 8, kNeg0, kNeg1, fpMask, nzIndex);

        Sub(expPos0, g0, center0, fpMask);
        Sub(expPos1, g1, center1, fpMask);
        Muls(expPos0, expPos0, KDA_FINALIZE_LN2, fpMask);
        Muls(expPos1, expPos1, KDA_FINALIZE_LN2, fpMask);
        Exp(expPos0, expPos0, fpMask);
        Exp(expPos1, expPos1, fpMask);
        FinalizeStorePair(bandExpPos + localOffset, expPos0, expPos1, fpMask);

        FinalizeLoadIn<bfloat16_t, false>(qBf, q + vectorOffset);
        CastHalf2Float<bfloat16_t>(q0, q1, qBf, bfMask);
        Mul(q0, q0, expPos0, fpMask);
        Mul(q1, q1, expPos1, fpMask);
        FinalizeStoreLocalPair(qPosNd + row * 8, q0, q1, fpMask, nzIndex);

        RegTensor<bfloat16_t> betaBf;
        RegTensor<float> betaFp;
        if constexpr (AscendC::IsSameType<BetaT, float>::value) {
            FinalizeLoadIn<float, true>(betaFp, beta + row);
        } else {
            FinalizeLoadIn<bfloat16_t, true>(betaBf, beta + row);
            Cast<float, bfloat16_t, ctHalf2Fp32Zero>(betaFp, betaBf, bfMask);
        }
        Mul(k0, k0, expPos0, fpMask);
        Mul(k1, k1, expPos1, fpMask);
        Mul(k0, k0, betaFp, fpMask);
        Mul(k1, k1, betaFp, fpMask);
        FinalizeStoreLocalPair(bkPosNd + row * 8, k0, k1, fpMask, nzIndex);
    }

    // Suffix rows [rowEnd, validRows): only qPos and bkPos are needed for Stage10.
    for (uint16_t row = rowEnd; row < validRows; ++row) {
        const uint32_t vectorOffset = static_cast<uint32_t>(row) * KDA_FINALIZE_DIM;
        RegTensor<float> e0, e1, k0, k1, q0, q1;
        RegTensor<bfloat16_t> kBf, qBf;
        FinalizeLoadPair(e0, e1, g + vectorOffset);
        Sub(e0, e0, center0, fpMask);
        Sub(e1, e1, center1, fpMask);
        Muls(e0, e0, KDA_FINALIZE_LN2, fpMask);
        Muls(e1, e1, KDA_FINALIZE_LN2, fpMask);
        Exp(e0, e0, fpMask);
        Exp(e1, e1, fpMask);
        FinalizeLoadIn<bfloat16_t, false>(qBf, q + vectorOffset);
        CastHalf2Float<bfloat16_t>(q0, q1, qBf, bfMask);
        Mul(q0, q0, e0, fpMask);
        Mul(q1, q1, e1, fpMask);
        FinalizeStoreLocalPair(qPosNd + row * 8, q0, q1, fpMask, nzIndex);

        FinalizeLoadIn<bfloat16_t, false>(kBf, k + vectorOffset);
        CastHalf2Float<bfloat16_t>(k0, k1, kBf, bfMask);
        RegTensor<bfloat16_t> betaBf;
        RegTensor<float> betaFp;
        if constexpr (AscendC::IsSameType<BetaT, float>::value) {
            FinalizeLoadIn<float, true>(betaFp, beta + row);
        } else {
            FinalizeLoadIn<bfloat16_t, true>(betaBf, beta + row);
            Cast<float, bfloat16_t, ctHalf2Fp32Zero>(betaFp, betaBf, bfMask);
        }
        Mul(k0, k0, e0, fpMask);
        Mul(k1, k1, e1, fpMask);
        Mul(k0, k0, betaFp, fpMask);
        Mul(k1, k1, betaFp, fpMask);
        FinalizeStoreLocalPair(bkPosNd + row * 8, k0, k1, fpMask, nzIndex);
    }
}

// Stage7 consumes the FP32 Cube result and the cached bandExpPos from Stage5,
// writes the final BF16 dq, and updates dg_base in FP32 for later K/gate stages.
template <bool HasQkL2Norm>
__simd_vf__ inline void FinalizeStage7VF(__ubuf__ bfloat16_t *dqOut, __ubuf__ float *dgBase, __ubuf__ float *dqLocalRaw,
                                         __ubuf__ float *dqBase, __ubuf__ float *bandExpPos, __ubuf__ bfloat16_t *q,
                                         __ubuf__ float *qRstd, uint16_t validRows, __ubuf__ float *diagonal,
                                         __ubuf__ bfloat16_t *k)
{
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    MaskReg fpMask = FinalizeMask<float, 64>();
    MaskReg bfMask = FinalizeMask<half, 128>();
    const uint16_t pairs = validRows / 2U;
    for (uint16_t pair = 0; pair < pairs; ++pair) {
        const uint16_t row = static_cast<uint16_t>(2U * pair);
        const uint32_t offA = static_cast<uint32_t>(row) * KDA_FINALIZE_DIM;
        const uint32_t offB = static_cast<uint32_t>(row + 1U) * KDA_FINALIZE_DIM;
        RegTensor<float> rawA0, rawA1, rawB0, rawB1, expA0, expA1, expB0, expB1;
        FinalizeLoadPair(rawA0, rawA1, dqLocalRaw + offA);
        FinalizeLoadPair(rawB0, rawB1, dqLocalRaw + offB);
        FinalizeLoadPair(expA0, expA1, bandExpPos + offA);
        FinalizeLoadPair(expB0, expB1, bandExpPos + offB);
        Mul(rawA0, rawA0, expA0, fpMask);
        Mul(rawA1, rawA1, expA1, fpMask);
        Mul(rawB0, rawB0, expB0, fpMask);
        Mul(rawB1, rawB1, expB1, fpMask);
        Muls(rawA0, rawA0, 1.0f / KDA_FINALIZE_LOCAL_SCALE, fpMask);
        Muls(rawA1, rawA1, 1.0f / KDA_FINALIZE_LOCAL_SCALE, fpMask);
        Muls(rawB0, rawB0, 1.0f / KDA_FINALIZE_LOCAL_SCALE, fpMask);
        Muls(rawB1, rawB1, 1.0f / KDA_FINALIZE_LOCAL_SCALE, fpMask);

        RegTensor<float> dqA0, dqA1, dqB0, dqB1;
        FinalizeLoadPair(dqA0, dqA1, dqBase + offA);
        FinalizeLoadPair(dqB0, dqB1, dqBase + offB);
        Add(dqA0, dqA0, rawA0, fpMask);
        Add(dqA1, dqA1, rawA1, fpMask);
        Add(dqB0, dqB0, rawB0, fpMask);
        Add(dqB1, dqB1, rawB1, fpMask);

        RegTensor<bfloat16_t> qBfA, qBfB;
        RegTensor<float> qA0, qA1, qB0, qB1;
        FinalizeLoadIn<bfloat16_t, false>(qBfA, q + offA);
        FinalizeLoadIn<bfloat16_t, false>(qBfB, q + offB);
        CastHalf2Float<bfloat16_t>(qA0, qA1, qBfA, bfMask);
        CastHalf2Float<bfloat16_t>(qB0, qB1, qBfB, bfMask);

        RegTensor<float> dgA0, dgA1, dgB0, dgB1, prodA0, prodA1, prodB0, prodB1;
        FinalizeLoadPair(dgA0, dgA1, dgBase + offA);
        FinalizeLoadPair(dgB0, dgB1, dgBase + offB);
        Mul(prodA0, qA0, rawA0, fpMask);
        Mul(prodA1, qA1, rawA1, fpMask);
        Mul(prodB0, qB0, rawB0, fpMask);
        Mul(prodB1, qB1, rawB1, fpMask);
        Add(dgA0, dgA0, prodA0, fpMask);
        Add(dgA1, dgA1, prodA1, fpMask);
        Add(dgB0, dgB0, prodB0, fpMask);
        Add(dgB1, dgB1, prodB1, fpMask);
        FinalizeStorePair(dgBase + offA, dgA0, dgA1, fpMask);
        FinalizeStorePair(dgBase + offB, dgB0, dgB1, fpMask);

        RegTensor<bfloat16_t> kbA, kbB;
        RegTensor<float> kA0, kA1, kB0, kB1, diagA, diagB;
        FinalizeLoadIn<bfloat16_t, false>(kbA, k + offA);
        FinalizeLoadIn<bfloat16_t, false>(kbB, k + offB);
        CastHalf2Float<bfloat16_t>(kA0, kA1, kbA, bfMask);
        CastHalf2Float<bfloat16_t>(kB0, kB1, kbB, bfMask);
        DataCopy<float, LoadDist::DIST_BRC_B32>(diagA, diagonal + row);
        DataCopy<float, LoadDist::DIST_BRC_B32>(diagB, diagonal + row + 1U);
        Mul(kA0, kA0, diagA, fpMask);
        Mul(kA1, kA1, diagA, fpMask);
        Mul(kB0, kB0, diagB, fpMask);
        Mul(kB1, kB1, diagB, fpMask);
        Add(dqA0, dqA0, kA0, fpMask);
        Add(dqA1, dqA1, kA1, fpMask);
        Add(dqB0, dqB0, kB0, fpMask);
        Add(dqB1, dqB1, kB1, fpMask);

        if constexpr (HasQkL2Norm) {
            RegTensor<float> dotA, dotB, rsA, rsB, dotBrcA, dotBrcB;
            Mul(prodA0, dqA0, qA0, fpMask);
            Mul(prodA1, dqA1, qA1, fpMask);
            Mul(prodB0, dqB0, qB0, fpMask);
            Mul(prodB1, dqB1, qB1, fpMask);
            Add(prodA0, prodA0, prodA1, fpMask);
            Add(prodB0, prodB0, prodB1, fpMask);
            ReduceSum(dotA, prodA0, fpMask);
            ReduceSum(dotB, prodB0, fpMask);
            DataCopy<float, LoadDist::DIST_BRC_B32>(rsA, qRstd + row);
            DataCopy<float, LoadDist::DIST_BRC_B32>(rsB, qRstd + row + 1U);
            Duplicate(dotBrcA, dotA, fpMask);
            Duplicate(dotBrcB, dotB, fpMask);
            Mul(prodA0, qA0, dotBrcA, fpMask);
            Mul(prodA1, qA1, dotBrcA, fpMask);
            Mul(prodB0, qB0, dotBrcB, fpMask);
            Mul(prodB1, qB1, dotBrcB, fpMask);
            Sub(dqA0, dqA0, prodA0, fpMask);
            Sub(dqA1, dqA1, prodA1, fpMask);
            Sub(dqB0, dqB0, prodB0, fpMask);
            Sub(dqB1, dqB1, prodB1, fpMask);
            Mul(dqA0, dqA0, rsA, fpMask);
            Mul(dqA1, dqA1, rsA, fpMask);
            Mul(dqB0, dqB0, rsB, fpMask);
            Mul(dqB1, dqB1, rsB, fpMask);
        }

        RegTensor<bfloat16_t> packedA, packedB;
        FinalizeCastBf16(packedA, dqA0, dqA1, fpMask);
        FinalizeCastBf16(packedB, dqB0, dqB1, fpMask);
        StoreAlign(dqOut + offA, packedA, bfMask);
        StoreAlign(dqOut + offB, packedB, bfMask);
    }
    const uint16_t tailRow = static_cast<uint16_t>(pairs * 2U);
    if (tailRow < validRows) {
        const uint32_t offset = static_cast<uint32_t>(tailRow) * KDA_FINALIZE_DIM;
        RegTensor<float> raw0, raw1, exp0, exp1, dq0, dq1;
        FinalizeLoadPair(raw0, raw1, dqLocalRaw + offset);
        FinalizeLoadPair(exp0, exp1, bandExpPos + offset);
        Mul(raw0, raw0, exp0, fpMask);
        Mul(raw1, raw1, exp1, fpMask);
        Muls(raw0, raw0, 1.0f / KDA_FINALIZE_LOCAL_SCALE, fpMask);
        Muls(raw1, raw1, 1.0f / KDA_FINALIZE_LOCAL_SCALE, fpMask);
        FinalizeLoadPair(dq0, dq1, dqBase + offset);
        Add(dq0, dq0, raw0, fpMask);
        Add(dq1, dq1, raw1, fpMask);

        RegTensor<bfloat16_t> qBf;
        RegTensor<float> q0, q1;
        FinalizeLoadIn<bfloat16_t, false>(qBf, q + offset);
        CastHalf2Float<bfloat16_t>(q0, q1, qBf, bfMask);

        RegTensor<float> dg0, dg1, product0, product1;
        FinalizeLoadPair(dg0, dg1, dgBase + offset);
        Mul(product0, q0, raw0, fpMask);
        Mul(product1, q1, raw1, fpMask);
        Add(dg0, dg0, product0, fpMask);
        Add(dg1, dg1, product1, fpMask);
        FinalizeStorePair(dgBase + offset, dg0, dg1, fpMask);

        RegTensor<bfloat16_t> kb;
        RegTensor<float> k0, k1, diag;
        FinalizeLoadIn<bfloat16_t, false>(kb, k + offset);
        CastHalf2Float<bfloat16_t>(k0, k1, kb, bfMask);
        DataCopy<float, LoadDist::DIST_BRC_B32>(diag, diagonal + tailRow);
        Mul(k0, k0, diag, fpMask);
        Mul(k1, k1, diag, fpMask);
        Add(dq0, dq0, k0, fpMask);
        Add(dq1, dq1, k1, fpMask);

        if constexpr (HasQkL2Norm) {
            RegTensor<float> dot, rstd, dotBrc;
            Mul(product0, dq0, q0, fpMask);
            Mul(product1, dq1, q1, fpMask);
            Add(product0, product0, product1, fpMask);
            ReduceSum(dot, product0, fpMask);
            DataCopy<float, LoadDist::DIST_BRC_B32>(rstd, qRstd + tailRow);
            Duplicate(dotBrc, dot, fpMask);
            Mul(product0, q0, dotBrc, fpMask);
            Mul(product1, q1, dotBrc, fpMask);
            Sub(dq0, dq0, product0, fpMask);
            Sub(dq1, dq1, product1, fpMask);
            Mul(dq0, dq0, rstd, fpMask);
            Mul(dq1, dq1, rstd, fpMask);
        }

        RegTensor<bfloat16_t> packed;
        FinalizeCastBf16(packed, dq0, dq1, fpMask);
        StoreAlign(dqOut + offset, packed, bfMask);
    }
}

// Fused Stage9 + Stage10: keeps dkDelta (left) and dbDelta in registers,
// replaces FP32 Div with Mul(bandExpNeg), reuses k for K L2Norm backward, and
// emits dkOut and strided dbOut directly in a single 2-row unrolled VF.
template <typename BetaT, bool HasNorm>
__simd_vf__ inline void FinalizeStage9And10VF(__ubuf__ bfloat16_t *dkOut, __ubuf__ BetaT *dbOut, __ubuf__ float *left,
                                              __ubuf__ float *right, __ubuf__ float *dkBase, __ubuf__ float *dbBase,
                                              __ubuf__ float *dg, __ubuf__ float *bandExpPos,
                                              __ubuf__ float *bandExpNeg, __ubuf__ bfloat16_t *k,
                                              __ubuf__ BetaT *beta, __ubuf__ float *kRstd, uint16_t rows,
                                              __ubuf__ float *diagonal, __ubuf__ bfloat16_t *q)
{
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    MaskReg mask = FinalizeMask<float, 64>();
    MaskReg bfMask = FinalizeMask<half, 128>();
    uint32_t count = 1;
    MaskReg scalarMask = UpdateMask<float>(count);
    const uint16_t pairs = rows / 2U;
    for (uint16_t pair = 0; pair < pairs; ++pair) {
        const uint16_t row = static_cast<uint16_t>(2U * pair);
        const uint32_t offA = static_cast<uint32_t>(row) * KDA_FINALIZE_DIM;
        const uint32_t offB = static_cast<uint32_t>(row + 1U) * KDA_FINALIZE_DIM;

        RegTensor<float> lA0, lA1, lB0, lB1, rA0, rA1, rB0, rB1;
        RegTensor<float> ePosA0, ePosA1, ePosB0, ePosB1, eNegA0, eNegA1, eNegB0, eNegB1;
        FinalizeLoadPair(lA0, lA1, left + offA);
        FinalizeLoadPair(lB0, lB1, left + offB);
        FinalizeLoadPair(rA0, rA1, right + offA);
        FinalizeLoadPair(rB0, rB1, right + offB);
        FinalizeLoadPair(ePosA0, ePosA1, bandExpPos + offA);
        FinalizeLoadPair(ePosB0, ePosB1, bandExpPos + offB);
        FinalizeLoadPair(eNegA0, eNegA1, bandExpNeg + offA);
        FinalizeLoadPair(eNegB0, eNegB1, bandExpNeg + offB);

        Mul(lA0, lA0, ePosA0, mask);
        Mul(lA1, lA1, ePosA1, mask);
        Mul(lB0, lB0, ePosB0, mask);
        Mul(lB1, lB1, ePosB1, mask);
        Muls(lA0, lA0, 1.0f / KDA_FINALIZE_LOCAL_SCALE, mask);
        Muls(lA1, lA1, 1.0f / KDA_FINALIZE_LOCAL_SCALE, mask);
        Muls(lB0, lB0, 1.0f / KDA_FINALIZE_LOCAL_SCALE, mask);
        Muls(lB1, lB1, 1.0f / KDA_FINALIZE_LOCAL_SCALE, mask);
        Mul(rA0, rA0, eNegA0, mask);
        Mul(rA1, rA1, eNegA1, mask);
        Mul(rB0, rB0, eNegB0, mask);
        Mul(rB1, rB1, eNegB1, mask);
        Muls(rA0, rA0, 1.0f / KDA_FINALIZE_LOCAL_SCALE, mask);
        Muls(rA1, rA1, 1.0f / KDA_FINALIZE_LOCAL_SCALE, mask);
        Muls(rB0, rB0, 1.0f / KDA_FINALIZE_LOCAL_SCALE, mask);
        Muls(rB1, rB1, 1.0f / KDA_FINALIZE_LOCAL_SCALE, mask);

        RegTensor<bfloat16_t> kbA, kbB, bbA, bbB;
        RegTensor<float> kA0, kA1, kB0, kB1, bA, bB;
        FinalizeLoadIn<bfloat16_t, false>(kbA, k + offA);
        FinalizeLoadIn<bfloat16_t, false>(kbB, k + offB);
        CastHalf2Float<bfloat16_t>(kA0, kA1, kbA, bfMask);
        CastHalf2Float<bfloat16_t>(kB0, kB1, kbB, bfMask);
        if constexpr (AscendC::IsSameType<BetaT, float>::value) {
            DataCopy<float, LoadDist::DIST_BRC_B32>(bA, beta + row);
            DataCopy<float, LoadDist::DIST_BRC_B32>(bB, beta + row + 1U);
        } else {
            DataCopy<bfloat16_t, LoadDist::DIST_BRC_B16>(bbA, beta + row);
            DataCopy<bfloat16_t, LoadDist::DIST_BRC_B16>(bbB, beta + row + 1U);
            Cast<float, bfloat16_t, ctHalf2Fp32Zero>(bA, bbA, mask);
            Cast<float, bfloat16_t, ctHalf2Fp32Zero>(bB, bbB, mask);
        }

        // db = dbBase + sum_d(left * k), stored directly to 32B-strided dbOut.
        RegTensor<float> pA0, pA1, pB0, pB1, sumA, sumB, dbA, dbB;
        Mul(pA0, lA0, kA0, mask);
        Mul(pA1, lA1, kA1, mask);
        Mul(pB0, lB0, kB0, mask);
        Mul(pB1, lB1, kB1, mask);
        Add(pA0, pA0, pA1, mask);
        Add(pB0, pB0, pB1, mask);
        ReduceSum(sumA, pA0, mask);
        ReduceSum(sumB, pB0, mask);
        DataCopy<float, LoadDist::DIST_BRC_B32>(dbA, dbBase + row);
        DataCopy<float, LoadDist::DIST_BRC_B32>(dbB, dbBase + row + 1U);
        Add(dbA, dbA, sumA, scalarMask);
        Add(dbB, dbB, sumB, scalarMask);
        if constexpr (AscendC::IsSameType<BetaT, float>::value) {
            StoreAlign(dbOut + row * 8U, dbA, scalarMask);
            StoreAlign(dbOut + (row + 1U) * 8U, dbB, scalarMask);
        } else {
            RegTensor<bfloat16_t> packedBA, packedBB;
            Cast<bfloat16_t, float, KDA_FINALIZE_FP32_TO_BF16_RNE>(packedBA, dbA, scalarMask);
            Cast<bfloat16_t, float, KDA_FINALIZE_FP32_TO_BF16_RNE>(packedBB, dbB, scalarMask);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dbOut + row * 16U, packedBA, scalarMask);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dbOut + (row + 1U) * 16U, packedBB, scalarMask);
        }

        Mul(lA0, lA0, bA, mask);
        Mul(lA1, lA1, bA, mask);
        Mul(lB0, lB0, bB, mask);
        Mul(lB1, lB1, bB, mask);
        Sub(pA0, lA0, rA0, mask);
        Sub(pA1, lA1, rA1, mask);
        Sub(pB0, lB0, rB0, mask);
        Sub(pB1, lB1, rB1, mask);
        Mul(pA0, pA0, kA0, mask);
        Mul(pA1, pA1, kA1, mask);
        Mul(pB0, pB0, kB0, mask);
        Mul(pB1, pB1, kB1, mask);
        RegTensor<float> gA0, gA1, gB0, gB1;
        FinalizeLoadPair(gA0, gA1, dg + offA);
        FinalizeLoadPair(gB0, gB1, dg + offB);
        Add(gA0, gA0, pA0, mask);
        Add(gA1, gA1, pA1, mask);
        Add(gB0, gB0, pB0, mask);
        Add(gB1, gB1, pB1, mask);
        FinalizeStorePair(dg + offA, gA0, gA1, mask);
        FinalizeStorePair(dg + offB, gB0, gB1, mask);

        Add(lA0, lA0, rA0, mask);
        Add(lA1, lA1, rA1, mask);
        Add(lB0, lB0, rB0, mask);
        Add(lB1, lB1, rB1, mask);
        RegTensor<bfloat16_t> qbA, qbB;
        RegTensor<float> qA0, qA1, qB0, qB1, diagA, diagB;
        FinalizeLoadIn<bfloat16_t, false>(qbA, q + offA);
        FinalizeLoadIn<bfloat16_t, false>(qbB, q + offB);
        CastHalf2Float<bfloat16_t>(qA0, qA1, qbA, bfMask);
        CastHalf2Float<bfloat16_t>(qB0, qB1, qbB, bfMask);
        DataCopy<float, LoadDist::DIST_BRC_B32>(diagA, diagonal + row);
        DataCopy<float, LoadDist::DIST_BRC_B32>(diagB, diagonal + row + 1U);
        Mul(qA0, qA0, diagA, mask);
        Mul(qA1, qA1, diagA, mask);
        Mul(qB0, qB0, diagB, mask);
        Mul(qB1, qB1, diagB, mask);
        Add(lA0, lA0, qA0, mask);
        Add(lA1, lA1, qA1, mask);
        Add(lB0, lB0, qB0, mask);
        Add(lB1, lB1, qB1, mask);

        RegTensor<float> baseA0, baseA1, baseB0, baseB1;
        FinalizeLoadPair(baseA0, baseA1, dkBase + offA);
        FinalizeLoadPair(baseB0, baseB1, dkBase + offB);
        Add(lA0, lA0, baseA0, mask);
        Add(lA1, lA1, baseA1, mask);
        Add(lB0, lB0, baseB0, mask);
        Add(lB1, lB1, baseB1, mask);

        if constexpr (HasNorm) {
            RegTensor<float> dotA, dotB, rsA, rsB, dotBrcA, dotBrcB;
            Mul(pA0, lA0, kA0, mask);
            Mul(pA1, lA1, kA1, mask);
            Mul(pB0, lB0, kB0, mask);
            Mul(pB1, lB1, kB1, mask);
            Add(pA0, pA0, pA1, mask);
            Add(pB0, pB0, pB1, mask);
            ReduceSum(dotA, pA0, mask);
            ReduceSum(dotB, pB0, mask);
            DataCopy<float, LoadDist::DIST_BRC_B32>(rsA, kRstd + row);
            DataCopy<float, LoadDist::DIST_BRC_B32>(rsB, kRstd + row + 1U);
            Duplicate(dotBrcA, dotA, mask);
            Duplicate(dotBrcB, dotB, mask);
            Mul(pA0, kA0, dotBrcA, mask);
            Mul(pA1, kA1, dotBrcA, mask);
            Mul(pB0, kB0, dotBrcB, mask);
            Mul(pB1, kB1, dotBrcB, mask);
            Sub(lA0, lA0, pA0, mask);
            Sub(lA1, lA1, pA1, mask);
            Sub(lB0, lB0, pB0, mask);
            Sub(lB1, lB1, pB1, mask);
            Mul(lA0, lA0, rsA, mask);
            Mul(lA1, lA1, rsA, mask);
            Mul(lB0, lB0, rsB, mask);
            Mul(lB1, lB1, rsB, mask);
        }

        RegTensor<bfloat16_t> packedA, packedB;
        FinalizeCastBf16(packedA, lA0, lA1, mask);
        FinalizeCastBf16(packedB, lB0, lB1, mask);
        StoreAlign(dkOut + offA, packedA, bfMask);
        StoreAlign(dkOut + offB, packedB, bfMask);
    }
    const uint16_t tailRow = static_cast<uint16_t>(pairs * 2U);
    if (tailRow < rows) {
        const uint32_t offset = static_cast<uint32_t>(tailRow) * KDA_FINALIZE_DIM;
        RegTensor<float> l0, l1, r0, r1, ePos0, ePos1, eNeg0, eNeg1, k0, k1, g0, g1, b;
        RegTensor<bfloat16_t> kb, bb;
        FinalizeLoadPair(l0, l1, left + offset);
        FinalizeLoadPair(r0, r1, right + offset);
        FinalizeLoadPair(ePos0, ePos1, bandExpPos + offset);
        FinalizeLoadPair(eNeg0, eNeg1, bandExpNeg + offset);
        Mul(l0, l0, ePos0, mask);
        Mul(l1, l1, ePos1, mask);
        Muls(l0, l0, 1.0f / KDA_FINALIZE_LOCAL_SCALE, mask);
        Muls(l1, l1, 1.0f / KDA_FINALIZE_LOCAL_SCALE, mask);
        Mul(r0, r0, eNeg0, mask);
        Mul(r1, r1, eNeg1, mask);
        Muls(r0, r0, 1.0f / KDA_FINALIZE_LOCAL_SCALE, mask);
        Muls(r1, r1, 1.0f / KDA_FINALIZE_LOCAL_SCALE, mask);
        FinalizeLoadIn<bfloat16_t, false>(kb, k + offset);
        CastHalf2Float<bfloat16_t>(k0, k1, kb, bfMask);
        if constexpr (AscendC::IsSameType<BetaT, float>::value) {
            DataCopy<float, LoadDist::DIST_BRC_B32>(b, beta + tailRow);
        } else {
            DataCopy<bfloat16_t, LoadDist::DIST_BRC_B16>(bb, beta + tailRow);
            Cast<float, bfloat16_t, ctHalf2Fp32Zero>(b, bb, mask);
        }
        RegTensor<float> p0, p1, sum, db;
        Mul(p0, l0, k0, mask);
        Mul(p1, l1, k1, mask);
        Add(p0, p0, p1, mask);
        ReduceSum(sum, p0, mask);
        DataCopy<float, LoadDist::DIST_BRC_B32>(db, dbBase + tailRow);
        Add(db, db, sum, scalarMask);
        if constexpr (AscendC::IsSameType<BetaT, float>::value) {
            StoreAlign(dbOut + tailRow * 8U, db, scalarMask);
        } else {
            RegTensor<bfloat16_t> packedB;
            Cast<bfloat16_t, float, KDA_FINALIZE_FP32_TO_BF16_RNE>(packedB, db, scalarMask);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dbOut + tailRow * 16U, packedB, scalarMask);
        }

        Mul(l0, l0, b, mask);
        Mul(l1, l1, b, mask);
        Sub(p0, l0, r0, mask);
        Sub(p1, l1, r1, mask);
        Mul(p0, p0, k0, mask);
        Mul(p1, p1, k1, mask);
        FinalizeLoadPair(g0, g1, dg + offset);
        Add(g0, g0, p0, mask);
        Add(g1, g1, p1, mask);
        FinalizeStorePair(dg + offset, g0, g1, mask);

        Add(l0, l0, r0, mask);
        Add(l1, l1, r1, mask);
        RegTensor<bfloat16_t> qb;
        RegTensor<float> q0, q1, diag, base0, base1;
        FinalizeLoadIn<bfloat16_t, false>(qb, q + offset);
        CastHalf2Float<bfloat16_t>(q0, q1, qb, bfMask);
        DataCopy<float, LoadDist::DIST_BRC_B32>(diag, diagonal + tailRow);
        Mul(q0, q0, diag, mask);
        Mul(q1, q1, diag, mask);
        Add(l0, l0, q0, mask);
        Add(l1, l1, q1, mask);
        FinalizeLoadPair(base0, base1, dkBase + offset);
        Add(l0, l0, base0, mask);
        Add(l1, l1, base1, mask);

        if constexpr (HasNorm) {
            RegTensor<float> dot, rs, dotBrc;
            Mul(p0, l0, k0, mask);
            Mul(p1, l1, k1, mask);
            Add(p0, p0, p1, mask);
            ReduceSum(dot, p0, mask);
            DataCopy<float, LoadDist::DIST_BRC_B32>(rs, kRstd + tailRow);
            Duplicate(dotBrc, dot, mask);
            Mul(p0, k0, dotBrc, mask);
            Mul(p1, k1, dotBrc, mask);
            Sub(l0, l0, p0, mask);
            Sub(l1, l1, p1, mask);
            Mul(l0, l0, rs, mask);
            Mul(l1, l1, rs, mask);
        }

        RegTensor<bfloat16_t> packed;
        FinalizeCastBf16(packed, l0, l1, mask);
        StoreAlign(dkOut + offset, packed, bfMask);
    }
}

// The dW residual has 128 columns. Produce two interleaved NZ rows per iteration.
__simd_vf__ inline void FinalizeDwResidualVF(__ubuf__ bfloat16_t *dst, __ubuf__ float *src)
{
    MaskReg fpMask = FinalizeMask<float, 64>();
    MaskReg bfMask = FinalizeMask<half, 128>();
    RegTensor<uint16_t> column, block, nzIndex;
    Arange(reinterpret_cast<RegTensor<int16_t> &>(column), int16_t(0));
    ShiftRights(block, column, int16_t(4), bfMask);
    Muls(block, block, uint16_t(1008), bfMask);
    Add(nzIndex, column, block, bfMask);
    static_assert(KDA_FINALIZE_CHUNK % 2U == 0U, "unrolled pairs need an even trip");
    constexpr uint16_t pairs = KDA_FINALIZE_CHUNK / 2U;
    for (uint16_t pair = 0; pair < pairs; ++pair) {
        const uint16_t row = static_cast<uint16_t>(2U * pair);
        RegTensor<float> valueA0, valueA1, highA0, highA1;
        RegTensor<float> valueB0, valueB1, highB0, highB1;
        RegTensor<bfloat16_t> packedA, packedB;
        FinalizeLoadPair(valueA0, valueA1, src + row * 128);
        FinalizeLoadPair(valueB0, valueB1, src + (row + 1U) * 128);
        Cast<bfloat16_t, float, KDA_FINALIZE_FP32_TO_BF16_RNE_ONE>(packedA, valueA1, fpMask);
        Cast<bfloat16_t, float, KDA_FINALIZE_FP32_TO_BF16_RNE_ONE>(packedB, valueB1, fpMask);
        Cast<bfloat16_t, float, KDA_FINALIZE_FP32_TO_BF16_RNE>(packedA, valueA0, fpMask);
        Cast<bfloat16_t, float, KDA_FINALIZE_FP32_TO_BF16_RNE>(packedB, valueB0, fpMask);
        CastHalf2Float<bfloat16_t>(highA0, highA1, packedA, bfMask);
        CastHalf2Float<bfloat16_t>(highB0, highB1, packedB, bfMask);
        Sub(valueA0, valueA0, highA0, fpMask);
        Sub(valueB0, valueB0, highB0, fpMask);
        Sub(valueA1, valueA1, highA1, fpMask);
        Sub(valueB1, valueB1, highB1, fpMask);
        Cast<bfloat16_t, float, KDA_FINALIZE_FP32_TO_BF16_RNE_ONE>(packedA, valueA1, fpMask);
        Cast<bfloat16_t, float, KDA_FINALIZE_FP32_TO_BF16_RNE_ONE>(packedB, valueB1, fpMask);
        Cast<bfloat16_t, float, KDA_FINALIZE_FP32_TO_BF16_RNE>(packedA, valueA0, fpMask);
        Cast<bfloat16_t, float, KDA_FINALIZE_FP32_TO_BF16_RNE>(packedB, valueB0, fpMask);
        Scatter(dst + row * 16, packedA, nzIndex, bfMask);
        Scatter(dst + (row + 1U) * 16, packedB, nzIndex, bfMask);
    }
}

__simd_vf__ inline void FinalizeResidualVF(__ubuf__ bfloat16_t *dst, __ubuf__ float *src, uint16_t blocks)
{
    MaskReg mask = FinalizeMask<float, 64>();
    RegTensor<uint16_t> column, block, nzIndex;
    MaskReg indexMask = FinalizeMask<half, 128>();
    Arange(reinterpret_cast<RegTensor<int16_t> &>(column), int16_t(0));
    ShiftRights(block, column, int16_t(4), indexMask);
    Muls(block, block, uint16_t(1008), indexMask);
    Add(nzIndex, column, block, indexMask);
    // Interleave independent operations from two blocks; handle an odd tail separately.
    const uint16_t pairs = blocks / 2U;
    for (uint16_t pair = 0; pair < pairs; ++pair) {
        const uint16_t blk = static_cast<uint16_t>(2U * pair);
        RegTensor<float> valueA, highA;
        RegTensor<float> valueB, highB;
        RegTensor<bfloat16_t> packedA, packedB;
        FinalizeLoad64(valueA, src + blk * 64U);
        FinalizeLoad64(valueB, src + (blk + 1U) * 64U);
        Cast<bfloat16_t, float, KDA_FINALIZE_FP32_TO_BF16_RNE>(packedA, valueA, mask);
        Cast<bfloat16_t, float, KDA_FINALIZE_FP32_TO_BF16_RNE>(packedB, valueB, mask);
        Cast<float, bfloat16_t, ctHalf2Fp32Zero>(highA, packedA, mask);
        Cast<float, bfloat16_t, ctHalf2Fp32Zero>(highB, packedB, mask);
        Sub(valueA, valueA, highA, mask);
        Sub(valueB, valueB, highB, mask);
        Cast<bfloat16_t, float, KDA_FINALIZE_FP32_TO_BF16_RNE>(packedA, valueA, mask);
        Cast<bfloat16_t, float, KDA_FINALIZE_FP32_TO_BF16_RNE>(packedB, valueB, mask);
        FinalizeStoreNz64(dst + blk * 16U, packedA, nzIndex);
        FinalizeStoreNz64(dst + (blk + 1U) * 16U, packedB, nzIndex);
    }
    const uint16_t tailBlk = static_cast<uint16_t>(pairs * 2U);
    if (tailBlk < blocks) {
        RegTensor<float> value, high;
        RegTensor<bfloat16_t> packed;
        FinalizeLoad64(value, src + tailBlk * 64U);
        Cast<bfloat16_t, float, KDA_FINALIZE_FP32_TO_BF16_RNE>(packed, value, mask);
        Cast<float, bfloat16_t, ctHalf2Fp32Zero>(high, packed, mask);
        Sub(value, value, high, mask);
        Cast<bfloat16_t, float, KDA_FINALIZE_FP32_TO_BF16_RNE>(packed, value, mask);
        FinalizeStoreNz64(dst + tailBlk * 16U, packed, nzIndex);
    }
}


#endif
