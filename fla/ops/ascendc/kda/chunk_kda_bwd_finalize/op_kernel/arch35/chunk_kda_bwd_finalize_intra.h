/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef CHUNK_KDA_BWD_FINALIZE_INTRA_H
#define CHUNK_KDA_BWD_FINALIZE_INTRA_H

// Included inside namespace KDA after the register load/store helpers.
// A feature-wise power-of-two shift cancels between the two GEMM operands.

constexpr CastTrait FINALIZE_SHIFT_CAST = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

__simd_callee__ inline void FinalizeShiftGate(RegTensor<float> &a, RegTensor<float> &b,
                                              uint16_t row, MaskReg &mask)
{
    RegTensor<int32_t> h;
    RegTensor<float> shift;
    Duplicate(h, int32_t(20 * (row / 8) - 52 * (row / 32)), mask);
    Cast<float, int32_t, FINALIZE_SHIFT_CAST>(shift, h, mask);
    Add(a, a, shift, mask);
    Add(b, b, shift, mask);
}

// The original cumulative gate is nonincreasing. Center on the shifted
// endpoints; the 32-row band base is added separately by Stage5.
__simd_vf__ inline void FinalizeIntraCenterVF(
    __ubuf__ float *g, __ubuf__ float *center, uint16_t rows)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    for (uint16_t half = 0; half < 2; ++half) {
        RegTensor<float> first, last, value;
        LoadAlign(first, g + half * 64);
        LoadAlign(last, g + (rows - 1U) * 128 + half * 64);
        Add(value, first, last, mask);
        Muls(value, value, 0.5f, mask);
        // Half of the last row's band-local shift, with h(0) = 0.
        if (((rows - 1U) & 8U) != 0) {
            Adds(value, value, 10.0f, mask);
        }
        if (rows > 16) {
            Adds(value, value, 20.0f, mask);
        }
        StoreAlign(center + half * 64, value, mask);
    }
}

#endif
