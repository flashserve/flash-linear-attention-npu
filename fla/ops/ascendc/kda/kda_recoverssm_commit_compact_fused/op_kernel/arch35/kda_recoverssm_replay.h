#pragma once

#include "kernel_operator.h"
#include "kda_recoverssm_exp_a5.h"
#include "../kda_recoverssm_commit_compact_fused_tiling.h"

namespace KdaRecoverssm
{
template <bool Fp32State>
__simd_vf__ inline void ReplayTokenA5(__ubuf__ float *state, __ubuf__ float *key, __ubuf__ float *gate,
                                      __ubuf__ float *correction, __ubuf__ int32_t *expTable)
{
    using namespace AscendC::MicroAPI;
    constexpr uint16_t lanes = 64;
    static_assert(KeyDim == 2 * lanes);
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> k0, k1, decay0, decay1;
    LoadAlign(k0, key);
    LoadAlign(k1, key + lanes);
    LoadAlign(decay0, gate);
    LoadAlign(decay1, gate + lanes);
    if constexpr (Fp32State) {
        A5Decay::ExpFp32(decay0, decay0, expTable, mask);
        A5Decay::ExpFp32(decay1, decay1, expTable, mask);
    } else {
        Exp(decay0, decay0, mask);
        Exp(decay1, decay1, mask);
    }

#pragma unroll 1
    for (uint16_t row = 0; row < A5Rows; ++row) {
        auto rowPtr = state + row * KeyDim;
        RegTensor<float> value0, value1, factor, update0, update1;
        LoadAlign(value0, rowPtr);
        LoadAlign(value1, rowPtr + lanes);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(factor, correction + row);
        Mul(value0, value0, decay0, mask);
        Mul(value1, value1, decay1, mask);
        if constexpr (Fp32State) {
            MulAddDst(value0, factor, k0, mask);
            MulAddDst(value1, factor, k1, mask);
        } else {
            Mul(update0, factor, k0, mask);
            Mul(update1, factor, k1, mask);
            Add(value0, value0, update0, mask);
            Add(value1, value1, update1, mask);
        }
        StoreAlign(rowPtr, value0, mask);
        StoreAlign(rowPtr + lanes, value1, mask);
    }
}
} // namespace KdaRecoverssm
