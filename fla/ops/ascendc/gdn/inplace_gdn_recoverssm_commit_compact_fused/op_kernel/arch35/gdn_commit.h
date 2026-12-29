// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "kernel_operator.h"
#include "../gdn_tile.h"

namespace GdnCommit {
using namespace AscendC;

// Each FP32 row occupies two 256-byte registers. Keep the row in registers
// until the next snapshot or final commit. MulAddDst rounds only once.
__simd_vf__ inline void ReplayVf(__ubuf__ float *state, __ubuf__ float *corr, __ubuf__ float *key,
                                    __ubuf__ float *decay, uint16_t steps)
{
    using namespace AscendC::MicroAPI;
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    for (uint16_t row = 0; row < ROWS; ++row) {
        RegTensor<float> lo, hi;
        LoadAlign(lo, state + row * DIM);
        LoadAlign(hi, state + row * DIM + DIM / 2);
        for (uint16_t t = 0; t < steps; ++t) {
            RegTensor<float> x, gate, k0, k1;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(gate, decay + t);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(x, corr + t * DIM + row);
            LoadAlign(k0, key + t * DIM);
            LoadAlign(k1, key + t * DIM + DIM / 2);
            Mul(lo, lo, gate, mask);
            Mul(hi, hi, gate, mask);
            MulAddDst(lo, x, k0, mask);
            MulAddDst(hi, x, k1, mask);
        }
        StoreAlign(state + row * DIM, lo, mask);
        StoreAlign(state + row * DIM + DIM / 2, hi, mask);
    }
}

__aicore__ inline void Replay(LocalTensor<float> h, LocalTensor<float> c,
                              LocalTensor<float> k, LocalTensor<float> decay,
                              LocalTensor<float>, uint16_t steps)
{
    ReplayVf(reinterpret_cast<__ubuf__ float *>(h.GetPhyAddr()),
             reinterpret_cast<__ubuf__ float *>(c.GetPhyAddr()),
             reinterpret_cast<__ubuf__ float *>(k.GetPhyAddr()),
             reinterpret_cast<__ubuf__ float *>(decay.GetPhyAddr()), steps);
}
} // namespace GdnCommit
