// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "kernel_operator.h"
#include "../gdn_tile.h"

namespace GdnCommit {
using namespace AscendC;

// The A2 multiply-add rounds the product before addition. Split each FP32
// correction into an 8-bit significand and its residual. Both partial products
// with a BF16 key fit in FP32. Recover the lost product bits, then use TwoSum
// to retain the rounding error of the state addition before the final round.
__aicore__ inline void ReplayStep(LocalTensor<float> h, LocalTensor<float> c,
                                  LocalTensor<float> k, LocalTensor<float> scratch)
{
    constexpr int halfRows = ROWS / 2;
    constexpr int elements = halfRows * DIM;
    auto hi = scratch[512];
    auto lo = scratch[576];
    auto rounded = scratch[640].ReinterpretCast<bfloat16_t>();
    Cast(rounded, c, RoundMode::CAST_RINT, ROWS);
    PipeBarrier<PIPE_V>();
    Cast(hi, rounded, RoundMode::CAST_NONE, ROWS);
    PipeBarrier<PIPE_V>();
    Sub(lo, c, hi, ROWS);
    PipeBarrier<PIPE_V>();
    auto bcHigh = scratch[704];
    auto bcLow = scratch[1216];
    Brcb(scratch, c, ROWS / 8, {1, 8});
    Brcb(bcHigh, hi, ROWS / 8, {1, 8});
    Brcb(bcLow, lo, ROWS / 8, {1, 8});
    PipeBarrier<PIPE_V>();
    auto product = scratch[2048];
    auto residue = product[elements];
    auto sum = residue[elements];
    auto delta = sum[elements];
    auto rest = delta[elements];
    BinaryRepeatParams outer{1, 0, 1, 16, 1, 0};
    for (int row = 0; row < ROWS; row += halfRows) {
        auto x = h[row * DIM];
        for (int col = 0; col < DIM; col += 64) {
            Mul(product[col], scratch[row * 8], k[col], 64, halfRows, outer);
            Mul(residue[col], bcHigh[row * 8], k[col], 64, halfRows, outer);
        }
        PipeBarrier<PIPE_V>();
        Sub(residue, residue, product, elements);
        Add(sum, x, product, elements);
        PipeBarrier<PIPE_V>();
        for (int col = 0; col < DIM; col += 64)
            MulAddDst<float, float>(residue[col], bcLow[row * 8], k[col], 64, halfRows, outer);
        Sub(delta, sum, x, elements);
        PipeBarrier<PIPE_V>();
        Sub(rest, sum, delta, elements);
        Sub(product, product, delta, elements);
        PipeBarrier<PIPE_V>();
        Sub(rest, x, rest, elements);
        PipeBarrier<PIPE_V>();
        Add(rest, rest, product, elements);
        PipeBarrier<PIPE_V>();
        Add(rest, rest, residue, elements);
        PipeBarrier<PIPE_V>();
        // TwoSum and the split product can form Inf - Inf even when the
        // uncorrected sum is valid. Finite residuals subtract to zero;
        // NaN and either infinity subtract to NaN. Reuse dead scratch.
        auto finite = product.ReinterpretCast<uint8_t>();
        Sub(delta, rest, rest, elements);
        Add(residue, sum, rest, elements);
        PipeBarrier<PIPE_V>();
        Compare(finite, delta, delta, CMPMODE::EQ, elements);
        PipeBarrier<PIPE_V>();
        Select(x, finite, residue, sum, SELMODE::VSEL_TENSOR_TENSOR_MODE, elements);
        PipeBarrier<PIPE_V>();
    }
}
__aicore__ inline void Replay(LocalTensor<float> h, LocalTensor<float> c,
                              LocalTensor<float> k, LocalTensor<float> decay,
                              LocalTensor<float> scratch, uint16_t steps)
{
    for (uint16_t t = 0; t < steps; ++t) {
        Muls(h, h, decay.GetValue(t), ROWS * DIM);
        PipeBarrier<PIPE_V>();
        ReplayStep(h, c[t * DIM], k[t * DIM], scratch);
    }
}
} // namespace GdnCommit
