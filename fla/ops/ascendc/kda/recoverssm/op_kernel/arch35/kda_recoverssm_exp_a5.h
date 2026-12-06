#pragma once

#include "kernel_operator.h"

namespace KdaRecoverssm {
namespace A5Decay {
using namespace AscendC::MicroAPI;

// FP32 EX2 segment coefficients and truncated partial-product approximation adapted from
// envytools, nvhw/sfu_tab.c and nvhw/sfu.c. Each row below is one coefficient over 64 segments.
// Copyright (C) 2015 Marcelina Kościelnicka <mwk@0x04.net>
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software
// and associated documentation files (the "Software"), to deal in the Software without
// restriction, including without limitation the rights to use, copy, modify, merge, publish,
// distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all copies or
// substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
// BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
// NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
// DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
constexpr int Segments = 64;
constexpr int32_t Coeff[3][Segments] = {
    {
        0x2000000, 0x2059347, 0x20b361b, 0x210e8a2, 0x216ab0f, 0x21c7d86, 0x2226039, 0x2285356,
        0x22e5709, 0x2346b7e, 0x23a90e5, 0x240c772, 0x2470f4e, 0x24d68ad, 0x253d3c0, 0x25a50b6,
        0x260dfc2, 0x2678117, 0x26e34e6, 0x274fb67, 0x27bd4c9, 0x282c145, 0x289c10b, 0x290d456,
        0x297fb5a, 0x29f364e, 0x2a6856a, 0x2ade8e7, 0x2b560fb, 0x2bcede2, 0x2c48fd7, 0x2cc4710,
        0x2d413cc, 0x2dbf648, 0x2e3eebe, 0x2ebfd6a, 0x2f4228e, 0x2fc5e67, 0x304b134, 0x30d1b33,
        0x3159ca8, 0x31e35d3, 0x326e6f7, 0x32fb054, 0x3389230, 0x3418ccf, 0x34aa076, 0x353cd6a,
        0x35d13f4, 0x3667457, 0x36feede, 0x37983d3, 0x383337d, 0x38cfe27, 0x396e41c, 0x3a0e5aa,
        0x3ab031d, 0x3b53cc1, 0x3bf92e7, 0x3ca05dd, 0x3d495f5, 0x3df437f, 0x3ea0ecc, 0x3f4f831,
    },
    {
        0x58b9, 0x59b0, 0x5aaa, 0x5ba7, 0x5ca6, 0x5da9, 0x5eae, 0x5fb6,
        0x60c0, 0x61ce, 0x62df, 0x63f2, 0x6509, 0x6623, 0x673f, 0x685f,
        0x6982, 0x6aa8, 0x6bd2, 0x6cfe, 0x6e2e, 0x6f61, 0x7098, 0x71d2,
        0x730f, 0x7450, 0x7594, 0x76dc, 0x7827, 0x7976, 0x7ac8, 0x7c1f,
        0x7d79, 0x7ed7, 0x8038, 0x819e, 0x8307, 0x8474, 0x85e5, 0x875b,
        0x88d4, 0x8a51, 0x8bd3, 0x8d59, 0x8ee3, 0x9071, 0x9204, 0x939b,
        0x9536, 0x96d6, 0x987b, 0x9a24, 0x9bd1, 0x9d84, 0x9f3b, 0xa0f7,
        0xa2b7, 0xa47d, 0xa648, 0xa817, 0xa9ec, 0xabc5, 0xada4, 0xaf88,
    },
    {
        0x1ee, 0x1f5, 0x1fa, 0x1ff, 0x206, 0x209, 0x20f, 0x214,
        0x21d, 0x222, 0x227, 0x22f, 0x234, 0x238, 0x241, 0x247,
        0x24d, 0x254, 0x258, 0x261, 0x267, 0x26e, 0x273, 0x279,
        0x281, 0x287, 0x28f, 0x295, 0x29e, 0x2a5, 0x2ae, 0x2b3,
        0x2bb, 0x2c1, 0x2cb, 0x2d1, 0x2da, 0x2e3, 0x2ec, 0x2f1,
        0x2fb, 0x305, 0x30b, 0x313, 0x31c, 0x326, 0x32d, 0x336,
        0x341, 0x34a, 0x351, 0x35a, 0x366, 0x36d, 0x377, 0x380,
        0x38d, 0x395, 0x39d, 0x3aa, 0x3b2, 0x3bf, 0x3c9, 0x3d4,
    }
};

// Upper half of the existing 4 KiB scratch. BF16 input expansion uses at most 64 BF16s here.
constexpr int TableOffset = 2048 / sizeof(int32_t);
__aicore__ inline void InitTable(AscendC::LocalTensor<int32_t> table)
{
    #pragma unroll
    for (int i = 0; i < Segments; ++i) {
        table.SetValue(i, Coeff[0][i]);
        table.SetValue(Segments + i, Coeff[1][i]);
        table.SetValue(2 * Segments + i, Coeff[2][i]);
    }
}

using IntReg = RegTensor<int32_t>;

__simd_callee__ inline void LowBits(IntReg &out, IntReg &x, int32_t bits, MaskReg &mask)
{
    IntReg bitMask;
    Duplicate(bitMask, bits);
    And(out, x, bitMask, mask);
}

// The SFU truncates each partial product before accumulating the square of the 17-bit residual.
__simd_callee__ inline void Square17(IntReg &square, IntReg &x, MaskReg &mask)
{
    IntReg sum, digit, part;
    Duplicate(sum, int32_t(0));
    #pragma unroll
    for (int i = 1; i < 17; ++i) {
        LowBits(digit, x, 1 << i, mask);
        MaskReg set;
        Compares<int32_t, AscendC::CMPMODE::NE>(set, digit, 0, mask);
        ShiftRights(part, x, static_cast<int16_t>(18 - i), set);
        Add(sum, sum, part, mask);
    }
    ShiftRights(square, sum, static_cast<int16_t>(1), mask);
}

constexpr CastTrait TruncateFixed = {RegLayout::UNKNOWN, SatMode::SAT, MaskMergeMode::ZEROING,
                                 AscendC::RoundMode::CAST_TRUNC};

__simd_callee__ inline void ExpFp32(RegTensor<float> &out, RegTensor<float> &gate,
    __ubuf__ int32_t *table, MaskReg &mask)
{
    RegTensor<float> log2Value, scaled;
    Muls(log2Value, gate, 0x1.715476p+0f, mask);  // FP32 log2(e).
    Muls(scaled, log2Value, 0x1p23f, mask);
    IntReg fixed, exponent, fraction, sign, index, x;
    Cast<int32_t, float, TruncateFixed>(fixed, scaled, mask);
    ShiftRights(exponent, fixed, static_cast<int16_t>(23), mask);
    ShiftRights(sign, fixed, static_cast<int16_t>(31), mask);
    LowBits(fraction, fixed, 0x7fffff, mask);
    Add(fraction, fraction, sign, mask);  // Negative non-integral arguments use one's complement.
    Maxs(fraction, fraction, 0, mask);
    ShiftRights(index, fraction, static_cast<int16_t>(17), mask);
    LowBits(x, fraction, 0x1ffff, mask);

    IntReg a, b, c, lookup, square, high, low, term;
    LoadAlign(lookup, table);
    auto &indices = reinterpret_cast<RegTensor<uint32_t> &>(index);
    Gather(a, lookup, indices);
    LoadAlign(lookup, table + Segments);
    Gather(b, lookup, indices);
    LoadAlign(lookup, table + 2 * Segments);
    Gather(c, lookup, indices);
    Square17(square, x, mask);

    // ((a << 13) + b*x + c*square + bias) >> 15, split to keep all intermediates in int32.
    ShiftRights(high, a, static_cast<int16_t>(2), mask);
    ShiftRights(term, x, static_cast<int16_t>(15), mask);
    Mul(term, term, b, mask);
    Add(high, high, term, mask);
    LowBits(low, a, 3, mask);
    ShiftLefts(low, low, static_cast<int16_t>(13), mask);
    LowBits(term, x, 0x7fff, mask);
    Mul(term, term, b, mask);
    Add(low, low, term, mask);
    Mul(term, c, square, mask);
    Add(low, low, term, mask);
    Adds(low, low, 0x77e2, mask);
    ShiftRights(low, low, static_cast<int16_t>(15), mask);
    Add(high, high, low, mask);
    Adds(exponent, exponent, 126, mask);
    ShiftLefts(exponent, exponent, static_cast<int16_t>(23), mask);
    Add(high, high, exponent, mask);

    // Use the platform's Exp for exceptional inputs and the subnormal/overflow tails.
    MaskReg normal, upper;
    Compares<float, AscendC::CMPMODE::GE>(normal, log2Value, -126.0f, mask);
    Compares<float, AscendC::CMPMODE::LT>(upper, log2Value, 128.0f, mask);
    And(normal, normal, upper, mask);
    RegTensor<float> tail;
    Exp(tail, gate, mask);
    Select(out, reinterpret_cast<RegTensor<float> &>(high), tail, normal);
}
} // namespace A5Decay
} // namespace KdaRecoverssm
