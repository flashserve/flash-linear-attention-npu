// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "kernel_utils/vector/regbase.hpp"

namespace KcpShmem::Arch35 {

// Transpose a contiguous [32 tokens, 64 keys] tile without changing BF16 bits.
__simd_vf__ inline void TransposeKeyRows(__ubuf__ uint16_t* output, __ubuf__ uint16_t* input)
{
    using namespace AscendC::MicroAPI;
    constexpr uint16_t keys = 64;
    constexpr uint16_t tokens = 32;
    // One 256-byte register contains two complete source rows.
    uint32_t valid = 2 * keys;
    MaskReg mask = UpdateMask<uint16_t>(valid);
    RegTensor<uint16_t> lane, half, base;
    Arange(reinterpret_cast<RegTensor<int16_t>&>(lane), int16_t{0});
    ShiftRights(half, lane, int16_t{6}, mask);
    Muls(base, lane, tokens, mask);
    Muls(half, half, uint16_t{keys * tokens - 1}, mask);
    Sub(base, base, half, mask);
    for (uint16_t row = 0; row < tokens; row += 2) {
        RegTensor<uint16_t> values, indices;
        LoadAlign(values, input + row * keys);
        Adds(indices, base, row, mask);
        Scatter(output, values, indices, mask);
    }
}

} // namespace KcpShmem::Arch35
