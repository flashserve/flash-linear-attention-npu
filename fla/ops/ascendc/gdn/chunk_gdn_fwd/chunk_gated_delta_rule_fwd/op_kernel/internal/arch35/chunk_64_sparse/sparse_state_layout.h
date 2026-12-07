/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#ifndef GDN_CHUNK64_SPARSE_STATE_LAYOUT_H
#define GDN_CHUNK64_SPARSE_STATE_LAYOUT_H

#include <cstdint>

namespace GdnChunk64Sparse {

// Host-testable parameter contract for reading one 64-row V band from a full
// [V,K] NZ state. With the source interpreted as [V,K], the non-transpose
// L1->L0B move supplies the corresponding [K,V] right operand to Mmad.
struct StateVFirstLoadParams {
    uint16_t mStartPosition;
    uint16_t kStartPosition;
    uint16_t mStep;
    uint16_t kStep;
    uint16_t srcStride;
    uint16_t dstStride;
    bool ifTranspose;
};

__aicore__ inline constexpr StateVFirstLoadParams MakeStateVFirstLoadParams(
    uint32_t rowOffset, uint32_t totalRows, uint32_t validRows, uint32_t totalCols)
{
    return {
        static_cast<uint16_t>(rowOffset / 16),
        0,
        static_cast<uint16_t>(validRows / 16),
        static_cast<uint16_t>(totalCols / 16),
        static_cast<uint16_t>(totalRows / 16),
        static_cast<uint16_t>(validRows / 16),
        false,
    };
}

} // namespace GdnChunk64Sparse

#endif // GDN_CHUNK64_SPARSE_STATE_LAYOUT_H
