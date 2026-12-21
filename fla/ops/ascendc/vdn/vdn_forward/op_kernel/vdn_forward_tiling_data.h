// SPDX-License-Identifier: BSD-3-Clause
#ifndef FLA_NPU_VDN_FORWARD_TILING_DATA_H
#define FLA_NPU_VDN_FORWARD_TILING_DATA_H

#include <cstdint>

namespace VdnBuffer {
enum Buffer {
    Q,
    K,
    V,
    Beta,
    Bounds,
    Ksp,
    Ktm,
    Vsp,
    Vtm,
    Y,
    Alpha,
    Seed,
    ConvOffsets,
    Packed,
    Filter,
    ConvOut,
    Panel,
    KTime,
    VTime,
    Key,
    Value,
    Query,
    K32,
    WK32,
    GramA,
    B16,
    B32,
    SystemMatrix,
    First,
    Inv,
    Eye,
    TwoEye,
    Work,
    Trans,
    Prefix,
    Suffix,
    LogsTmp,
    Logs,
    State,
    BufferCount
};
constexpr uint32_t GATHER_COUNT = 6480 + 8192;
} // namespace VdnBuffer

struct VdnForwardTilingData {
    uint64_t offsets[VdnBuffer::BufferCount - VdnBuffer::Alpha];
    int32_t frames;
    int32_t heads;
    int32_t gridH;
    int32_t gridW;
    int32_t tile;
    int32_t bridgePanel;
    int32_t steps;
    int32_t conv;
    int32_t cubeConv;
    int32_t width;
    int32_t length;
    int32_t textSteps;
    int32_t alphaBf16;
    int32_t textStride[6];
    float twiceScale;
    float negativeScaleSquared;
    float textScale;
};
#endif // FLA_NPU_VDN_FORWARD_TILING_DATA_H
