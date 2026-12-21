// SPDX-License-Identifier: BSD-3-Clause
#ifndef FLA_NPU_VDN_FORWARD_BUFFERS_H
#define FLA_NPU_VDN_FORWARD_BUFFERS_H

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
#endif // FLA_NPU_VDN_FORWARD_BUFFERS_H
