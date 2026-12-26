// SPDX-License-Identifier: BSD-3-Clause
#ifndef VDN_FORWARD_STRUCT_H
#define VDN_FORWARD_STRUCT_H

#include <cstdint>
#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(VdnForward, ASCENDC_TPL_UINT_DECL(HEAD_DIM, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST, 128));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(HEAD_DIM, ASCENDC_TPL_UI_LIST, 128)));

// Buffer IDs are shared with host tiling. Only entries from Alpha onwards
// have workspace offsets, in the order used by SaveToBuffer.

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

#endif // VDN_FORWARD_STRUCT_H
