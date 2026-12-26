// SPDX-License-Identifier: BSD-3-Clause
#ifndef VDN_FORWARD_TILING_H
#define VDN_FORWARD_TILING_H

#include <cstdint>
#include "register/tilingdata_base.h"
#include "../../op_kernel/vdn_forward_struct.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(VdnForwardTilingData)
TILING_DATA_FIELD_DEF_ARR(uint64_t, 29, offsets);
TILING_DATA_FIELD_DEF(int32_t, frames);
TILING_DATA_FIELD_DEF(int32_t, heads);
TILING_DATA_FIELD_DEF(int32_t, gridH);
TILING_DATA_FIELD_DEF(int32_t, gridW);
TILING_DATA_FIELD_DEF(int32_t, tile);
TILING_DATA_FIELD_DEF(int32_t, bridgePanel);
TILING_DATA_FIELD_DEF(int32_t, steps);
TILING_DATA_FIELD_DEF(int32_t, conv);
TILING_DATA_FIELD_DEF(int32_t, cubeConv);
TILING_DATA_FIELD_DEF(int32_t, width);
TILING_DATA_FIELD_DEF(int32_t, length);
TILING_DATA_FIELD_DEF(int32_t, textSteps);
TILING_DATA_FIELD_DEF(int32_t, alphaBf16);
TILING_DATA_FIELD_DEF_ARR(int32_t, 6, textStride);
TILING_DATA_FIELD_DEF(float, twiceScale);
TILING_DATA_FIELD_DEF(float, negativeScaleSquared);
TILING_DATA_FIELD_DEF(float, textScale);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(VdnForward, VdnForwardTilingData)

} // namespace optiling

#endif // VDN_FORWARD_TILING_H
