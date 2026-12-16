// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "ascendc/host_api/tiling/template_argument.h"

namespace KdaGatePost {
ASCENDC_TPL_ARGS_DECL(KdaGateBwdPost,
    ASCENDC_TPL_UINT_DECL(GATE_MODE, 3, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3, 4));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_UINT_SEL(GATE_MODE, ASCENDC_TPL_UI_LIST, 1, 3)),
// Both registrations use the same safe/unsafe modes for dense and packed on Arch22.
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 2201
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_UINT_SEL(GATE_MODE, ASCENDC_TPL_UI_LIST, 2, 4)),
#endif
);

#if !defined(ASCENDC_TPL_KERNEL) && !defined(ASCENDC_TPL_PRE)
inline uint64_t Encode(bool safeGate)
{
    return GET_TPL_TILING_KEY(safeGate ? 1U : 3U);
}
#endif
} // namespace KdaGatePost
