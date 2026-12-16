// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "ascendc/host_api/tiling/template_argument.h"

// UINT encodes the declaration index. Start at zero to preserve the existing launch IDs.
ASCENDC_TPL_ARGS_DECL(ChunkKdaBwd,
    ASCENDC_TPL_UINT_DECL(BWD_MODE, 4, ASCENDC_TPL_UI_RANGE, 1, 0, 8));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
        ASCENDC_TPL_UINT_SEL(BWD_MODE, ASCENDC_TPL_UI_LIST, 1, 2, 3, 4, 5, 6, 7, 8)));
