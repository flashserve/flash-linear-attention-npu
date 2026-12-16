// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(ChunkKdaFwd,
    ASCENDC_TPL_UINT_DECL(FWD_MODE, 2, ASCENDC_TPL_UI_LIST, 0, 1, 2));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
        ASCENDC_TPL_UINT_SEL(FWD_MODE, ASCENDC_TPL_UI_LIST, 1, 2)));
