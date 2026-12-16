// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(ChunkGatedDeltaRuleFwdH,
    ASCENDC_TPL_UINT_DECL(V_DIM, 2, ASCENDC_TPL_UI_LIST, 0, 128, 256));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
        ASCENDC_TPL_UINT_SEL(V_DIM, ASCENDC_TPL_UI_LIST, 128)),
// The Arch22 FP32 preload path requires K=V=128.
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 2201 || !defined(ORIG_DTYPE_K) || ORIG_DTYPE_K != DT_FLOAT
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
        ASCENDC_TPL_UINT_SEL(V_DIM, ASCENDC_TPL_UI_LIST, 256)),
#endif
);
