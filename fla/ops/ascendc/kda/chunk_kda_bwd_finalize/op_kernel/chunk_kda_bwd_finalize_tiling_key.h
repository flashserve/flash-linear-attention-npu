// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "ascendc/host_api/tiling/template_argument.h"

// UINT encodes the declaration index. Start at zero to preserve the existing launch IDs.
ASCENDC_TPL_ARGS_DECL(ChunkKdaBwdFinalize,
    ASCENDC_TPL_UINT_DECL(FINALIZE_MODE, 9, ASCENDC_TPL_UI_RANGE, 1, 0, 302));

ASCENDC_TPL_SEL(
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ == 3510
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
        ASCENDC_TPL_UINT_SEL(FINALIZE_MODE, ASCENDC_TPL_UI_LIST, 1, 2, 3, 4)),
#endif
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 3510
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 2201 || !defined(ORIG_DTYPE_Q) || ORIG_DTYPE_Q != DT_FLOAT
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
        ASCENDC_TPL_UINT_SEL(FINALIZE_MODE, ASCENDC_TPL_UI_LIST, 101, 102)),
#endif
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 2201 || !defined(ORIG_DTYPE_Q) || ORIG_DTYPE_Q == DT_FLOAT
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_UINT_SEL(FINALIZE_MODE, ASCENDC_TPL_UI_LIST, 201, 202)),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
        ASCENDC_TPL_UINT_SEL(FINALIZE_MODE, ASCENDC_TPL_UI_LIST, 301, 302)),
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 2201
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
        ASCENDC_TPL_UINT_SEL(FINALIZE_MODE, ASCENDC_TPL_UI_LIST, 203)),
#endif
#endif
#endif
);
