/**
 * Copyright (c) 2025 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file causal_conv1d_tiling_key.h
 * \brief CausalConv1d tiling template key definitions.
 */

#ifndef __CAUSAL_CONV1D_TILING_KEY_H__
#define __CAUSAL_CONV1D_TILING_KEY_H__

#include "causal_conv1d_tiling_data.h"
#include "ascendc/host_api/tiling/template_argument.h"

#define CAUSAL_CONV1D_TPL_RUN_MODE_FN 0
#define CAUSAL_CONV1D_TPL_RUN_MODE_UPDATE 1
#define CAUSAL_CONV1D_TPL_WIDTH_RUNTIME 0
#define CAUSAL_CONV1D_TPL_WIDTH_2 1
#define CAUSAL_CONV1D_TPL_WIDTH_3 2
#define CAUSAL_CONV1D_TPL_WIDTH_4 3
#define CAUSAL_CONV1D_TPL_STRIDE_4096 0
#define CAUSAL_CONV1D_TPL_STRIDE_5120 1
#define CAUSAL_CONV1D_TPL_STRIDE_8192 2
ASCENDC_TPL_ARGS_DECL(CausalConv1d,
                      ASCENDC_TPL_UINT_DECL(runModeKey, 1, ASCENDC_TPL_UI_LIST, CAUSAL_CONV1D_TPL_RUN_MODE_FN,
                                            CAUSAL_CONV1D_TPL_RUN_MODE_UPDATE),
                      ASCENDC_TPL_UINT_DECL(widthKey, 2, ASCENDC_TPL_UI_LIST, CAUSAL_CONV1D_TPL_WIDTH_RUNTIME,
                                            CAUSAL_CONV1D_TPL_WIDTH_2, CAUSAL_CONV1D_TPL_WIDTH_3,
                                            CAUSAL_CONV1D_TPL_WIDTH_4),
                      ASCENDC_TPL_UINT_DECL(strideKey, 2, ASCENDC_TPL_UI_LIST, CAUSAL_CONV1D_TPL_STRIDE_4096,
                                            CAUSAL_CONV1D_TPL_STRIDE_5120, CAUSAL_CONV1D_TPL_STRIDE_8192));

#define CAUSAL_CONV1D_TPL_SEL_ENTRY(RUN_MODE, WIDTH, STRIDE)                                                  \
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(runModeKey, ASCENDC_TPL_UI_LIST, RUN_MODE),                    \
                         ASCENDC_TPL_UINT_SEL(widthKey, ASCENDC_TPL_UI_LIST, WIDTH),                          \
                         ASCENDC_TPL_UINT_SEL(strideKey, ASCENDC_TPL_UI_LIST, STRIDE),                        \
                         ASCENDC_TPL_TILING_STRUCT_SEL(CausalConv1dTilingData))

ASCENDC_TPL_SEL(
    CAUSAL_CONV1D_TPL_SEL_ENTRY(CAUSAL_CONV1D_TPL_RUN_MODE_UPDATE, CAUSAL_CONV1D_TPL_WIDTH_RUNTIME,
                                CAUSAL_CONV1D_TPL_STRIDE_4096),
    CAUSAL_CONV1D_TPL_SEL_ENTRY(CAUSAL_CONV1D_TPL_RUN_MODE_UPDATE, CAUSAL_CONV1D_TPL_WIDTH_RUNTIME,
                                CAUSAL_CONV1D_TPL_STRIDE_5120),
    CAUSAL_CONV1D_TPL_SEL_ENTRY(CAUSAL_CONV1D_TPL_RUN_MODE_UPDATE, CAUSAL_CONV1D_TPL_WIDTH_RUNTIME,
                                CAUSAL_CONV1D_TPL_STRIDE_8192),
    CAUSAL_CONV1D_TPL_SEL_ENTRY(CAUSAL_CONV1D_TPL_RUN_MODE_FN, CAUSAL_CONV1D_TPL_WIDTH_2,
                                CAUSAL_CONV1D_TPL_STRIDE_4096),
    CAUSAL_CONV1D_TPL_SEL_ENTRY(CAUSAL_CONV1D_TPL_RUN_MODE_FN, CAUSAL_CONV1D_TPL_WIDTH_3,
                                CAUSAL_CONV1D_TPL_STRIDE_4096),
    CAUSAL_CONV1D_TPL_SEL_ENTRY(CAUSAL_CONV1D_TPL_RUN_MODE_FN, CAUSAL_CONV1D_TPL_WIDTH_4,
                                CAUSAL_CONV1D_TPL_STRIDE_4096));

#undef CAUSAL_CONV1D_TPL_SEL_ENTRY

#endif
