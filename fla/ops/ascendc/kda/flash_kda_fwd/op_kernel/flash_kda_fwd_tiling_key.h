/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#pragma once
#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(FlashKdaFwd, ASCENDC_TPL_BOOL_DECL(SAVE_CACHE, 0, 1), ASCENDC_TPL_BOOL_DECL(GENERAL_GATE, 0, 1),
                      ASCENDC_TPL_BOOL_DECL(SMALL_BH, 0, 1));
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_BOOL_SEL(SAVE_CACHE, 0, 1), ASCENDC_TPL_BOOL_SEL(GENERAL_GATE, 0, 1),
                                     ASCENDC_TPL_BOOL_SEL(SMALL_BH, 0)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_BOOL_SEL(SAVE_CACHE, 0), ASCENDC_TPL_BOOL_SEL(GENERAL_GATE, 0),
                                     ASCENDC_TPL_BOOL_SEL(SMALL_BH, 1)));
