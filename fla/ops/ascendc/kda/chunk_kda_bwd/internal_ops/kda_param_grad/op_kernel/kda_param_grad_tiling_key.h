// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once
#include <cstdint>
#include "ascendc/host_api/tiling/template_argument.h"
ASCENDC_TPL_ARGS_DECL(KdaParamGrad, ASCENDC_TPL_BOOL_DECL(PACKED, 0, 1));
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_BOOL_SEL(PACKED, 0)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_BOOL_SEL(PACKED, 1)));

struct KdaParamGradTiling {
    int64_t sequences, heads, tokens;
    int64_t slots;
    float scale, lower;
    bool qkTokenMajor, vTokenMajor;
};
