// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once
#include <cstdint>
#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(KdaStateScan, ASCENDC_TPL_BOOL_DECL(WIDE, 0, 1));
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_BOOL_SEL(WIDE, 0)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_BOOL_SEL(WIDE, 1)));

struct KdaStateScanTiling {
    int64_t sequences;
    int64_t heads;
    int64_t keyHeads;
    int64_t tokens;
    int64_t chunk;
    float logBase;
    float epsilon;
    float sigmoidScale;
    bool tokenMajor;
    bool normalize;
    bool packed;
    bool hasInitial;
};
