#pragma once
#include <cstdint>
#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(KdaBwdScan, ASCENDC_TPL_BOOL_DECL(IS_VARIABLE, 0, 1));
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_BOOL_SEL(IS_VARIABLE, 0)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_BOOL_SEL(IS_VARIABLE, 1)));

struct KdaBwdScanTiling {
    int64_t batch;
    int64_t heads;
    int64_t tokens;
    int64_t sequences;
    int64_t chunks;
    float scale;
};
