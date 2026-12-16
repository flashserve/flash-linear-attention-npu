// Copyright (c) 2026 Tianjin University, Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
#pragma once

#include "ascendc/host_api/tiling/template_argument.h"

#define RKDA_TPL_COMPAT 0
#define RKDA_TPL_V_FIRST 1
#define RKDA_TPL_K_FIRST 2
#define RKDA_TPL_V_FIRST_FUSED 3
#define RKDA_TPL_K_FIRST_FUSED 4
#define RKDA_TPL_DECODE64_PRE 5
#define RKDA_TPL_DECODE64_RAW 6

ASCENDC_TPL_ARGS_DECL(RecurrentKda,
    ASCENDC_TPL_UINT_DECL(KERNEL_MODE, ASCENDC_TPL_4_BW, ASCENDC_TPL_UI_LIST,
        RKDA_TPL_COMPAT, RKDA_TPL_V_FIRST, RKDA_TPL_K_FIRST, RKDA_TPL_V_FIRST_FUSED, RKDA_TPL_K_FIRST_FUSED,
        RKDA_TPL_DECODE64_PRE, RKDA_TPL_DECODE64_RAW));

// Short and decode use the existing mode numbers on Arch22. Filter only
// required dtypes here; shape, layout and optional inputs are checked by Host.
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_UINT_SEL(KERNEL_MODE, ASCENDC_TPL_UI_LIST,
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && defined(ORIG_DTYPE_QUERY) && \
    defined(ORIG_DTYPE_INITIAL_STATE) && defined(ORIG_DTYPE_GATE) && defined(ORIG_DTYPE_BETA)
#if ORIG_DTYPE_INITIAL_STATE == DT_FLOAT && ORIG_DTYPE_BETA == ORIG_DTYPE_QUERY
#if ORIG_DTYPE_GATE == DT_FLOAT
            RKDA_TPL_V_FIRST, RKDA_TPL_K_FIRST,
#if ORIG_DTYPE_QUERY != DT_FLOAT
            RKDA_TPL_V_FIRST_FUSED, RKDA_TPL_DECODE64_PRE,
#endif
#elif ORIG_DTYPE_GATE == ORIG_DTYPE_QUERY
            RKDA_TPL_K_FIRST_FUSED, RKDA_TPL_DECODE64_RAW,
#endif
#endif
            RKDA_TPL_COMPAT
#else
            RKDA_TPL_COMPAT, RKDA_TPL_V_FIRST, RKDA_TPL_K_FIRST, RKDA_TPL_V_FIRST_FUSED, RKDA_TPL_K_FIRST_FUSED,
            RKDA_TPL_DECODE64_PRE, RKDA_TPL_DECODE64_RAW
#endif
        )));
