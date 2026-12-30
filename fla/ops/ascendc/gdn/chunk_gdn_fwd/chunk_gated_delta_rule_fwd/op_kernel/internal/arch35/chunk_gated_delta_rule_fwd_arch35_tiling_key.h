/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#ifndef CHUNK_GATED_DELTA_RULE_FWD_ARCH35_TILING_KEY_H
#define CHUNK_GATED_DELTA_RULE_FWD_ARCH35_TILING_KEY_H

#if defined(ASCENDC_TPL_PRE)
#include "kernel_type.h"
#endif
#include "ascendc/host_api/tiling/template_argument.h"

// Keep the dtype values stable across host and device compilation.  The
// template selector below restricts each device image to its actual input
// dtype, while host tiling passes the dtype observed on the input descriptor.
#define GDN_TPL_FP16 0
#define GDN_TPL_BF16 1

ASCENDC_TPL_ARGS_DECL(ChunkGatedDeltaRuleFwd,
    ASCENDC_TPL_DTYPE_DECL(D_T_Q, GDN_TPL_FP16, GDN_TPL_BF16),
    ASCENDC_TPL_UINT_DECL(ROUTE, 9, ASCENDC_TPL_UI_LIST, 1, 2, 32, 64, 301),
    ASCENDC_TPL_BOOL_DECL(DUAL_CONSUMER, 0, 1)
);

// Phase 6 accepts both Q dtypes, while chunk32/chunk64 are BF16-only.
#define GDN_FWD_ARCH35_FP16_ROUTES 1, 2
#if !defined(ORIG_DTYPE_Q) || ((ORIG_DTYPE_Q == DT_BF16) && \
    defined(ORIG_DTYPE_INITIAL_STATE) && \
    ((ORIG_DTYPE_INITIAL_STATE == DT_FLOAT) || (ORIG_DTYPE_INITIAL_STATE == DT_BF16)))
#define GDN_FWD_ARCH35_ROUTES 1, 2, 32, 64, 301
#else
#define GDN_FWD_ARCH35_ROUTES 1, 2, 32, 64
#endif

#if !defined(ORIG_DTYPE_Q) || (ORIG_DTYPE_Q == DT_FLOAT16)
#define GDN_FWD_ARCH35_FP16_SEL \
    ASCENDC_TPL_ARGS_SEL( \
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2), \
        ASCENDC_TPL_DTYPE_SEL(D_T_Q, GDN_TPL_FP16), \
        ASCENDC_TPL_UINT_SEL(ROUTE, ASCENDC_TPL_UI_LIST, GDN_FWD_ARCH35_FP16_ROUTES), \
        ASCENDC_TPL_BOOL_SEL(DUAL_CONSUMER, 0))
#endif
#if !defined(ORIG_DTYPE_Q) || (ORIG_DTYPE_Q == DT_BF16)
#define GDN_FWD_ARCH35_BF16_SEL \
    ASCENDC_TPL_ARGS_SEL( \
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2), \
        ASCENDC_TPL_DTYPE_SEL(D_T_Q, GDN_TPL_BF16), \
        ASCENDC_TPL_UINT_SEL(ROUTE, ASCENDC_TPL_UI_LIST, GDN_FWD_ARCH35_ROUTES), \
        ASCENDC_TPL_BOOL_SEL(DUAL_CONSUMER, 0))
#endif

#if defined(GDN_FWD_ARCH35_FP16_SEL) && defined(GDN_FWD_ARCH35_BF16_SEL)
ASCENDC_TPL_SEL(GDN_FWD_ARCH35_FP16_SEL, GDN_FWD_ARCH35_BF16_SEL);
#elif defined(GDN_FWD_ARCH35_FP16_SEL)
ASCENDC_TPL_SEL(GDN_FWD_ARCH35_FP16_SEL);
#elif defined(GDN_FWD_ARCH35_BF16_SEL)
ASCENDC_TPL_SEL(GDN_FWD_ARCH35_BF16_SEL);
#endif
#undef GDN_FWD_ARCH35_ROUTES
#undef GDN_FWD_ARCH35_FP16_ROUTES
#ifdef GDN_FWD_ARCH35_FP16_SEL
#undef GDN_FWD_ARCH35_FP16_SEL
#endif
#ifdef GDN_FWD_ARCH35_BF16_SEL
#undef GDN_FWD_ARCH35_BF16_SEL
#endif

#endif // CHUNK_GATED_DELTA_RULE_FWD_ARCH35_TILING_KEY_H
